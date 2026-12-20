#include "llama-seismic-io.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <queue>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#ifdef _WIN32
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    include <malloc.h>
#else
#    include <cerrno>
#    include <fcntl.h>
#    include <sys/stat.h>
#    include <unistd.h>
#endif

// ============================================================================
// Brick 1: llama_moe_predictor implementation
// ============================================================================

struct llama_moe_predictor::impl {
    struct edge {
        uint16_t dst    = 0;
        float    weight = 0.0f;
    };

    int32_t n_layers  = 0;
    int32_t n_experts = 0;
    int32_t top_edges = 16;

    // Sparse top-K outgoing edges per (layer, src_expert) -> dst_expert in next layer
    // Size: n_layers * n_experts * top_edges
    std::vector<edge> edges;

    // Per-layer EMA frequency prior: n_layers * n_experts
    std::vector<float> freq;

    // Sequence state
    int32_t              last_layer = -1;
    std::vector<int32_t> last_experts;

    // Last predictions per layer for online hit-rate evaluation
    std::vector<std::vector<int32_t>> last_preds;

    // Scratch buffers to avoid per-call heap allocations
    std::vector<int32_t> uniq_buf;
    std::vector<float>   score_buf;
    std::vector<int32_t> idx_buf;

    // Stats
    llama_moe_predictor_stats stats;

    // Hyperparameters
    static constexpr float EDGE_DECAY   = 0.94f;
    static constexpr float FREQ_DECAY   = 0.985f;
    static constexpr float PRIOR_WEIGHT = 0.15f;

    impl(int32_t nl, int32_t ne, int32_t te)
        : n_layers(std::max<int32_t>(1, nl))
        , n_experts(std::max<int32_t>(1, ne))
        , top_edges(std::max<int32_t>(4, te))
        , edges((size_t) n_layers * (size_t) n_experts * (size_t) top_edges)
        , freq((size_t) n_layers * (size_t) n_experts, 0.0f)
        , last_preds((size_t) n_layers)
        , score_buf((size_t) n_experts, 0.0f)
        , idx_buf((size_t) n_experts, 0) {}

    void update_edge(int32_t src_layer, int32_t src_e, int32_t dst_e) {
        edge * row = edges.data() + ((size_t) src_layer * (size_t) n_experts + (size_t) src_e) * (size_t) top_edges;
        int32_t found   = -1;
        int32_t min_idx = 0;
        float   min_w   = row[0].weight;

        for (int32_t i = 0; i < top_edges; ++i) {
            row[i].weight *= EDGE_DECAY;
            if (row[i].weight > 0.0f && (int32_t) row[i].dst == dst_e) {
                found = i;
            }
            if (row[i].weight < min_w) {
                min_w   = row[i].weight;
                min_idx = i;
            }
        }

        if (found >= 0) {
            row[found].weight += 1.0f;
        } else {
            row[min_idx].dst    = (uint16_t) dst_e;
            row[min_idx].weight = 1.0f;
        }
    }

    void observe(int32_t layer, const int32_t * experts, size_t n_sel) {
        if (layer < 0 || layer >= n_layers || experts == nullptr || n_sel == 0) {
            return;
        }

        // Deduplicate selected experts
        uniq_buf.clear();
        for (size_t i = 0; i < n_sel; ++i) {
            const int32_t e = experts[i];
            if (e < 0 || e >= n_experts) {
                continue;
            }
            if (std::find(uniq_buf.begin(), uniq_buf.end(), e) == uniq_buf.end()) {
                uniq_buf.push_back(e);
            }
        }
        if (uniq_buf.empty()) {
            return;
        }

        stats.layers_observed++;

        // Score any prediction previously made for this layer
        const auto & pred = last_preds[(size_t) layer];
        if (!pred.empty()) {
            uint64_t hits = 0;
            for (int32_t e : uniq_buf) {
                if (std::find(pred.begin(), pred.end(), e) != pred.end()) {
                    hits++;
                }
            }
            stats.predictions_total += uniq_buf.size();
            stats.predictions_hit   += hits;
            last_preds[(size_t) layer].clear();
        }

        // Update EMA frequency prior for this layer
        float * f_row = freq.data() + (size_t) layer * (size_t) n_experts;
        for (int32_t e = 0; e < n_experts; ++e) {
            f_row[e] *= FREQ_DECAY;
        }
        for (int32_t e : uniq_buf) {
            f_row[e] += 1.0f;
        }

        // Update inter-layer transition edges if we have a preceding layer in this forward pass
        if (last_layer >= 0 && last_layer < layer && !last_experts.empty()) {
            for (int32_t src_e : last_experts) {
                for (int32_t dst_e : uniq_buf) {
                    update_edge(last_layer, src_e, dst_e);
                }
            }
        }

        last_layer   = layer;
        last_experts = uniq_buf;
    }

    void predict(
        int32_t from_layer,
        const int32_t * from_experts,
        size_t n_from,
        int32_t target_layer,
        int32_t k_pred,
        std::vector<int32_t> & out_experts,
        bool record_for_eval,
        int32_t k_eval) {
        out_experts.clear();
        if (from_layer < 0 || from_layer >= n_layers ||
            target_layer < 0 || target_layer >= n_layers ||
            k_pred <= 0) {
            return;
        }

        const int32_t k = std::min<int32_t>(k_pred, n_experts);
        const float * f_row = freq.data() + (size_t) target_layer * (size_t) n_experts;

        // Base score from target layer frequency prior
        for (int32_t e = 0; e < n_experts; ++e) {
            score_buf[(size_t) e] = PRIOR_WEIGHT * f_row[e];
            idx_buf[(size_t) e]   = e;
        }

        // Accumulate transition weights from active experts at from_layer
        if (from_experts != nullptr && n_from > 0) {
            for (size_t i = 0; i < n_from; ++i) {
                const int32_t src_e = from_experts[i];
                if (src_e < 0 || src_e >= n_experts) {
                    continue;
                }
                const edge * row = edges.data() + ((size_t) from_layer * (size_t) n_experts + (size_t) src_e) * (size_t) top_edges;
                for (int32_t j = 0; j < top_edges; ++j) {
                    if (row[j].weight > 0.0f && (int32_t) row[j].dst < n_experts) {
                        score_buf[row[j].dst] += row[j].weight;
                    }
                }
            }
        }

        std::partial_sort(
            idx_buf.begin(),
            idx_buf.begin() + k,
            idx_buf.end(),
            [this](int32_t a, int32_t b) {
                return score_buf[(size_t) a] > score_buf[(size_t) b];
            });

        out_experts.reserve((size_t) k);
        for (int32_t i = 0; i < k; ++i) {
            const int32_t e = idx_buf[(size_t) i];
            if (score_buf[(size_t) e] <= 0.0f) {
                break;
            }
            out_experts.push_back(e);
        }

        if (record_for_eval) {
            const size_t n_eval = (k_eval > 0) ? std::min<size_t>((size_t) k_eval, out_experts.size()) : out_experts.size();
            last_preds[(size_t) target_layer].assign(out_experts.begin(), out_experts.begin() + n_eval);
        }
    }
};

llama_moe_predictor::llama_moe_predictor(int32_t n_layers, int32_t n_experts, int32_t top_edges)
    : pimpl(std::make_unique<impl>(n_layers, n_experts, top_edges)) {}

llama_moe_predictor::~llama_moe_predictor() = default;

void llama_moe_predictor::observe(int32_t layer, const int32_t * experts, size_t n_experts_sel) {
    pimpl->observe(layer, experts, n_experts_sel);
}

void llama_moe_predictor::predict(
    int32_t from_layer,
    const int32_t * from_experts,
    size_t n_from,
    int32_t target_layer,
    int32_t k_pred,
    std::vector<int32_t> & out_experts,
    bool record_for_eval,
    int32_t k_eval) {
    pimpl->predict(from_layer, from_experts, n_from, target_layer, k_pred, out_experts, record_for_eval, k_eval);
}

void llama_moe_predictor::reset_sequence() {
    pimpl->last_layer = -1;
    pimpl->last_experts.clear();
}

llama_moe_predictor_stats llama_moe_predictor::get_stats() const {
    return pimpl->stats;
}

// ============================================================================
// Brick 2A: llama_seismic_file (Cross-platform direct uncached positional reader)
// ============================================================================

namespace {

struct aligned_tls_buffer {
    uint8_t * ptr   = nullptr;
    size_t    cap   = 0;
    size_t    align = 4096;
#ifdef _WIN32
    HANDLE    hEvent = nullptr;
#endif

    ~aligned_tls_buffer() {
        release_buf();
#ifdef _WIN32
        if (hEvent != nullptr) {
            CloseHandle(hEvent);
            hEvent = nullptr;
        }
#endif
    }

    void release_buf() {
        if (ptr != nullptr) {
#ifdef _WIN32
            _aligned_free(ptr);
#else
            free(ptr);
#endif
            ptr = nullptr;
            cap = 0;
        }
    }

    uint8_t * ensure(size_t needed, size_t req_align) {
        const size_t a = std::max<size_t>(req_align, 4096);
        if (ptr != nullptr && cap >= needed && align >= a) {
            return ptr;
        }
        release_buf();
        const size_t alloc_size = ((needed + a - 1) / a) * a;
#ifdef _WIN32
        ptr = (uint8_t *) _aligned_malloc(alloc_size, a);
#else
        void * p = nullptr;
        if (posix_memalign(&p, a, alloc_size) == 0) {
            ptr = (uint8_t *) p;
        } else {
            ptr = nullptr;
        }
#endif
        if (ptr != nullptr) {
            cap   = alloc_size;
            align = a;
        }
        return ptr;
    }

#ifdef _WIN32
    HANDLE ensure_event() {
        if (hEvent == nullptr) {
            hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        } else {
            ResetEvent(hEvent);
        }
        return hEvent;
    }
#endif
};

aligned_tls_buffer & get_tls_bounce() {
    thread_local aligned_tls_buffer tls;
    return tls;
}

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string & s) {
    if (s.empty()) {
        return {};
    }
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), nullptr, 0);
    if (n <= 0) {
        return {};
    }
    std::wstring w((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), w.data(), n);
    return w;
}
#endif

} // namespace

struct llama_seismic_file::impl {
    std::string path_str;
    uint64_t    size_bytes = 0;
    size_t      align      = 4096;
    bool        direct_io  = false;
#ifdef _WIN32
    HANDLE      handle     = INVALID_HANDLE_VALUE;
#else
    int         fd         = -1;
#endif

    ~impl() { close(); }

    void close() {
#ifdef _WIN32
        if (handle != INVALID_HANDLE_VALUE) {
            CloseHandle(handle);
            handle = INVALID_HANDLE_VALUE;
        }
#else
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
#endif
        size_bytes = 0;
        direct_io  = false;
    }

    bool open(const std::string & p, bool want_direct) {
        close();
        path_str = p;
        align    = 4096;

#ifdef _WIN32
        const std::wstring wpath = utf8_to_wide(p);
        if (wpath.empty()) {
            return false;
        }
        const DWORD share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
        if (want_direct) {
            handle = CreateFileW(
                wpath.c_str(),
                GENERIC_READ,
                share,
                nullptr,
                OPEN_EXISTING,
                FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                nullptr);
            if (handle != INVALID_HANDLE_VALUE) {
                direct_io = true;
            }
        }
        if (handle == INVALID_HANDLE_VALUE) {
            handle = CreateFileW(
                wpath.c_str(),
                GENERIC_READ,
                share,
                nullptr,
                OPEN_EXISTING,
                FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                nullptr);
            direct_io = false;
        }
        if (handle == INVALID_HANDLE_VALUE) {
            return false;
        }
        LARGE_INTEGER li = {};
        if (!GetFileSizeEx(handle, &li) || li.QuadPart < 0) {
            close();
            return false;
        }
        size_bytes = (uint64_t) li.QuadPart;
        return true;
#elif defined(__linux__)
        if (want_direct) {
            fd = ::open(p.c_str(), O_RDONLY | O_DIRECT);
            if (fd >= 0) {
                direct_io = true;
            }
        }
        if (fd < 0) {
            fd = ::open(p.c_str(), O_RDONLY);
            direct_io = false;
        }
        if (fd < 0) {
            return false;
        }
        struct stat st = {};
        if (fstat(fd, &st) != 0 || st.st_size < 0) {
            close();
            return false;
        }
        size_bytes = (uint64_t) st.st_size;
        return true;
#elif defined(__APPLE__)
        fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) {
            return false;
        }
        if (want_direct && fcntl(fd, F_NOCACHE, 1) != -1) {
            direct_io = true;
        }
        struct stat st = {};
        if (fstat(fd, &st) != 0 || st.st_size < 0) {
            close();
            return false;
        }
        size_bytes = (uint64_t) st.st_size;
        return true;
#else
        return false;
#endif
    }

    bool is_open() const {
#ifdef _WIN32
        return handle != INVALID_HANDLE_VALUE;
#else
        return fd >= 0;
#endif
    }

    bool pread_exact(uint64_t offset, size_t len, void * dst) const {
        if (!is_open() || dst == nullptr) {
            return false;
        }
        if (len == 0) {
            return true;
        }
        if (offset > size_bytes || len > size_bytes - offset) {
            return false;
        }

        const size_t a = align;
        constexpr size_t MAX_CHUNK = 16ull * 1024 * 1024; // 16 MiB aligned chunks

        aligned_tls_buffer & tls = get_tls_bounce();
        uint8_t * out_ptr = (uint8_t *) dst;

        size_t copied = 0;
        while (copied < len) {
            const uint64_t cur_off       = offset + copied;
            const uint64_t aligned_start = cur_off & ~((uint64_t) a - 1);
            const size_t   skew          = (size_t) (cur_off - aligned_start);
            const size_t   rem           = len - copied;
            const size_t   max_useful    = MAX_CHUNK - skew;
            const size_t   take          = std::min(rem, max_useful);
            const size_t   read_len      = ((skew + take + a - 1) / a) * a;

            uint8_t * bounce = tls.ensure(read_len, a);
            if (bounce == nullptr) {
                return false;
            }

            const size_t need_bytes = skew + take;
            size_t got = 0;

            while (got < need_bytes) {
                const uint64_t io_off = aligned_start + got;
                const size_t   io_req = read_len - got;
#ifdef _WIN32
                HANDLE ev = tls.ensure_event();
                if (ev == nullptr) {
                    return false;
                }
                OVERLAPPED ov = {};
                ov.Offset     = (DWORD) (io_off & 0xFFFFFFFFULL);
                ov.OffsetHigh = (DWORD) (io_off >> 32);
                ov.hEvent     = ev;

                DWORD n_read = 0;
                BOOL ok = ReadFile(handle, bounce + got, (DWORD) io_req, nullptr, &ov);
                if (!ok) {
                    const DWORD err = GetLastError();
                    if (err != ERROR_IO_PENDING) {
                        return false;
                    }
                }
                if (!GetOverlappedResult(handle, &ov, &n_read, TRUE)) {
                    const DWORD err = GetLastError();
                    if (err == ERROR_HANDLE_EOF && got + n_read >= need_bytes) {
                        got += n_read;
                        break;
                    }
                    return false;
                }
                if (n_read == 0) {
                    return false;
                }
                got += (size_t) n_read;
#else
                const ssize_t n_read = ::pread(fd, bounce + got, io_req, (off_t) io_off);
                if (n_read < 0) {
                    if (errno == EINTR) {
                        continue;
                    }
                    return false;
                }
                if (n_read == 0) {
                    return false;
                }
                got += (size_t) n_read;
#endif
                if (got >= need_bytes) {
                    break;
                }
                // For direct I/O short reads, rewind to sector boundary
                if (direct_io) {
                    const size_t aligned_got = got & ~(a - 1);
                    if (aligned_got == 0) {
                        return false;
                    }
                    got = aligned_got;
                }
            }

            std::memcpy(out_ptr + copied, bounce + skew, take);
            copied += take;
        }

        return true;
    }
};

llama_seismic_file::llama_seismic_file() : pimpl(std::make_unique<impl>()) {}
llama_seismic_file::~llama_seismic_file() = default;

bool llama_seismic_file::open(const std::string & path, bool use_direct_io) {
    return pimpl->open(path, use_direct_io);
}
void llama_seismic_file::close() { pimpl->close(); }
bool llama_seismic_file::is_open() const { return pimpl->is_open(); }
bool llama_seismic_file::has_direct_io() const { return pimpl->direct_io; }
size_t llama_seismic_file::alignment() const { return pimpl->align; }
uint64_t llama_seismic_file::file_size() const { return pimpl->size_bytes; }
const std::string & llama_seismic_file::path() const { return pimpl->path_str; }
bool llama_seismic_file::pread_exact(uint64_t offset, size_t len, void * dst) const {
    return pimpl->pread_exact(offset, len, dst);
}

// ============================================================================
// Brick 2B: llama_seismic_io (3-tier priority scheduler + Tier-2 RAM LRU)
// ============================================================================

namespace {

struct span_key {
    int32_t  file_id = -1;
    uint64_t offset  = 0;
    size_t   size    = 0;

    bool operator==(const span_key & o) const {
        return file_id == o.file_id && offset == o.offset && size == o.size;
    }
};

struct span_key_hash {
    size_t operator()(const span_key & k) const noexcept {
        uint64_t h = (uint64_t) k.file_id * 0x9E3779B97F4A7C15ULL;
        h ^= k.offset + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h ^= (uint64_t) k.size + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        return (size_t) h;
    }
};

} // namespace

struct llama_seismic_io::impl {
    struct reg_file {
        std::unique_ptr<llama_seismic_file> file;
        const uint8_t * mmap_addr = nullptr;
        size_t          mmap_size = 0;
    };

    struct cache_node {
        span_key                                    key;
        std::shared_ptr<const std::vector<uint8_t>> data;
        bool                                        from_speculative = false;
        bool                                        spec_counted     = false;
    };

    struct inflight_entry {
        span_key                                    key;
        std::atomic<bool>                           claimed{false};
        std::atomic<bool>                           promoted{false};
        std::mutex                                  mtx;
        std::condition_variable                     cv;
        bool                                        done = false;
        bool                                        ok   = false;
        std::shared_ptr<const std::vector<uint8_t>> data;
        bool                                        from_speculative = false;
    };

    struct io_task {
        llama_seismic_priority           prio           = LLAMA_SEISMIC_PRIO_SPECULATIVE;
        uint64_t                         deadline_epoch = UINT64_MAX;
        uint64_t                         seq            = 0;
        std::shared_ptr<inflight_entry>  entry;

        // std::priority_queue puts the "greatest" element on top, so invert comparison
        bool operator<(const io_task & o) const {
            if (prio != o.prio) {
                return (uint8_t) prio > (uint8_t) o.prio; // lower enum value = higher priority
            }
            if (deadline_epoch != o.deadline_epoch) {
                return deadline_epoch > o.deadline_epoch; // earlier deadline first
            }
            return seq > o.seq; // FIFO tie-breaker
        }
    };

    llama_seismic_io_config cfg;
    std::vector<reg_file>   files;
    mutable std::mutex      files_mtx;

    // Tier-2 RAM LRU cache + in-flight coalescing table
    mutable std::mutex cache_mtx;
    std::list<cache_node> lru_list;
    std::unordered_map<span_key, std::list<cache_node>::iterator, span_key_hash> lru_map;
    std::unordered_map<span_key, std::shared_ptr<inflight_entry>, span_key_hash> inflight_map;
    size_t cache_used_bytes = 0;

    // Priority work queue
    std::mutex              queue_mtx;
    std::condition_variable queue_cv;
    std::condition_variable drain_cv;
    std::priority_queue<io_task> queue;
    uint64_t                next_seq     = 0;
    size_t                  active_tasks = 0;
    bool                    stop         = false;

    std::vector<std::thread> workers;

    // Monotonic execution epoch
    std::atomic<uint64_t> epoch{0};

    // Stats (atomic for lock-free increments)
    std::atomic<uint64_t> direct_bytes_read{0};
    std::atomic<uint64_t> urgent_reads{0};
    std::atomic<uint64_t> demand_misses{0};
    std::atomic<uint64_t> ram_tier_hits{0};
    std::atomic<uint64_t> speculative_prefetches{0};
    std::atomic<uint64_t> speculative_hits{0};
    std::atomic<uint64_t> stale_cancelled{0};
    std::atomic<uint64_t> read_errors{0};

    llama_seismic_probe_result last_probe;

    explicit impl(const llama_seismic_io_config & c) : cfg(c) {
        if (cfg.n_threads < 1) {
            cfg.n_threads = 1;
        }
        if (cfg.n_threads > 16) {
            cfg.n_threads = 16;
        }
        workers.reserve((size_t) cfg.n_threads);
        for (int32_t i = 0; i < cfg.n_threads; ++i) {
            workers.emplace_back([this] { worker_loop(); });
        }
    }

    ~impl() {
        {
            std::lock_guard<std::mutex> lock(queue_mtx);
            stop = true;
        }
        queue_cv.notify_all();
        for (auto & t : workers) {
            if (t.joinable()) {
                t.join();
            }
        }
    }

    int32_t register_file(const std::string & path, const uint8_t * mmap_addr, size_t mmap_size) {
        auto f = std::make_unique<llama_seismic_file>();
        if (!f->open(path, cfg.use_direct_io)) {
            return -1;
        }
        int32_t id = -1;
        {
            std::lock_guard<std::mutex> lock(files_mtx);
            id = (int32_t) files.size();
            files.push_back({ std::move(f), mmap_addr, mmap_size });
        }
        uint64_t reg_size = 0;
        {
            std::lock_guard<std::mutex> lock(files_mtx);
            reg_size = files[(size_t) id].file->file_size();
        }
        if (cfg.run_startup_probe && !last_probe.ok && reg_size >= 8ull * 1024 * 1024) {
            last_probe = probe_file(id, 256 * 1024, 16);
        }
        return id;
    }

    bool resolve_mmap(const uint8_t * ptr, size_t size, int32_t & out_file_id, uint64_t & out_offset) const {
        if (ptr == nullptr || size == 0) {
            return false;
        }
        std::lock_guard<std::mutex> lock(files_mtx);
        for (size_t i = 0; i < files.size(); ++i) {
            const auto & rf = files[i];
            if (rf.mmap_addr != nullptr && ptr >= rf.mmap_addr && ptr + size <= rf.mmap_addr + rf.mmap_size) {
                out_file_id = (int32_t) i;
                out_offset  = (uint64_t) (ptr - rf.mmap_addr);
                return true;
            }
        }
        return false;
    }

    llama_seismic_probe_result probe_file(int32_t file_id, size_t block_size, size_t n_blocks) {
        llama_seismic_probe_result res;
        const llama_seismic_file * f = nullptr;
        {
            std::lock_guard<std::mutex> lock(files_mtx);
            if (file_id < 0 || (size_t) file_id >= files.size()) {
                return res;
            }
            f = files[(size_t) file_id].file.get();
        }
        const uint64_t fsize = f->file_size();
        const size_t   align = f->alignment();
        block_size = ((std::max<size_t>(block_size, align) + align - 1) / align) * align;
        if (fsize < block_size || n_blocks == 0) {
            return res;
        }

        const uint64_t max_off = (fsize - block_size) & ~((uint64_t) align - 1);
        std::vector<uint64_t> offsets(n_blocks, 0);
        for (size_t i = 0; i < n_blocks; ++i) {
            // Spread probe offsets across the file to avoid sequential prefetch bias
            const uint64_t raw = n_blocks > 1 ? (max_off * i) / (n_blocks - 1) : 0;
            offsets[i] = raw & ~((uint64_t) align - 1);
        }

        std::vector<uint8_t> tmp(block_size);
        const auto t0 = std::chrono::steady_clock::now();
        size_t ok_blocks = 0;
        for (size_t i = 0; i < n_blocks; ++i) {
            if (f->pread_exact(offsets[i], block_size, tmp.data())) {
                ok_blocks++;
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();

        if (ok_blocks > 0 && sec > 0.0) {
            res.ok             = true;
            res.direct_io      = f->has_direct_io();
            res.alignment      = align;
            res.bytes_probed   = ok_blocks * block_size;
            res.throughput_gb  = ((double) res.bytes_probed / 1e9) / sec;
            res.avg_latency_us = (sec * 1e6) / (double) ok_blocks;
        }
        return res;
    }

    void cache_insert_locked(const span_key & k, std::shared_ptr<const std::vector<uint8_t>> data, bool from_spec) {
        if (cfg.ram_cache_bytes == 0 || !data || data->size() > cfg.ram_cache_bytes) {
            return;
        }
        auto it = lru_map.find(k);
        if (it != lru_map.end()) {
            lru_list.splice(lru_list.begin(), lru_list, it->second);
            return;
        }
        while (cache_used_bytes + data->size() > cfg.ram_cache_bytes && !lru_list.empty()) {
            const auto & back = lru_list.back();
            cache_used_bytes -= back.data->size();
            lru_map.erase(back.key);
            lru_list.pop_back();
        }
        lru_list.push_front({ k, std::move(data), from_spec, false });
        lru_map[k] = lru_list.begin();
        cache_used_bytes += lru_list.front().data->size();
    }

    void finish_inflight(const std::shared_ptr<inflight_entry> & entry, bool ok, std::shared_ptr<const std::vector<uint8_t>> data) {
        {
            std::lock_guard<std::mutex> lock(cache_mtx);
            if (ok && data) {
                // If already joined by an URGENT caller while in-flight, mark spec_counted so it isn't double-counted on a later LRU hit
                cache_insert_locked(entry->key, data, entry->from_speculative && !entry->promoted.load(std::memory_order_relaxed));
            }
            auto it = inflight_map.find(entry->key);
            if (it != inflight_map.end() && it->second.get() == entry.get()) {
                inflight_map.erase(it);
            }
        }
        {
            std::lock_guard<std::mutex> lock(entry->mtx);
            entry->data = std::move(data);
            entry->ok   = ok;
            entry->done = true;
        }
        entry->cv.notify_all();
    }

    void advance_epoch(uint64_t new_epoch) {
        uint64_t prev = epoch.load(std::memory_order_relaxed);
        while (new_epoch > prev && !epoch.compare_exchange_weak(prev, new_epoch, std::memory_order_relaxed)) {
        }
        // Prune stale SPECULATIVE tasks currently waiting in the priority queue
        std::vector<std::shared_ptr<inflight_entry>> cancelled;
        {
            std::lock_guard<std::mutex> lock(queue_mtx);
            if (!queue.empty()) {
                std::vector<io_task> kept;
                kept.reserve(queue.size());
                while (!queue.empty()) {
                    io_task t = queue.top();
                    queue.pop();
                    if (t.prio == LLAMA_SEISMIC_PRIO_SPECULATIVE &&
                        t.deadline_epoch <= new_epoch &&
                        !t.entry->promoted.load(std::memory_order_relaxed)) {
                        if (!t.entry->claimed.exchange(true, std::memory_order_acq_rel)) {
                            cancelled.push_back(std::move(t.entry));
                            stale_cancelled.fetch_add(1, std::memory_order_relaxed);
                        }
                    } else {
                        kept.push_back(std::move(t));
                    }
                }
                for (auto & t : kept) {
                    queue.push(std::move(t));
                }
            }
        }
        for (auto & e : cancelled) {
            finish_inflight(e, false, nullptr);
        }
    }

    bool is_cached(int32_t file_id, uint64_t offset, size_t size) const {
        const span_key k{ file_id, offset, size };
        std::lock_guard<std::mutex> lock(cache_mtx);
        return lru_map.find(k) != lru_map.end();
    }

    void prefetch_async(int32_t file_id, uint64_t offset, size_t size, llama_seismic_priority prio, uint64_t deadline_epoch) {
        if (file_id < 0 || size == 0) {
            return;
        }
        if (prio == LLAMA_SEISMIC_PRIO_SPECULATIVE && deadline_epoch <= epoch.load(std::memory_order_relaxed)) {
            stale_cancelled.fetch_add(1, std::memory_order_relaxed);
            return;
        }

        const span_key k{ file_id, offset, size };
        std::shared_ptr<inflight_entry> entry;
        {
            std::lock_guard<std::mutex> lock(cache_mtx);
            if (lru_map.find(k) != lru_map.end()) {
                return; // already in Tier-2 RAM warm cache
            }
            if (inflight_map.find(k) != inflight_map.end()) {
                return; // already in flight
            }
            entry = std::make_shared<inflight_entry>();
            entry->key              = k;
            entry->from_speculative = (prio == LLAMA_SEISMIC_PRIO_SPECULATIVE);
            inflight_map[k]         = entry;
        }

        if (prio == LLAMA_SEISMIC_PRIO_SPECULATIVE) {
            speculative_prefetches.fetch_add(1, std::memory_order_relaxed);
        } else if (prio == LLAMA_SEISMIC_PRIO_URGENT) {
            demand_misses.fetch_add(1, std::memory_order_relaxed);
            entry->promoted.store(true, std::memory_order_relaxed);
        }

        {
            std::lock_guard<std::mutex> lock(queue_mtx);
            queue.push({ prio, deadline_epoch, next_seq++, std::move(entry) });
        }
        queue_cv.notify_one();
    }

    std::shared_ptr<const std::vector<uint8_t>> read_urgent(int32_t file_id, uint64_t offset, size_t size) {
        if (file_id < 0 || size == 0) {
            return nullptr;
        }
        urgent_reads.fetch_add(1, std::memory_order_relaxed);

        const span_key k{ file_id, offset, size };
        std::shared_ptr<inflight_entry> entry;
        bool need_push = false;
        bool joined_spec = false;

        {
            std::lock_guard<std::mutex> lock(cache_mtx);
            auto it = lru_map.find(k);
            if (it != lru_map.end()) {
                lru_list.splice(lru_list.begin(), lru_list, it->second);
                ram_tier_hits.fetch_add(1, std::memory_order_relaxed);
                if (it->second->from_speculative && !it->second->spec_counted) {
                    it->second->spec_counted = true;
                    speculative_hits.fetch_add(1, std::memory_order_relaxed);
                }
                return it->second->data;
            }

            auto iit = inflight_map.find(k);
            if (iit != inflight_map.end()) {
                entry = iit->second;
                entry->promoted.store(true, std::memory_order_release);
                joined_spec = entry->from_speculative;
                // Push an URGENT handle so it preempts any queued SPECULATIVE work if not yet claimed
                if (!entry->claimed.load(std::memory_order_acquire)) {
                    need_push = true;
                }
            } else {
                demand_misses.fetch_add(1, std::memory_order_relaxed);
                entry                   = std::make_shared<inflight_entry>();
                entry->key              = k;
                entry->from_speculative = false;
                entry->promoted.store(true, std::memory_order_relaxed);
                inflight_map[k]         = entry;
                need_push               = true;
            }
        }

        if (need_push) {
            {
                std::lock_guard<std::mutex> lock(queue_mtx);
                queue.push({ LLAMA_SEISMIC_PRIO_URGENT, 0, next_seq++, entry });
            }
            queue_cv.notify_one();
        }

        std::unique_lock<std::mutex> lock(entry->mtx);
        entry->cv.wait(lock, [&] { return entry->done; });
        if (entry->ok && entry->data) {
            if (joined_spec) {
                speculative_hits.fetch_add(1, std::memory_order_relaxed);
            }
            return entry->data;
        }
        return nullptr;
    }

    void drain() {
        std::unique_lock<std::mutex> lock(queue_mtx);
        drain_cv.wait(lock, [this] { return queue.empty() && active_tasks == 0; });
    }

    void worker_loop() {
        for (;;) {
            io_task task;
            {
                std::unique_lock<std::mutex> lock(queue_mtx);
                queue_cv.wait(lock, [this] { return stop || !queue.empty(); });
                if (stop && queue.empty()) {
                    return;
                }
                task = std::move(const_cast<io_task &>(queue.top()));
                queue.pop();
                active_tasks++;
            }

            // Skip if another worker already claimed this entry (e.g., via URGENT promotion)
            if (!task.entry->claimed.exchange(true, std::memory_order_acq_rel)) {
                const bool stale =
                    task.prio == LLAMA_SEISMIC_PRIO_SPECULATIVE &&
                    task.deadline_epoch <= epoch.load(std::memory_order_relaxed) &&
                    !task.entry->promoted.load(std::memory_order_acquire);

                if (stale) {
                    stale_cancelled.fetch_add(1, std::memory_order_relaxed);
                    finish_inflight(task.entry, false, nullptr);
                } else {
                    const llama_seismic_file * f = nullptr;
                    {
                        std::lock_guard<std::mutex> flock(files_mtx);
                        if (task.entry->key.file_id >= 0 && (size_t) task.entry->key.file_id < files.size()) {
                            f = files[(size_t) task.entry->key.file_id].file.get();
                        }
                    }

                    auto buf = std::make_shared<std::vector<uint8_t>>(task.entry->key.size);
                    bool ok  = false;
                    if (f != nullptr) {
                        ok = f->pread_exact(task.entry->key.offset, task.entry->key.size, buf->data());
                    }
                    if (ok) {
                        direct_bytes_read.fetch_add(task.entry->key.size, std::memory_order_relaxed);
                        finish_inflight(task.entry, true, std::move(buf));
                    } else {
                        read_errors.fetch_add(1, std::memory_order_relaxed);
                        finish_inflight(task.entry, false, nullptr);
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lock(queue_mtx);
                active_tasks--;
                if (queue.empty() && active_tasks == 0) {
                    drain_cv.notify_all();
                }
            }
        }
    }

    llama_seismic_io_stats get_stats() const {
        llama_seismic_io_stats st;
        st.direct_bytes_read      = direct_bytes_read.load(std::memory_order_relaxed);
        st.urgent_reads           = urgent_reads.load(std::memory_order_relaxed);
        st.demand_misses          = demand_misses.load(std::memory_order_relaxed);
        st.ram_tier_hits          = ram_tier_hits.load(std::memory_order_relaxed);
        st.speculative_prefetches = speculative_prefetches.load(std::memory_order_relaxed);
        st.speculative_hits       = speculative_hits.load(std::memory_order_relaxed);
        st.stale_cancelled        = stale_cancelled.load(std::memory_order_relaxed);
        st.read_errors            = read_errors.load(std::memory_order_relaxed);
        st.ram_cache_cap_bytes    = cfg.ram_cache_bytes;
        {
            std::lock_guard<std::mutex> lock(cache_mtx);
            st.ram_cache_used_bytes = cache_used_bytes;
        }
        return st;
    }
};

llama_seismic_io::llama_seismic_io(const llama_seismic_io_config & cfg)
    : pimpl(std::make_unique<impl>(cfg)) {}

llama_seismic_io::~llama_seismic_io() = default;

int32_t llama_seismic_io::register_file(const std::string & path, const uint8_t * mmap_addr, size_t mmap_size) {
    return pimpl->register_file(path, mmap_addr, mmap_size);
}

bool llama_seismic_io::resolve_mmap(const uint8_t * ptr, size_t size, int32_t & out_file_id, uint64_t & out_offset) const {
    return pimpl->resolve_mmap(ptr, size, out_file_id, out_offset);
}

llama_seismic_probe_result llama_seismic_io::probe_file(int32_t file_id, size_t block_size, size_t n_blocks) {
    return pimpl->probe_file(file_id, block_size, n_blocks);
}

void llama_seismic_io::advance_epoch(uint64_t new_epoch) { pimpl->advance_epoch(new_epoch); }
uint64_t llama_seismic_io::current_epoch() const { return pimpl->epoch.load(std::memory_order_relaxed); }

bool llama_seismic_io::is_cached(int32_t file_id, uint64_t offset, size_t size) const {
    return pimpl->is_cached(file_id, offset, size);
}

void llama_seismic_io::prefetch_async(
    int32_t file_id,
    uint64_t offset,
    size_t size,
    llama_seismic_priority prio,
    uint64_t deadline_epoch) {
    pimpl->prefetch_async(file_id, offset, size, prio, deadline_epoch);
}

std::shared_ptr<const std::vector<uint8_t>> llama_seismic_io::read_urgent(int32_t file_id, uint64_t offset, size_t size) {
    return pimpl->read_urgent(file_id, offset, size);
}

void llama_seismic_io::drain() { pimpl->drain(); }

llama_seismic_io_stats llama_seismic_io::get_stats() const { return pimpl->get_stats(); }
llama_seismic_probe_result llama_seismic_io::get_last_probe() const { return pimpl->last_probe; }
