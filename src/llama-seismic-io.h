#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// ============================================================================
// Brick 1: Online Inter-Layer MoE Expert Predictor
// ============================================================================
// Learns sparse EMA-weighted co-activation transitions (layer L -> L+1) plus
// per-layer recency/frequency priors with <10 us overhead per layer.

struct llama_moe_predictor_stats {
    uint64_t predictions_total = 0;
    uint64_t predictions_hit   = 0;
    uint64_t layers_observed   = 0;

    double hit_rate() const {
        return predictions_total > 0 ? (100.0 * (double) predictions_hit / (double) predictions_total) : 0.0;
    }
};

class llama_moe_predictor {
public:
    llama_moe_predictor(int32_t n_layers, int32_t n_experts, int32_t top_edges = 16);
    ~llama_moe_predictor();

    // Observe the actual experts selected at 'layer' (deduplicates internally),
    // score any prior prediction made for 'layer', and update transition weights
    // from the previously observed layer.
    void observe(int32_t layer, const int32_t * experts, size_t n_experts_sel);

    // Predict top-'k_pred' experts for 'target_layer' given 'from_experts' active
    // at 'from_layer'. Records predictions for accuracy tracking if record_for_eval is true.
    void predict(
        int32_t from_layer,
        const int32_t * from_experts,
        size_t n_from,
        int32_t target_layer,
        int32_t k_pred,
        std::vector<int32_t> & out_experts,
        bool record_for_eval = true,
        int32_t k_eval = 0);

    // Reset token-level sequence state (e.g. start of a new forward pass).
    void reset_sequence();

    llama_moe_predictor_stats get_stats() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

// ============================================================================
// Brick 2: Direct Uncached 3-Tier (VRAM -> RAM -> SSD) Async Priority I/O
//          Engine ("Seismic-style")
// ============================================================================

enum llama_seismic_priority : uint8_t {
    LLAMA_SEISMIC_PRIO_URGENT      = 0, // Demand miss for current layer (preempts all)
    LLAMA_SEISMIC_PRIO_SPECULATIVE = 1, // Predicted L+1 / L+2 expert prefetch
    LLAMA_SEISMIC_PRIO_BACKGROUND  = 2, // Engram cold table / warmup
};

struct llama_seismic_probe_result {
    bool   ok            = false;
    bool   direct_io     = false;
    size_t alignment     = 4096;
    double throughput_gb = 0.0; // Uncached NVMe throughput in GB/s
    double avg_latency_us = 0.0; // Average read latency in microseconds
    size_t bytes_probed  = 0;
};

struct llama_seismic_io_stats {
    uint64_t direct_bytes_read      = 0;
    uint64_t urgent_reads           = 0;
    uint64_t demand_misses          = 0;
    uint64_t ram_tier_hits          = 0;
    uint64_t speculative_prefetches = 0;
    uint64_t speculative_hits       = 0;
    uint64_t stale_cancelled        = 0;
    uint64_t read_errors            = 0;
    size_t   ram_cache_used_bytes   = 0;
    size_t   ram_cache_cap_bytes    = 0;
};

struct llama_seismic_io_config {
    int32_t n_threads        = 8;
    size_t  ram_cache_bytes  = 512ull * 1024 * 1024; // 512 MiB Tier-2 RAM warm pool
    bool    use_direct_io    = true;
    bool    run_startup_probe = true;
};

// Low-level cross-platform direct uncached positional file reader.
// Supports arbitrary unaligned (offset, len) spans including 64-bit offsets > 4 GiB.
class llama_seismic_file {
public:
    llama_seismic_file();
    ~llama_seismic_file();

    llama_seismic_file(const llama_seismic_file &) = delete;
    llama_seismic_file & operator=(const llama_seismic_file &) = delete;

    bool open(const std::string & path, bool use_direct_io = true);
    void close();

    bool     is_open() const;
    bool     has_direct_io() const;
    size_t   alignment() const;
    uint64_t file_size() const;
    const std::string & path() const;

    // Bit-exact positional read into 'dst' for arbitrary (offset, len).
    // Thread-safe: each thread maintains its own aligned bounce buffer / overlapped event.
    bool pread_exact(uint64_t offset, size_t len, void * dst) const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

// Async priority I/O scheduler with Tier-2 RAM LRU warm cache, in-flight coalescing,
// monotonic layer-epoch cancellation, and startup NVMe micro-probe.
class llama_seismic_io {
public:
    explicit llama_seismic_io(const llama_seismic_io_config & cfg = {});
    ~llama_seismic_io();

    llama_seismic_io(const llama_seismic_io &) = delete;
    llama_seismic_io & operator=(const llama_seismic_io &) = delete;

    // Register a file (e.g. a GGUF shard) with optional mmap base address for pointer lookup.
    // Returns file_id >= 0 on success, or -1 on failure.
    int32_t register_file(const std::string & path, const uint8_t * mmap_addr = nullptr, size_t mmap_size = 0);

    // Resolve a host mmap pointer [ptr, ptr + size) to (file_id, file_offset).
    bool resolve_mmap(const uint8_t * ptr, size_t size, int32_t & out_file_id, uint64_t & out_offset) const;

    // Run lightweight uncached NVMe micro-probe on a registered file (~10-30 ms).
    llama_seismic_probe_result probe_file(int32_t file_id, size_t block_size = 256 * 1024, size_t n_blocks = 16);

    // Advance monotonic execution epoch (e.g. (token_seq << 16) | layer_id).
    // Immediately cancels any queued SPECULATIVE requests with deadline_epoch <= new_epoch.
    void advance_epoch(uint64_t new_epoch);
    uint64_t current_epoch() const;

    // Check if span is currently resident in Tier-2 RAM warm cache.
    bool is_cached(int32_t file_id, uint64_t offset, size_t size) const;

    // Enqueue an asynchronous prefetch into the Tier-2 RAM warm cache.
    // No-op if already cached or already in-flight.
    void prefetch_async(
        int32_t file_id,
        uint64_t offset,
        size_t size,
        llama_seismic_priority prio = LLAMA_SEISMIC_PRIO_SPECULATIVE,
        uint64_t deadline_epoch = UINT64_MAX);

    // Urgent demand read: checks Tier-2 RAM cache first, then coalesces with any
    // in-flight speculative read (promoting it to URGENT), else dispatches at URGENT.
    // Returns shared pointer to cached byte buffer on success, nullptr on error.
    std::shared_ptr<const std::vector<uint8_t>> read_urgent(
        int32_t file_id,
        uint64_t offset,
        size_t size);

    // Wait for all currently queued work to drain (used in tests / shutdown).
    void drain();

    llama_seismic_io_stats     get_stats() const;
    llama_seismic_probe_result get_last_probe() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
