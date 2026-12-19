#define _CRT_SECURE_NO_WARNINGS
#include "llama-seismic-io.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static void test_direct_io_bit_exact() {
    const std::string path = "test_seismic_io_data.bin";
    const size_t total_size = 12 * 1024 * 1024 + 137; // 12 MiB + unaligned tail

    // Generate deterministic pseudo-random file
    std::vector<uint8_t> golden(total_size);
    uint64_t x = 0x123456789ABCDEF0ULL;
    for (size_t i = 0; i < total_size; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        golden[i] = (uint8_t) ((x * 0x2545F4914F6CDD1DULL) >> 56);
    }

    FILE * fp = std::fopen(path.c_str(), "wb");
    assert(fp != nullptr);
    const size_t nw = std::fwrite(golden.data(), 1, total_size, fp);
    assert(nw == total_size);
    std::fclose(fp);

    llama_seismic_file sf;
    assert(sf.open(path, true));
    assert(sf.is_open());
    assert(sf.file_size() == total_size);

    // Test various unaligned offsets, tiny/medium/multi-MB spans, and EOF boundary
    struct span { uint64_t off; size_t len; };
    const std::vector<span> spans = {
        { 0, 1 },
        { 0, 4096 },
        { 1, 17 },
        { 4095, 2 },
        { 4095, 8194 },
        { 13, 100000 },
        { 1024 * 1024 + 333, 2 * 1024 * 1024 + 777 },
        { total_size - 137, 137 },
        { total_size - 5000, 5000 },
        { 0, total_size },
    };

    for (const auto & s : spans) {
        std::vector<uint8_t> buf(s.len, 0xAA);
        const bool ok = sf.pread_exact(s.off, s.len, buf.data());
        assert(ok);
        assert(std::memcmp(buf.data(), golden.data() + s.off, s.len) == 0);
    }

    // Out-of-bounds must fail cleanly
    uint8_t tmp[16];
    assert(!sf.pread_exact(total_size, 1, tmp));
    assert(!sf.pread_exact(total_size - 4, 8, tmp));

    const bool was_direct = sf.has_direct_io();
    const size_t align = sf.alignment();
    sf.close();
    std::printf("[PASS] test_direct_io_bit_exact (direct=%s, align=%zu, %zu spans verified bit-exact)\n",
        was_direct ? "on" : "fallback", align, spans.size());
}

static void test_priority_and_epoch_cancel() {
    const std::string path = "test_seismic_io_data.bin";

    llama_seismic_io_config cfg;
    cfg.n_threads = 2;
    cfg.ram_cache_bytes = 32 * 1024 * 1024;
    cfg.use_direct_io = true;
    cfg.run_startup_probe = true;

    llama_seismic_io sio(cfg);
    const int32_t fid = sio.register_file(path, nullptr, 0);
    assert(fid >= 0);

    const auto pr = sio.get_last_probe();
    assert(pr.ok);
    std::printf("[INFO] Startup probe: %.2f GB/s, %.0f us avg latency (direct=%s)\n",
        pr.throughput_gb, pr.avg_latency_us, pr.direct_io ? "on" : "off");

    // Enqueue many speculative reads with epoch deadlines 1..200, then immediately advance epoch to 180
    for (uint64_t ep = 1; ep <= 200; ++ep) {
        const uint64_t off = (ep * 4096) % (10 * 1024 * 1024);
        sio.prefetch_async(fid, off, 32768, LLAMA_SEISMIC_PRIO_SPECULATIVE, ep);
    }
    sio.advance_epoch(180);

    // Issue an URGENT demand read and verify bit-exact result & RAM-tier hit on repeat
    auto b1 = sio.read_urgent(fid, 12345, 65536);
    assert(b1 != nullptr && b1->size() == 65536);

    auto b2 = sio.read_urgent(fid, 12345, 65536);
    assert(b2 != nullptr && b2.get() == b1.get()); // exact same RAM-tier cached buffer!

    // Speculative prefetch -> drain -> read_urgent must hit Tier-2 RAM and increment speculative_hits
    sio.prefetch_async(fid, 500000, 16384, LLAMA_SEISMIC_PRIO_SPECULATIVE, 999);
    sio.drain();
    assert(sio.is_cached(fid, 500000, 16384));
    auto b3 = sio.read_urgent(fid, 500000, 16384);
    assert(b3 != nullptr && b3->size() == 16384);

    const auto st = sio.get_stats();
    assert(st.ram_tier_hits >= 2);
    assert(st.speculative_hits >= 1);
    assert(st.stale_cancelled >= 1);
    assert(st.read_errors == 0);

    std::printf("[PASS] test_priority_and_epoch_cancel (ram_hits=%llu, spec_hits=%llu, stale_cancelled=%llu)\n",
        (unsigned long long) st.ram_tier_hits,
        (unsigned long long) st.speculative_hits,
        (unsigned long long) st.stale_cancelled);

    std::remove(path.c_str());
}

static void test_moe_predictor_convergence() {
    const int32_t n_layers  = 12;
    const int32_t n_experts = 128;
    const int32_t k_used    = 8;

    llama_moe_predictor pred(n_layers, n_experts, 16);

    // Synthetic routing with 4 distinct "topic regimes" where layer L's experts strongly correlate with layer L+1
    std::mt19937 rng(42);
    std::vector<int32_t> preds;

    for (int tok = 0; tok < 120; ++tok) {
        pred.reset_sequence();
        const int regime = tok % 4;
        for (int il = 0; il < n_layers; ++il) {
            std::vector<int32_t> sel(k_used);
            const int base = (regime * 24 + il * 5) % n_experts;
            for (int j = 0; j < 6; ++j) {
                sel[j] = (base + j) % n_experts; // 6 correlated experts
            }
            for (int j = 6; j < k_used; ++j) {
                sel[j] = (int32_t) (rng() % n_experts); // 2 noisy experts
            }

            pred.observe(il, sel.data(), sel.size());
            if (il + 1 < n_layers) {
                pred.predict(il, sel.data(), sel.size(), il + 1, k_used, preds, true);
            }
        }
    }

    const auto st = pred.get_stats();
    std::printf("[PASS] test_moe_predictor_convergence (hit_rate=%.2f%%, %llu/%llu)\n",
        st.hit_rate(), (unsigned long long) st.predictions_hit, (unsigned long long) st.predictions_total);
    assert(st.hit_rate() > 65.0);
}

int main() {
    test_direct_io_bit_exact();
    test_priority_and_epoch_cancel();
    test_moe_predictor_convergence();
    std::printf("ALL SEISMIC I/O + MOE PREDICTOR UNIT TESTS PASSED!\n");
    return 0;
}
