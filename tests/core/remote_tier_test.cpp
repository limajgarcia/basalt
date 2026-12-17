// tests/core/remote_tier_test.cpp - the shared expert tier with a remote expert peer on a synthetic pack: split mode
// sends a share of every layer's CPU experts to an in-process worker over a real socket, and their rows come out
// bitwise equal to the same tier without peers. A third tier speaks the v8 wire (per-expert types instead of one
// uniform pair): the same rows through the peer's per-expert formats.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/remote/worker_server.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace basalt;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

constexpr int kLayers = 2, kExperts = 8, kSlots = 2, kDim = 256, kQ4K = 12;

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

// the spec both tiers share: every expert in the RAM tier (the slots stay copies), a quarter of each layer's CPU
// experts to the peer when one is named
core::ExpertTierSpec spec_of(const std::string& path, size_t bytes, int fd, uint64_t blob, const std::string& peer,
                             bool v8 = false) {
    core::ExpertTierSpec spec;
    spec.area = "basalt test";
    spec.name = "test";
    spec.n_layers = kLayers;
    spec.n_expert = kExperts;
    spec.top_k = 1;
    spec.n_embd = kDim;
    spec.n_ff = kDim;
    for (int l = 0; l < kLayers; ++l) {
        core::ExpertTierSpec::Layer lay;
        lay.gu_type = kQ4K;
        lay.d_type = kQ4K;
        lay.offset = (uint64_t) l * kExperts * blob;
        lay.blob_bytes = blob;
        lay.clamp = 0.f;
        if (v8)   // the same types, declared per expert: the wire carries arrays instead of one uniform pair
            for (int e = 0; e < kExperts; ++e) {
                lay.expert_gu_type.push_back(kQ4K);
                lay.expert_up_type.push_back(-1);
                lay.expert_d_type.push_back(kQ4K);
                lay.expert_offset.push_back((uint64_t) e * blob);
                lay.expert_bytes.push_back(blob);
            }
        spec.layers.push_back(lay);
    }
    spec.diag_tier_ram = kExperts;   // every expert in the RAM tier, so split decides what the peer takes
    spec.diag_tier_vram = kSlots;    // 2 copies per layer on the GPU: the rest goes through the CPU or the peer
    if (!peer.empty()) {
        spec.remote_peers = {peer};
        spec.remote_mode = "split";
        spec.remote_share = 0.25f;
    }
    spec.path = path;
    spec.fd = fd;
    spec.range = core::FileRange(path, 0, bytes);
    return spec;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("remote_tier_test: no GPU, skipped\n");
        return 77;
    }

    // the synthetic pack: uniform Q4_K experts of random bytes with a finite fp16 scale in every block -- random bytes
    // alone would leave NaN scales, and every row would be NaN whatever computed it
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
    const uint64_t blob = L.bytes;
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/remote_tier_test.bin";
    std::vector<uint8_t> data((size_t) kLayers * kExperts * blob);
    {
        Lcg r{7};
        for (uint8_t& b : data) b = (uint8_t) r.next();
        const size_t bs = (size_t) ggml_type_size((ggml_type) kQ4K);
        Lcg h{11};
        for (size_t o = 0; o + 4 <= data.size(); o += bs) {
            const uint16_t d = (uint16_t) ((9u << 10) | (h.next() & 0x3FF));   // an fp16 near 2^-6, finite
            std::memcpy(&data[o], &d, 2);       // the block's d
            std::memcpy(&data[o + 2], &d, 2);   // and its dmin
        }
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;

    // a worker in-process on an OS-chosen port, served on its own thread
    remote::worker::Config wc;
    wc.listen = "127.0.0.1:0";
    wc.pool_workers = 1;
    wc.timeout_ms = 10000;
    remote::worker::WorkerServer server(wc);
    std::string err;
    if (!server.listen(err)) {
        std::printf("FAIL remote_tier_test: cannot listen: %s\n", err.c_str());
        return 1;
    }
    std::thread srv([&server] {
        std::string rerr;
        server.run(rerr);
    });
    const std::string addr = "127.0.0.1:" + std::to_string(server.port());

    // the v8 tier gets its own worker: one WorkerServer serves one session at a time, and the split tier and the v8
    // tier are connected at the same time
    remote::worker::WorkerServer server2(wc);
    if (!server2.listen(err)) {
        std::printf("FAIL remote_tier_test: cannot listen (second worker): %s\n", err.c_str());
        return 1;
    }
    std::thread srv2([&server2] {
        std::string rerr;
        server2.run(rerr);
    });
    const std::string addr2 = "127.0.0.1:" + std::to_string(server2.port());

    core::ExpertTierSpec specA = spec_of(path, data.size(), fd, blob, addr);
    core::ExpertTierSpec specB = spec_of(path, data.size(), fd, blob, "");
    core::ExpertTierSpec specC = spec_of(path, data.size(), fd, blob, addr2, true);

    float* h_rowsA = nullptr;
    float* h_rowsB = nullptr;
    float* h_rowsC = nullptr;
    CHECK(cudaHostAlloc((void**) &h_rowsA, kExperts * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) ==
          cudaSuccess);
    CHECK(cudaHostAlloc((void**) &h_rowsB, kExperts * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) ==
          cudaSuccess);
    CHECK(cudaHostAlloc((void**) &h_rowsC, kExperts * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) ==
          cudaSuccess);
    if (g_fail) return 1;

    {
        core::ExpertTier tierA(specA), tierB(specB);
        core::LoadPlan planA, planB;
        core::ExpertTier::Reserve reserve;
        bool ok = tierA.open(reserve, h_rowsA, planA, err);
        if (ok) {
            core::Loader loader;
            ok = loader.run(planA, err) && tierA.attach(err);
        }
        if (!ok) {
            std::fprintf(stderr, "FAIL remote_tier_test: tier with peer: %s\n", err.c_str());
            ++g_fail;
        }
        if (!g_fail) {
            ok = tierB.open(reserve, h_rowsB, planB, err);
            if (ok) {
                core::Loader loader;
                ok = loader.run(planB, err) && tierB.attach(err);
            }
            if (!ok) {
                std::fprintf(stderr, "FAIL remote_tier_test: tier without peer: %s\n", err.c_str());
                ++g_fail;
            }
        }
        core::ExpertTier tierC(specC);
        core::LoadPlan planC;
        if (!g_fail) {
            ok = tierC.open(reserve, h_rowsC, planC, err);
            if (ok) {
                core::Loader loader;
                ok = loader.run(planC, err) && tierC.attach(err);
            }
            if (!ok) {
                std::fprintf(stderr, "FAIL remote_tier_test: v8 tier with peer: %s\n", err.c_str());
                ++g_fail;
            }
        }
        if (!g_fail) {
            // one token, all 8 experts of every layer: the two seeded copies hit the GPU, a share goes to the peer, the
            // rest stays local; the rows of both tiers must agree bitwise wherever the CPU or the peer computed them
            std::vector<float> x(kDim);
            {
                Lcg r{1234};
                for (float& v : x) v = (float) (r.next() >> 8) / 8388608.0f - 1.0f;
            }
            std::vector<float> rowsA((size_t) kExperts * kDim, 0.0f), rowsB((size_t) kExperts * kDim, 0.0f),
                rowsC((size_t) kExperts * kDim, 0.0f);
            int32_t ids[kExperts];
            for (int e = 0; e < kExperts; ++e) ids[e] = e;

            // the copies seed from what each tier holds in RAM: split leaves the hottest base_n ranks home, so A, B
            // and C all seed experts {0, 1} and every rank past the peer's share stays comparable -- the peer computes
            // ranks 2..6 in A and C, and the last rank goes through the CPU in all three. C is the v8 wire: the same
            // rows through per-expert formats instead of one uniform pair.
            int n_remote = 0, n_compared = 0, n_compared_c = 0;
            for (int l = 0; l < kLayers; ++l) {
                tierA.begin_token(1);
                tierB.begin_token(1);
                tierC.begin_token(1);
                core::ExpertTier::Lookup lkA, lkB, lkC;
                CHECK(tierA.lookup(l, ids, kExperts, lkA, err));
                CHECK(tierB.lookup(l, ids, kExperts, lkB, err));
                CHECK(tierC.lookup(l, ids, kExperts, lkC, err));
                for (int i = 0; i < kExperts; ++i)
                    if (lkA.remote[i] >= 0) ++n_remote;
                tierA.start_cpu(l, x.data(), lkA, rowsA.data());
                tierA.finish_cpu();
                tierB.start_cpu(l, x.data(), lkB, rowsB.data());
                tierB.finish_cpu();
                tierC.start_cpu(l, x.data(), lkC, rowsC.data());
                tierC.finish_cpu();
                for (int i = 0; i < kExperts; ++i) {
                    if (lkA.dev[i] || lkB.dev[i]) continue;
                    CHECK(lkB.remote[i] == -1);   // the tier without peers keeps everything at home
                    ++n_compared;
                    CHECK(std::memcmp(rowsA.data() + (size_t) i * kDim, rowsB.data() + (size_t) i * kDim,
                                      (size_t) kDim * sizeof(float)) == 0);
                    if (lkC.dev[i] || lkB.dev[i]) continue;
                    CHECK(lkB.remote[i] == -1);
                    ++n_compared_c;
                    CHECK(std::memcmp(rowsC.data() + (size_t) i * kDim, rowsB.data() + (size_t) i * kDim,
                                      (size_t) kDim * sizeof(float)) == 0);
                }
            }
            std::printf("ok   remote tier: %d remote rows, %d compared rows (split vs home), %d compared rows (v8 vs home)\n",
                        n_remote, n_compared, n_compared_c);
            // split_num 5 of 8 per layer go to the peer, past the base_n ranks the copies seed from; the 6 the peer
            // does not take stay comparable in all three tiers
            CHECK(n_remote == 5 * kLayers);
            CHECK(n_compared == 6 * kLayers);
            CHECK(n_compared_c == n_compared);
            CHECK(tierA.lookups() == (int64_t) kLayers * kExperts);
            CHECK(tierB.lookups() == (int64_t) kLayers * kExperts);
            CHECK(tierC.lookups() == (int64_t) kLayers * kExperts);
        }
    }   // the tiers destruct: every client says CLOSE before the workers stop

    server.stop();
    srv.join();
    server2.stop();
    srv2.join();
    cudaFreeHost(h_rowsA);
    cudaFreeHost(h_rowsB);
    cudaFreeHost(h_rowsC);
    if (g_fail) {
        std::printf("%d failures\n", g_fail);
        return 1;
    }
    std::printf("remote_tier_test: ok\n");
    return 0;
}