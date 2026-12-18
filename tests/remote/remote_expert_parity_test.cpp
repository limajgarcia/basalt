// tests/remote/remote_expert_parity_test.cpp - the remote expert path against the local pool: bit-identical rows.
//
//     build/remote_expert_parity_test
//
// A worker runs in-process on 127.0.0.1 (an OS-chosen port) and a client speaks BSRP to it over a real socket:
// the handshake, the blob uploads, then a layer's window submitted the way the tier submits it. Every output row
// must be bitwise what the local ExpertPool writes for the same jobs - the same blob bytes (uploaded verbatim),
// the same formats (the worker rebuilds them from the wire with the same native_fmt call), the same quantized
// activations, whatever the grouping cut. The v8 case alternates two gate types that share an activation type:
// the host's grouped path would run them in ONE group, the client's runs of equal type cut them in two, and the
// rows must not move (quantization keys off the activation type alone). A tiny RAM budget must refuse the uploads
// at LOAD_DONE, and a window's rows must land in the order the host scatters them in.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/remote/client.hpp"
#include "basalt/remote/protocol.hpp"
#include "basalt/remote/worker_server.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace remote = basalt::remote;

namespace {

constexpr int H = cpu::H, FF = cpu::FF, MAXT = cpu::MAXT;
constexpr float kSentinel = -1.2345e30f;

// NVFP4: rows quantized from random values with a spread of block scales, and the blob's FP32 scale tail.
void fill_nvfp4_blob(uint8_t* p, const cpu::NativeFmt& f, uint64_t seed) {
    std::mt19937 rng((uint32_t) seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ex(-6.f, 2.f), ts(0.004f, 0.03f);
    const auto* tr = ggml_get_type_traits(GGML_TYPE_NVFP4);
    std::vector<float> row((size_t) std::max(f.n_embd, f.n_ff));
    auto fill = [&](uint8_t* dst, int rows, int cols, size_t row_bytes) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; c += 16) {
                const float m = std::exp2(ex(rng));
                for (int j = 0; j < 16; ++j) row[(size_t) (c + j)] = nd(rng) * m;
            }
            tr->from_float_ref(row.data(), dst + (size_t) r * row_bytes, cols);
        }
    };
    fill(p, 2 * FF, (int) f.n_embd, f.gu_row);
    fill(p + f.down_off, H, (int) f.n_ff, f.d_row);
    const float tail[4] = {ts(rng), ts(rng), ts(rng), 0.f};
    std::memcpy(p + f.bytes - cpu::kNvfp4Tail, tail, sizeof tail);
}

// Random bytes with a valid small fp16 scale at the start of every block of the gate/up and down parts.
void fill_blob(uint8_t* p, const cpu::NativeFmt& f, uint64_t seed) {
    if (f.gu_type == GGML_TYPE_NVFP4) {
        fill_nvfp4_blob(p, f, seed);
        return;
    }
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i + 8 <= f.bytes; i += 8) {
        const uint64_t v = rng();
        std::memcpy(p + i, &v, 8);
    }
    auto scales = [&](size_t off, size_t len, int type) {
        const size_t bs = ggml_type_size((ggml_type) type);
        for (size_t b = 0; b + bs <= len; b += bs) {
            const uint16_t d = (uint16_t) (0x2800 + (p[off + b] & 0xff));
            if (type == GGML_TYPE_IQ1_M) {
                uint16_t sc[4];
                std::memcpy(sc, p + off + b + bs - 8, 8);
                for (int k = 0; k < 4; ++k) sc[k] = (uint16_t) ((sc[k] & 0x0fffu) | (((d >> (4 * k)) & 0xfu) << 12));
                std::memcpy(p + off + b + bs - 8, sc, 8);
            } else {
                std::memcpy(p + off + b, &d, 2);
            }
        }
    };
    scales(0, 2 * f.up_off, f.gu_type);
    scales(f.down_off, f.bytes - f.down_off, f.d_type);
}

/// One expert's window share: the types its format is built from (the v8 case gives each expert its own).
struct Expert {
    int gu = 0, d = 0, up = -1;
    cpu::NativeFmt f;
    std::vector<uint8_t> blob;
};

/// The window as the tier hands it over: entry i is expert `experts[i]` with the tokens [starts[i], starts[i+1]).
struct Window {
    std::vector<int> experts, starts, tok, row;
    int n = 0, n_tok = 0;
};

/// The host's grouped path, locally: the groups it would cut (equal activation type and kernel family), each
/// group's jobs chunked in MAXT rows, quantized with the group's representative, run through the pool.
void local_grouped(const std::vector<Expert>& ex, const Window& w, const std::vector<float>& x,
                   std::vector<float>& rows, size_t act_stride, cpu::ExpertPool& pool, bool v8) {
    const size_t n_embd = (size_t) H;
    std::vector<uint8_t> act(act_stride * (size_t) w.n_tok);
    size_t done_entries = 0;
    while (done_entries < (size_t) w.n) {
        // the group starts at the first entry not yet run; its representative is that entry's expert's format
        const int rep_e = w.experts[(size_t) done_entries];
        const cpu::NativeFmt& rep = v8 ? ex[(size_t) rep_e].f : ex[(size_t) 0].f;
        std::vector<cpu::ExpertJobMulti> jobs;
        bool quantized[64] = {};
        size_t i = done_entries;
        for (; i < (size_t) w.n; ++i) {
            const cpu::NativeFmt& fi = v8 ? ex[(size_t) w.experts[i]].f : rep;
            if (fi.gu_act != rep.gu_act) break;   // the family check rides along: these pairs share it
            for (int j = w.starts[(size_t) i]; j < w.starts[(size_t) i + 1]; ++j) {
                if ((j - w.starts[(size_t) i]) % MAXT == 0) jobs.push_back(cpu::ExpertJobMulti{});
                cpu::ExpertJobMulti& jb = jobs.back();
                jb.blob = ex[(size_t) w.experts[i]].blob.data();
                jb.fmt = v8 ? &ex[(size_t) w.experts[i]].f : nullptr;
                const int t = w.tok[(size_t) j];
                if (!quantized[t]) {
                    cpu::native_quant_act(rep, x.data() + (size_t) t * n_embd, act.data() + (size_t) t * act_stride);
                    quantized[t] = true;
                }
                jb.nact[jb.nt] = act.data() + (size_t) t * act_stride;
                jb.out[jb.nt] = rows.data() + (size_t) w.row[(size_t) j] * n_embd;
                ++jb.nt;
            }
        }
        pool.run_split_multi_native(rep, jobs.data(), (int) jobs.size());
        done_entries = i;
    }
}

/// The wire for one layer of these experts.
remote::ModelWire wire_of(const std::vector<Expert>& ex, bool v8) {
    remote::ModelWire m;
    m.n_layers = 1;
    m.n_expert = (int32_t) ex.size();
    m.n_embd = H;
    m.n_ff = FF;
    m.per_expert_v8 = v8;
    remote::LayerWire lw;
    lw.gu_type = ex.empty() ? 0 : ex[0].gu;
    lw.d_type = ex.empty() ? 0 : ex[0].d;
    lw.up_type = -1;
    lw.clamp = 0.f;
    lw.gate_softcap = 0.f;
    lw.up_softcap = 0.f;
    lw.gelu = false;
    if (v8)
        for (const Expert& e : ex) {
            lw.expert_gu_type.push_back(e.gu);
            lw.expert_up_type.push_back(e.up);
            lw.expert_d_type.push_back(e.d);
        }
    m.layers.push_back(std::move(lw));
    return m;
}

/// One window against a worker over a real socket: the rows the pool writes locally, the rows the peer sends back.
int run_case(const std::string& name, const std::vector<Expert>& ex, const Window& w, const std::vector<float>& x,
             bool v8, cpu::ExpertPool& pool, int worker_count) {
    size_t act_stride = cpu::native_act_stride();
    for (const Expert& e : ex) act_stride = std::max(act_stride, e.f.act_bytes);
    act_stride = (act_stride + 63) / 64 * 64;

    // The window's pairs name their destination rows (T x K of them, past the old 64-row bound): size both buffers by
    // the widest row the window names.
    size_t n_rows = 0;
    for (int r : w.row) n_rows = std::max(n_rows, (size_t) r + 1);
    std::vector<float> rows_local(n_rows * H, kSentinel), rows_remote(n_rows * H, kSentinel);
    local_grouped(ex, w, x, rows_local, act_stride, pool, v8);

    remote::worker::Config wc;
    wc.listen = "127.0.0.1:0";
    wc.pool_workers = worker_count;
    wc.timeout_ms = 10000;
    remote::worker::WorkerServer server(wc);
    std::string err;
    if (!server.listen(err)) {
        std::printf("FAIL %s: cannot listen: %s\n", name.c_str(), err.c_str());
        return 1;
    }
    std::thread srv([&server, &err] {
        std::string rerr;
        server.run(rerr);
    });

    remote::RemoteExpertClient client({ "127.0.0.1:" + std::to_string(server.port()) }, 10000);
    if (!client.open(wire_of(ex, v8), err)) {
        std::printf("FAIL %s: open: %s\n", name.c_str(), err.c_str());
        client.close();
        server.stop();
        srv.join();
        return 1;
    }
    for (size_t e = 0; e < ex.size(); ++e) {
        remote::UploadBlob up;
        up.layer = 0;
        up.expert = (int32_t) e;
        up.blob = ex[e].blob;
        if (!client.queue_upload(0, std::move(up), err)) {
            std::printf("FAIL %s: upload %zu: %s\n", name.c_str(), e, err.c_str());
            client.close();
            server.stop();
            srv.join();
            return 1;
        }
    }
    if (!client.wait_uploads(err)) {
        std::printf("FAIL %s: uploads: %s\n", name.c_str(), err.c_str());
        client.close();
        server.stop();
        srv.join();
        return 1;
    }
    client.submit(0, 0, x.data(), w.n_tok, rows_remote.data(), w.experts.data(), w.starts.data(), w.tok.data(),
                  w.row.data(), w.n, H);
    client.finish(err);
    if (!err.empty()) {
        std::printf("FAIL %s: finish: %s\n", name.c_str(), err.c_str());
        client.close();
        server.stop();
        srv.join();
        return 1;
    }
    // The peer's telemetry after the batch: alive, the batch counted with its rows and its time, the uploads held
    int sbad = 0;
    const std::vector<remote::PeerStats> st = client.stats();
    const size_t total_rows = w.tok.size();
    if (st.size() != 1 || !st[0].alive || st[0].batches == 0 || st[0].rows != total_rows || st[0].avg_ms <= 0 ||
        st[0].last_ms <= 0 || st[0].experts_held != (int64_t) ex.size() || st[0].stored_bytes == 0 ||
        (st[0].isa != "avx2" && st[0].isa != "avx512")) {
        std::printf("FAIL %s: stats: peers %zu, alive %d, batches %llu, rows %llu of %zu, avg %.3f ms, last %.3f ms, "
                    "held %lld, stored %llu, isa %s\n",
                    name.c_str(), st.size(), st.empty() ? -1 : (int) st[0].alive,
                    st.empty() ? 0ull : (unsigned long long) st[0].batches, st.empty() ? 0ull : (unsigned long long) st[0].rows,
                    total_rows, st.empty() ? 0.0 : st[0].avg_ms, st.empty() ? 0.0 : st[0].last_ms,
                    st.empty() ? 0ll : (long long) st[0].experts_held, st.empty() ? 0ull : (unsigned long long) st[0].stored_bytes,
                    st.empty() ? "-" : st[0].isa.c_str());
        ++sbad;
    }
    client.close();
    server.stop();
    srv.join();

    int bad = sbad;
    for (size_t j = 0; j < w.row.size() && bad < 5; ++j) {
        const float* a = rows_local.data() + (size_t) w.row[j] * H;
        const float* b = rows_remote.data() + (size_t) w.row[j] * H;
        if (std::memcmp(a, b, (size_t) H * sizeof(float)) != 0) {
            std::printf("FAIL %s: row %zu differs\n", name.c_str(), j);
            ++bad;
        }
    }
    if (!bad) std::printf("ok   %s: %d rows bitwise equal\n", name.c_str(), (int) w.row.size());
    return bad;
}

/// Two workers at once: the entries split between the peers, both submits in flight before the finish. Each peer's
/// I/O thread owns its own socket, so the two batches travel together, and every row still lands bitwise where the
/// local pool would have written it.
int run_multi_peer_case(const std::string& name, const std::vector<Expert>& ex, const Window& w, size_t split_at,
                        const std::vector<float>& x, cpu::ExpertPool& pool, int worker_count) {
    size_t act_stride = cpu::native_act_stride();
    for (const Expert& e : ex) act_stride = std::max(act_stride, e.f.act_bytes);
    act_stride = (act_stride + 63) / 64 * 64;
    size_t n_rows = 0;
    for (int r : w.row) n_rows = std::max(n_rows, (size_t) r + 1);
    std::vector<float> rows_local(n_rows * H, kSentinel), rows_remote(n_rows * H, kSentinel);
    local_grouped(ex, w, x, rows_local, act_stride, pool, false);

    remote::worker::Config wc;
    wc.listen = "127.0.0.1:0";
    wc.pool_workers = worker_count;
    wc.timeout_ms = 10000;
    remote::worker::WorkerServer srv0(wc), srv1(wc);
    std::string err;
    if (!srv0.listen(err)) {
        std::printf("FAIL %s: peer 0 cannot listen: %s\n", name.c_str(), err.c_str());
        return 1;
    }
    if (!srv1.listen(err)) {
        std::printf("FAIL %s: peer 1 cannot listen: %s\n", name.c_str(), err.c_str());
        srv0.stop();
        return 1;
    }
    std::thread t0([&srv0] {
        std::string rerr;
        srv0.run(rerr);
    });
    std::thread t1([&srv1] {
        std::string rerr;
        srv1.run(rerr);
    });
    remote::RemoteExpertClient client({ "127.0.0.1:" + std::to_string(srv0.port()),
                                        "127.0.0.1:" + std::to_string(srv1.port()) },
                                       10000);
    auto cleanup = [&]() {
        client.close();
        srv0.stop();
        srv1.stop();
        t0.join();
        t1.join();
    };
    if (!client.open(wire_of(ex, false), err)) {
        std::printf("FAIL %s: open: %s\n", name.c_str(), err.c_str());
        cleanup();
        return 1;
    }
    for (size_t e = 0; e < ex.size(); ++e) {
        remote::UploadBlob up;
        up.layer = 0;
        up.expert = (int32_t) e;
        up.blob = ex[e].blob;
        if (!client.queue_upload(e < split_at ? 0 : 1, std::move(up), err)) {
            std::printf("FAIL %s: upload %zu: %s\n", name.c_str(), e, err.c_str());
            cleanup();
            return 1;
        }
    }
    if (!client.wait_uploads(err)) {
        std::printf("FAIL %s: uploads: %s\n", name.c_str(), err.c_str());
        cleanup();
        return 1;
    }
    // Each peer's share of the window: its entries with starts of their own; tok and row keep their global values,
    // they name x's rows and the rows buffer both peers scatter into.
    std::vector<int> exp0, exp1, tok0, tok1, row0, row1, st0{0}, st1{0};
    for (size_t i = 0; i < split_at; ++i) {
        exp0.push_back((int) i);
        tok0.insert(tok0.end(), w.tok.begin() + w.starts[i], w.tok.begin() + w.starts[i + 1]);
        row0.insert(row0.end(), w.row.begin() + w.starts[i], w.row.begin() + w.starts[i + 1]);
        st0.push_back((int) tok0.size());
    }
    for (size_t i = split_at; i < ex.size(); ++i) {
        exp1.push_back((int) i);
        tok1.insert(tok1.end(), w.tok.begin() + w.starts[i], w.tok.begin() + w.starts[i + 1]);
        row1.insert(row1.end(), w.row.begin() + w.starts[i], w.row.begin() + w.starts[i + 1]);
        st1.push_back((int) tok1.size());
    }
    client.submit(0, 0, x.data(), w.n_tok, rows_remote.data(), exp0.data(), st0.data(), tok0.data(), row0.data(),
                  (int) exp0.size(), H);
    client.submit(1, 0, x.data(), w.n_tok, rows_remote.data(), exp1.data(), st1.data(), tok1.data(), row1.data(),
                  (int) exp1.size(), H);
    client.finish(err);
    if (!err.empty()) {
        std::printf("FAIL %s: finish: %s\n", name.c_str(), err.c_str());
        cleanup();
        return 1;
    }
    // Each peer's telemetry: its own share of the window counted against it, neither peer's rows in the other's
    int sbad = 0;
    const std::vector<remote::PeerStats> st = client.stats();
    if (st.size() != 2 || !st[0].alive || !st[1].alive || st[0].batches != 1 || st[1].batches != 1 ||
        st[0].rows != tok0.size() || st[1].rows != tok1.size() || st[0].avg_ms <= 0 || st[1].avg_ms <= 0 ||
        st[0].experts_held != (int64_t) split_at || st[1].experts_held != (int64_t) (ex.size() - split_at)) {
        std::printf("FAIL %s: stats: peers %zu, alive %d/%d, batches %llu/%llu, rows %llu (of %zu) / %llu (of %zu), "
                    "held %lld/%lld\n",
                    name.c_str(), st.size(), st.size() < 2 ? -1 : (int) st[0].alive, st.size() < 2 ? -1 : (int) st[1].alive,
                    st.size() < 2 ? 0ull : (unsigned long long) st[0].batches, st.size() < 2 ? 0ull : (unsigned long long) st[1].batches,
                    st.size() < 2 ? 0ull : (unsigned long long) st[0].rows, tok0.size(),
                    st.size() < 2 ? 0ull : (unsigned long long) st[1].rows, tok1.size(),
                    st.size() < 2 ? 0ll : (long long) st[0].experts_held, st.size() < 2 ? 0ll : (long long) st[1].experts_held);
        ++sbad;
    }
    cleanup();

    int bad = sbad;
    for (size_t j = 0; j < w.row.size() && bad < 5; ++j) {
        const float* a = rows_local.data() + (size_t) w.row[j] * H;
        const float* b = rows_remote.data() + (size_t) w.row[j] * H;
        if (std::memcmp(a, b, (size_t) H * sizeof(float)) != 0) {
            std::printf("FAIL %s: row %zu differs\n", name.c_str(), j);
            ++bad;
        }
    }
    if (!bad) std::printf("ok   %s: %d rows bitwise equal across 2 peers\n", name.c_str(), (int) w.row.size());
    return bad;
}

}  // namespace

int main() {
    if (!cpu::cpu_avx2_ok()) {
        std::printf("remote_expert_parity_test SKIPPED: this CPU lacks AVX2\n");
        return 0;
    }
    int bad = 0;
    std::mt19937 rng(7);
    const int hw = (int) std::thread::hardware_concurrency();
    cpu::ExpertPool pool(std::max(3, std::min(15, hw - 1)));

    // The uniform cases: one format for the layer's experts, 1/4/8-token windows. IQ1_M/IQ4_NL is the ds1214 pack's
    // own quantization; IQ4_NL/IQ4_NL closes the gate side of the pair the other cases leave open. (Q4_K/Q4_K cannot
    // join here: its 256-value blocks do not divide this test's n_ff = 640 -- remote_tier_test covers it at 256.)
    for (auto g : {std::pair<int, int>{22, 20}, {42, 42}, {40, 40}, {23, 20}, {29, 20}, {20, 20}}) {
        std::vector<Expert> ex(6);
        for (Expert& e : ex) {
            e.gu = g.first;
            e.d = g.second;
            std::string err;
            if (!cpu::native_fmt(e.gu, e.d, H, FF, e.f, err)) {
                std::printf("FAIL native_fmt(%d, %d): %s\n", e.gu, e.d, err.c_str());
                return 1;
            }
            e.blob.resize(e.f.bytes);
            fill_blob(e.blob.data(), e.f, (uint64_t) e.gu * 1000 + (uint64_t) e.d * 100 + 1);
        }
        for (int T : {1, 4, 8}) {
            Window w;
            w.n_tok = T;
            for (size_t e = 0; e < ex.size(); ++e) {
                w.starts.push_back((int) w.tok.size());
                const int nt = 1 + (int) (rng() % (unsigned) T);
                for (int t = 0; t < nt; ++t) {
                    w.tok.push_back((int) (rng() % (unsigned) T));
                    w.row.push_back(0);   // the permutation below fills it
                }
                w.experts.push_back((int) e);
            }
            w.starts.push_back((int) w.tok.size());
            w.n = (int) w.experts.size();
            // the rows are a permutation of the entries' slots, so an ordering bug cannot hide
            std::vector<int> perm(w.tok.size());
            std::iota(perm.begin(), perm.end(), 0);
            for (size_t i = perm.size(); i > 1; --i) std::swap(perm[i - 1], perm[rng() % i]);
            for (size_t i = 0; i < perm.size(); ++i) w.row[i] = perm[i];
            std::vector<float> x((size_t) T * H);
            std::normal_distribution<float> nd(0.f, 1.f);
            for (float& v : x) v = nd(rng);
            bad += run_case("uniform " + std::to_string(g.first) + "/" + std::to_string(g.second) + " T=" +
                                std::to_string(T),
                            ex, w, x, false, pool, 3);
        }
    }

    // The v8 case: two gate types sharing an activation type (IQ2_S and IQ3_S both quantize with QK8), so the
    // host's grouped path runs them in ONE group while the client's runs of equal type cut them in two.
    {
        std::vector<Expert> ex;
        for (auto g : {std::pair<int, int>{22, 20}, {21, 20}, {22, 20}, {23, 20}, {21, 20}, {22, 20}}) {
            Expert e;
            e.gu = g.first;
            e.d = g.second;
            std::string err;
            if (!cpu::native_fmt(e.gu, e.d, H, FF, e.f, err)) {
                std::printf("FAIL native_fmt(%d, %d): %s\n", e.gu, e.d, err.c_str());
                return 1;
            }
            e.blob.resize(e.f.bytes);
            fill_blob(e.blob.data(), e.f, (uint64_t) e.gu * 1000 + 7);
            ex.push_back(std::move(e));
        }
        const int T = 4;
        Window w;
        w.n_tok = T;
        for (size_t e = 0; e < ex.size(); ++e) {
            w.starts.push_back((int) w.tok.size());
            const int nt = 1 + (int) (rng() % (unsigned) T);
            for (int t = 0; t < nt; ++t) {
                w.tok.push_back((int) (rng() % (unsigned) T));
                w.row.push_back(0);
            }
            w.experts.push_back((int) e);
        }
        w.starts.push_back((int) w.tok.size());
        w.n = (int) w.experts.size();
        std::vector<int> perm(w.tok.size());
        std::iota(perm.begin(), perm.end(), 0);
        for (size_t i = perm.size(); i > 1; --i) std::swap(perm[i - 1], perm[rng() % i]);
        for (size_t i = 0; i < perm.size(); ++i) w.row[i] = perm[i];
        std::vector<float> x((size_t) T * H);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (float& v : x) v = nd(rng);
        bad += run_case("v8 mixed gu_act", ex, w, x, true, pool, 3);
    }

    // A window wider than 64 rows: 8 experts x 12 tokens name 96 output rows (T x K), past the old 64-row bound the
    // worker used for both its activations and its staged rows. Every row must still land where the local pool put it.
    {
        std::vector<Expert> ex(8);
        for (Expert& e : ex) {
            e.gu = 40;
            e.d = 40;
            std::string ferr;
            if (!cpu::native_fmt(e.gu, e.d, H, FF, e.f, ferr)) {
                std::printf("FAIL native_fmt(%d, %d): %s\n", e.gu, e.d, ferr.c_str());
                return 1;
            }
            e.blob.resize(e.f.bytes);
            fill_blob(e.blob.data(), e.f, (uint64_t) e.gu * 1000 + (uint64_t) e.d * 100 + 1);
        }
        const int T = 12;
        Window w;
        w.n_tok = T;
        for (size_t e = 0; e < ex.size(); ++e) {
            w.starts.push_back((int) w.tok.size());
            for (int t = 0; t < T; ++t) {   // every entry sees every token: 8 x 12 = 96 rows
                w.tok.push_back(t);
                w.row.push_back(0);
            }
            w.experts.push_back((int) e);
        }
        w.starts.push_back((int) w.tok.size());
        w.n = (int) w.experts.size();
        std::vector<int> perm(w.tok.size());
        std::iota(perm.begin(), perm.end(), 0);
        for (size_t i = perm.size(); i > 1; --i) std::swap(perm[i - 1], perm[rng() % i]);
        for (size_t i = 0; i < perm.size(); ++i) w.row[i] = perm[i];
        std::vector<float> x((size_t) T * H);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (float& v : x) v = nd(rng);
        bad += run_case("wide window 8 x 12 = 96 rows", ex, w, x, false, pool, 3);
    }

    // Two peers at once: 8 experts split 4/4 between two workers, both submits in flight before the finish.
    {
        std::vector<Expert> ex(8);
        for (Expert& e : ex) {
            e.gu = 22;
            e.d = 20;
            std::string ferr;
            if (!cpu::native_fmt(e.gu, e.d, H, FF, e.f, ferr)) {
                std::printf("FAIL native_fmt(%d, %d): %s\n", e.gu, e.d, ferr.c_str());
                return 1;
            }
            e.blob.resize(e.f.bytes);
            fill_blob(e.blob.data(), e.f, (uint64_t) e.gu * 1000 + (uint64_t) e.d * 100 + 1);
        }
        const int T = 8;
        Window w;
        w.n_tok = T;
        for (size_t e = 0; e < ex.size(); ++e) {
            w.starts.push_back((int) w.tok.size());
            const int nt = 1 + (int) (rng() % (unsigned) T);
            for (int t = 0; t < nt; ++t) {
                w.tok.push_back((int) (rng() % (unsigned) T));
                w.row.push_back(0);
            }
            w.experts.push_back((int) e);
        }
        w.starts.push_back((int) w.tok.size());
        w.n = (int) w.experts.size();
        std::vector<int> perm(w.tok.size());
        std::iota(perm.begin(), perm.end(), 0);
        for (size_t i = perm.size(); i > 1; --i) std::swap(perm[i - 1], perm[rng() % i]);
        for (size_t i = 0; i < perm.size(); ++i) w.row[i] = perm[i];
        std::vector<float> x((size_t) T * H);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (float& v : x) v = nd(rng);
        bad += run_multi_peer_case("two peers in parallel", ex, w, 4, x, pool, 2);
    }

    // A tiny RAM budget must refuse the uploads at LOAD_DONE.
    {
        remote::worker::Config wc;
        wc.listen = "127.0.0.1:0";
        wc.ram_budget_bytes = 4096;
        wc.pool_workers = 1;
        wc.timeout_ms = 10000;
        remote::worker::WorkerServer server(wc);
        std::string err;
        if (!server.listen(err)) {
            std::printf("FAIL budget: cannot listen: %s\n", err.c_str());
            ++bad;
        } else {
            std::thread srv([&server] {
                std::string rerr;
                server.run(rerr);
            });
            remote::RemoteExpertClient client({ "127.0.0.1:" + std::to_string(server.port()) }, 10000);
            std::vector<Expert> ex(1);
            ex[0].gu = 22;
            ex[0].d = 20;
            std::string ferr;
            cpu::native_fmt(ex[0].gu, ex[0].d, H, FF, ex[0].f, ferr);
            ex[0].blob.assign(ex[0].f.bytes, 0x5a);
            bool refused = false;
            if (client.open(wire_of(ex, false), err)) {
                remote::UploadBlob up;
                up.layer = 0;
                up.expert = 0;
                up.blob = ex[0].blob;
                refused = client.queue_upload(0, std::move(up), err) && !client.wait_uploads(err);
            }
            client.close();
            server.stop();
            srv.join();
            if (!refused) {
                std::printf("FAIL budget: the uploads were not refused\n");
                ++bad;
            } else
                std::printf("ok   budget: the uploads were refused\n");
        }
    }

    std::printf("remote_expert_parity_test: %d failures\n", bad);
    return bad ? 1 : 0;
}
