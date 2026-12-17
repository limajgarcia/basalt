// src/remote/worker_server.cpp - see include/basalt/remote/worker_server.hpp.
#include "basalt/remote/worker_server.hpp"

#include "basalt/kernels/cpu/expert_layout.hpp"   // the ISA probes of HELLO_ACK
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/remote/protocol.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <vector>

namespace basalt::remote {
namespace worker {

namespace {

/// The activations bound of one batch: a window names its tokens by row, and the host's activation buffer (core's
/// kMaxRows) is exactly that wide.
constexpr int kMaxTokens = 64;
/// The staged output rows of one batch: every (expert, token) pair of the window gets a row of its own, so the bound
/// is the window's rows times the experts each token routes to -- the host's rows buffer is exactly that wide (64
/// rows of at most 16 experts: 1024 staged rows, 28 MiB at n_embd = 7168, negligible beside the blobs).
constexpr int kMaxOutputs = 64 * 16;
/// A sanity bound on the destination row index the host names. Nothing here indexes by it (the rows stage in order
/// and the client scatters them by their own pointers); it only catches a corrupt message far past any real window.
constexpr int kMaxOutRow = 64 * 64;
/// The jobs bound of one batch (the host's own cap, mirrored).
constexpr int kMaxJobs = 512 + 64;

/// One expert blob in the store.
struct Blob {
    uint8_t* ptr = nullptr;
    uint64_t bytes = 0;
};

}  // namespace

/// One connection's model state, rebuilt from its INIT_MODEL: the formats (the host's very numbers, so the worker's
/// native_fmt call lands on the same NativeFmt), the blob store within the budget, and the two staging buffers the
/// batches quantize into and stage their rows in.
struct WorkerServer::Session {
    bool ready = false;
    int n_layers = 0, n_expert = 0, n_embd = 0, n_ff = 0;
    bool per_expert = false;
    uint64_t budget = 0, stored = 0;
    size_t uploads = 0;
    int sticky = kStatusOk;   ///< the first refusal since INIT_MODEL; LOAD_DONE_ACK reports it
    std::vector<kernels::cpu::NativeFmt> fmt_;     ///< [n_layers] the uniform formats
    std::vector<kernels::cpu::NativeFmt> fmt_at_;  ///< [n_layers * n_expert] the v8 per-expert ones
    std::vector<Blob> blobs_;                      ///< [n_layers * n_expert]
    uint8_t* act = nullptr;
    size_t act_stride = 0;
    std::vector<float> rows;   ///< kMaxOutputs * n_embd: the batch's staged rows
    // Live activity counters printed at most every 2 s (and after a short idle pause) off the critical path.
    uint64_t total_batches = 0, total_rows = 0;
    uint64_t win_batches = 0, win_rows = 0, win_us = 0;
    std::chrono::steady_clock::time_point last_log_t{};
    std::chrono::steady_clock::time_point last_eval_t{};

    void release() {
        for (Blob& b : blobs_)
            if (b.ptr) platform::free_aligned(b.ptr);
        blobs_.clear();
        if (act) platform::free_aligned(act);
        act = nullptr;
    }
};

WorkerServer::WorkerServer(Config cfg)
    : cfg_(std::move(cfg)),
      pool_(kernels::cpu::start_pool_workers(cfg.pool_workers, false, kernels::cpu::PoolAffinity::All),
            kernels::cpu::PoolAffinity::All) {
    session_ = std::make_unique<Session>();
}

WorkerServer::~WorkerServer() {
    stop();
    if (session_) session_->release();
}

bool WorkerServer::listen(std::string& err) { return listen_.listen(cfg_.listen, err); }

void WorkerServer::stop() {
    stop_ = true;
    if (platform::TcpStream* c = current_.load()) c->close();
}

bool WorkerServer::run(std::string& err) {
    err.clear();
    for (;;) {
        if (stop_) break;
        platform::TcpStream conn;
        if (!listen_.accept(conn, 100, err)) {
            if (!err.empty()) return false;   // the listening socket itself broke
            continue;                         // the tick ended empty: check stop_ again
        }
        conn.set_timeouts(cfg_.timeout_ms, cfg_.timeout_ms);
        session_->release();
        *session_ = Session{};
        current_ = &conn;
        std::string serr;
        const bool ok = serve(conn, serr);
        current_ = nullptr;
        conn.close();
        if (!ok && !serr.empty()) basalt::log::warn("basalt worker", "session ended: %s", serr.c_str());
    }
    err.clear();
    return true;
}

/// One message at a time, request-response; false ends the session (the reason in `err`, empty for a clean CLOSE).
bool WorkerServer::serve(platform::TcpStream& sock, std::string& err) {
    Session& s = *session_;
    err.clear();
    bool greeted = false;   // before HELLO, bound idle wait so a stray port-scanner cannot lock the worker
    auto flush_activity = [&](const char* tag) {
        if (s.win_batches == 0) return;
        const double avg_ms = (double) s.win_us / (1000.0 * (double) s.win_batches);
        basalt::log::info("basalt worker", "%s: +%llu batch%s, +%llu expert%s (avg %.1f ms/batch) | total: %llu batches, %llu experts",
                          tag, (unsigned long long) s.win_batches, s.win_batches == 1 ? "" : "es",
                          (unsigned long long) s.win_rows, s.win_rows == 1 ? "" : "s", avg_ms,
                          (unsigned long long) s.total_batches, (unsigned long long) s.total_rows);
        s.win_batches = 0;
        s.win_rows = 0;
        s.win_us = 0;
        s.last_log_t = std::chrono::steady_clock::now();
    };
    for (;;) {
        // After HELLO, wait indefinitely between messages: in --serve mode the host may spend >60 s loading its
        // local RAM tier or sit idle for hours between prompts. Before HELLO, drop silent connections after 5 s.
        int waited_ms = 0;
        while (!stop_) {
            if (sock.wait_readable(200, err)) break;
            if (!err.empty()) return false;
            if (!greeted) {
                waited_ms += 200;
                if (waited_ms >= 5000) {
                    err = "timed out waiting for HELLO";
                    return false;
                }
            } else if (s.win_batches > 0) {
                const auto now = std::chrono::steady_clock::now();
                if (std::chrono::duration_cast<std::chrono::milliseconds>(now - s.last_eval_t).count() >= 1500)
                    flush_activity("idle");
            }
        }
        if (stop_) {
            err.clear();
            return true;
        }
        uint8_t head[kHeaderBytes];
        if (!sock.recv_all(head, sizeof head, err)) return false;
        MsgHeader h;
        if (!parse_header(head, h)) {
            err = "a message that is not BSRP v1";
            return false;
        }
        if (h.payload_bytes > kMaxMessage) {
            err = "a message larger than the cap";
            return false;
        }
        std::vector<uint8_t> payload(h.payload_bytes);
        if (h.payload_bytes && !sock.recv_all(payload.data(), h.payload_bytes, err)) return false;
        Reader r(payload.data(), payload.size());
        auto reply = [&](const Writer& w) {
            const std::vector<uint8_t> msg = w.message();
            return sock.send_all(msg.data(), msg.size(), err);
        };
        switch (h.type) {
            case kHello: {
                uint32_t ver = 0, flags = 0;
                if (!r.u32(ver) || !r.u32(flags) || !r.done()) {
                    err = "HELLO does not parse";
                    return false;
                }
                const uint64_t avail = budget_bytes();
                uint32_t isa = 0;
                if (kernels::cpu::cpu_avx2_ok()) isa |= kIsaAvx2;
                if (kernels::cpu::cpu_avx512_ok()) isa |= kIsaAvx512;
                if (kernels::cpu::cpu_neon_ok()) isa |= kIsaNeon;
                Writer w;
                w.begin(kHelloAck, h.seq);
                w.i32(kStatusOk);
                w.u32(isa);
                w.i32(pool_.workers());
                w.u64(avail);
                w.u8(0);   // has_local_pack: a v1 worker holds no pack of its own
                const uint8_t sha[16] = {};
                w.raw(sha, sizeof sha);
                if (!reply(w)) return false;
                greeted = true;
                basalt::log::info("basalt worker", "peer hello: %d pool workers, %.1f GiB available", pool_.workers(),
                                  (double) avail / 1073741824.0);
                break;
            }
            case kInitModel: {
                ModelWire m;
                if (!read_model(r, m, 4096)) {
                    err = "INIT_MODEL does not parse";
                    return false;
                }
                s.n_layers = m.n_layers;
                s.n_expert = m.n_expert;
                s.n_embd = m.n_embd;
                s.n_ff = m.n_ff;
                s.per_expert = m.per_expert_v8;
                s.budget = budget_bytes();
                s.fmt_.assign((size_t) m.n_layers, kernels::cpu::NativeFmt{});
                std::string ferr;
                for (int l = 0; l < m.n_layers && s.sticky == kStatusOk; ++l) {
                    const LayerWire& lw = m.layers[(size_t) l];
                    kernels::cpu::NativeFmt f;
                    if (lw.gu_type < 0 || lw.d_type < 0) {   // a layer with no experts (a dense lead): the empty format stays
                        s.fmt_[(size_t) l] = f;
                        continue;
                    }
                    if (!kernels::cpu::native_fmt(lw.gu_type, lw.d_type, m.n_embd, m.n_ff, f, ferr, lw.clamp,
                                                  lw.up_type)) {
                        s.sticky = kStatusBadMessage;
                        err = "layer " + std::to_string(l) + ": " + ferr;
                    }
                    f.gate_softcap = lw.gate_softcap;
                    f.up_softcap = lw.up_softcap;
                    f.gelu = lw.gelu;
                    s.fmt_[(size_t) l] = f;
                }
                if (s.sticky == kStatusOk && s.per_expert) {
                    s.fmt_at_.assign((size_t) m.n_layers * (size_t) m.n_expert, kernels::cpu::NativeFmt{});
                    for (int l = 0; l < m.n_layers && s.sticky == kStatusOk; ++l) {
                        const LayerWire& lw = m.layers[(size_t) l];
                        if (lw.gu_type < 0 || lw.d_type < 0) continue;   // a layer with no experts, no formats
                        for (int e = 0; e < m.n_expert && s.sticky == kStatusOk; ++e) {
                            if ((size_t) e >= lw.expert_gu_type.size() || (size_t) e >= lw.expert_d_type.size() ||
                                lw.expert_gu_type[(size_t) e] < 0 || lw.expert_d_type[(size_t) e] < 0)
                                continue;   // an expert with no blob of its own: no format, and none is ever asked for
                            kernels::cpu::NativeFmt f;
                            if (!kernels::cpu::native_fmt(lw.expert_gu_type[(size_t) e], lw.expert_d_type[(size_t) e],
                                                          m.n_embd, m.n_ff, f, ferr, lw.clamp,
                                                          lw.expert_up_type[(size_t) e])) {
                                s.sticky = kStatusBadMessage;
                                err = "layer " + std::to_string(l) + " expert " + std::to_string(e) + ": " + ferr;
                            }
                            f.gate_softcap = lw.gate_softcap;
                            f.up_softcap = lw.up_softcap;
                            f.gelu = lw.gelu;
                            s.fmt_at_[(size_t) l * (size_t) m.n_expert + (size_t) e] = f;
                        }
                    }
                }
                s.act_stride = kernels::cpu::native_act_stride();
                for (const kernels::cpu::NativeFmt& f : s.fmt_) s.act_stride = std::max(s.act_stride, f.act_bytes);
                for (const kernels::cpu::NativeFmt& f : s.fmt_at_) s.act_stride = std::max(s.act_stride, f.act_bytes);
                s.act_stride = (s.act_stride + 63) / 64 * 64;
                s.act = (uint8_t*) platform::alloc_aligned(s.act_stride * (size_t) kMaxTokens, 64);
                s.blobs_.assign((size_t) m.n_layers * (size_t) m.n_expert, Blob{});
                s.rows.assign((size_t) kMaxOutputs * (size_t) m.n_embd, 0.f);
                s.ready = s.sticky == kStatusOk && s.act != nullptr;
                Writer w;
                w.begin(kInitModelAck, h.seq);
                w.i32(s.ready ? kStatusOk : s.sticky);
                w.u64(s.budget);
                if (!reply(w)) return false;
                if (!s.ready) {
                    if (err.empty()) err = "the activation buffer is not there";
                    return false;
                }
                basalt::log::info("basalt worker", "model: %d layers x %d experts, n_embd %d, n_ff %d, budget %.1f GiB",
                                  m.n_layers, m.n_expert, m.n_embd, m.n_ff, (double) s.budget / 1073741824.0);
                break;
            }
            case kUploadExpert: {
                int32_t layer = 0, expert = 0;
                uint64_t bytes = 0;
                if (!r.i32(layer) || !r.i32(expert) || !r.u64(bytes)) {
                    err = "UPLOAD_EXPERT does not parse";
                    return false;
                }
                const size_t idx = (size_t) layer * (size_t) s.n_expert + (size_t) expert;
                if (!s.ready || layer < 0 || expert < 0 || idx >= s.blobs_.size() || bytes == 0 ||
                    bytes > kMaxMessage) {
                    s.sticky = kStatusUnknownExpert;
                    basalt::log::warn("basalt worker", "upload of layer %d expert %d is out of range", layer, expert);
                    break;
                }
                const uint8_t* body = r.peek((size_t) bytes);
                if (!body) {
                    err = "UPLOAD_EXPERT is short of its blob";
                    return false;
                }
                if (s.stored + bytes > s.budget) {
                    s.sticky = kStatusBudget;
                    basalt::log::warn("basalt worker", "the budget of %.1f GiB is full; layer %d expert %d refused",
                                      (double) s.budget / 1073741824.0, layer, expert);
                    break;
                }
                uint8_t* mem = (uint8_t*) platform::alloc_aligned((size_t) bytes, 64);
                if (!mem) {
                    s.sticky = kStatusInternal;
                    err = "the blob's memory is not there";
                    return false;
                }
                std::memcpy(mem, body, (size_t) bytes);
                s.stored -= s.blobs_[idx].bytes;
                platform::free_aligned(s.blobs_[idx].ptr);
                s.blobs_[idx] = Blob{mem, bytes};
                s.stored += bytes;
                ++s.uploads;
                break;
            }
            case kLoadDone: {
                uint64_t total = 0;
                if (!r.u64(total) || !r.done()) {
                    err = "LOAD_DONE does not parse";
                    return false;
                }
                int status = s.sticky;
                if (status == kStatusOk && total != s.uploads) status = kStatusBadMessage;
                Writer w;
                w.begin(kLoadDoneAck, h.seq);
                w.i32(status);
                if (!reply(w)) return false;
                basalt::log::info("basalt worker", "loads done: %zu blobs, %.1f GiB stored%s", s.uploads,
                                  (double) s.stored / 1073741824.0, status ? " (refused)" : "");
                break;
            }
            case kEvalBatch: {
                int n_outputs = 0;
                const auto t0 = std::chrono::steady_clock::now();
                const int status = s.ready ? eval_batch(s, r, &n_outputs) : kStatusNotReady;
                const auto t1 = std::chrono::steady_clock::now();
                Writer w;
                w.begin(kEvalResult, h.seq);
                w.i32(status);
                w.i32(status == kStatusOk ? n_outputs : 0);
                w.u32(kActF32);
                if (status == kStatusOk && n_outputs > 0)
                    w.raw(s.rows.data(), (size_t) n_outputs * (size_t) s.n_embd * sizeof(float));
                if (!reply(w)) return false;
                if (status != kStatusOk) {
                    err = "the batch was refused (status " + std::to_string(status) + ")";
                    return false;   // a refused batch ends the session: the host zeroes its rows and moves on
                }
                // Log off the critical path (after reply is on the wire): first batch immediately, then every 2 s.
                const uint64_t dt_us = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
                ++s.total_batches;
                s.total_rows += (uint64_t) n_outputs;
                ++s.win_batches;
                s.win_rows += (uint64_t) n_outputs;
                s.win_us += dt_us;
                s.last_eval_t = t1;
                if (s.total_batches == 1 ||
                    std::chrono::duration_cast<std::chrono::milliseconds>(t1 - s.last_log_t).count() >= 2000) {
                    flush_activity("active");
                }
                break;
            }
            case kPing: {
                uint64_t t = 0;
                if (!r.u64(t) || !r.done()) {
                    err = "PING does not parse";
                    return false;
                }
                Writer w;
                w.begin(kPong, h.seq);
                w.u64(t);
                if (!reply(w)) return false;
                break;
            }
            case kClose:
                flush_activity("done");
                if (s.total_batches > 0)
                    basalt::log::info("basalt worker", "session closed: %llu batches, %llu experts computed",
                                      (unsigned long long) s.total_batches, (unsigned long long) s.total_rows);
                err.clear();
                return true;
            default:
                err = "message " + std::to_string(h.type) + " out of session";
                return false;
        }
    }
}

/// One EVAL_BATCH: the groups the host cut, run one after another through the pool. The rows stage in order (the
/// group's jobs in the order they came, each job's tokens in order), which is the order the host scatters them in.
/// A group quantizes with its first job's expert's format, the way the host's grouped path does.
int WorkerServer::eval_batch(Session& s, Reader& r, int* n_outputs) {
    int32_t layer = 0, n_tok = 0, n_groups = 0;
    uint32_t act_flags = 0;
    if (!r.i32(layer) || !r.i32(n_tok) || !r.u32(act_flags)) return kStatusBadMessage;
    if (act_flags != kActF32 || layer < 0 || layer >= s.n_layers || n_tok < 1 || n_tok > kMaxTokens) return kStatusBadMessage;
    const size_t n_embd = (size_t) s.n_embd;
    // the window's activations come before the groups, so this peeks them out of the payload where they are and the
    // quantization below reads each token straight out of them.
    const float* x = (const float*) r.peek((size_t) n_tok * n_embd * sizeof(float));
    if (!x) return kStatusBadMessage;
    if (!r.i32(n_groups) || n_groups < 0 || n_groups > kMaxJobs) return kStatusBadMessage;
    int done = 0, jobs_total = 0;
    for (int g = 0; g < n_groups; ++g) {
        int32_t n_jobs = 0;
        if (!r.i32(n_jobs) || n_jobs < 1 || jobs_total + n_jobs > kMaxJobs) return kStatusBadMessage;
        jobs_total += n_jobs;
        std::vector<kernels::cpu::ExpertJobMulti> jobs((size_t) n_jobs);
        bool quantized[kMaxTokens] = {};
        const kernels::cpu::NativeFmt* rep_fmt = nullptr;
        for (int j = 0; j < n_jobs; ++j) {
            int32_t expert = 0, nt = 0;
            if (!r.i32(expert) || !r.i32(nt) || expert < 0 || expert >= s.n_expert || nt < 1 || nt > kernels::cpu::MAXT ||
                done + nt > kMaxOutputs)
                return kStatusBadMessage;
            kernels::cpu::ExpertJobMulti& jb = jobs[(size_t) j];
            const size_t idx = (size_t) layer * (size_t) s.n_expert + (size_t) expert;
            jb.blob = s.blobs_[idx].ptr;
            if (!jb.blob) return kStatusUnknownExpert;
            jb.fmt = s.per_expert ? &s.fmt_at_[idx] : nullptr;
            if (rep_fmt == nullptr) rep_fmt = jb.fmt ? jb.fmt : &s.fmt_[(size_t) layer];
            for (int t = 0; t < nt; ++t) {
                int32_t tok = 0, out_row = 0;
                if (!r.i32(tok) || !r.i32(out_row) || tok < 0 || tok >= n_tok || out_row < 0 || out_row >= kMaxOutRow)
                    return kStatusBadMessage;
                if (!quantized[tok]) {
                    kernels::cpu::native_quant_act(*rep_fmt, x + (size_t) tok * n_embd,
                                                  s.act + (size_t) tok * s.act_stride);
                    quantized[tok] = true;
                }
                jb.nact[t] = s.act + (size_t) tok * s.act_stride;
                jb.out[t] = s.rows.data() + (size_t) done * n_embd;
                ++done;
                ++jb.nt;
            }
        }
        pool_.run_split_multi_native(*rep_fmt, jobs.data(), n_jobs);
    }
    if (!r.done()) return kStatusBadMessage;
    *n_outputs = done;
    return kStatusOk;
}

/// What this worker may store for experts: the RAM budget, under what the machine has free.
uint64_t WorkerServer::budget_bytes() const {
    const uint64_t avail = platform::available_memory();
    if (cfg_.ram_budget_bytes > 0 && cfg_.ram_budget_bytes < avail) return cfg_.ram_budget_bytes;
    // No budget named (or one the machine cannot keep): promise less than all of the free RAM -- the OS and whatever
    // runs beside the worker need room too (2 GiB of headroom, or half of what is free when even that does not fit).
    constexpr uint64_t kDefaultReserve = 2ull << 30;
    return avail > kDefaultReserve ? avail - kDefaultReserve : avail / 2;
}

int WorkerServer::pool_workers() const { return pool_.workers(); }

}  // namespace worker
}  // namespace basalt::remote
