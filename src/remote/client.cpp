// src/remote/client.cpp - see include/basalt/remote/client.hpp.
#include "basalt/remote/client.hpp"

#include "basalt/kernels/cpu/expert.hpp"   // MAXT: the jobs chunk the same way the local pool's do
#include "basalt/log.hpp"

#include <chrono>
#include <cstring>

namespace basalt::remote {

namespace {

/// Mirrors core::ExpertTier::kMaxJobs: a window's entries in jobs of MAXT rows, at most kMaxK experts wide.
constexpr int kMaxJobs = 512 + 64;
/// Default socket connect/send/recv bound when --remote-timeout-ms is 0: long enough for multi-MB blob uploads
/// over 1 GbE and slow peer CPUs, short enough that a peer vanishing mid-decode never stalls the GPU forever.
constexpr int kDefaultTimeoutMs = 15000;

uint64_t now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/// A HELLO_ACK's isa_flags as the XPEER line's ISA word: the highest set bit, or "scalar" when none is.
const char* isa_name(uint32_t isa) {
    if (isa & kIsaAvx512) return "avx512";
    if (isa & kIsaAvx2) return "avx2";
    if (isa & kIsaNeon) return "neon";
    return "scalar";
}

}  // namespace

RemoteExpertClient::RemoteExpertClient(std::vector<std::string> addresses, int timeout_ms)
    : timeout_ms_(timeout_ms > 0 ? timeout_ms : kDefaultTimeoutMs) {
    for (std::string& a : addresses) {
        auto p = std::make_unique<Peer>();
        p->address = std::move(a);
        peers_.push_back(std::move(p));
    }
}

RemoteExpertClient::~RemoteExpertClient() { close(); }

bool RemoteExpertClient::alive(size_t p) const { return p < peers_.size() && !peers_[(size_t) p]->dead; }

void RemoteExpertClient::close() {
    for (size_t i = 0; i < peers_.size(); ++i) {
        Peer& p = *peers_[(size_t) i];
        bool pending = false;
        {
            std::lock_guard lk(p.mu);
            p.stop = true;
            pending = p.batch != nullptr;   // the peer's I/O thread may be inside its recv
        }
        p.cv.notify_all();
        if (pending) p.sock.close();   // break a recv blocked on a batch at once; the thread ends it and exits on stop
        if (p.io.joinable()) p.io.join();
        if (opened_ && !pending && !p.dead) {   // an orderly goodbye on the idle connection: the worker ends the
            p.sock.set_timeouts(200, 200);      // session clean instead of logging a socket that broke. Best effort
            Writer w;                          // and bounded: teardown never waits on a peer that is gone
            w.begin(kClose, ++p.seq);
            std::string cerr;
            (void) send_msg(i, w.message(), cerr);
        }
        p.sock.close();   // a thread blocked in send/recv returns at once
    }
    peers_.clear();
    opened_ = false;
}

bool RemoteExpertClient::send_msg(size_t pi, const std::vector<uint8_t>& msg, std::string& err) {
    // No lock: one thread owns one socket at a time -- the calling thread until wait_uploads() hands it to the
    // peer's I/O thread, which owns it from the first batch on.
    Peer& p = *peers_[(size_t) pi];
    return p.sock.send_all(msg.data(), msg.size(), err);
}

bool RemoteExpertClient::recv_payload(size_t pi, MsgHeader& h, std::vector<uint8_t>& payload, std::string& err) {
    Peer& p = *peers_[(size_t) pi];   // its owner calls this (see send_msg); no lock sits between peers
    uint8_t head[kHeaderBytes];
    if (!p.sock.recv_all(head, sizeof head, err)) return false;
    if (!parse_header(head, h)) {
        err = "the peer's answer is not a BSRP message";
        return false;
    }
    if (h.payload_bytes > kMaxMessage) {
        err = "the peer's message is absurdly large";
        return false;
    }
    payload.resize(h.payload_bytes);
    if (h.payload_bytes && !p.sock.recv_all(payload.data(), h.payload_bytes, err)) return false;
    return true;
}

bool RemoteExpertClient::hello(size_t pi, std::string& err) {
    Peer& p = *peers_[(size_t) pi];
    err.clear();
    if (!p.sock.connect(p.address, timeout_ms_, err)) return false;
    p.sock.set_timeouts(timeout_ms_, timeout_ms_);
    {
        Writer w;
        w.begin(kHello, ++p.seq);
        w.u32(kVersion);
        w.u32(0);   // flags
        if (!send_msg(pi, w.message(), err)) return false;
        MsgHeader h;
        std::vector<uint8_t> payload;
        if (!recv_payload(pi, h, payload, err)) return false;
        if (h.type != kHelloAck) {
            err = "the peer answered HELLO with message " + std::to_string(h.type);
            return false;
        }
        Reader r(payload.data(), payload.size());
        int32_t status = 0;
        uint32_t isa = 0;
        int32_t workers = 0;
        uint8_t has_pack = 0, pack_sha[16] = {};
        if (!r.i32(status) || !r.u32(isa) || !r.i32(workers) || !r.u64(p.avail_ram) || !r.u8(has_pack) ||
            !r.raw(pack_sha, sizeof pack_sha) || !r.done() || status != kStatusOk) {
            err = "the peer refused the handshake";
            return false;
        }
        p.n_workers = workers;
        p.isa_flags = isa;
    }
    {
        const uint64_t t0 = now_ns();
        Writer w;
        w.begin(kPing, ++p.seq);
        w.u64(t0);
        if (!send_msg(pi, w.message(), err)) return false;
        MsgHeader h;
        std::vector<uint8_t> payload;
        if (!recv_payload(pi, h, payload, err)) return false;
        if (h.type != kPong) {
            err = "the peer answered PING with message " + std::to_string(h.type);
            return false;
        }
        Reader r(payload.data(), payload.size());
        uint64_t echoed = 0;
        if (!r.u64(echoed) || !r.done()) {
            err = "the peer's PONG does not parse";
            return false;
        }
        p.rtt_ms = (double) (now_ns() - t0) / 1e6;
    }
    return true;
}

bool RemoteExpertClient::init_peer(size_t pi, const ModelWire& model, std::string& err) {
    err.clear();
    Writer w;
    write_model(w, ++peers_[(size_t) pi]->seq, model);
    if (!send_msg(pi, w.message(), err)) return false;
    MsgHeader h;
    std::vector<uint8_t> payload;
    if (!recv_payload(pi, h, payload, err)) return false;
    if (h.type != kInitModelAck) {
        err = "the peer answered INIT_MODEL with message " + std::to_string(h.type);
        return false;
    }
    Reader r(payload.data(), payload.size());
    int32_t status = 0;
    uint64_t budget = 0;
    if (!r.i32(status) || !r.u64(budget) || !r.done() || status != kStatusOk) {
        err = "the peer refused the model geometry";
        return false;
    }
    return true;
}

bool RemoteExpertClient::connect(std::string& err) {
    err.clear();
    if (peers_.empty()) {
        err = "no remote peers given";
        return false;
    }
    for (size_t i = 0; i < peers_.size(); ++i) {
        Peer& p = *peers_[(size_t) i];
        if (!hello(i, err)) {
            err = "remote peer " + p.address + ": " + err;
            close();
            return false;
        }
    }
    opened_ = true;   // the I/O threads start when the uploads are acked (wait_uploads): the start owns every socket
    return true;
}

bool RemoteExpertClient::init_model(const ModelWire& model, std::string& err) {
    err.clear();
    model_ = model;
    for (size_t i = 0; i < peers_.size(); ++i) {
        Peer& p = *peers_[(size_t) i];
        if (!init_peer(i, model, err)) {
            err = "remote peer " + p.address + ": " + err;
            close();
            return false;
        }
        basalt::log::info("basalt remote", "peer %s: %d pool workers, %.1f GiB available, %.2f ms round trip",
                          p.address.c_str(), p.n_workers, (double) p.avail_ram / 1073741824.0, p.rtt_ms);
    }
    return true;
}

bool RemoteExpertClient::open(const ModelWire& model, std::string& err) {
    return connect(err) && init_model(model, err);
}

bool RemoteExpertClient::queue_upload(size_t pi, UploadBlob up, std::string& err) {
    Peer& p = *peers_[(size_t) pi];
    err.clear();
    if (p.dead) {
        err = "the peer is done for: " + p.error;
        return false;
    }
    Writer w;
    w.begin(kUploadExpert, ++p.seq);
    w.i32(up.layer);
    w.i32(up.expert);
    w.u64(up.blob.size());
    w.raw(up.blob.data(), up.blob.size());
    if (!send_msg(pi, w.message(), err)) {
        err = "the upload of layer " + std::to_string(up.layer) + " expert " + std::to_string(up.expert) + " failed: " + err;
        return false;
    }
    ++p.uploads_sent;
    p.uploaded_bytes += up.blob.size();
    return true;
}

bool RemoteExpertClient::wait_uploads(std::string& err) {
    err.clear();
    for (size_t i = 0; i < peers_.size(); ++i) {
        Peer& p = *peers_[(size_t) i];
        if (p.dead) {
            err = "remote peer " + p.address + ": " + p.error;
            return false;
        }
        Writer w;
        w.begin(kLoadDone, ++p.seq);
        w.u64(p.uploads_sent);
        if (!send_msg(i, w.message(), err)) {
            err = "remote peer " + p.address + ": LOAD_DONE failed: " + err;
            return false;
        }
        MsgHeader h;
        std::vector<uint8_t> payload;
        if (!recv_payload(i, h, payload, err)) {
            err = "remote peer " + p.address + ": LOAD_DONE_ACK failed: " + err;
            return false;
        }
        if (h.type != kLoadDoneAck) {
            err = "remote peer " + p.address + ": answered LOAD_DONE with message " + std::to_string(h.type);
            return false;
        }
        Reader r(payload.data(), payload.size());
        int32_t status = 0;
        if (!r.i32(status) || !r.done()) {
            err = "remote peer " + p.address + ": LOAD_DONE_ACK does not parse";
            return false;
        }
        if (status != kStatusOk) {
            err = "remote peer " + p.address + " refused the uploads (status " + std::to_string(status) + ")";
            return false;
        }
    }
    // Every socket is done being the start's: the I/O threads take them over, one per peer, and from here on each
    // peer's thread is the only one that touches its socket -- N peers compute in parallel, no lock between them.
    for (size_t i = 0; i < peers_.size(); ++i)
        peers_[(size_t) i]->io = std::thread(&RemoteExpertClient::peer_loop, this, i);
    return true;
}

void RemoteExpertClient::submit(size_t pi, int32_t layer, const float* x, int n_tok, float* rows, const int* experts,
                                const int* starts, const int* tok, const int* row, int n, int n_embd) {
    Peer& p = *peers_[(size_t) pi];
    // The previous layer's batch is joined before this one is submitted (finish_cpu runs between the layers).
    {
        std::unique_lock lk(p.mu);
        p.cv.wait(lk, [&] { return p.stop || p.batch == nullptr; });
        if (p.stop) return;
    }
    const size_t n_embd_sz = (size_t) n_embd;
    auto b = std::make_unique<Batch>();
    b->row_floats = n_embd_sz;
    for (int i = 0; i < n; ++i)
        for (int j = starts[i]; j < starts[i + 1]; ++j) b->rows.push_back(rows + (size_t) row[j] * n_embd_sz);
    if (p.dead) {   // nothing goes out: finish() zeroes these rows and logs nothing again
        b->done = true;
        b->failed = true;
        std::lock_guard lk(p.mu);
        p.batch = std::move(b);
        return;
    }
    if (!p.io.joinable())   // a caller that never uploaded gets its thread here (wait_uploads normally started it)
        p.io = std::thread(&RemoteExpertClient::peer_loop, this, pi);
    // The jobs chunk exactly the way the local pool's do: one expert's entries in jobs of at most MAXT rows. A v8
    // layer's jobs group into runs of equal gate type, a uniform layer into one group; the grouping never changes
    // a row's bits (quantization keys off the activation type alone, and the pool's rows are batch-invariant),
    // only how the worker's batches cut.
    std::vector<int32_t> job_expert, job_group;
    std::vector<std::vector<int32_t>> job_tok, job_out;
    int cur_group = -1, last_gu = -2;
    bool dropped = false;
    for (int i = 0; i < n && !dropped; ++i) {
        const int32_t e = experts[i];
        int gu = 0;
        if (model_.per_expert_v8 && (size_t) layer < model_.layers.size()) {
            const LayerWire& lw = model_.layers[(size_t) layer];
            if ((size_t) e < lw.expert_gu_type.size()) gu = lw.expert_gu_type[(size_t) e];
        }
        if (model_.per_expert_v8 ? gu != last_gu : i == 0) {
            ++cur_group;
            last_gu = gu;
        }
        for (int j = starts[i]; j < starts[i + 1]; ++j) {
            if ((j - starts[i]) % kernels::cpu::MAXT == 0) {
                if ((int) job_expert.size() >= kMaxJobs) {   // the tier's cap: the rest drops here as it drops there
                    dropped = true;
                    break;
                }
                job_expert.push_back(e);
                job_group.push_back(cur_group);
                job_tok.emplace_back();
                job_out.emplace_back();
            }
            job_tok.back().push_back(tok[j]);
            job_out.back().push_back(row[j]);
        }
    }
    // The rows the batch promises are exactly the rows its jobs name: what the tier's job cap drops never goes out,
    // so it is not in b->rows either -- the peer's count and finish()'s scatter always agree, and a dropped row is
    // left to the local paths exactly as the local pool's cap drops it.
    size_t included = 0;
    for (const std::vector<int32_t>& jt : job_tok) included += jt.size();
    b->rows.resize(included);
    const int n_groups = cur_group + 1;
    if (n_groups <= 0) return;   // nothing of this layer belongs to this peer
    Writer w;
    w.begin(kEvalBatch, ++p.seq);
    w.i32(layer);
    w.i32(n_tok);
    w.u32(kActF32);
    // the window's activations come before the groups: the worker peeks them from the payload where they are and
    // quantizes each token out of them as it walks the groups' jobs.
    w.raw(x, (size_t) n_tok * n_embd_sz * sizeof(float));
    w.i32(n_groups);
    for (int g = 0; g < n_groups; ++g) {
        int n_jobs = 0;
        for (size_t j = 0; j < job_expert.size(); ++j)
            if (job_group[j] == g) ++n_jobs;
        w.i32(n_jobs);
        for (size_t j = 0; j < job_expert.size(); ++j) {
            if (job_group[j] != g) continue;
            w.i32(job_expert[j]);
            w.i32((int32_t) job_tok[j].size());
            // the tokens and their destination rows alternate, the way the worker reads them: each token's row
            // comes right after it.
            for (size_t t = 0; t < job_tok[j].size(); ++t) {
                w.i32(job_tok[j][t]);
                w.i32(job_out[j][t]);
            }
        }
    }
    b->msg = w.message();
    std::lock_guard lk(p.mu);
    p.batch = std::move(b);
    p.cv.notify_all();
}

void RemoteExpertClient::finish(std::string& err) {
    err.clear();
    for (size_t i = 0; i < peers_.size(); ++i) {
        Peer& p = *peers_[(size_t) i];
        {
            std::unique_lock lk(p.mu);
            if (p.batch) p.cv.wait(lk, [&] { return p.batch->done || p.stop; });
        }
        Batch* b = p.batch.get();
        if (b && b->failed) {
            zero_rows(*b);
            if (err.empty())
                err = "remote peer " + p.address + ": " + (p.error.empty() ? std::string("the batch failed") : p.error);
        }
        std::lock_guard lk(p.mu);
        p.batch.reset();
    }
}

void RemoteExpertClient::peer_loop(size_t pi) {
    Peer& p = *peers_[(size_t) pi];
    for (;;) {
        Batch* b = nullptr;
        {
            std::unique_lock lk(p.mu);
            // one batch is served once: finish() keeps p.batch until the caller joins it, so the predicate waits for a
            // batch that has not been served yet -- re-grabbing a served one would race finish()'s reset
            p.cv.wait(lk, [&] { return p.stop || (p.batch != nullptr && !p.batch->done); });
            if (p.stop) return;
            b = p.batch.get();
        }
        std::string err;
        const bool ok = serve_batch(pi, *b, err);
        {
            std::lock_guard lk(p.mu);
            b->done = true;
            if (!ok && !p.dead) {
                b->failed = true;
                p.dead = true;
                p.error = err;
                p.sock.close();
            }
        }
        p.cv.notify_all();
        if (!ok)
            basalt::log::error("basalt remote", "peer %s: %s; from here on its experts read as zeros",
                               p.address.c_str(), err.c_str());
    }
}

bool RemoteExpertClient::serve_batch(size_t pi, Batch& b, std::string& err) {
    err.clear();
    const uint64_t t0 = now_ns();   // the batch's round trip: out, the peer's compute, back and scattered
    if (!send_msg(pi, b.msg, err)) return false;
    MsgHeader h;
    std::vector<uint8_t> payload;
    if (!recv_payload(pi, h, payload, err)) return false;
    if (h.type != kEvalResult) {
        err = "the peer answered EVAL_BATCH with message " + std::to_string(h.type);
        return false;
    }
    Reader r(payload.data(), payload.size());
    int32_t status = 0, n_outputs = 0;
    uint32_t out_flags = 0;
    if (!r.i32(status) || !r.i32(n_outputs) || !r.u32(out_flags)) {
        err = "the peer's EVAL_RESULT does not parse";
        return false;
    }
    if (status != kStatusOk) {
        err = "the peer refused the batch (status " + std::to_string(status) + ")";
        return false;
    }
    if (out_flags != kActF32 || n_outputs < 0 || (size_t) n_outputs != b.rows.size()) {
        err = "the peer's EVAL_RESULT does not match the batch: " + std::to_string(n_outputs) + " rows for " +
              std::to_string(b.rows.size()) + " expected";
        return false;
    }
    for (size_t i = 0; i < b.rows.size(); ++i) {
        const float* src = (const float*) r.peek(b.row_floats * sizeof(float));
        if (!src) {
            err = "the peer's EVAL_RESULT is short";
            return false;
        }
        std::memcpy(b.rows[i], src, b.row_floats * sizeof(float));
    }
    Peer& p = *peers_[(size_t) pi];
    const uint64_t dt_us = (now_ns() - t0) / 1000;
    p.batches_done.fetch_add(1, std::memory_order_relaxed);
    p.rows_done.fetch_add(b.rows.size(), std::memory_order_relaxed);
    p.total_batch_us.fetch_add(dt_us, std::memory_order_relaxed);
    p.last_batch_us.store(dt_us, std::memory_order_relaxed);
    return true;
}

void RemoteExpertClient::zero_rows(Batch& b) const {
    for (float* row : b.rows) std::memset(row, 0, b.row_floats * sizeof(float));
}

std::vector<PeerStats> RemoteExpertClient::stats() const {
    std::vector<PeerStats> out;
    out.reserve(peers_.size());
    for (const std::unique_ptr<Peer>& up : peers_) {
        const Peer& p = *up;
        PeerStats s;
        s.address = p.address;
        s.isa = isa_name(p.isa_flags);
        s.alive = !p.dead;
        s.workers = p.n_workers;
        s.avail_bytes = p.avail_ram;
        s.stored_bytes = p.uploaded_bytes;
        s.experts_held = (int64_t) p.uploads_sent;
        s.rtt_ms = p.rtt_ms;
        const uint64_t batches = p.batches_done.load(std::memory_order_relaxed);
        s.batches = batches;
        s.rows = p.rows_done.load(std::memory_order_relaxed);
        if (batches > 0) {
            s.avg_ms = (double) p.total_batch_us.load(std::memory_order_relaxed) / (double) batches / 1000.0;
            s.last_ms = (double) p.last_batch_us.load(std::memory_order_relaxed) / 1000.0;
        }
        out.push_back(std::move(s));
    }
    return out;
}

}  // namespace basalt::remote
