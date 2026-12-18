// include/basalt/remote/client.hpp - the host side of the remote expert peers: one connection each, the start's
// handshake and uploads, and the decode's per-layer batches.
//
// The tier submits a layer's remote share before it starts its local CPU pool (the bytes are already on the wire
// while the local pool computes), and joins it inside finish_cpu: a peer that fails or times out fails the layer's
// rows to zeros and is done for - the GPU's wait word is always raised, never held by the network. Each peer has
// one I/O thread that owns its socket from the first batch on (they start when the uploads are acked), strictly
// request-response (one batch at a time), which is what the worker's pool needs anyway: N peers compute in
// parallel and no lock sits between them. The start's handshake, uploads and LOAD_DONE run on the calling
// thread, while no batch exists and the I/O threads have not started.
#pragma once

#include "basalt/remote/protocol.hpp"
#include "basalt/platform/socket.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::remote {

/// One expert blob on its way to a peer.
struct UploadBlob {
    int32_t layer = 0, expert = 0;
    std::vector<uint8_t> blob;
};

/// One peer's telemetry, a thread-safe snapshot for the console's XPEER line and the server's figures: what the
/// handshake said about it, what it holds, and what its batches have done.
struct PeerStats {
    std::string address;
    std::string isa;             ///< "avx512", "avx2", "neon" or "scalar": the highest set isa_flags bit, or none
    bool alive = false;
    int64_t workers = 0;
    uint64_t avail_bytes = 0;    ///< the RAM budget the handshake announced
    uint64_t stored_bytes = 0;   ///< the blob bytes uploaded to it
    int64_t experts_held = 0;    ///< the blobs uploaded to it
    double rtt_ms = 0;           ///< the start's ping round trip, 0 when it was never measured
    double avg_ms = 0;           ///< total_batch_us / batches, 0 without a batch
    double last_ms = 0;          ///< the last batch's round trip, 0 without one
    uint64_t batches = 0;        ///< the EVAL_BATCHes it served
    uint64_t rows = 0;           ///< the result rows it scattered
};

/// One layer's share in flight: the framed message to send and, per output row, where the row it comes back in
/// lands on the host.
struct Batch {
    std::vector<uint8_t> msg;
    std::vector<float*> rows;   ///< [n_outputs] the destination row of each result row
    size_t row_floats = 0;      ///< floats per row (n_embd)
    bool done = false;
    bool failed = false;
};

class RemoteExpertClient {
public:
    /// `timeout_ms` bounds one connect, one send and one receive (the start's uploads are bounded by it too).
    RemoteExpertClient(std::vector<std::string> addresses, int timeout_ms);
    ~RemoteExpertClient();
    RemoteExpertClient(const RemoteExpertClient&) = delete;
    RemoteExpertClient& operator=(const RemoteExpertClient&) = delete;

    /// Connects to every peer and runs HELLO/ACK plus a PING for the round trip: the tier sizes its remote slots
    /// from the handshake's `avail_ram` before it knows the model's geometry. False, with why, when any peer
    /// refuses: the caller's start ends here and the connections are closed.
    bool connect(std::string& err);
    /// Sends INIT_MODEL (the geometry and formats) to every peer. False, with why, when any peer refuses.
    bool init_model(const ModelWire& model, std::string& err);
    /// connect() then init_model(); the parity test's one call.
    bool open(const ModelWire& model, std::string& err);
    /// Ends every connection and joins the I/O threads: a batch still in flight has its socket closed first (a
    /// blocked recv returns at once); an idle connection says CLOSE, bounded, before it goes.
    void close();

    size_t peer_count() const { return peers_.size(); }
    const std::string& address(size_t p) const { return peers_[(size_t) p]->address; }
    bool alive(size_t p) const;
    /// What the handshake said about peer `p` (0 before it).
    uint64_t avail_ram(size_t p) const { return peers_[(size_t) p]->avail_ram; }
    int n_workers(size_t p) const { return peers_[(size_t) p]->n_workers; }
    double rtt_ms(size_t p) const { return peers_[(size_t) p]->rtt_ms; }
    /// Every peer's telemetry, one PeerStats per peer in the order they were given: safe from any thread while
    /// batches run (the counters are atomic; the rest the start wrote before the I/O threads began).
    std::vector<PeerStats> stats() const;

    /// Sends one expert's blob to peer `p` on the calling thread (the start's uploads run before any batch, at
    /// the network's pace); false, with why, when `p` is done for or the send fails.
    bool queue_upload(size_t p, UploadBlob up, std::string& err);
    /// Every peer's LOAD_DONE out and acked, each with the count of blobs it was sent. False when a peer failed
    /// the start.
    bool wait_uploads(std::string& err);

    /// Submits peer `p`'s share of one layer: `experts[starts[k] .. starts[k+1])` are the entries of expert `k`
    /// (token `tok[j]` - a row of `x`, which holds n_tok rows of n_embd floats - landing in output row `row[j]`
    /// of `rows`). The message goes out on `p`'s thread; finish() joins it. A peer that is done for gets its rows
    /// zeroed instead.
    void submit(size_t p, int32_t layer, const float* x, int n_tok, float* rows, const int* experts, const int* starts,
                const int* tok, const int* row, int n, int n_embd);
    /// Joins every peer's batch in flight: the rows landed, or zeroed when the peer failed. Always returns.
    void finish(std::string& err);

private:
    struct Peer {
        std::string address;
        platform::TcpStream sock;
        std::thread io;
        std::mutex mu;
        std::condition_variable cv;
        bool stop = false;
        std::atomic<bool> dead{false};   ///< the I/O thread writes it; every reader (alive, close, submit) reads it
        std::string error;   ///< the first failure, for the log line
        uint32_t seq = 0;    ///< the next message's correlation id (the calling thread's alone until the I/O
                             ///< thread starts, which never bumps it: it re-sends the batch's message)
        // the handshake
        uint64_t avail_ram = 0;
        int n_workers = 0;
        double rtt_ms = 0;
        uint32_t isa_flags = 0;    ///< the HELLO_ACK's isa_flags: what its CPUs compute with
        size_t uploads_sent = 0;   ///< blobs handed to queue_upload for this peer
        uint64_t uploaded_bytes = 0;   ///< the blob bytes queue_upload sent to this peer
        // decode: the I/O thread's serve_batch counts them, stats() reads them from any thread
        std::atomic<uint64_t> batches_done{0};
        std::atomic<uint64_t> rows_done{0};
        std::atomic<uint64_t> total_batch_us{0};   ///< the batches' round trips summed, in microseconds
        std::atomic<uint64_t> last_batch_us{0};    ///< the last batch's round trip, in microseconds
        std::unique_ptr<Batch> batch;
    };

    void peer_loop(size_t pi);
    /// connect()'s sends and reads for one peer, on the calling thread before the I/O thread starts.
    bool hello(size_t pi, std::string& err);
    /// init_model()'s send and read for one peer.
    bool init_peer(size_t pi, const ModelWire& model, std::string& err);
    bool send_msg(size_t pi, const std::vector<uint8_t>& msg, std::string& err);
    /// Reads one message's payload; false with why (any failure ends the peer).
    bool recv_payload(size_t pi, MsgHeader& h, std::vector<uint8_t>& payload, std::string& err);
    /// Sends the batch and scatters its rows; false with why on any failure.
    bool serve_batch(size_t pi, Batch& b, std::string& err);
    void zero_rows(Batch& b) const;

    std::vector<std::unique_ptr<Peer>> peers_;
    int timeout_ms_ = 0;
    ModelWire model_;
    bool opened_ = false;
};

}  // namespace basalt::remote
