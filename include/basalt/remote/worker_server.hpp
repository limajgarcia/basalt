// include/basalt/remote/worker_server.hpp - the worker side of the remote expert peers: one connection at a time,
// a session per connection (HELLO, INIT_MODEL, the uploads, then the decode's batches), and the CPU expert pool
// that computes them. No CUDA, no engine: this is what basalt-expert-worker runs on the peer machine.
//
// The session rebuilds the very formats the host sent (the same native_fmt call over the same numbers), stores
// each uploaded blob 64-byte aligned within the RAM budget, and runs every batch group the host cut, sequentially,
// through the pool - so a remote row comes back bitwise the row the host's own pool would have written.
#pragma once

#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/socket.hpp"
#include "basalt/remote/protocol.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

namespace basalt::remote {
namespace worker {

struct Config {
    std::string listen = "0.0.0.0:9100";
    uint64_t ram_budget_bytes = 0;   ///< 0: whatever the machine has free
    int pool_workers = 0;            ///< 0: the pool's own count for this machine
    int timeout_ms = 60000;          ///< a served socket's send/receive stall bound
};

class WorkerServer {
public:
    explicit WorkerServer(Config cfg);
    ~WorkerServer();
    WorkerServer(const WorkerServer&) = delete;
    WorkerServer& operator=(const WorkerServer&) = delete;

    /// Binds the listening socket. False, with why, when the address is taken.
    bool listen(std::string& err);
    /// The bound port (0 before listen()).
    uint16_t port() const { return listen_.local_port(); }
    /// Serves connections until stop(): one session each, back to accepting when one ends. False only when the
    /// listening socket itself breaks.
    bool run(std::string& err);
    /// Ends run() and any session in flight (the socket it holds is closed, so a blocked read returns at once).
    void stop();
    /// The budget uploads run against: the configured one, or a share of the free RAM when it is zero (the OS and
    /// whatever runs beside the worker keep room of their own).
    uint64_t budget_bytes() const;
    /// The pool's worker count as it started: what --pool-workers asked for, or the machine's own number.
    int pool_workers() const;

private:
    struct Session;   // defined in the .cpp: the connection's model state
    bool serve(platform::TcpStream& sock, std::string& err);
    int eval_batch(Session& s, Reader& r, int* n_outputs);

    Config cfg_;
    platform::TcpStream listen_;
    std::atomic<bool> stop_{false};
    std::atomic<platform::TcpStream*> current_{nullptr};   // the session in flight, for stop()
    kernels::cpu::ExpertPool pool_;
    std::unique_ptr<Session> session_;
};

}  // namespace worker
}  // namespace basalt::remote
