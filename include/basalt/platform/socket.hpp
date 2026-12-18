// include/basalt/platform/socket.hpp - one TCP connection, the Winsock and POSIX spellings living here so the
// engine above it never names an OS. The remote expert peers (basalt/remote) are its main users: a persistent
// connection per peer, TCP_NODELAY on it, and whole-message reads and writes with timeouts; the CLI also checks
// a --remote-peer address with split_address() below.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::platform {

class TcpStream {
public:
    TcpStream();
    TcpStream(TcpStream&& o) noexcept;
    TcpStream& operator=(TcpStream&& o) noexcept;
    TcpStream(const TcpStream&) = delete;
    TcpStream& operator=(const TcpStream&) = delete;
    ~TcpStream();

    /// Connects to "host:port" within `timeout_ms` (a host of "" or "0.0.0.0" is loopback here; the port is
    /// required). False, with why, when it cannot reach it.
    bool connect(const std::string& host_port, int timeout_ms, std::string& err);
    /// Listens on "host:port"; port 0 asks the OS for one (`local_port` says which). Backlog 8.
    bool listen(const std::string& host_port, std::string& err);
    /// The port this stream listens on (0 when it does not listen or the OS chose one it has not said).
    uint16_t local_port() const { return local_port_; }
    /// Waits up to `poll_ms` for the next connection on a listening stream. False with an empty `err` is that
    /// wait ending empty (the caller checks its own stop flag); false with `err` is a failure.
    bool accept(TcpStream& out, int poll_ms, std::string& err);
    /// Sends and receives up to this many milliseconds each (0: the platform's own, which blocks). One call
    /// serves the thread that owns the stream.
    void set_timeouts(int send_ms, int recv_ms);
    /// Waits up to `poll_ms` for the peer to send at least one byte or close the connection.
    /// True when readable/closed; false with empty `err` on tick timeout, false with `err` on failure.
    bool wait_readable(int poll_ms, std::string& err);
    /// Writes all `n` bytes, or fails with why (a failed write leaves the stream broken: the peer may hold part).
    bool send_all(const void* data, size_t n, std::string& err);
    /// Reads all `n` bytes, or fails with why (a peer that closed early, or a timeout, breaks the stream).
    bool recv_all(void* data, size_t n, std::string& err);
    /// Ends the connection: a thread blocked in send_all/recv_all returns at once with a failure.
    void close();
    bool valid() const;

private:
    uintptr_t h_ = 0;   ///< the OS handle (~0: none)
    uint16_t local_port_ = 0;
    bool broken_ = false;
    int send_ms_ = 0, recv_ms_ = 0;
};

/// Splits a "HOST:PORT" address the way connect() and listen() read it: the last colon separates, "[…]" brackets
/// an IPv6 host, and the port is one to five digits no greater than 65535. False when that shape is wrong; an
/// empty host is loopback to connect(), and port 0 asks the OS for one at listen(). The CLI checks a
/// --remote-peer address with it, so a malformed one fails at startup instead of as a peer never seen.
bool split_address(const std::string& host_port, std::string& host, uint16_t& port);

}  // namespace basalt::platform
