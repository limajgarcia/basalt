// src/platform/socket.cpp - see include/basalt/platform/socket.hpp.
#include "basalt/platform/socket.hpp"

#include <cstring>
#include <limits>
#include <mutex>
#include <string>

#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace basalt::platform {

namespace {

constexpr uintptr_t kNone = ~(uintptr_t) 0;
#if defined(_WIN32)
using handle_t = SOCKET;
constexpr uintptr_t kMaxSend = 0x7fffffffu;
#else
using handle_t = int;
constexpr uintptr_t kMaxSend = (uintptr_t) (std::numeric_limits<ssize_t>::max)();
#endif

#if defined(_WIN32)
/// Winsock once per process, before the first socket.
void wsa_init() {
    static std::once_flag once;
    std::call_once(once, [] {
        WSADATA d;
        WSAStartup(MAKEWORD(2, 2), &d);
    });
}
#endif

std::string last_error() {
#if defined(_WIN32)
    const int e = WSAGetLastError();
    switch (e) {
        case WSAETIMEDOUT: return "timed out";
        case WSAECONNRESET: return "connection reset by the peer";
        case WSAECONNREFUSED: return "connection refused";
        case WSAENETDOWN: return "network is down";
        case WSAEHOSTUNREACH: return "host unreachable";
        case WSAENETUNREACH: return "network unreachable";
        default: return "winsock error " + std::to_string(e);
    }
#else
    const int e = errno;
    switch (e) {
        case ETIMEDOUT: return "timed out";
        case ECONNRESET: return "connection reset by the peer";
        case ECONNREFUSED: return "connection refused";
        case EHOSTUNREACH: return "host unreachable";
        case ENETUNREACH: return "network unreachable";
        default: return std::strerror(e);
    }
#endif
}

void set_opt(handle_t h, int level, int opt, const void* v, int len) {
#if defined(_WIN32)
    setsockopt(h, level, opt, (const char*) v, len);
#else
    setsockopt(h, level, opt, v, (socklen_t) len);
#endif
}

void set_no_delay(handle_t h) {
    const int on = 1;
    set_opt(h, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on);
}

void set_buffers(handle_t h) {
    const int sz = 1 << 20;
    set_opt(h, SOL_SOCKET, SO_SNDBUF, &sz, sizeof sz);
    set_opt(h, SOL_SOCKET, SO_RCVBUF, &sz, sizeof sz);
}

void set_nosigpipe(handle_t h) {
#if defined(SO_NOSIGPIPE)
    const int on = 1;
    set_opt(h, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on);   // macOS/BSD have no MSG_NOSIGNAL: the socket itself must not signal
#else
    (void) h;   // Windows: MSG_NOSIGNAL covers the send path; there is no socket-level option here
#endif
}

void set_blocking(handle_t h, bool block) {
#if defined(_WIN32)
    u_long mode = block ? 0 : 1;
    ioctlsocket(h, FIONBIO, &mode);
#else
    const int fl = fcntl(h, F_GETFL, 0);
    if (fl >= 0) fcntl(h, F_SETFL, block ? (fl & ~O_NONBLOCK) : (fl | O_NONBLOCK));
#endif
}

uintptr_t open_socket(const addrinfo* ai) {
#if defined(_WIN32)
    const SOCKET s = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    return s == INVALID_SOCKET ? kNone : (uintptr_t) s;
#else
    const int s = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    return s < 0 ? kNone : (uintptr_t) s;
#endif
}

void close_socket(uintptr_t h) {
#if defined(_WIN32)
    closesocket((SOCKET) h);
#else
    ::close((int) h);
#endif
}

/// The port a socket is bound to (0 when it cannot say).
uint16_t query_port(uintptr_t h) {
    struct sockaddr_storage name;
#if defined(_WIN32)
    int len = (int) sizeof name;
    if (getsockname((SOCKET) h, (sockaddr*) &name, &len) != 0) return 0;
#else
    socklen_t len = sizeof name;
    if (getsockname((int) h, (sockaddr*) &name, &len) != 0) return 0;
#endif
    if (name.ss_family == AF_INET) return ntohs(((sockaddr_in*) &name)->sin_port);
    if (name.ss_family == AF_INET6) return ntohs(((sockaddr_in6*) &name)->sin6_port);
    return 0;
}

/// Waits for `events` on `h` up to `timeout_ms`; false on a poll failure or the wait ending empty.
bool poll_one(uintptr_t h, short events, int timeout_ms) {
#if defined(_WIN32)
    pollfd pfd;
    pfd.fd = (SOCKET) h;
    pfd.events = events;
    pfd.revents = 0;
    const int pr = WSAPoll(&pfd, 1, timeout_ms);
    if (pr <= 0) return false;
    return (pfd.revents & (events | POLLERR | POLLHUP)) != 0;
#else
    struct pollfd pfd;
    pfd.fd = (int) h;
    pfd.events = events;
    pfd.revents = 0;
    const int pr = poll(&pfd, 1, timeout_ms);
    if (pr <= 0) return false;
    return (pfd.revents & (POLLERR | POLLHUP | events)) != 0;
#endif
}

}  // namespace

/// "HOST:PORT" -> (host, port): the last colon separates, "[…]" brackets an IPv6 host, and the port is one to
/// five digits no greater than 65535. False when that shape is wrong. Declared in the header because connect()
/// and listen() read it and the CLI checks a --remote-peer address with it.
bool split_address(const std::string& host_port, std::string& host, uint16_t& port) {
    const size_t colon = host_port.rfind(':');
    if (colon == std::string::npos || colon + 1 >= host_port.size()) return false;
    host = host_port.substr(0, colon);
    if (host.size() >= 2 && host.front() == '[' && host.back() == ']')
        host = host.substr(1, host.size() - 2);   // "[::1]:9100" names the same address as "::1"; getaddrinfo wants it bare
    const std::string ps = host_port.substr(colon + 1);
    if (ps.empty() || ps.size() > 5) return false;
    uint32_t v = 0;
    for (char c : ps) {
        if (c < '0' || c > '9') return false;
        v = v * 10 + (uint32_t) (c - '0');
    }
    if (v > 65535) return false;
    port = (uint16_t) v;
    return true;
}

TcpStream::TcpStream() : h_(kNone) {}

TcpStream::TcpStream(TcpStream&& o) noexcept
    : h_(o.h_), local_port_(o.local_port_), broken_(o.broken_), send_ms_(o.send_ms_), recv_ms_(o.recv_ms_) {
    o.h_ = kNone;
    o.local_port_ = 0;
}

TcpStream& TcpStream::operator=(TcpStream&& o) noexcept {
    if (this != &o) {
        close();
        h_ = o.h_;
        local_port_ = o.local_port_;
        broken_ = o.broken_;
        send_ms_ = o.send_ms_;
        recv_ms_ = o.recv_ms_;
        o.h_ = kNone;
        o.local_port_ = 0;
    }
    return *this;
}

TcpStream::~TcpStream() { close(); }

bool TcpStream::valid() const { return h_ != kNone; }

void TcpStream::close() {
    if (h_ == kNone) return;
#if defined(_WIN32)
    shutdown((SOCKET) h_, SD_BOTH);
    closesocket((SOCKET) h_);
#else
    shutdown((int) h_, SHUT_RDWR);
    ::close((int) h_);
#endif
    h_ = kNone;
    local_port_ = 0;
}

void TcpStream::set_timeouts(int send_ms, int recv_ms) {
    send_ms_ = send_ms;
    recv_ms_ = recv_ms;
    if (h_ == kNone) return;
#if defined(_WIN32)
    if (send_ms > 0) {
        const DWORD v = (DWORD) send_ms;
        set_opt((handle_t) h_, SOL_SOCKET, SO_SNDTIMEO, &v, sizeof v);
    }
    if (recv_ms > 0) {
        const DWORD v = (DWORD) recv_ms;
        set_opt((handle_t) h_, SOL_SOCKET, SO_RCVTIMEO, &v, sizeof v);
    }
#else
    struct timeval tv;
    if (send_ms > 0) {
        tv.tv_sec = send_ms / 1000;
        tv.tv_usec = (send_ms % 1000) * 1000;
        set_opt((handle_t) h_, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    }
    if (recv_ms > 0) {
        tv.tv_sec = recv_ms / 1000;
        tv.tv_usec = (recv_ms % 1000) * 1000;
        set_opt((handle_t) h_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    }
#endif
}

bool TcpStream::connect(const std::string& host_port, int timeout_ms, std::string& err) {
    err.clear();
#if defined(_WIN32)
    wsa_init();
#endif
    std::string host;
    uint16_t port = 0;
    if (!split_address(host_port, host, port)) {
        err = "not a host:port address: '" + host_port + "'";
        return false;
    }
    if (port == 0) {
        err = "no port to connect to: '" + host_port + "'";
        return false;
    }
    if (host.empty() || host == "0.0.0.0") host = "127.0.0.1";
    char port_s[8];
    std::snprintf(port_s, sizeof port_s, "%u", (unsigned) port);
    addrinfo hints{}, *list = nullptr;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    const int gr = getaddrinfo(host.c_str(), port_s, &hints, &list);
    if (gr != 0) {
        err = "cannot resolve '" + host + "': " + gai_strerror(gr);
        return false;
    }
    uintptr_t made = kNone;
    std::string why = last_error();
    for (const addrinfo* ai = list; ai && made == kNone; ai = ai->ai_next) {
        const uintptr_t s = open_socket(ai);
        if (s == kNone) continue;
        set_blocking((handle_t) s, false);
        set_no_delay((handle_t) s);
        set_buffers((handle_t) s);
        set_nosigpipe((handle_t) s);
#if defined(_WIN32)
        const int cr = ::connect((SOCKET) s, ai->ai_addr, (int) ai->ai_addrlen);
        const bool pending = cr == SOCKET_ERROR && WSAGetLastError() == WSAEWOULDBLOCK;
#else
        const int cr = ::connect((int) s, ai->ai_addr, ai->ai_addrlen);
        const bool pending = cr < 0 && errno == EINPROGRESS;
#endif
        bool ok = cr == 0;
        if (!ok && pending) {
            // The connect completes on its own: wait for writability within the budget, then read the error.
            const int budget = timeout_ms > 0 ? timeout_ms : 5000;
            const int tick = 50;
            int waited = 0;
            bool ready = false;
            while (waited < budget) {
                if (poll_one(s, POLLOUT, tick)) {
                    ready = true;
                    break;
                }
                waited += tick;
            }
            int so = 0;
#if defined(_WIN32)
            int slen = sizeof so;
            if (ready) getsockopt((SOCKET) s, SOL_SOCKET, SO_ERROR, (char*) &so, &slen);
#else
            socklen_t slen = sizeof so;
            if (ready) getsockopt((int) s, SOL_SOCKET, SO_ERROR, &so, &slen);
#endif
            ok = ready && so == 0;
        }
        set_blocking((handle_t) s, true);
        if (ok) {
            made = s;
            break;
        }
        why = last_error();
        close_socket(s);
    }
    freeaddrinfo(list);
    if (made == kNone) {
        err = "cannot connect to " + host_port + ": " + why;
        return false;
    }
    h_ = made;
    local_port_ = 0;
    set_timeouts(send_ms_, recv_ms_);
    return true;
}

bool TcpStream::listen(const std::string& host_port, std::string& err) {
    err.clear();
#if defined(_WIN32)
    wsa_init();
#endif
    std::string host;
    uint16_t port = 0;
    if (!split_address(host_port, host, port)) {
        err = "not a host:port address: '" + host_port + "'";
        return false;
    }
    const bool any = host.empty() || host == "0.0.0.0";
    const bool v6any = host == "::";
    char port_s[8];
    std::snprintf(port_s, sizeof port_s, "%u", (unsigned) port);
    addrinfo hints{}, *list = nullptr;
    // "0.0.0.0" names IPv4 and nothing else: pinning the family keeps a dual-stack machine from answering on "::"
    // first, where Windows' default IPV6_V6ONLY would then refuse every IPv4 peer. "::" asks for IPv6, made
    // dual-stack below so the IPv4 peers reach it too.
    hints.ai_family = any ? AF_INET : (v6any ? AF_INET6 : AF_UNSPEC);
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    const int gr = getaddrinfo(any ? nullptr : host.c_str(), port_s, &hints, &list);
    if (gr != 0) {
        err = "cannot listen on '" + host_port + "': " + gai_strerror(gr);
        return false;
    }
    uintptr_t made = kNone;
    std::string why = last_error();
    for (const addrinfo* ai = list; ai && made == kNone; ai = ai->ai_next) {
        const uintptr_t s = open_socket(ai);
        if (s == kNone) continue;
        const int on = 1;
        set_opt((handle_t) s, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
        if (v6any && ai->ai_family == AF_INET6) {
            const int off = 0;
            set_opt((handle_t) s, IPPROTO_IPV6, IPV6_V6ONLY, &off, sizeof off);   // dual stack: IPv4 peers reach it too
        }
#if defined(_WIN32)
        const int br = bind((SOCKET) s, ai->ai_addr, (int) ai->ai_addrlen);
        const int lr = br == 0 ? ::listen((SOCKET) s, 8) : -1;
#else
        const int br = ::bind((int) s, ai->ai_addr, ai->ai_addrlen);
        const int lr = br == 0 ? ::listen((int) s, 8) : -1;
#endif
        if (lr == 0) {
            made = s;
            break;
        }
        why = last_error();
        close_socket(s);
    }
    freeaddrinfo(list);
    if (made == kNone) {
        err = "cannot listen on " + host_port + ": " + why;
        return false;
    }
    h_ = made;
    local_port_ = query_port(made);
    set_no_delay((handle_t) h_);
    set_buffers((handle_t) h_);
    set_blocking((handle_t) h_, false);   // accept() ticks: the server checks its stop flag between them
    return true;
}

bool TcpStream::accept(TcpStream& out, int poll_ms, std::string& err) {
    err.clear();
    if (h_ == kNone) {
        err = "not listening";
        return false;
    }
    if (!poll_one(h_, POLLIN, poll_ms)) return false;   // the wait ended empty
#if defined(_WIN32)
    const SOCKET s = ::accept((SOCKET) h_, nullptr, nullptr);
    if (s == INVALID_SOCKET) {
        const int e = WSAGetLastError();
        if (e == WSAEINTR || e == WSAECONNRESET) return false;
        err = last_error();
        return false;
    }
    out.h_ = (uintptr_t) s;
#else
    const int s = ::accept((int) h_, nullptr, nullptr);
    if (s < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) return false;
        err = last_error();
        return false;
    }
    out.h_ = (uintptr_t) s;
#endif
    out.local_port_ = 0;
    out.broken_ = false;
    set_blocking((handle_t) out.h_, true);
    // The accepted socket inherits nothing: the worker's answers must not wait on Nagle, and it gets the same
    // buffers the listener asked for.
    set_no_delay((handle_t) out.h_);
    set_buffers((handle_t) out.h_);
    set_nosigpipe((handle_t) out.h_);
    return true;
}

bool TcpStream::wait_readable(int poll_ms, std::string& err) {
    err.clear();
    if (h_ == kNone) {
        err = "not connected";
        return false;
    }
    if (broken_) {
        err = "the connection is broken";
        return false;
    }
#if defined(_WIN32)
    pollfd pfd;
    pfd.fd = (SOCKET) h_;
    pfd.events = POLLIN;
    pfd.revents = 0;
    const int pr = WSAPoll(&pfd, 1, poll_ms);
    if (pr == 0) return false;
    if (pr < 0) {
        if (WSAGetLastError() == WSAEINTR) return false;
        broken_ = true;
        err = last_error();
        return false;
    }
    return (pfd.revents & (POLLIN | POLLERR | POLLHUP)) != 0;
#else
    struct pollfd pfd;
    pfd.fd = (int) h_;
    pfd.events = POLLIN;
    pfd.revents = 0;
    const int pr = poll(&pfd, 1, poll_ms);
    if (pr == 0) return false;
    if (pr < 0) {
        if (errno == EINTR) return false;
        broken_ = true;
        err = last_error();
        return false;
    }
    return (pfd.revents & (POLLIN | POLLERR | POLLHUP)) != 0;
#endif
}

bool TcpStream::send_all(const void* data, size_t n, std::string& err) {
    err.clear();
    if (h_ == kNone) {
        err = "not connected";
        return false;
    }
    if (broken_) {
        err = "the connection is broken";
        return false;
    }
    const uint8_t* p = (const uint8_t*) data;
    size_t left = n;
    while (left > 0) {
        const size_t chunk = left > kMaxSend ? kMaxSend : left;
#if defined(_WIN32)
        const int sent = ::send((SOCKET) h_, (const char*) p, (int) chunk, 0);
        if (sent == SOCKET_ERROR) {
            const int e = WSAGetLastError();
            if (e == WSAEINTR) continue;
            broken_ = true;
            err = last_error();
            return false;
        }
        if (sent == 0) {
            broken_ = true;
            err = "the peer closed the connection";
            return false;
        }
#else
        // A hung-up peer must not kill the worker with SIGPIPE: MSG_NOSIGNAL turns it into EPIPE (macOS has no
        // MSG_NOSIGNAL; set_nosigpipe() covers those sockets instead).
#if defined(MSG_NOSIGNAL)
        const int flags = MSG_NOSIGNAL;
#else
        const int flags = 0;
#endif
        const ssize_t sent = ::send((int) h_, p, chunk, flags);
        if (sent < 0) {
            if (errno == EINTR) continue;
            broken_ = true;
            err = last_error();
            return false;
        }
#endif
        p += sent;
        left -= (size_t) sent;
    }
    return true;
}

bool TcpStream::recv_all(void* data, size_t n, std::string& err) {
    err.clear();
    if (h_ == kNone) {
        err = "not connected";
        return false;
    }
    if (broken_) {
        err = "the connection is broken";
        return false;
    }
    uint8_t* p = (uint8_t*) data;
    size_t left = n;
    while (left > 0) {
        const size_t chunk = left > kMaxSend ? kMaxSend : left;
#if defined(_WIN32)
        const int got = ::recv((SOCKET) h_, (char*) p, (int) chunk, 0);
        if (got == 0) {
            broken_ = true;
            err = "the peer closed the connection";
            return false;
        }
        if (got == SOCKET_ERROR) {
            const int e = WSAGetLastError();
            if (e == WSAEINTR) continue;
            broken_ = true;
            err = last_error();
            return false;
        }
        p += got;
        left -= (size_t) got;
#else
        const ssize_t got = ::recv((int) h_, p, chunk, 0);
        if (got == 0) {
            broken_ = true;
            err = "the peer closed the connection";
            return false;
        }
        if (got < 0) {
            if (errno == EINTR) continue;
            broken_ = true;
            err = last_error();
            return false;
        }
        p += got;
        left -= (size_t) got;
#endif
    }
    return true;
}

}  // namespace basalt::platform
