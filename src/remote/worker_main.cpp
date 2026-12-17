// src/remote/worker_main.cpp - basalt-expert-worker: the CUDA-free executable a peer machine runs to hold the
// experts the host spills to it. One line starts it:
//
//   basalt-expert-worker --listen 0.0.0.0:9100 --ram-budget-gib 32 --pool-workers 0
//
// It listens, answers the handshake, stores the uploads within the budget and computes the host's batches with its
// own CPU expert pool. Ctrl-C (or the process ending) is the stop.
#include "basalt/remote/worker_server.hpp"

#include "basalt/log.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

void usage(const char* argv0) {
    std::printf(
        "usage: %s [--listen HOST:PORT] [--ram-budget-gib N] [--pool-workers N]\n"
        "\n"
        "  --listen HOST:PORT   where to accept the host's connection (default 0.0.0.0:9100)\n"
        "  --ram-budget-gib N   the most expert bytes this worker stores (default: all the RAM free)\n"
        "  --pool-workers N     the CPU pool's worker count (default: this machine's own)\n",
        argv0);
}

bool parse_double(const char* s, double& out) {
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (!end || *end != '\0') return false;
    out = v;
    return true;
}

bool parse_int(const char* s, int& out) {
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (!end || *end != '\0') return false;
    out = (int) v;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    basalt::remote::worker::Config cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") {
            usage(argv[0]);
            return 0;
        } else if (a == "--listen") {
            cfg.listen = next("--listen");
        } else if (a == "--ram-budget-gib") {
            double g = 0;
            if (!parse_double(next("--ram-budget-gib"), g) || g < 0) {
                std::fprintf(stderr, "--ram-budget-gib needs a number\n");
                return 2;
            }
            cfg.ram_budget_bytes = (uint64_t) (g * 1073741824.0);
        } else if (a == "--pool-workers") {
            int n = 0;
            if (!parse_int(next("--pool-workers"), n) || n < 0) {
                std::fprintf(stderr, "--pool-workers needs a number\n");
                return 2;
            }
            cfg.pool_workers = n;
        } else {
            std::fprintf(stderr, "unknown argument '%s'\n", a.c_str());
            usage(argv[0]);
            return 2;
        }
    }
    basalt::remote::worker::WorkerServer server(cfg);
    std::string err;
    if (!server.listen(err)) {
        basalt::log::error("basalt worker", "cannot listen on %s: %s", cfg.listen.c_str(), err.c_str());
        return 1;
    }
    basalt::log::info("basalt worker", "listening on %s, RAM budget %.1f GiB, %d pool workers", cfg.listen.c_str(),
                      (double) server.budget_bytes() / 1073741824.0, server.pool_workers());
    if (!server.run(err)) {
        basalt::log::error("basalt worker", "stopped: %s", err.c_str());
        return 1;
    }
    return 0;
}
