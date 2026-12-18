#!/usr/bin/env python3
"""--remote-peer: the address must be HOST:PORT, and a bad one is refused during argument parsing.

usage: remote_peer_flag_test.py <flag_dump binary>

The flag belongs to deepseek41, so every run names that model to flag_dump: the parser scopes a model's
flags to the model, and without it --remote-peer is unknown before its value is ever read.

Each --remote-peer word is checked where the engine checks every flag: an address that is not HOST:PORT,
carries whitespace, or names port 0 is refused on stderr with exit 2.  The console reads the peers' XPEER
lines space-separated, so an address that would break them never reaches the peers.  The good cases are
`--remote-peer HOST:PORT --help` (the flags parse and --help ends the run with 0 before any model or GPU is
touched), including the flag twice over and the bracketed IPv6 spelling.
"""
import os
import subprocess
import sys

BAD = [
    ["--remote-peer", "bad addr"],         # whitespace would break the XPEER line
    ["--remote-peer", "10.0.0.1: 9100"],   # whitespace inside the value
    ["--remote-peer", "garbage"],          # no colon at all
    ["--remote-peer", "host:"],            # no port
    ["--remote-peer", "host:91a0"],        # the port is not digits
    ["--remote-peer", "10.0.0.1:70000"],   # a port above 65535
    ["--remote-peer", "10.0.0.1:123456"],  # a port longer than five digits
    ["--remote-peer", "host:0"],           # port 0 has nothing to connect to
]
GOOD = [
    ["--remote-peer", "10.0.0.1:9100", "--help"],
    ["--remote-peer", "localhost:9100", "--help"],
    ["--remote-peer", "[::1]:9101", "--help"],   # the bracketed IPv6 spelling
    ["--remote-peer", ":9100", "--help"],        # an empty host is loopback, as connect() reads it
    ["--remote-peer", "10.0.0.1:9100", "--remote-peer", "[::1]:9101", "--help"],   # the flag repeats
]


def run(binary, words):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}   # parsing decides; no GPU is in the picture
    return subprocess.run([binary, "deepseek41", *words], capture_output=True, text=True, timeout=30, env=env)


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    binary = sys.argv[1]
    fails = []
    for words in BAD:
        r = run(binary, words)
        if r.returncode != 2 or "--remote-peer" not in r.stderr:
            fails.append(f"{' '.join(words)}: exit={r.returncode} stderr={r.stderr[:200]!r}")
    for words in GOOD:
        r = run(binary, words)
        if r.returncode != 0:
            fails.append(f"{' '.join(words)}: exit={r.returncode} stderr={r.stderr[:200]!r}")
    for f in fails:
        print("FAIL:", f)
    print("remote_peer_flag_test: " + ("FAILED: %d" % len(fails) if fails else "all passed"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())