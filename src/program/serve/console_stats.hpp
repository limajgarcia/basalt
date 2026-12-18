// src/program/serve/console_stats.hpp - what the server's console shows per slot and of the experts, once it asks
// (`STATS`): each slot's decode windows, its drafts by position and the expert lookups of its windows, and the
// expert map's sample.  Counted on the host from figures the windows already have; written at most twice a second
// while windows run, and when a request ends.
//
//   XSLOT <slot> <windows> <tokens> <hits> <lookups> <offloaded> <files> <remote> <accepted>/<offered>,...
//       the counts of the engine run of a request in that slot (the current one, or the last), from its start; the
//       last field has one entry per draft position (1, 2, ...) up to the last one offered, or "-" before any draft
//   XMAP <kind> <total> <homes> <routed>,...
//       the map's 576 cells (fewer for fewer pairs; core/expert_map.hpp): kind "experts": each cell a slice of the
//       `total` (layer, expert) pairs, `homes` one digit per cell (core::ExpertHome, the slowest tier serving over a
//       quarter of its lookups), `routed` its lookups since the last XMAP line; kind "weights" (a dense model): each
//       cell a slice of the `total` bytes of the layers' weights, its home where most of them live, `routed` all 0
//   XPEER <idx> <address> <alive> <isa> <workers> <avail_bytes> <stored_bytes> <experts_held> <rtt_ms> <batches> <rows> <avg_ms> <last_ms>
//       one per remote expert peer, with the lines of the same tick: its index and address, whether it is alive, the
//       ISA its CPUs compute with (avx512, avx2, neon or scalar), its pool's workers, the RAM budget it announced
//       and the blob bytes and blobs it holds, then the timings in ms with two decimals - the ping round trip and
//       the batches' average and last - "-" where nothing was measured (the batch ones before its first batch)
//
// The expert counts are those of DONE: `lookups` the main card or the CPU served, `hits` the main card's share of
// them, `offloaded` what a bus copy or another card served, `files` the lookups read from the pack file, `remote`
// those a remote expert peer computed.  A window several slots share (a batch round) counts its lookups for each
// of them.
#pragma once

#include "basalt/remote/client.hpp"

#include <chrono>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::program::serve {

/// The model's expert counts so far (ModelSession::ExpertCounts' fields).
struct LookupCounts {
    int64_t hits = 0, lookups = 0, offloaded = 0, files = 0, remote = 0;
};

struct SlotTally {
    static constexpr int kPositions = 16;
    int64_t windows = 0, tokens = 0;
    LookupCounts look;
    int64_t offered[kPositions] = {}, accepted[kPositions] = {};
    int positions = 0;   ///< draft positions offered so far
    bool changed = false;   ///< moved since its last XSLOT line
};

class ConsoleStats {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr double kEverySeconds = 0.5;

    bool on = false;

    /// A request's engine run starts in `slot`: its counts start from zero.
    void start(int slot) {
        if (slot < 0) slot = 0;
        SlotTally& t = at(slot);
        t = SlotTally{};
        t.changed = true;
    }
    /// One decode window of `slot`: `offered` drafts, the first `accepted` of them kept, `tokens` sent.
    void window(int slot, int offered, int accepted, int tokens) {
        if (slot < 0) slot = 0;
        SlotTally& t = at(slot);
        ++t.windows;
        t.tokens += tokens;
        if (offered > SlotTally::kPositions) offered = SlotTally::kPositions;
        if (accepted > offered) accepted = offered;
        for (int j = 0; j < offered; ++j) ++t.offered[j];
        for (int j = 0; j < accepted; ++j) ++t.accepted[j];
        if (offered > t.positions) t.positions = offered;
        t.changed = true;
        if (!in_round(slot)) round_.push_back(slot);
    }
    /// A window or round starts: the counts its lookups are measured from.
    void lookups_begin(const LookupCounts& c) {
        look0_ = c;
        round_.clear();
    }
    /// It ended: the lookups since lookups_begin go to every slot that had a window in it.
    void lookups_end(const LookupCounts& c) {
        const LookupCounts d{c.hits - look0_.hits, c.lookups - look0_.lookups, c.offloaded - look0_.offloaded,
                             c.files - look0_.files, c.remote - look0_.remote};
        for (const int b : round_) {
            LookupCounts& l = at(b).look;
            l.hits += d.hits;
            l.lookups += d.lookups;
            l.offloaded += d.offloaded;
            l.files += d.files;
            l.remote += d.remote;
        }
        round_.clear();
        look0_ = c;
    }
    /// Whether the lines are due now (half a second since the last ones), or `force`d.
    bool due(Clock::time_point now, bool force) {
        if (!on) return false;
        if (!force && std::chrono::duration<double>(now - last_).count() < kEverySeconds) return false;
        last_ = now;
        return true;
    }
    /// The XSLOT lines of the slots whose counts moved since the last call.
    std::string slot_lines() {
        std::string out;
        for (size_t b = 0; b < tally_.size(); ++b) {
            if (!tally_[b].changed) continue;
            tally_[b].changed = false;
            out += slot_line((int) b);
        }
        return out;
    }
    std::string slot_line(int slot) const {
        const SlotTally& t = tally_[(size_t) slot];
        std::string s = "XSLOT " + std::to_string(slot) + " " + std::to_string(t.windows) + " " + std::to_string(t.tokens) +
                        " " + std::to_string(t.look.hits) + " " + std::to_string(t.look.lookups) + " " +
                        std::to_string(t.look.offloaded) + " " + std::to_string(t.look.files) + " " +
                        std::to_string(t.look.remote) + " ";
        if (t.positions == 0) s += "-";
        for (int j = 0; j < t.positions; ++j)
            s += (j ? "," : "") + std::to_string(t.accepted[j]) + "/" + std::to_string(t.offered[j]);
        return s + "\n";
    }
    const SlotTally* slot(int b) const { return b >= 0 && (size_t) b < tally_.size() ? &tally_[(size_t) b] : nullptr; }

    /// `kind`: "experts" (total pairs) or "weights" (total bytes of a dense model's layers).
    static std::string map_line(const char* kind, int64_t total, const std::vector<uint8_t>& homes, const std::vector<uint32_t>& routed) {
        std::string s = std::string("XMAP ") + kind + " " + std::to_string(total) + " ";
        for (const uint8_t h : homes) s += (char) ('0' + (h > 9 ? 9 : h));
        s += " ";
        for (size_t i = 0; i < routed.size(); ++i) s += (i ? "," : "") + std::to_string(routed[i]);
        return s + "\n";
    }

    /// One remote peer's XPEER line (remote/client.hpp PeerStats): the thirteen fields above, the timings in ms
    /// with two decimals and "-" where nothing was measured - the ping round trip before the handshake, the batch
    /// ones before the peer's first batch.
    static std::string peer_line(int idx, const basalt::remote::PeerStats& s) {
        const auto ms = [](double v) {
            char b[32];
            std::snprintf(b, sizeof b, "%.2f", v);
            return std::string(b);
        };
        std::string t = "XPEER " + std::to_string(idx) + " " + s.address + " " + (s.alive ? "1" : "0") + " " + s.isa +
                        " " + std::to_string(s.workers) + " " + std::to_string(s.avail_bytes) + " " +
                        std::to_string(s.stored_bytes) + " " + std::to_string(s.experts_held) + " " +
                        (s.rtt_ms > 0 ? ms(s.rtt_ms) : std::string("-")) + " " + std::to_string(s.batches) + " " +
                        std::to_string(s.rows) + " " + (s.batches > 0 ? ms(s.avg_ms) : std::string("-")) + " " +
                        (s.batches > 0 ? ms(s.last_ms) : std::string("-"));
        return t + "\n";
    }

private:
    SlotTally& at(int slot) {
        if (slot < 0) slot = 0;
        if ((size_t) slot >= tally_.size()) tally_.resize((size_t) slot + 1);
        return tally_[(size_t) slot];
    }
    bool in_round(int slot) const {
        for (const int b : round_) if (b == slot) return true;
        return false;
    }
    std::vector<SlotTally> tally_;
    std::vector<int> round_;
    LookupCounts look0_;
    Clock::time_point last_{};
};

}  // namespace basalt::program::serve
