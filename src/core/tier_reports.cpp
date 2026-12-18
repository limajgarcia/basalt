// src/core/tier_reports.cpp - a session's reports over its expert tiers.
#include "basalt/core/tier_reports.hpp"

#include "basalt/core/expert_map.hpp"
#include "basalt/program/expert_spill.hpp"

#include <algorithm>

namespace basalt::core {

model::ModelSession::ExpertCounts tier_counts(Tiers tiers) {
    model::ModelSession::ExpertCounts n;
    for (const ExpertTier* t : tiers) {
        if (!t) continue;
        n.hits += t->hits();
        n.lookups += t->lookups();
        n.offloaded += t->offloaded();
        n.files += t->file_lookups();
        n.remote += t->remote_lookups();
    }
    return n;
}

std::vector<remote::PeerStats> tier_remote_stats(Tiers tiers) {
    std::vector<remote::PeerStats> out;
    for (ExpertTier* t : tiers) {
        if (!t) continue;
        for (const remote::PeerStats& s : t->remote_stats()) {
            auto it = std::find_if(out.begin(), out.end(),
                                   [&s](const remote::PeerStats& o) { return o.address == s.address; });
            if (it == out.end()) {   // a device this session has not seen before: its figures as they are
                out.push_back(s);
                continue;
            }
            remote::PeerStats& o = *it;   // a tier beside it shares the device: the work sums into one figure
            const double total_ms = o.avg_ms * (double) o.batches + s.avg_ms * (double) s.batches;
            o.alive = o.alive || s.alive;
            o.batches += s.batches;
            o.rows += s.rows;
            o.stored_bytes += s.stored_bytes;
            o.experts_held += s.experts_held;
            o.avg_ms = o.batches > 0 ? total_ms / (double) o.batches : 0.0;
            if (s.batches > 0) o.last_ms = s.last_ms;
        }
    }
    return out;
}

std::vector<model::ModelSession::CardExperts> tier_cards(Tiers tiers) {
    std::vector<model::ModelSession::CardExperts> out;
    for (const ExpertTier* t : tiers) {
        if (!t) continue;
        for (const ExpertTier::CardSlots& s : t->slots_by_card()) out.push_back({s.device, s.slots, s.bytes});
    }
    return out;
}

bool tier_map(Tiers tiers, int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    bool any = false;
    std::vector<uint8_t> pair_home;
    std::vector<uint32_t> lookups;
    for (ExpertTier* t : tiers) {
        if (!t) continue;
        std::vector<uint8_t> c_home;
        std::vector<uint32_t> c_look;
        t->expert_pairs(c_home, c_look);
        pair_home.insert(pair_home.end(), c_home.begin(), c_home.end());
        lookups.insert(lookups.end(), c_look.begin(), c_look.end());
        any = true;
    }
    total = (int64_t) pair_home.size();
    expert_map_build(pair_home, lookups, homes, routed);   // one map over the tiers' pairs in layer order
    return any;
}

std::string tier_info_words(Tiers tiers, const std::string& kv) {
    int64_t slots = 0, primary = 0, ram_mib = 0;
    program::ExpertSpill spill{};
    bool any = false;
    for (const ExpertTier* t : tiers) {
        if (!t) continue;
        slots += (int64_t) t->gpu_slots();
        primary += (int64_t) t->slots();
        ram_mib += t->ram_bytes() >> 20;
        spill.experts += t->spill().experts;
        spill.total += t->spill().total;
        spill.bytes += t->spill().bytes;
        any = true;
    }
    if (!any) return {};
    return "expert_slots=" + std::to_string(slots) + " expert_slots_primary=" + std::to_string(primary) +
           " ram_experts_mib=" + std::to_string(ram_mib) + " " + kv + " " + program::spill_words(spill);
}

}  // namespace basalt::core
