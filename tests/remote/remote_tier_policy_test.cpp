// tests/remote/remote_tier_policy_test.cpp - the placement policy with remote expert peers: the homes' remote share,
// where each routing rank lands, and how the peers split the remote experts (spill's quotas, split's twentieths).
#include "basalt/core/tier_policy.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using namespace basalt::core::policy;

static int g_fail = 0;
#define CHECK(c)                                                                  \
    do {                                                                            \
        if (!(c)) {                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                               \
        }                                                                           \
    } while (0)

int main() {
    // without remote_slots the plan is the one it always was, and 0 slots leave it the same
    {
        const Homes a = plan_homes(10, 2, 0, 3, -1);
        CHECK(a.main == 2 && a.peer == 0 && a.ram == 3 && a.remote == 0 && a.file == 5);
        const Homes b = plan_homes(10, 2, 0, 3, -1, 0);
        CHECK(b.main == a.main && b.peer == a.peer && b.ram == a.ram && b.remote == 0 && b.file == a.file);
    }

    // the peers take what RAM leaves the file, and no more than they can hold
    {
        const Homes h = plan_homes(10, 2, 0, 3, -1, 3);
        CHECK(h.ram == 3 && h.remote == 3 && h.file == 2);
        const Homes big = plan_homes(10, 2, 0, 3, -1, 100);
        CHECK(big.ram == 3 && big.remote == 5 && big.file == 0);   // 100 slots clamp to the 5 the file would hold
        // roomy RAM keeps the main card's homes, and the peers still take after the RAM's share
        const Homes r = plan_homes(10, 2, 0, 6, 12, 2);
        CHECK(r.main == 0 && r.ram == 6 && r.remote == 2 && r.file == 2);
        // the places always add up to the model's experts, whatever the slots
        for (int ram = 0; ram <= 10; ++ram)
            for (int rem = 0; rem <= 10; ++rem) {
                const Homes h = plan_homes(10, 2, 1, ram, -1, rem);
                CHECK(h.main + h.peer + h.ram + h.remote + h.file == 10);
                CHECK(h.remote >= 0 && h.file >= 0 && h.ram >= 0);
            }
    }

    // place_of_rank: remote sits between the RAM tier and the file, in rank order
    {
        const Homes h{2, 0, 3, 2, 3};
        for (int r = 0; r < 2; ++r) CHECK(place_of_rank(h, 0, r) == Place::Main);
        for (int r = 2; r < 5; ++r) CHECK(place_of_rank(h, 0, r) == Place::Ram);
        for (int r = 5; r < 7; ++r) CHECK(place_of_rank(h, 0, r) == Place::Remote);
        for (int r = 7; r < 10; ++r) CHECK(place_of_rank(h, 0, r) == Place::File);
        // copies-only: the head of the RAM tier leads, and remote still follows the RAM's rest
        const Homes c{0, 0, 4, 2, 4};
        CHECK(place_of_rank(c, 4, 0) == Place::Ram && place_of_rank(c, 4, 3) == Place::Ram);
        CHECK(place_of_rank(c, 4, 4) == Place::Remote && place_of_rank(c, 4, 5) == Place::Remote);
        CHECK(place_of_rank(c, 4, 6) == Place::File && place_of_rank(c, 4, 9) == Place::File);
        // every rank lands once, in the homes' counts
        int counts[5] = {};
        for (int r = 0; r < 10; ++r) counts[(int) place_of_rank(h, 0, r)]++;
        CHECK(counts[(int) Place::Main] == h.main && counts[(int) Place::Ram] == h.ram &&
              counts[(int) Place::Remote] == h.remote && counts[(int) Place::File] == h.file);
    }

    // spill: the peers hold the remote-placed experts in order, each up to its quota
    {
        const std::vector<int> quota{3, 1};
        CHECK(remote_owner_of(quota, 0) == 0 && remote_owner_of(quota, 2) == 0);
        CHECK(remote_owner_of(quota, 3) == 1);
        CHECK(remote_owner_of(quota, 4) == -1);
        CHECK(remote_owner_of({}, 0) == -1);
        // one peer takes all it can hold; an empty quota takes nothing
        const std::vector<int> one{4};
        CHECK(remote_owner_of(one, 3) == 0 && remote_owner_of(one, 4) == -1);
    }

    // split: the share in twentieths, never zero and never everything
    {
        CHECK(split_twentieths(0.5f) == 10);
        CHECK(split_twentieths(0.25f) == 5);
        CHECK(split_twentieths(1.0f) == 19);
        CHECK(split_twentieths(0.04f) == 1);
        CHECK(split_twentieths(0.001f) == 1);
    }

    if (g_fail) {
        std::printf("%d failures\n", g_fail);
        return 1;
    }
    std::printf("remote tier policy: ok\n");
    return 0;
}