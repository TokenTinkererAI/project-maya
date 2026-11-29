// maya-ik2's offload path: the order the VRAM tier takes the experts in (no GPU here; tests/ik2_tier_test.cpp upstream).
//
// The tier (ExpertCache::init's pools, then the warm) is filled once at load from the expert profile (IK2_WARM's
// picks a visit).  Two orders:
//  - picks: every expert by its picks a byte, the most first (v1.1.82 and before);
//  - layers (IK2_TIER_ORDER=layers): whole layers, the most visits a byte first - a looped model's core layers
//    (Inkling 2 Mini's 6 .. 17 run three times a token) before the others - and inside a layer by picks.  Fewer
//    layer visits then wait for an expert from RAM: a visit whose experts are all in the tier goes straight through,
//    one with a miss waits for the copy (or the CPU lane).
// Only which experts sit in VRAM changes; the decode mode and the prompts' prefetch keep the profile's own counts.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <numeric>
#include <vector>

namespace ik2::tier {

// IK2_TIER_ORDER (tests): "layers" 1, "picks" 0; anything else (unset, "auto") -1 (today's picks a byte)
inline int forced_order(const char* s) {
    if (!s || !*s) return -1;
    if (!std::strcmp(s, "layers")) return 1;
    if (!std::strcmp(s, "picks")) return 0;
    return -1;
}

// The whole-layer order: every expert key (l * E + e) in the order the tier takes them.  visits[l]: the times a
// token runs weight layer l; slot_bytes[l]: one of its experts' slot; picks[l * E + e]: the profile's counts.  The
// layers by visits a byte (the most first), then by their picks a byte, then by index; inside a layer by picks
// (the most first, ties by expert index).
inline std::vector<int> layer_order(const std::vector<int>& visits, const std::vector<size_t>& slot_bytes,
                                    const std::vector<double>& picks, int E) {
    const int L = (int) visits.size();
    std::vector<double> tot((size_t) L, 0.0);
    for (int l = 0; l < L; ++l)
        for (int e = 0; e < E; ++e) tot[(size_t) l] += picks[(size_t) l * E + e];
    std::vector<int> lay((size_t) L);
    std::iota(lay.begin(), lay.end(), 0);
    std::stable_sort(lay.begin(), lay.end(), [&](int a, int b) {
        const double va = visits[(size_t) a] / (double) slot_bytes[(size_t) a];
        const double vb = visits[(size_t) b] / (double) slot_bytes[(size_t) b];
        if (va != vb) return va > vb;
        const double ta = tot[(size_t) a] / (double) slot_bytes[(size_t) a];
        const double tb = tot[(size_t) b] / (double) slot_bytes[(size_t) b];
        if (ta != tb) return ta > tb;
        return a < b;
    });
    std::vector<int> out;
    out.reserve((size_t) L * E);
    std::vector<int> ex((size_t) E);
    for (int l : lay) {
        std::iota(ex.begin(), ex.end(), 0);
        std::stable_sort(ex.begin(), ex.end(), [&](int a, int b) {
            return picks[(size_t) l * E + a] > picks[(size_t) l * E + b];
        });
        for (int e : ex) out.push_back(l * E + e);
    }
    return out;
}

// key -> its place in an order (the warm and the lending sort by it, the lowest first)
inline std::vector<int> ranks(const std::vector<int>& order) {
    std::vector<int> r(order.size(), 0);
    for (size_t i = 0; i < order.size(); ++i) r[(size_t) order[i]] = (int) i;
    return r;
}

// The tier's pools sized in an order (ExpertCache::init): each pool starts at its minimum (pmin, its first pmin
// experts in the order), then every expert in the order takes a slot of its pool while the pool has fewer than pmax
// and the budget left holds one (a smaller slot may still fit after one that did not).  pool_of[l]: layer l's pool
// (-1: not this GPU's).  Returns the bytes left.
inline size_t size_pools(const std::vector<int>& order, const std::vector<int>& pool_of, int E,
                         const std::vector<size_t>& pool_sb, const std::vector<int>& pmin,
                         const std::vector<int>& pmax, size_t budget, std::vector<int>& n_slots) {
    const size_t np = pool_sb.size();
    n_slots.assign(np, 0);
    size_t left = budget;
    for (size_t p = 0; p < np; ++p) n_slots[p] = pmin[p], left -= std::min(left, (size_t) pmin[p] * pool_sb[p]);
    std::vector<int> seen(np, 0);
    for (int key : order) {
        const int p = pool_of[(size_t) (key / E)];
        if (p < 0) continue;
        if (seen[(size_t) p]++ < pmin[(size_t) p]) continue;   // (in the pool's minimum already)
        if (n_slots[(size_t) p] < pmax[(size_t) p] && pool_sb[(size_t) p] <= left)
            ++n_slots[(size_t) p], left -= pool_sb[(size_t) p];
    }
    return left;
}

}  // namespace ik2::tier
