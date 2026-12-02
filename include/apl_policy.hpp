#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <vector>

namespace prefix_convexity {

/**
 * Adaptive-Prefix-Landlord (APL) — Header-Only Drop-In Policy (Gap-Tolerant O(1) Sampled)
 *
 * Parameter-free primal-dual prefix-cache eviction policy with a 2-float self-correcting
 * online reuse estimator (p_new, p_ver) and a strictly bounded O(C) FIFO ghost queue.
 *
 * Cost model: c(depth) = alpha + beta * depth
 * Theoretical guarantee (exact-min variant, Theorem 4):
 *   Cost_APL(sigma) <= (M_max / r_min) * k * OPT_GT(sigma) + const,
 *   strictly independent of beta/alpha and context length L.
 */
class AdaptivePrefixLandlord {
public:
    AdaptivePrefixLandlord(size_t capacity, double alpha = 865.0, double beta = 2.0,
                           size_t n_sample = 128, double r_min = 0.08, double m_max = 2.0)
        : cap_(capacity), alpha_(alpha), beta_(beta), n_sample_(n_sample),
          r_min_(r_min), m_max_(m_max) {
        active_.reserve(capacity);
        pos_.reserve(capacity * 2);
        ghost_set_.reserve(capacity * 2);
    }

    bool contains(uint64_t bid) const { return pos_.find(bid) != pos_.end(); }
    size_t size() const { return active_.size(); }
    double p_new() const { return p_new_; }
    double p_ver() const { return p_ver_; }

    /**
     * Serve one request (ordered prefix block IDs [0 .. L-1]).
     * Returns number of resident blocks hit (Gap-Tolerant semantics) and recomputation cost.
     */
    std::pair<size_t, double> serve_request(const std::vector<uint64_t>& blocks) {
        req_epoch_++;
        size_t L = blocks.size();
        if (L == 0 || L > cap_) return {0, 0.0};

        // Phase 1: Probe and pin resident blocks
        size_t hits = 0;
        double recomp_cost = 0.0;
        std::vector<int32_t> hit_idx(L, -1);
        for (size_t i = 0; i < L; ++i) {
            auto it = pos_.find(blocks[i]);
            if (it != pos_.end()) {
                hits++;
                hit_idx[i] = it->second;
                active_[it->second].pin_epoch = req_epoch_;
            } else {
                recomp_cost += block_cost(i);
            }
        }

        // Phase 2: Evict unpinned blocks if needed
        size_t missing = L - hits;
        if (active_.size() + missing > cap_) {
            size_t needed = (active_.size() + missing) - cap_;
            evict_unpinned(needed);
        }

        // Phase 3: Insert/touch deepest-first (PrefixSim default)
        double r_hat = std::clamp(p_new_ / std::max(0.05, p_ver_), r_min_, 1.0);
        for (size_t k = L; k-- > 0;) {
            uint64_t bid = blocks[k];
            double c = block_cost(k);
            auto it = pos_.find(bid);
            if (it != pos_.end()) {
                Entry& e = active_[it->second];
                if (e.hits < 65000) e.hits++;
                double mult = std::min(m_max_, 1.0 + 0.2 * std::log1p(e.hits));
                e.key = L_clock_ + mult * c;
            } else {
                bool in_ghost = (ghost_set_.find(bid) != ghost_set_.end());
                if (in_ghost) p_new_ = (1.0 - eta_) * p_new_ + eta_ * 1.0;
                double mult = in_ghost ? 1.0 : r_hat;
                Entry e{bid, static_cast<int32_t>(k), L_clock_ + mult * c, 0, req_epoch_, !in_ghost};
                pos_[bid] = static_cast<int32_t>(active_.size());
                active_.push_back(e);
            }
        }
        return {hits, recomp_cost};
    }

private:
    struct Entry {
        uint64_t bid;
        int32_t depth;
        double key;
        uint16_t hits;
        uint64_t pin_epoch;
        bool started_unverified;
    };

    inline double block_cost(size_t depth) const { return alpha_ + beta_ * static_cast<double>(depth); }

    inline uint32_t fast_rand_idx(uint32_t bound) {
        uint64_t x = rng_;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        rng_ = x;
        uint32_t r = static_cast<uint32_t>((x * 0x2545F4914F6CDD1DULL) >> 32);
        return static_cast<uint32_t>((static_cast<uint64_t>(r) * bound) >> 32);
    }

    void add_ghost(uint64_t bid) {
        if (ghost_set_.find(bid) != ghost_set_.end()) return;
        if (ghost_fifo_.size() >= cap_) {
            ghost_set_.erase(ghost_fifo_.front());
            ghost_fifo_.pop_front();
        }
        ghost_fifo_.push_back(bid);
        ghost_set_[bid] = 1;
    }

    void evict_unpinned(size_t needed) {
        while (needed > 0 && !active_.empty()) {
            uint32_t sz = static_cast<uint32_t>(active_.size());
            int32_t best_idx = -1;
            double best_key = 1e300;
            size_t draws = std::min<size_t>(sz, n_sample_);
            for (size_t s = 0; s < draws; ++s) {
                int32_t idx = static_cast<int32_t>(fast_rand_idx(sz));
                if (active_[idx].pin_epoch == req_epoch_) continue;
                if (active_[idx].key < best_key) {
                    best_key = active_[idx].key;
                    best_idx = idx;
                }
            }
            if (best_idx == -1) {
                for (size_t i = 0; i < active_.size(); ++i) {
                    if (active_[i].pin_epoch != req_epoch_) { best_idx = static_cast<int32_t>(i); break; }
                }
            }
            if (best_idx == -1) break;
            Entry v = active_[best_idx];
            if (v.key > L_clock_) L_clock_ = v.key;
            double reused = (v.hits >= 1) ? 1.0 : 0.0;
            if (v.started_unverified) p_new_ = (1.0 - eta_) * p_new_ + eta_ * reused;
            else p_ver_ = (1.0 - eta_) * p_ver_ + eta_ * reused;
            add_ghost(v.bid);

            // O(1) swap-and-pop removal
            pos_.erase(v.bid);
            if (static_cast<size_t>(best_idx) + 1 < active_.size()) {
                active_[best_idx] = active_.back();
                pos_[active_[best_idx].bid] = best_idx;
            }
            active_.pop_back();
            needed--;
        }
    }

    size_t cap_, n_sample_;
    double alpha_, beta_, r_min_, m_max_;
    double L_clock_ = 0.0;
    double p_new_ = 0.5, p_ver_ = 0.9;
    static constexpr double eta_ = 1.0 / 2048.0;
    uint64_t req_epoch_ = 0;
    uint64_t rng_ = 0x9e3779b97f4a7c15ULL;

    std::vector<Entry> active_;
    std::unordered_map<uint64_t, int32_t> pos_;
    std::deque<uint64_t> ghost_fifo_;
    std::unordered_map<uint64_t, uint8_t> ghost_set_;
};

} // namespace prefix_convexity
