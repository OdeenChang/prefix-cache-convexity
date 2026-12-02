#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>
#include <zstd.h>

#pragma pack(push, 1)
struct LcpHeader {
    uint64_t start_magic, version, stat_version, n_req, n_block, n_unique_block;
    int64_t n_session, n_user, max_blocks_per_req, first_t, last_t, blk_sz_tok, n_type;
    char type_names[32][32];
    int64_t stat_unused[861];
    uint64_t hdr_unused[21];
    uint64_t end_magic;
};
struct LcpReqRecord {
    int64_t start_t, complete_t, chat_id, parent_chat_id, session_next_req;
    uint32_t session_id, user_id, n_blocks;
    int32_t input_len, output_len, turn, type_id;
};
struct LcpBlockEntry {
    uint64_t block_id;
    int64_t next_access_delta;
};
#pragma pack(pop)

class ZstdStreamReader {
public:
    explicit ZstdStreamReader(const std::string& path) {
        fp_ = std::fopen(path.c_str(), "rb");
        if (!fp_) { std::cerr << "Cannot open " << path << "\n"; std::exit(1); }
        dstream_ = ZSTD_createDStream();
        ZSTD_initDStream(dstream_);
        in_buf_.resize(1 << 18);
        out_buf_.resize(1 << 20);
        in_ = {in_buf_.data(), 0, 0};
    }
    ~ZstdStreamReader() {
        if (dstream_) ZSTD_freeDStream(dstream_);
        if (fp_) std::fclose(fp_);
    }
    bool read_exact(void* dst, size_t n) {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t rem = n;
        while (rem > 0) {
            if (out_pos_ < out_len_) {
                size_t take = std::min(out_len_ - out_pos_, rem);
                std::memcpy(p, out_buf_.data() + out_pos_, take);
                p += take; out_pos_ += take; rem -= take;
                continue;
            }
            if (!refill()) return false;
        }
        return true;
    }
private:
    bool refill() {
        out_pos_ = out_len_ = 0;
        while (out_len_ == 0) {
            if (in_.pos == in_.size) {
                size_t rd = std::fread(in_buf_.data(), 1, in_buf_.size(), fp_);
                if (rd == 0) return false;
                in_ = {in_buf_.data(), rd, 0};
            }
            ZSTD_outBuffer out = {out_buf_.data(), out_buf_.size(), 0};
            size_t ret = ZSTD_decompressStream(dstream_, &out, &in_);
            if (ZSTD_isError(ret)) std::exit(1);
            out_len_ = out.pos;
        }
        return true;
    }
    FILE* fp_ = nullptr;
    ZSTD_DStream* dstream_ = nullptr;
    std::vector<uint8_t> in_buf_, out_buf_;
    ZSTD_inBuffer in_{};
    size_t out_pos_ = 0, out_len_ = 0;
};

class FlatMap {
public:
    explicit FlatMap(size_t cap_hint) {
        size_t sz = 1;
        while (sz < cap_hint * 4) sz <<= 1;
        mask_ = sz - 1;
        keys_.assign(sz, 0);
        vals_.assign(sz, -1);
    }
    static inline uint64_t mix(uint64_t x) {
        x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
        return x;
    }
    inline int32_t find(uint64_t k) const {
        size_t idx = mix(k) & mask_;
        while (true) {
            uint64_t cur = keys_[idx];
            if (cur == k) return vals_[idx];
            if (cur == 0) return -1;
            idx = (idx + 1) & mask_;
        }
    }
    inline void insert(uint64_t k, int32_t v) {
        size_t idx = mix(k) & mask_;
        while (true) {
            uint64_t cur = keys_[idx];
            if (cur == 0 || cur == k) { keys_[idx] = k; vals_[idx] = v; return; }
            idx = (idx + 1) & mask_;
        }
    }
    inline void erase(uint64_t k) {
        size_t idx = mix(k) & mask_;
        while (true) {
            uint64_t cur = keys_[idx];
            if (cur == 0) return;
            if (cur == k) {
                size_t hole = idx, cur_i = (hole + 1) & mask_;
                while (keys_[cur_i] != 0) {
                    size_t ideal = mix(keys_[cur_i]) & mask_;
                    if (((cur_i - ideal) & mask_) >= ((cur_i - hole) & mask_)) {
                        keys_[hole] = keys_[cur_i]; vals_[hole] = vals_[cur_i];
                        hole = cur_i;
                    }
                    cur_i = (cur_i + 1) & mask_;
                }
                keys_[hole] = 0; vals_[hole] = -1;
                return;
            }
            idx = (idx + 1) & mask_;
        }
    }
private:
    size_t mask_;
    std::vector<uint64_t> keys_;
    std::vector<int32_t> vals_;
};

class BoundedGhost {
public:
    explicit BoundedGhost(int cap) : cap_(cap), ring_(std::max(1, cap), 0), map_(std::max(64, cap)) {}
    inline bool contains(uint64_t k) const { return cap_ > 0 && map_.find(k) != -1; }
    inline void add(uint64_t k) {
        if (cap_ <= 0 || map_.find(k) != -1) return;
        if (count_ == cap_) {
            uint64_t old = ring_[head_];
            if (old != 0) map_.erase(old);
            ring_[head_] = k; map_.insert(k, head_);
            head_ = (head_ + 1 == cap_) ? 0 : head_ + 1;
        } else {
            int pos = (head_ + count_) % cap_;
            ring_[pos] = k; map_.insert(k, pos);
            count_++;
        }
    }
private:
    int cap_ = 0, head_ = 0, count_ = 0;
    std::vector<uint64_t> ring_;
    FlatMap map_;
};

struct HeapItem {
    double prio; uint64_t tie; int32_t slot; uint32_t gen;
    bool operator>(const HeapItem& o) const {
        return prio != o.prio ? prio > o.prio : tie > o.tie;
    }
};

struct BenchRow {
    std::string trace, regime, policy;
    int C = 0;
    int64_t total_blocks = 0;
    double hit_pct = 0, csr_pct = 0, mean_rec = 0, p95_rec = 0, p99_rec = 0, turn_p99 = 0;
    double p_new_final = 0, elapsed_s = 0, mops = 0;
};

struct MemReq {
    int32_t turn = 0;
    std::vector<uint64_t> blocks;
    std::vector<int64_t> next_vtime;
};

std::vector<MemReq> load_mooncake(const std::string& path) {
    std::vector<MemReq> out;
    std::ifstream fin(path);
    std::unordered_map<int64_t, uint64_t> ever;
    std::string line;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        size_t hp = line.find("\"hash_ids\"");
        if (hp == std::string::npos) continue;
        size_t lb = line.find('[', hp), rb = line.find(']', lb);
        const char* cur = line.c_str() + lb + 1;
        const char* end = line.c_str() + rb;
        MemReq r;
        int seen_prefix = 0;
        while (cur < end) {
            while (cur < end && (*cur == ' ' || *cur == ',' || *cur == '\t')) cur++;
            if (cur >= end) break;
            char* nxt = nullptr;
            int64_t raw = std::strtoll(cur, &nxt, 10);
            if (nxt == cur) break;
            cur = nxt;
            uint64_t bid = static_cast<uint64_t>(raw) + 1;
            if (ever.count(raw)) seen_prefix++;
            ever[raw] = bid;
            r.blocks.push_back(bid);
        }
        if (!r.blocks.empty()) {
            r.turn = (seen_prefix >= 4) ? 1 : 0;
            out.push_back(std::move(r));
        }
    }
    // Reverse pass for exact next_vtime (1-based block access index)
    int64_t total_v = 0;
    for (const auto& r : out) total_v += static_cast<int64_t>(r.blocks.size());
    std::unordered_map<uint64_t, int64_t> last_seen;
    last_seen.reserve(300000);
    int64_t v = total_v;
    for (int ri = static_cast<int>(out.size()) - 1; ri >= 0; --ri) {
        auto& r = out[ri];
        r.next_vtime.resize(r.blocks.size());
        for (int j = static_cast<int>(r.blocks.size()) - 1; j >= 0; --j) {
            uint64_t b = r.blocks[j];
            auto it = last_seen.find(b);
            r.next_vtime[j] = (it == last_seen.end()) ? -1 : it->second;
            last_seen[b] = v;
            v--;
        }
    }
    return out;
}

inline double bcost(int pos, double A, double B) { return A + B * static_cast<double>(pos); }

// Unified Policy Enum (12 core policies across Regime I & Regime II)
enum class Pol {
    // Regime I: Prefix-Closed Radix Tree
    RADIX_LRU,
    RADIX_RR16,
    RADIX_LANDLORD,      // Leaf-Activated Landlord (ablation: no gating)
    RADIX_APL_NOGHOST,   // Ablation: adaptive gating without Ghost
    RADIX_APL,           // Full parameter-free APL (Leaf-Activated + Active-Continuation + Bounded Ghost)
    // Regime II: Gap-Tolerant
    GAP_LRU,
    GAP_S3FIFO,          // SOSP'23 (10% S, 90% M, bounded C ghost)
    GAP_SIEVE,           // NSDI'24 (1-bit visited hand)
    GAP_GDSF_COMP,       // Classic freq*cost + L_clock (S128)
    GAP_RANDCOMP,        // Harvard PrefixSim exact cost/age (S128)
    GAP_APL_NOGHOST,     // Ablation: Gap-APL without Ghost
    GAP_APL,             // Full parameter-free Gap-APL (S128, bounded [r_min, M_max] for Theorem 3B!)
    GAP_BELADY_COMP      // Harvard offline oracle (S128)
};

std::string pol_name(Pol p) {
    switch (p) {
        case Pol::RADIX_LRU: return "Radix-LRU";
        case Pol::RADIX_RR16: return "Radix-RR(16)";
        case Pol::RADIX_LANDLORD: return "Radix-Landlord";
        case Pol::RADIX_APL_NOGHOST: return "Radix-APL(noGh)";
        case Pol::RADIX_APL: return "Radix-APL";
        case Pol::GAP_LRU: return "Gap-LRU";
        case Pol::GAP_S3FIFO: return "Gap-S3FIFO";
        case Pol::GAP_SIEVE: return "Gap-SIEVE";
        case Pol::GAP_GDSF_COMP: return "Gap-GDSF-Comp";
        case Pol::GAP_RANDCOMP: return "Gap-RandComp";
        case Pol::GAP_APL_NOGHOST: return "Gap-APL(noGh)";
        case Pol::GAP_APL: return "Gap-APL";
        case Pol::GAP_BELADY_COMP: return "Gap-BeladyComp";
    }
    return "?";
}

bool is_radix_pol(Pol p) {
    return p == Pol::RADIX_LRU || p == Pol::RADIX_RR16 || p == Pol::RADIX_LANDLORD ||
           p == Pol::RADIX_APL_NOGHOST || p == Pol::RADIX_APL;
}

template <typename NextReqFn>
BenchRow run_radix(const std::string& tname, int C, double A, double B, Pol pol,
                   int64_t max_blk_hint, int64_t n_req_hint, NextReqFn next_req) {
    double t0 = omp_get_wtime();
    struct Slot {
        uint64_t bid = 0;
        int32_t parent_slot = -1, depth = 0, res_children = 0, pin_req = -1;
        uint64_t last_access = 0;
        double key = 0.0;
        uint32_t gen = 0;
        uint16_t hit_cnt = 0;
        uint8_t alive = 0, started_unv = 1;
    };
    std::vector<Slot> pool(C);
    std::vector<int32_t> free_slots(C);
    for (int i = 0; i < C; ++i) free_slots[i] = C - 1 - i;
    FlatMap map(C);
    bool use_gh = (pol == Pol::RADIX_APL);
    bool use_apl = (pol == Pol::RADIX_APL || pol == Pol::RADIX_APL_NOGHOST);
    bool use_ll = (pol == Pol::RADIX_LANDLORD || use_apl);
    BoundedGhost ghost(use_gh ? C : 0);

    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> heap;
    std::deque<std::pair<int32_t, uint32_t>> rr_q;

    int occupied = 0;
    uint64_t aclk = 0;
    double L_clock = 0.0;
    double p_new = 0.5, p_ver = 0.9;
    const double eta = 1.0 / 2048.0, r_min = 0.08, M_max = 2.0;

    auto push_leaf = [&](int32_t s) {
        if (!pool[s].alive || pool[s].res_children != 0) return;
        pool[s].gen++;
        if (pol == Pol::RADIX_RR16) rr_q.emplace_back(s, pool[s].gen);
        else {
            double pr = (pol == Pol::RADIX_LRU) ? static_cast<double>(pool[s].last_access) : pool[s].key;
            heap.push({pr, pool[s].last_access, s, pool[s].gen});
        }
    };

    std::vector<uint64_t> blks;
    std::vector<int64_t> nxtv;
    blks.reserve(max_blk_hint + 16);
    nxtv.reserve(max_blk_hint + 16);
    std::vector<int32_t> slots(max_blk_hint + 16);
    std::vector<HeapItem> def_heap;
    std::vector<std::pair<int32_t, uint32_t>> def_rr;

    int64_t tot_blocks_i = 0;
    double tot_b = 0, hit_b = 0, tot_c = 0, sav_c = 0;
    std::vector<double> all_rec, turn_rec;
    all_rec.reserve(n_req_hint);
    turn_rec.reserve(n_req_hint / 2);

    int32_t turn = 0, ri = 0;
    while (next_req(blks, nxtv, turn)) {
        ri++;
        int L = static_cast<int>(blks.size());
        if (L == 0 || L > C) continue;
        if (static_cast<int>(slots.size()) < L) slots.resize(L);
        tot_blocks_i += L;

        int phit = 0;
        for (int i = 0; i < L; ++i) {
            int32_t s = map.find(blks[i]);
            slots[i] = s;
            if (s != -1) phit++; else break;
        }
        for (int i = phit; i < L; ++i) slots[i] = -1;

        double rt = 0, rs = 0;
        for (int i = 0; i < L; ++i) {
            double c = bcost(i, A, B);
            rt += c;
            if (i < phit) rs += c;
        }
        double rrec = rt - rs;
        tot_b += L; hit_b += phit; tot_c += rt; sav_c += rs;
        all_rec.push_back(rrec);
        if (turn > 0) turn_rec.push_back(rrec);

        for (int i = 0; i < phit; ++i) pool[slots[i]].pin_req = ri;
        int needed = (occupied + (L - phit)) - C;
        if (needed > 0) {
            if (pol == Pol::RADIX_RR16) {
                def_rr.clear();
                while (needed > 0 && !rr_q.empty()) {
                    auto [s, g] = rr_q.front(); rr_q.pop_front();
                    if (g != pool[s].gen || !pool[s].alive || pool[s].res_children != 0) continue;
                    if (pool[s].pin_req == ri) { def_rr.emplace_back(s, g); continue; }
                    int32_t cur = s; int taken = 0;
                    while (needed > 0 && taken < 16 && cur != -1 &&
                           pool[cur].alive && pool[cur].res_children == 0 && pool[cur].pin_req != ri) {
                        int32_t ps = pool[cur].parent_slot;
                        map.erase(pool[cur].bid); pool[cur].alive = 0; pool[cur].gen++;
                        free_slots.push_back(cur); occupied--; needed--; taken++;
                        if (ps != -1 && pool[ps].alive) pool[ps].res_children--;
                        cur = ps;
                    }
                    if (cur != -1 && pool[cur].alive && pool[cur].res_children == 0) push_leaf(cur);
                }
                for (auto& it : def_rr)
                    if (it.second == pool[it.first].gen && pool[it.first].alive && pool[it.first].res_children == 0)
                        rr_q.push_front(it);
            } else {
                def_heap.clear();
                while (needed > 0 && !heap.empty()) {
                    auto top = heap.top(); heap.pop();
                    int32_t s = top.slot;
                    if (top.gen != pool[s].gen || !pool[s].alive || pool[s].res_children != 0) continue;
                    if (pool[s].pin_req == ri) { def_heap.push_back(top); continue; }
                    if (use_ll && pool[s].key > L_clock) L_clock = pool[s].key;
                    if (use_apl) {
                        double reused = (pool[s].hit_cnt >= 1) ? 1.0 : 0.0;
                        if (pool[s].started_unv) p_new = (1.0 - eta) * p_new + eta * reused;
                        else p_ver = (1.0 - eta) * p_ver + eta * reused;
                        if (use_gh) ghost.add(pool[s].bid);
                    }
                    int32_t ps = pool[s].parent_slot;
                    map.erase(pool[s].bid); pool[s].alive = 0; pool[s].gen++;
                    free_slots.push_back(s); occupied--; needed--;
                    if (ps != -1 && pool[ps].alive) {
                        pool[ps].res_children--;
                        if (pool[ps].res_children == 0) {
                            // Leaf-Activated Cumulative Credit (from Stage 1 Theorem/Red-Team finding!)
                            if (pol == Pol::RADIX_LANDLORD) {
                                pool[ps].key = std::max(pool[ps].key, L_clock + bcost(pool[ps].depth, A, B));
                            } else if (use_apl) {
                                double rh = std::clamp(p_new / std::max(0.05, p_ver), r_min, 1.0);
                                double m = (pool[ps].started_unv == 0 || pool[ps].hit_cnt > 0)
                                               ? std::min(M_max, 1.0 + 0.2 * std::log1p(pool[ps].hit_cnt))
                                               : rh;
                                pool[ps].key = std::max(pool[ps].key, L_clock + m * bcost(pool[ps].depth, A, B));
                            }
                            push_leaf(ps);
                        }
                    }
                }
                for (const auto& it : def_heap)
                    if (it.gen == pool[it.slot].gen && pool[it.slot].alive && pool[it.slot].res_children == 0)
                        heap.push(it);
            }
        }

        aclk++;
        double r_hat = std::clamp(p_new / std::max(0.05, p_ver), r_min, 1.0);
        int32_t prev_s = -1;
        for (int i = 0; i < L; ++i) {
            uint64_t bid = blks[i];
            int32_t s = slots[i];
            bool was_hit = (s != -1);
            bool in_gh = (!was_hit && use_gh && ghost.contains(bid));
            if (in_gh) p_new = (1.0 - eta) * p_new + eta * 1.0;
            if (!was_hit) {
                s = free_slots.back(); free_slots.pop_back(); occupied++;
                pool[s].bid = bid; pool[s].parent_slot = prev_s; pool[s].depth = i;
                pool[s].res_children = 0; pool[s].hit_cnt = 0; pool[s].pin_req = -1;
                pool[s].alive = 1; pool[s].started_unv = in_gh ? 0 : 1;
                map.insert(bid, s);
                if (prev_s != -1) {
                    if (pool[prev_s].res_children == 0) pool[prev_s].gen++;
                    pool[prev_s].res_children++;
                }
            } else {
                if (pool[s].hit_cnt < 65000) pool[s].hit_cnt++;
            }
            pool[s].last_access = aclk;
            if (pol == Pol::RADIX_LANDLORD) {
                pool[s].key = L_clock + bcost(i, A, B);
            } else if (use_apl) {
                double c = bcost(i, A, B);
                bool ver = was_hit || in_gh;
                double mult = ver ? std::min(M_max, 1.0 + 0.2 * std::log1p(pool[s].hit_cnt)) : r_hat;
                pool[s].key = L_clock + mult * c;
            }
            prev_s = s;
        }
        if (prev_s != -1 && pool[prev_s].res_children == 0) push_leaf(prev_s);
    }

    auto pct = [](std::vector<double>& v, double q) -> double {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return v[std::min(v.size() - 1, static_cast<size_t>(q * (v.size() - 1)))];
    };
    double sec = omp_get_wtime() - t0;
    return {tname, "PrefixClosed", pol_name(pol), C, tot_blocks_i,
            hit_b / std::max(1.0, tot_b) * 100.0,
            sav_c / std::max(1.0, tot_c) * 100.0,
            (tot_c - sav_c) / std::max<size_t>(1, all_rec.size()),
            pct(all_rec, 0.95), pct(all_rec, 0.99), pct(turn_rec, 0.99),
            p_new, sec, (tot_blocks_i / 1e6) / std::max(1e-6, sec)};
}

template <typename NextReqFn>
BenchRow run_gap(const std::string& tname, int C, double A, double B, Pol pol,
                 int64_t max_blk_hint, int64_t n_req_hint, NextReqFn next_req) {
    double t0 = omp_get_wtime();
    struct Slot {
        uint64_t bid = 0;
        int32_t depth = 0, prev = -1, next = -1, arr_pos = -1, pin_req = -1;
        uint64_t last_vtime = 0;
        int64_t next_vtime = -1;
        double key = 0.0;
        uint16_t hit_cnt = 0;
        uint8_t alive = 0, visited = 0, s3_freq = 0, s3_loc = 0, started_unv = 1;
    };
    std::vector<Slot> pool(C);
    std::vector<int32_t> free_slots(C);
    for (int i = 0; i < C; ++i) free_slots[i] = C - 1 - i;
    FlatMap map(C);

    bool use_gh = (pol == Pol::GAP_APL || pol == Pol::GAP_S3FIFO);
    BoundedGhost ghost(use_gh ? C : 0);

    // O(1) Doubly linked list for LRU & SIEVE (head = newest, tail = oldest)
    int32_t dl_head = -1, dl_tail = -1, sieve_hand = -1;
    auto dl_unlink = [&](int32_t s) {
        if (sieve_hand == s) sieve_hand = pool[s].prev;
        int32_t pr = pool[s].prev, nx = pool[s].next;
        if (pr != -1) pool[pr].next = nx; else dl_head = nx;
        if (nx != -1) pool[nx].prev = pr; else dl_tail = pr;
        pool[s].prev = pool[s].next = -1;
    };
    auto dl_push_front = [&](int32_t s) {
        pool[s].prev = -1; pool[s].next = dl_head;
        if (dl_head != -1) pool[dl_head].prev = s; else dl_tail = s;
        dl_head = s;
    };

    // O(1) S3-FIFO queues (S = 10%, M = 90%)
    int S_cap = std::max(1, C / 10);
    std::deque<int32_t> s3_S, s3_M;

    // Dense active list for O(1) sampling (GDSF-Comp, RandComp, APL, BeladyComp)
    std::vector<int32_t> active;
    active.reserve(C);
    auto act_add = [&](int32_t s) { pool[s].arr_pos = static_cast<int32_t>(active.size()); active.push_back(s); };
    auto act_rem = [&](int32_t s) {
        int32_t p = pool[s].arr_pos, last = active.back();
        active[p] = last; pool[last].arr_pos = p; active.pop_back(); pool[s].arr_pos = -1;
    };

    uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
    auto fast_idx = [&](uint32_t bound) -> uint32_t {
        uint64_t x = rng_state;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27; rng_state = x;
        uint32_t r = static_cast<uint32_t>((x * 0x2545F4914F6CDD1DULL) >> 32);
        return static_cast<uint32_t>((static_cast<uint64_t>(r) * bound) >> 32);
    };
    std::vector<std::pair<double, int32_t>> cand_buf;
    cand_buf.reserve(256);
    std::vector<uint32_t> smark(C, 0);
    uint32_t sepoch = 0;

    bool is_sample_pol = (pol == Pol::GAP_GDSF_COMP || pol == Pol::GAP_RANDCOMP ||
                          pol == Pol::GAP_APL_NOGHOST || pol == Pol::GAP_APL ||
                          pol == Pol::GAP_BELADY_COMP);
    bool is_apl = (pol == Pol::GAP_APL || pol == Pol::GAP_APL_NOGHOST);

    int occupied = 0;
    double L_clock = 0.0;
    uint64_t vtime = 0;
    double p_new = 0.5, p_ver = 0.9;
    const double eta = 1.0 / 2048.0, r_min = 0.08, M_max = 2.0;

    std::vector<uint64_t> blks;
    std::vector<int64_t> nxtv;
    blks.reserve(max_blk_hint + 16);
    nxtv.reserve(max_blk_hint + 16);
    std::vector<int32_t> slots(max_blk_hint + 16);

    int64_t tot_blocks_i = 0;
    double tot_b = 0, hit_b = 0, tot_c = 0, sav_c = 0;
    std::vector<double> all_rec, turn_rec;
    all_rec.reserve(n_req_hint);
    turn_rec.reserve(n_req_hint / 2);

    int32_t turn = 0, ri = 0;
    while (next_req(blks, nxtv, turn)) {
        ri++;
        int L = static_cast<int>(blks.size());
        int64_t req_vstart = static_cast<int64_t>(vtime);
        vtime += L;
        if (L == 0 || L > C) continue;
        if (static_cast<int>(slots.size()) < L) slots.resize(L);
        tot_blocks_i += L;

        int hits = 0;
        double rt = 0, rs = 0;
        for (int i = 0; i < L; ++i) {
            int32_t s = map.find(blks[i]);
            slots[i] = s;
            double c = bcost(i, A, B);
            rt += c;
            if (s != -1) { hits++; rs += c; pool[s].pin_req = ri; }
        }
        double rrec = rt - rs;
        tot_b += L; hit_b += hits; tot_c += rt; sav_c += rs;
        all_rec.push_back(rrec);
        if (turn > 0) turn_rec.push_back(rrec);

        int needed = (occupied + (L - hits)) - C;
        if (needed > 0) {
            if (pol == Pol::GAP_LRU) {
                int32_t cur = dl_tail;
                while (needed > 0 && cur != -1) {
                    int32_t pr = pool[cur].prev;
                    if (pool[cur].pin_req != ri) {
                        dl_unlink(cur); map.erase(pool[cur].bid);
                        pool[cur].alive = 0; free_slots.push_back(cur);
                        occupied--; needed--;
                    }
                    cur = pr;
                }
            } else if (pol == Pol::GAP_SIEVE) {
                while (needed > 0 && dl_tail != -1) {
                    if (sieve_hand == -1) sieve_hand = dl_tail;
                    int steps = 0;
                    bool ok = false;
                    while (steps < C * 3 && sieve_hand != -1) {
                        steps++;
                        int32_t s = sieve_hand;
                        int32_t nxt_hand = (pool[s].prev != -1) ? pool[s].prev : dl_tail;
                        if (pool[s].pin_req == ri) { sieve_hand = nxt_hand; continue; }
                        if (pool[s].visited) {
                            pool[s].visited = 0;
                            sieve_hand = nxt_hand;
                        } else {
                            dl_unlink(s); map.erase(pool[s].bid);
                            pool[s].alive = 0; free_slots.push_back(s);
                            occupied--; needed--; ok = true; break;
                        }
                    }
                    if (!ok) break;
                }
            } else if (pol == Pol::GAP_S3FIFO) {
                while (needed > 0) {
                    bool ev = false;
                    int guard = 0;
                    while (!ev && !s3_S.empty() && (static_cast<int>(s3_S.size()) > S_cap || s3_M.empty()) && guard < C * 2) {
                        guard++;
                        int32_t s = s3_S.front(); s3_S.pop_front();
                        if (!pool[s].alive || pool[s].s3_loc != 1) continue;
                        if (pool[s].pin_req == ri) { s3_S.push_back(s); continue; }
                        if (pool[s].s3_freq > 0) {
                            pool[s].s3_freq = 0; pool[s].s3_loc = 2; s3_M.push_back(s);
                        } else {
                            ghost.add(pool[s].bid);
                            map.erase(pool[s].bid); pool[s].alive = 0; pool[s].s3_loc = 0;
                            free_slots.push_back(s); occupied--; needed--; ev = true;
                        }
                    }
                    guard = 0;
                    while (!ev && !s3_M.empty() && guard < C * 4) {
                        guard++;
                        int32_t s = s3_M.front(); s3_M.pop_front();
                        if (!pool[s].alive || pool[s].s3_loc != 2) continue;
                        if (pool[s].pin_req == ri) { s3_M.push_back(s); continue; }
                        if (pool[s].s3_freq > 0) {
                            pool[s].s3_freq--; s3_M.push_back(s);
                        } else {
                            map.erase(pool[s].bid); pool[s].alive = 0; pool[s].s3_loc = 0;
                            free_slots.push_back(s); occupied--; needed--; ev = true;
                        }
                    }
                    if (!ev) {
                        bool ok = false;
                        for (size_t k = 0; k < s3_S.size(); ++k) {
                            int32_t s = s3_S.front(); s3_S.pop_front();
                            if (pool[s].alive && pool[s].pin_req != ri) {
                                map.erase(pool[s].bid); pool[s].alive = 0; pool[s].s3_loc = 0;
                                free_slots.push_back(s); occupied--; needed--; ok = true; break;
                            }
                            s3_S.push_back(s);
                        }
                        if (!ok) break;
                    }
                }
            } else {
                // Sampled O(1) eviction (S128, micro-batch 16)
                const int n_sample = 128;
                while (needed > 0 && !active.empty()) {
                    uint32_t sz = static_cast<uint32_t>(active.size());
                    int batch = std::min(needed, 16);
                    int draws = std::min<int>(static_cast<int>(sz), n_sample);
                    cand_buf.clear();
                    if (++sepoch == 0) { std::fill(smark.begin(), smark.end(), 0); sepoch = 1; }
                    for (int k = 0; k < draws; ++k) {
                        int32_t s = active[fast_idx(sz)];
                        if (pool[s].pin_req == ri || smark[s] == sepoch) continue;
                        smark[s] = sepoch;
                        double sc = 0.0;
                        if (pol == Pol::GAP_RANDCOMP) {
                            double age = static_cast<double>(std::max<uint64_t>(1, vtime - pool[s].last_vtime));
                            sc = age / bcost(pool[s].depth, A, B);
                        } else if (pol == Pol::GAP_BELADY_COMP) {
                            double c = bcost(pool[s].depth, A, B);
                            double dist = (pool[s].next_vtime < 0)
                                              ? 1e18
                                              : static_cast<double>(std::max<int64_t>(1, pool[s].next_vtime - req_vstart));
                            sc = dist / c;
                        } else {
                            // GDSF-Comp / APL: evict smallest key -> largest (-key)
                            sc = -pool[s].key;
                        }
                        cand_buf.emplace_back(sc, s);
                    }
                    if (cand_buf.empty()) {
                        for (int32_t s : active) if (pool[s].pin_req != ri) {
                            cand_buf.emplace_back(0.0, s);
                            if (static_cast<int>(cand_buf.size()) >= batch) break;
                        }
                    }
                    if (cand_buf.empty()) break;
                    int take = std::min<int>(batch, static_cast<int>(cand_buf.size()));
                    if (take < static_cast<int>(cand_buf.size())) {
                        std::nth_element(cand_buf.begin(), cand_buf.begin() + take, cand_buf.end(),
                                         [](const auto& a, const auto& b) { return a.first > b.first; });
                    }
                    for (int j = 0; j < take; ++j) {
                        int32_t v = cand_buf[j].second;
                        if (!pool[v].alive) continue;
                        if (pol == Pol::GAP_GDSF_COMP || is_apl) {
                            if (pool[v].key > L_clock) L_clock = pool[v].key;
                        }
                        if (is_apl) {
                            double reused = (pool[v].hit_cnt >= 1) ? 1.0 : 0.0;
                            if (pool[v].started_unv) p_new = (1.0 - eta) * p_new + eta * reused;
                            else p_ver = (1.0 - eta) * p_ver + eta * reused;
                            if (use_gh) ghost.add(pool[v].bid);
                        }
                        act_rem(v); map.erase(pool[v].bid); pool[v].alive = 0;
                        free_slots.push_back(v); occupied--; needed--;
                    }
                }
            }
        }

        // Phase 3: Deepest-first replay (matches PrefixSim exact default!)
        double r_hat = std::clamp(p_new / std::max(0.05, p_ver), r_min, 1.0);
        for (int i = L - 1; i >= 0; --i) {
            uint64_t bid = blks[i];
            int32_t s = slots[i];
            bool was_hit = (s != -1);
            bool in_gh = (!was_hit && use_gh && ghost.contains(bid));
            if (is_apl && in_gh) p_new = (1.0 - eta) * p_new + eta * 1.0;

            if (!was_hit) {
                s = free_slots.back(); free_slots.pop_back(); occupied++;
                pool[s].bid = bid; pool[s].depth = i; pool[s].hit_cnt = 0;
                pool[s].pin_req = -1; pool[s].alive = 1; pool[s].visited = 0;
                pool[s].started_unv = in_gh ? 0 : 1;
                map.insert(bid, s);
                if (pol == Pol::GAP_LRU || pol == Pol::GAP_SIEVE) dl_push_front(s);
                else if (pol == Pol::GAP_S3FIFO) {
                    pool[s].s3_freq = 0;
                    if (in_gh) { pool[s].s3_loc = 2; s3_M.push_back(s); }
                    else { pool[s].s3_loc = 1; s3_S.push_back(s); }
                } else {
                    act_add(s);
                }
            } else {
                if (pool[s].hit_cnt < 65000) pool[s].hit_cnt++;
                if (pol == Pol::GAP_LRU) { dl_unlink(s); dl_push_front(s); }
                else if (pol == Pol::GAP_SIEVE) pool[s].visited = 1;
                else if (pol == Pol::GAP_S3FIFO) { if (pool[s].s3_freq < 3) pool[s].s3_freq++; }
            }
            pool[s].last_vtime = vtime;
            if (!nxtv.empty()) pool[s].next_vtime = nxtv[i];
            if (pol == Pol::GAP_GDSF_COMP) {
                pool[s].key = L_clock + static_cast<double>(pool[s].hit_cnt + 1) * bcost(i, A, B);
            } else if (is_apl) {
                double c = bcost(i, A, B);
                bool ver = was_hit || in_gh;
                double mult = ver ? std::min(M_max, 1.0 + 0.2 * std::log1p(pool[s].hit_cnt)) : r_hat;
                pool[s].key = L_clock + mult * c;
            }
        }
    }

    auto pct = [](std::vector<double>& v, double q) -> double {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return v[std::min(v.size() - 1, static_cast<size_t>(q * (v.size() - 1)))];
    };
    double sec = omp_get_wtime() - t0;
    return {tname, "GapTolerant", pol_name(pol), C, tot_blocks_i,
            hit_b / std::max(1.0, tot_b) * 100.0,
            sav_c / std::max(1.0, tot_c) * 100.0,
            (tot_c - sav_c) / std::max<size_t>(1, all_rec.size()),
            pct(all_rec, 0.95), pct(all_rec, 0.99), pct(turn_rec, 0.99),
            p_new, sec, (tot_blocks_i / 1e6) / std::max(1e-6, sec)};
}

int main(int argc, char** argv) {
    // Mode: "mooncake" | "freeinference" | "chutes"
    std::string mode = (argc >= 2) ? argv[1] : "mooncake";
    std::string dir = "data/";
    std::string out_csv = "results/bench_" + mode + ".csv";

    std::vector<Pol> pols = {
        Pol::RADIX_LRU, Pol::RADIX_RR16, Pol::RADIX_LANDLORD, Pol::RADIX_APL_NOGHOST, Pol::RADIX_APL,
        Pol::GAP_LRU, Pol::GAP_S3FIFO, Pol::GAP_SIEVE, Pol::GAP_GDSF_COMP, Pol::GAP_RANDCOMP,
        Pol::GAP_APL_NOGHOST, Pol::GAP_APL, Pol::GAP_BELADY_COMP
    };

    struct Job { int kind; int C; double A, B; Pol p; };
    std::vector<Job> jobs;
    std::vector<MemReq> mc_conv, mc_tool;

    if (mode == "mooncake") {
        mc_conv = load_mooncake(dir + "conversation_trace.jsonl");
        mc_tool = load_mooncake(dir + "toolagent_trace.jsonl");
        for (int k : {0, 1})
            for (int C : {2048, 4096, 8192, 16384})
                for (auto p : pols) jobs.push_back({k, C, 10.0, 1.0, p});
    } else if (mode == "freeinference") {
        for (int C : {16384, 32768, 65536})
            for (auto p : pols) jobs.push_back({2, C, 865.0, 2.0, p});
    } else if (mode == "chutes") {
        for (int C : {16384, 32768, 65536})
            for (auto p : pols) jobs.push_back({3, C, 865.0, 2.0, p});
    }

    std::vector<BenchRow> out(jobs.size());
    double t0 = omp_get_wtime();

    #pragma omp parallel for schedule(dynamic) num_threads(mode == "mooncake" ? 24 : 13)
    for (size_t i = 0; i < jobs.size(); ++i) {
        const auto& j = jobs[i];
        if (j.kind == 0 || j.kind == 1) {
            const auto& vec = (j.kind == 0) ? mc_conv : mc_tool;
            std::string nm = (j.kind == 0) ? "Mooncake-Conv" : "Mooncake-Tool";
            size_t idx = 0;
            auto fn = [&](std::vector<uint64_t>& b, std::vector<int64_t>& nv, int32_t& turn) -> bool {
                if (idx >= vec.size()) return false;
                b = vec[idx].blocks; nv = vec[idx].next_vtime; turn = vec[idx].turn; idx++;
                return true;
            };
            out[i] = is_radix_pol(j.p)
                         ? run_radix(nm, j.C, j.A, j.B, j.p, 300, vec.size(), fn)
                         : run_gap(nm, j.C, j.A, j.B, j.p, 300, vec.size(), fn);
        } else {
            std::string path = dir + ((j.kind == 2) ? "freeinference.lcp.zst" : "chutes.lcp.zst");
            std::string nm = (j.kind == 2) ? "freeinference" : "chutes";
            ZstdStreamReader rd(path);
            LcpHeader hdr{};
            rd.read_exact(&hdr, sizeof(hdr));
            std::vector<LcpBlockEntry> raw(hdr.max_blocks_per_req + 16);
            int64_t seen = 0;
            auto fn = [&](std::vector<uint64_t>& b, std::vector<int64_t>& nv, int32_t& turn) -> bool {
                if (seen >= hdr.n_req) return false;
                LcpReqRecord rec{};
                if (!rd.read_exact(&rec, sizeof(rec))) return false;
                if (rec.n_blocks > 0) rd.read_exact(raw.data(), rec.n_blocks * sizeof(LcpBlockEntry));
                b.resize(rec.n_blocks);
                nv.resize(rec.n_blocks);
                int64_t run_v = 0;
                for (uint32_t k = 0; k < rec.n_blocks; ++k) {
                    b[k] = raw[k].block_id;
                    run_v += raw[k].next_access_delta;
                    nv[k] = run_v;
                }
                turn = rec.turn;
                seen++;
                return true;
            };
            out[i] = is_radix_pol(j.p)
                         ? run_radix(nm, j.C, j.A, j.B, j.p, hdr.max_blocks_per_req, hdr.n_req, fn)
                         : run_gap(nm, j.C, j.A, j.B, j.p, hdr.max_blocks_per_req, hdr.n_req, fn);
            #pragma omp critical
            {
                std::cerr << "  [done] " << nm << " C=" << j.C << " | " << out[i].policy
                          << " | Hit=" << std::fixed << std::setprecision(2) << out[i].hit_pct
                          << "% | CSR=" << out[i].csr_pct << "% | TurnP99=" << std::setprecision(0)
                          << out[i].turn_p99 << " | " << std::setprecision(1) << out[i].elapsed_s << "s\n" << std::flush;
            }
        }
    }

    std::ofstream fout(out_csv);
    fout << "trace,cache_size,regime,policy,total_blocks,hit_pct,csr_pct,mean_rec,p95_rec,p99_rec,turn_p99,p_new,elapsed_s,mops\n";
    for (const auto& r : out) {
        fout << r.trace << "," << r.C << "," << r.regime << "," << r.policy << "," << r.total_blocks << ","
             << std::fixed << std::setprecision(3) << r.hit_pct << "," << r.csr_pct << ","
             << std::setprecision(1) << r.mean_rec << "," << r.p95_rec << "," << r.p99_rec << ","
             << r.turn_p99 << "," << std::setprecision(4) << r.p_new_final << ","
             << std::setprecision(2) << r.elapsed_s << "," << r.mops << "\n";
    }
    std::cout << "Mode [" << mode << "] finished " << jobs.size() << " runs in "
              << std::fixed << std::setprecision(1) << (omp_get_wtime() - t0) << "s -> " << out_csv << "\n";
    return 0;
}
