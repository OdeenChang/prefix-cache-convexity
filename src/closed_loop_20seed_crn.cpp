#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <queue>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

// ============================================================================
// Experiment 1A: Closed-Loop Agentic Serving & Metastable Cache Collapse
// Directly tests our Convexity Law prediction under Little's Law dynamics
// ("Bursts That Outlast Themselves", 2026):
//   - Sessions arrive at rate lambda (Poisson) with multi-turn agent trajectories
//   - Each session runs T turns separated by tool/think time Z
//   - GPU prefills requests FCFS at fixed compute rate MU_GPU (FLOPs/sec)
//   - A transient burst (2.5x lambda for 10s) perturbs the system mid-run
//   - We measure: (1) Post-burst recovery vs persistent metastable collapse,
//     (2) Exact stability threshold lambda_max, (3) Mean & P99 TTFT!
// ============================================================================

struct SessionState {
    int id;
    int turns_total;
    int turn_cur;
    int base_len;   // turn 0 blocks
    int delta_len;  // blocks added per turn
    std::vector<int> blocks; // global block ids
};

struct Event {
    double time;
    int type; // 0 = new session arrival, 1 = next turn arrival, 2 = prefill completion
    int sid;
    bool operator>(const Event& o) const { return time > o.time; }
};

struct SimMetrics {
    std::string workload;
    std::string policy;
    double lambda;
    double pre_csr, post_csr;
    double post_mean_ttft, post_p99_ttft;
    double max_queue_len;
    double avg_concurrency_post;
    bool collapsed; // true if post-burst queue blows up or CSR stays collapsed
};

enum class CLPolicy {
    RADIX_LRU,
    RADIX_RR,
    RADIX_APL,
    GAP_RANDCOMP,
    GAP_APL
};

std::string cl_name(CLPolicy p) {
    switch (p) {
        case CLPolicy::RADIX_LRU: return "Radix-LRU";
        case CLPolicy::RADIX_RR: return "Radix-RR";
        case CLPolicy::RADIX_APL: return "Radix-APL";
        case CLPolicy::GAP_RANDCOMP: return "Gap-RandComp";
        case CLPolicy::GAP_APL: return "Gap-APL";
    }
    return "?";
}

struct HeapNode {
    double prio; uint64_t tie; int blk; uint32_t gen;
    bool operator>(const HeapNode& o) const {
        return prio != o.prio ? prio > o.prio : tie > o.tie;
    }
};

// Workload modes:
//   0 = Homogeneous Long Agents (all sessions ~60-100 blocks, tests pure Theorem 1 2x FLOP trap!)
//   1 = Heterogeneous Mixed Agents + Single-Turn Flood (heavy length skew 8..120 blocks + 40% 1-turn!)
SimMetrics run_closed_loop(int workload_mode, CLPolicy pol, double lambda, int C,
                           double A, double B, double gpu_rate, double Z_think,
                           uint64_t seed, bool enable_burst) {
    std::mt19937_64 rng(seed);
    std::mt19937_64 pol_rng(seed ^ 0x9e3779b97f4a7c15ULL);
    std::exponential_distribution<double> exp1(1.0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    const double T_WARMUP = 40.0;
    const double T_BURST_START = 40.0;
    const double T_BURST_END = 55.0;   // 15s transient 2.0x burst
    const double T_END = 140.0;        // 85s post-burst window to test metastability!
    const double T_POST_MEAS = 80.0;   // measure steady state in [80, 140]

    // Dynamic prefix-tree nodes
    std::vector<int> parent;
    std::vector<int> depth;
    std::vector<uint8_t> resident;
    std::vector<int> res_children;
    std::vector<uint64_t> last_acc;
    std::vector<double> key;
    std::vector<uint32_t> gen;
    std::vector<uint16_t> hit_cnt;
    std::vector<uint8_t> started_unv;
    std::vector<int> pin_cnt;
    // Bounded ghost FIFO
    std::deque<int> ghost_q;
    std::unordered_map<int, int> ghost_set;

    auto new_node = [&](int p, int d) -> int {
        int id = static_cast<int>(parent.size());
        parent.push_back(p);
        depth.push_back(d);
        resident.push_back(0);
        res_children.push_back(0);
        last_acc.push_back(0);
        key.push_back(0.0);
        gen.push_back(0);
        hit_cnt.push_back(0);
        started_unv.push_back(1);
        pin_cnt.push_back(0);
        return id;
    };

    // Active block list for Gap policies
    std::vector<int> active;
    std::unordered_map<int, int> active_pos;
    auto act_add = [&](int u) { active_pos[u] = static_cast<int>(active.size()); active.push_back(u); };
    auto act_rem = [&](int u) {
        int p = active_pos[u], last = active.back();
        active[p] = last; active_pos[last] = p; active.pop_back(); active_pos.erase(u);
    };

    std::priority_queue<HeapNode, std::vector<HeapNode>, std::greater<HeapNode>> heap;
    std::deque<std::pair<int, uint32_t>> rr_q;

    int occupied = 0;
    uint64_t aclk = 0;
    double L_clock = 0.0;
    double p_new = 0.5, p_ver = 0.9;
    const double eta = 1.0 / 512.0, r_min = 0.08;
    bool is_gap = (pol == CLPolicy::GAP_RANDCOMP || pol == CLPolicy::GAP_APL);

    auto ghost_add = [&](int u) {
        if (ghost_set.count(u)) return;
        if (static_cast<int>(ghost_q.size()) >= C) {
            int old = ghost_q.front(); ghost_q.pop_front();
            ghost_set.erase(old);
        }
        ghost_q.push_back(u);
        ghost_set[u] = 1;
    };

    auto push_leaf = [&](int u) {
        if (!resident[u] || res_children[u] != 0) return;
        gen[u]++;
        if (pol == CLPolicy::RADIX_RR) {
            rr_q.emplace_back(u, gen[u]);
        } else {
            double prio = (pol == CLPolicy::RADIX_LRU) ? static_cast<double>(last_acc[u]) : key[u];
            heap.push({prio, last_acc[u], u, gen[u]});
        }
    };

    std::vector<SessionState> sessions;
    std::priority_queue<Event, std::vector<Event>, std::greater<Event>> evq;
    std::deque<std::pair<int, double>> gpu_wait_q; // (sid, arrival_time)
    bool gpu_busy = false;
    double gpu_cur_start = 0.0;
    int gpu_cur_sid = -1;
    double gpu_cur_arr = 0.0;

    // Schedule first arrival
    auto schedule_next_arrival = [&](double now) {
        double rate = (enable_burst && now >= T_BURST_START && now < T_BURST_END) ? (lambda * 2.0) : lambda;
        double dt = exp1(rng) / std::max(1e-6, rate);
        if (now + dt < T_END) evq.push({now + dt, 0, -1});
    };
    schedule_next_arrival(0.0);

    auto create_session = [&]() -> int {
        int sid = static_cast<int>(sessions.size());
        SessionState s;
        s.id = sid;
        s.turn_cur = 0;
        if (workload_mode == 0) {
            // Homogeneous long multi-turn agents (5 turns, starting at 70 blocks + 6 per turn -> 70..94 blocks)
            s.turns_total = 5;
            s.base_len = 70;
            s.delta_len = 6;
        } else {
            // Heterogeneous: 45% single-turn short/medium queries (10..40 blks),
            // 35% short multi-turn (12..25 blks, 4 turns),
            // 20% heavy long-context agents (70..110 blks, 6 turns)
            double u = uni(rng);
            if (u < 0.45) {
                s.turns_total = 1;
                s.base_len = 10 + static_cast<int>(uni(rng) * 35);
                s.delta_len = 0;
            } else if (u < 0.80) {
                s.turns_total = 4;
                s.base_len = 12 + static_cast<int>(uni(rng) * 14);
                s.delta_len = 4;
            } else {
                s.turns_total = 6;
                s.base_len = 70 + static_cast<int>(uni(rng) * 40);
                s.delta_len = 6;
            }
        }
        int prev = -1;
        for (int i = 0; i < s.base_len; ++i) {
            int nid = new_node(prev, i);
            s.blocks.push_back(nid);
            prev = nid;
        }
        sessions.push_back(std::move(s));
        return sid;
    };

    double pre_tot_c = 0, pre_sav_c = 0;
    double post_tot_c = 0, post_sav_c = 0;
    std::vector<double> post_ttfts;
    double max_q = 0.0;
    int active_sessions = 0;
    double conc_integral = 0.0, last_conc_t = T_POST_MEAS;

    auto start_prefill = [&](double now, int sid, double arr_t) {
        auto& s = sessions[sid];
        const auto& blks = s.blocks;
        int L = static_cast<int>(blks.size());

        // Phase 1: Match
        double rt = 0, rs = 0;
        int hits = 0;
        if (!is_gap) {
            int phit = 0;
            while (phit < L && resident[blks[phit]]) phit++;
            hits = phit;
            for (int i = 0; i < L; ++i) {
                double c = A + B * i;
                rt += c;
                if (i < phit) rs += c;
            }
        } else {
            for (int i = 0; i < L; ++i) {
                double c = A + B * i;
                rt += c;
                if (resident[blks[i]]) { hits++; rs += c; }
            }
        }
        double rrec = rt - rs;
        if (now >= 10.0 && now < T_BURST_START) { pre_tot_c += rt; pre_sav_c += rs; }
        if (now >= T_POST_MEAS) { post_tot_c += rt; post_sav_c += rs; }

        // Pin arriving request blocks
        for (int u : blks) pin_cnt[u]++;
        int missing = L - hits;
        int needed = (occupied + missing) - C;

        // Phase 2: Evict
        if (needed > 0) {
            if (!is_gap) {
                if (pol == CLPolicy::RADIX_RR) {
                    std::vector<std::pair<int, uint32_t>> def;
                    while (needed > 0 && !rr_q.empty()) {
                        auto [u, g] = rr_q.front(); rr_q.pop_front();
                        if (g != gen[u] || !resident[u] || res_children[u] != 0) continue;
                        if (pin_cnt[u] > 0) { def.emplace_back(u, g); continue; }
                        // Evict 2-block tail chunk per RR turn (matches RR-Evict fine-grained chunk!)
                        int cur = u, taken = 0;
                        while (needed > 0 && taken < 2 && cur != -1 &&
                               resident[cur] && res_children[cur] == 0 && pin_cnt[cur] == 0) {
                            resident[cur] = 0; gen[cur]++; occupied--; needed--; taken++;
                            int p = parent[cur];
                            if (p != -1 && resident[p]) res_children[p]--;
                            cur = p;
                        }
                        if (cur != -1 && resident[cur] && res_children[cur] == 0) push_leaf(cur);
                    }
                    for (auto& it : def)
                        if (it.second == gen[it.first] && resident[it.first] && res_children[it.first] == 0)
                            rr_q.push_front(it);
                } else {
                    std::vector<HeapNode> def;
                    while (needed > 0 && !heap.empty()) {
                        auto top = heap.top(); heap.pop();
                        int u = top.blk;
                        if (top.gen != gen[u] || !resident[u] || res_children[u] != 0) continue;
                        if (pin_cnt[u] > 0) { def.push_back(top); continue; }
                        if (pol == CLPolicy::RADIX_APL) {
                            if (key[u] > L_clock) L_clock = key[u];
                            double reused = (hit_cnt[u] >= 1) ? 1.0 : 0.0;
                            if (started_unv[u]) p_new = (1.0 - eta) * p_new + eta * reused;
                            else p_ver = (1.0 - eta) * p_ver + eta * reused;
                            ghost_add(u);
                        }
                        resident[u] = 0; gen[u]++; occupied--; needed--;
                        int p = parent[u];
                        if (p != -1 && resident[p]) {
                            res_children[p]--;
                            if (res_children[p] == 0) push_leaf(p);
                        }
                    }
                    for (auto& it : def)
                        if (it.gen == gen[it.blk] && resident[it.blk] && res_children[it.blk] == 0)
                            heap.push(it);
                }
            } else {
                // Gap-Tolerant sampling eviction (S64)
                while (needed > 0 && !active.empty()) {
                    int sz = static_cast<int>(active.size());
                    int best_u = -1; double best_sc = -1e30;
                    for (int k = 0; k < 64; ++k) {
                        int cand = active[pol_rng() % sz];
                        if (pin_cnt[cand] > 0) continue;
                        double sc = 0.0;
                        if (pol == CLPolicy::GAP_RANDCOMP) {
                            double age = static_cast<double>(std::max<uint64_t>(1, aclk - last_acc[cand]));
                            sc = age / (A + B * depth[cand]);
                        } else {
                            sc = -key[cand];
                        }
                        if (sc > best_sc) { best_sc = sc; best_u = cand; }
                    }
                    if (best_u == -1) {
                        for (int cand : active) if (pin_cnt[cand] == 0) { best_u = cand; break; }
                    }
                    if (best_u == -1) break;
                    if (pol == CLPolicy::GAP_APL) {
                        if (key[best_u] > L_clock) L_clock = key[best_u];
                        double reused = (hit_cnt[best_u] >= 1) ? 1.0 : 0.0;
                        if (started_unv[best_u]) p_new = (1.0 - eta) * p_new + eta * reused;
                        else p_ver = (1.0 - eta) * p_ver + eta * reused;
                        ghost_add(best_u);
                    }
                    act_rem(best_u); resident[best_u] = 0; occupied--; needed--;
                }
            }
        }

        // Phase 3: Insert & touch
        aclk++;
        double r_hat = std::clamp(p_new / std::max(0.05, p_ver), r_min, 1.0);
        // Key Structural Insight: if this request already hit existing prefix blocks (hits >= 4),
        // it is an active multi-turn continuation -> newly appended suffix inherits verified status!
        bool active_continuation = (hits >= 4);
        for (int i = 0; i < L; ++i) {
            int u = blks[i];
            bool was_res = resident[u];
            bool in_gh = (!was_res && (pol == CLPolicy::RADIX_APL || pol == CLPolicy::GAP_APL) && ghost_set.count(u));
            if (in_gh) p_new = (1.0 - eta) * p_new + eta * 1.0;
            if (!was_res) {
                resident[u] = 1; res_children[u] = 0; hit_cnt[u] = 0;
                started_unv[u] = (in_gh || active_continuation) ? 0 : 1;
                occupied++;
                if (is_gap) act_add(u);
                else {
                    int p = parent[u];
                    if (p != -1 && resident[p]) { res_children[p]++; gen[p]++; }
                }
            } else {
                if (hit_cnt[u] < 65000) hit_cnt[u]++;
            }
            last_acc[u] = aclk;
            if (pol == CLPolicy::RADIX_APL || pol == CLPolicy::GAP_APL) {
                double c = A + B * i;
                bool ver = was_res || in_gh || active_continuation;
                double mult = ver ? (1.0 + 0.2 * std::log1p(hit_cnt[u])) : r_hat;
                key[u] = L_clock + mult * c;
            }
        }
        if (!is_gap) {
            int leaf = blks[L - 1];
            if (res_children[leaf] == 0) push_leaf(leaf);
        }

        // Service time = recompute_flops / gpu_rate + small base decode overhead
        double svc = rrec / gpu_rate + 0.02;
        gpu_busy = true;
        gpu_cur_start = now;
        gpu_cur_sid = sid;
        gpu_cur_arr = arr_t;
        evq.push({now + svc, 2, sid});
    };

    while (!evq.empty()) {
        Event ev = evq.top(); evq.pop();
        if (ev.time > T_END) break;
        if (ev.time >= T_POST_MEAS) {
            conc_integral += active_sessions * (ev.time - last_conc_t);
            last_conc_t = ev.time;
        }
        if (ev.type == 0) {
            // New session arrives
            schedule_next_arrival(ev.time);
            int sid = create_session();
            active_sessions++;
            if (!gpu_busy) start_prefill(ev.time, sid, ev.time);
            else {
                gpu_wait_q.emplace_back(sid, ev.time);
                if (ev.time >= T_POST_MEAS && gpu_wait_q.size() > max_q) max_q = gpu_wait_q.size();
            }
        } else if (ev.type == 1) {
            // Existing session next turn arrives after think/tool time Z
            int sid = ev.sid;
            auto& s = sessions[sid];
            int prev = s.blocks.back();
            int cur_d = static_cast<int>(s.blocks.size());
            for (int k = 0; k < s.delta_len; ++k) {
                int nid = new_node(prev, cur_d + k);
                s.blocks.push_back(nid);
                prev = nid;
            }
            if (!gpu_busy) start_prefill(ev.time, sid, ev.time);
            else {
                gpu_wait_q.emplace_back(sid, ev.time);
                if (ev.time >= T_POST_MEAS && gpu_wait_q.size() > max_q) max_q = gpu_wait_q.size();
            }
        } else {
            // Prefill completion
            int sid = ev.sid;
            auto& s = sessions[sid];
            for (int u : s.blocks) pin_cnt[u]--;
            double ttft = ev.time - gpu_cur_arr;
            if (ev.time >= T_POST_MEAS) post_ttfts.push_back(ttft);

            s.turn_cur++;
            if (s.turn_cur < s.turns_total) {
                double think = Z_think * (0.5 + uni(rng)); // Uniform[0.5Z, 1.5Z]
                evq.push({ev.time + think, 1, sid});
            } else {
                active_sessions--;
            }

            gpu_busy = false;
            if (!gpu_wait_q.empty()) {
                auto [nsid, narr] = gpu_wait_q.front();
                gpu_wait_q.pop_front();
                start_prefill(ev.time, nsid, narr);
            }
        }
    }

    double mean_ttft = 0.0, p99_ttft = 0.0;
    if (!post_ttfts.empty()) {
        mean_ttft = std::accumulate(post_ttfts.begin(), post_ttfts.end(), 0.0) / post_ttfts.size();
        std::sort(post_ttfts.begin(), post_ttfts.end());
        p99_ttft = post_ttfts[std::min(post_ttfts.size() - 1, static_cast<size_t>(0.99 * (post_ttfts.size() - 1)))];
    }
    double pre_csr = pre_sav_c / std::max(1.0, pre_tot_c) * 100.0;
    double post_csr = post_sav_c / std::max(1.0, post_tot_c) * 100.0;
    bool collapsed = (p99_ttft > 5.0 || max_q > 50);

    return {workload_mode == 0 ? "Homogeneous-Agents" : "Heterogeneous-Skew",
            cl_name(pol), lambda, pre_csr, post_csr, mean_ttft, p99_ttft, max_q,
            conc_integral / std::max(1.0, T_END - T_POST_MEAS), collapsed};
}

int main() {
    const int C = 1200;
    const double A = 5.0, B = 1.0, GPU_RATE = 60000.0, Z_THINK = 2.5;
    const int N_SEEDS = 20;

    std::vector<CLPolicy> pols = {
        CLPolicy::RADIX_LRU, CLPolicy::RADIX_RR, CLPolicy::RADIX_APL,
        CLPolicy::GAP_RANDCOMP, CLPolicy::GAP_APL
    };

    struct Job { int w; CLPolicy p; double lam; int seed_idx; bool burst; };
    std::vector<Job> jobs;
    std::vector<double> lams_hom = {0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8};
    std::vector<double> lams_het = {2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0};
    for (bool b : {true, false}) {
        for (double l : lams_hom) for (auto p : pols) for (int s = 0; s < N_SEEDS; ++s) jobs.push_back({0, p, l, s, b});
        for (double l : lams_het) for (auto p : pols) for (int s = 0; s < N_SEEDS; ++s) jobs.push_back({1, p, l, s, b});
    }

    std::vector<SimMetrics> res(jobs.size());
    double t0 = omp_get_wtime();
    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < jobs.size(); ++i) {
        res[i] = run_closed_loop(jobs[i].w, jobs[i].p, jobs[i].lam, C, A, B, GPU_RATE, Z_THINK,
                                 1007ULL + jobs[i].seed_idx * 97ULL, jobs[i].burst);
    }
    std::cerr << "Closed-loop burst+noburst sweep (" << jobs.size() << " runs) finished in "
              << std::fixed << std::setprecision(1) << (omp_get_wtime() - t0) << "s\n";

    std::ofstream fout("results/closed_loop_v2_summary.csv");
    fout << "burst,workload,lambda,policy,collapse_count,n_seeds,collapse_prob,mean_pre_csr,mean_post_csr,mean_ttft,mean_p99_ttft,median_p99_ttft,mean_max_q\n";
    std::ofstream fpair("results/closed_loop_paired_seeds.csv");
    fpair << "burst,workload,lambda,seed_idx,policy,collapsed,post_csr,mean_ttft,p99_ttft,max_q\n";

    for (size_t i = 0; i < jobs.size(); ++i) {
        if ((jobs[i].w == 0 && (std::abs(jobs[i].lam - 1.2) < 1e-6 || std::abs(jobs[i].lam - 2.2) < 1e-6)) ||
            (jobs[i].w == 1 && std::abs(jobs[i].lam - 4.5) < 1e-6)) {
            fpair << (jobs[i].burst ? "burst" : "noburst") << "," << res[i].workload << ","
                  << jobs[i].lam << "," << jobs[i].seed_idx << "," << res[i].policy << ","
                  << (res[i].collapsed ? 1 : 0) << "," << res[i].post_csr << ","
                  << res[i].post_mean_ttft << "," << res[i].post_p99_ttft << "," << res[i].max_queue_len << "\n";
        }
    }

    auto summarize = [&](bool b, int w, const std::vector<double>& lams) {
        std::string wname = (w == 0) ? "Homogeneous-Agents" : "Heterogeneous-Skew";
        std::string bname = b ? "burst" : "noburst";
        for (double l : lams) {
            for (auto p : pols) {
                std::string pn = cl_name(p);
                int coll = 0, cnt = 0;
                double pre = 0, post = 0, mtt = 0, p99 = 0, mq = 0;
                std::vector<double> p99s;
                for (size_t i = 0; i < jobs.size(); ++i) {
                    if (jobs[i].burst == b && jobs[i].w == w && jobs[i].p == p && std::abs(jobs[i].lam - l) < 1e-6) {
                        if (res[i].collapsed) coll++;
                        pre += res[i].pre_csr; post += res[i].post_csr;
                        mtt += res[i].post_mean_ttft; p99 += res[i].post_p99_ttft;
                        mq += res[i].max_queue_len;
                        p99s.push_back(res[i].post_p99_ttft);
                        cnt++;
                    }
                }
                std::sort(p99s.begin(), p99s.end());
                double med_p99 = p99s[p99s.size() / 2];
                fout << bname << "," << wname << "," << l << "," << pn << ","
                     << coll << "," << cnt << "," << (double(coll)/cnt) << ","
                     << (pre/cnt) << "," << (post/cnt) << ","
                     << (mtt/cnt) << "," << (p99/cnt) << "," << med_p99 << "," << (mq/cnt) << "\n";
            }
        }
    };
    for (bool b : {true, false}) { summarize(b, 0, lams_hom); summarize(b, 1, lams_het); }
    return 0;
}
