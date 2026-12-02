#include <algorithm>
#include <cassert>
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
// True Common-Random-Numbers (CRN) Closed-Loop Agentic Serving Simulator
// Guarantees BIT-FOR-BIT IDENTICAL exogenous arrival timestamps, session
// types/lengths, and inter-turn think times across all policies per seed:
//   1. Exact piecewise-constant non-homogeneous Poisson process (NHPP) for
//      session arrivals switching rate cleanly at T_BURST_START & T_BURST_END.
//   2. Entire session trace (arrival_time, turns_total, base_len, delta_len,
//      per-turn think_times[]) is pre-generated ONCE per (workload, lambda,
//      seed, burst) BEFORE invoking any cache policy.
//   3. Uses exact Algorithm 1 APL credit/EWMA/ghost rules (eta=1/2048,
//      r_min=0.08, M_max=2.0, mult=min(2.0, 1+0.2*ln(1+hits))) with decoupled
//      policy RNG (S=128 sampling in Gap-Tolerant, exact leaf heap in Radix).
// ============================================================================

struct PreGenSession {
    double arrival_time;
    int turns_total;
    int base_len;
    int delta_len;
    std::vector<double> thinks; // size = turns_total - 1
};

struct SessionState {
    int id;
    int turns_total;
    int turn_cur;
    int delta_len;
    std::vector<int> blocks;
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
    double post_turn_rate; // measured turns/s completed in [T_POST_MEAS, T_END]
    double max_queue_len;
    double avg_concurrency_post;
    bool collapsed;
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

constexpr double T_BURST_START = 40.0;
constexpr double T_BURST_END   = 55.0;
constexpr double T_POST_MEAS   = 80.0;
constexpr double T_END         = 140.0;

// Exact piecewise-constant NHPP + pre-generated session specs & think times
std::vector<PreGenSession> generate_trace(int workload_mode, double lambda,
                                          double Z_think, uint64_t seed,
                                          bool enable_burst) {
    std::mt19937_64 arr_rng(seed);
    std::mt19937_64 spec_rng(seed ^ 0xa5a5a5a55a5a5a5aULL);
    std::mt19937_64 think_rng(seed ^ 0x3c6ef372fe94f82bULL);
    std::exponential_distribution<double> exp1(1.0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    std::vector<std::pair<double, double>> segs;
    if (enable_burst) {
        segs = {{T_BURST_START, lambda}, {T_BURST_END, lambda * 2.0}, {T_END, lambda}};
    } else {
        segs = {{T_END, lambda}};
    }

    // Exact NHPP by memorylessness: advance piecewise across rate boundaries
    std::vector<double> arr_times;
    double t = 0.0;
    size_t si = 0;
    while (si < segs.size() && t < T_END) {
        double seg_end = segs[si].first;
        double rate = segs[si].second;
        double dt = exp1(arr_rng) / std::max(1e-9, rate);
        if (t + dt < seg_end) {
            t += dt;
            arr_times.push_back(t);
        } else {
            t = seg_end;
            si++;
        }
    }

    std::vector<PreGenSession> trace;
    trace.reserve(arr_times.size());
    for (double at : arr_times) {
        PreGenSession s;
        s.arrival_time = at;
        if (workload_mode == 0) {
            s.turns_total = 5;
            s.base_len = 70;
            s.delta_len = 6;
        } else {
            double u = uni(spec_rng);
            if (u < 0.45) {
                s.turns_total = 1;
                s.base_len = 10 + static_cast<int>(uni(spec_rng) * 35);
                s.delta_len = 0;
            } else if (u < 0.80) {
                s.turns_total = 4;
                s.base_len = 12 + static_cast<int>(uni(spec_rng) * 14);
                s.delta_len = 4;
            } else {
                s.turns_total = 6;
                s.base_len = 70 + static_cast<int>(uni(spec_rng) * 40);
                s.delta_len = 6;
            }
        }
        s.thinks.resize(std::max(0, s.turns_total - 1));
        for (int k = 0; k < s.turns_total - 1; ++k) {
            s.thinks[k] = Z_think * (0.5 + uni(think_rng));
        }
        trace.push_back(std::move(s));
    }
    return trace;
}

SimMetrics run_closed_loop(int workload_mode, CLPolicy pol, double lambda, int C,
                           double A, double B, double gpu_rate,
                           const std::vector<PreGenSession>& trace,
                           uint64_t seed) {
    std::mt19937_64 pol_rng(seed ^ 0x9e3779b97f4a7c15ULL);

    std::vector<int> parent, depth, res_children, pin_cnt;
    std::vector<uint8_t> resident, started_unv;
    std::vector<uint64_t> last_acc;
    std::vector<double> key;
    std::vector<uint32_t> gen;
    std::vector<uint16_t> hit_cnt;
    std::deque<int> ghost_q;
    std::unordered_map<int, int> ghost_set;

    auto new_node = [&](int p, int d) -> int {
        int id = static_cast<int>(parent.size());
        parent.push_back(p); depth.push_back(d);
        resident.push_back(0); res_children.push_back(0);
        last_acc.push_back(0); key.push_back(0.0);
        gen.push_back(0); hit_cnt.push_back(0);
        started_unv.push_back(1); pin_cnt.push_back(0);
        return id;
    };

    auto ghost_add = [&](int u) {
        if (ghost_set.count(u)) return;
        if (static_cast<int>(ghost_q.size()) >= C) {
            int old = ghost_q.front(); ghost_q.pop_front();
            ghost_set.erase(old);
        }
        ghost_q.push_back(u);
        ghost_set[u] = 1;
    };

    std::priority_queue<HeapNode, std::vector<HeapNode>, std::greater<HeapNode>> heap;
    std::deque<std::pair<int, uint32_t>> rr_q;
    std::vector<int> active;
    std::unordered_map<int, int> act_pos;
    auto act_add = [&](int u) { act_pos[u] = static_cast<int>(active.size()); active.push_back(u); };
    auto act_rem = [&](int u) {
        int pos = act_pos[u], last = active.back();
        active[pos] = last; act_pos[last] = pos;
        active.pop_back(); act_pos.erase(u);
    };

    bool is_gap = (pol == CLPolicy::GAP_RANDCOMP || pol == CLPolicy::GAP_APL);
    bool is_apl = (pol == CLPolicy::RADIX_APL || pol == CLPolicy::GAP_APL);
    int occupied = 0;
    uint64_t aclk = 0;
    double L_clock = 0.0;
    // Exact Algorithm 1 fixed defaults!
    double p_new = 0.5, p_ver = 0.9;
    const double eta = 1.0 / 2048.0, r_min = 0.08, M_max = 2.0;

    auto push_leaf = [&](int u) {
        if (!resident[u] || res_children[u] != 0) return;
        gen[u]++;
        if (pol == CLPolicy::RADIX_RR) rr_q.emplace_back(u, gen[u]);
        else if (pol == CLPolicy::RADIX_LRU) heap.push({static_cast<double>(last_acc[u]), last_acc[u], u, gen[u]});
        else if (pol == CLPolicy::RADIX_APL) heap.push({key[u], last_acc[u], u, gen[u]});
    };

    std::vector<SessionState> sessions(trace.size());
    std::priority_queue<Event, std::vector<Event>, std::greater<Event>> evq;
    std::deque<std::pair<int, double>> gpu_wait_q;
    bool gpu_busy = false;
    double gpu_cur_arr = 0.0;

    // Schedule ALL pre-generated session arrivals directly!
    for (size_t sid = 0; sid < trace.size(); ++sid) {
        evq.push({trace[sid].arrival_time, 0, static_cast<int>(sid)});
    }

    double pre_tot_c = 0, pre_sav_c = 0;
    double post_tot_c = 0, post_sav_c = 0;
    std::vector<double> post_ttfts;
    int post_completed_turns = 0;
    double max_q = 0.0;
    int active_sessions = 0;
    double conc_integral = 0.0, last_conc_t = T_POST_MEAS;

    auto start_prefill = [&](double now, int sid, double arr_t) {
        auto& s = sessions[sid];
        const auto& blks = s.blocks;
        int L = static_cast<int>(blks.size());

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

        for (int u : blks) pin_cnt[u]++;
        int missing = L - hits;
        int needed = (occupied + missing) - C;

        if (needed > 0) {
            if (!is_gap) {
                if (pol == CLPolicy::RADIX_RR) {
                    std::vector<std::pair<int, uint32_t>> def;
                    while (needed > 0 && !rr_q.empty()) {
                        auto [u, g] = rr_q.front(); rr_q.pop_front();
                        if (g != gen[u] || !resident[u] || res_children[u] != 0) continue;
                        if (pin_cnt[u] > 0) { def.emplace_back(u, g); continue; }
                        int chunk = std::min(needed, 16);
                        int cur = u;
                        for (int st = 0; st < chunk && cur != -1; ++st) {
                            if (!resident[cur] || res_children[cur] != 0 || pin_cnt[cur] > 0) break;
                            resident[cur] = 0; gen[cur]++; occupied--; needed--;
                            int p = parent[cur];
                            if (p != -1 && resident[p]) {
                                res_children[p]--;
                                cur = (res_children[p] == 0) ? p : -1;
                            } else cur = -1;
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
                // Gap-Tolerant O(1) sampling (S=128, exact Algorithm 1!)
                while (needed > 0 && !active.empty()) {
                    int sz = static_cast<int>(active.size());
                    int draws = std::min(sz, 128);
                    int best_u = -1; double best_sc = -1e30;
                    for (int k = 0; k < draws; ++k) {
                        int cand = active[pol_rng() % sz];
                        if (pin_cnt[cand] > 0) continue;
                        double sc = (pol == CLPolicy::GAP_RANDCOMP)
                                        ? static_cast<double>(std::max<uint64_t>(1, aclk - last_acc[cand])) / (A + B * depth[cand])
                                        : -key[cand];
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

        // Phase 3: Exact Algorithm 1 insertion/touch (no extra heuristics!)
        aclk++;
        double r_hat = std::clamp(p_new / std::max(0.05, p_ver), r_min, 1.0);
        for (int step = 0; step < L; ++step) {
            int i = is_gap ? (L - 1 - step) : step;
            int u = blks[i];
            bool was_res = resident[u];
            bool in_gh = (!was_res && is_apl && ghost_set.count(u));
            if (in_gh) p_new = (1.0 - eta) * p_new + eta * 1.0;
            if (!was_res) {
                resident[u] = 1; res_children[u] = 0; hit_cnt[u] = 0;
                started_unv[u] = in_gh ? 0 : 1;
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
            if (is_apl) {
                double c = A + B * i;
                bool ver = was_res || in_gh;
                double mult = ver ? std::min(M_max, 1.0 + 0.2 * std::log1p(hit_cnt[u])) : r_hat;
                key[u] = L_clock + mult * c;
            }
        }
        if (!is_gap) {
            int leaf = blks[L - 1];
            if (res_children[leaf] == 0) push_leaf(leaf);
        }

        double svc = rrec / gpu_rate + 0.02;
        gpu_busy = true;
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
            int sid = ev.sid;
            const auto& spec = trace[sid];
            auto& s = sessions[sid];
            s.id = sid; s.turns_total = spec.turns_total; s.turn_cur = 0; s.delta_len = spec.delta_len;
            s.blocks.reserve(spec.base_len + spec.turns_total * spec.delta_len);
            int prev = -1;
            for (int i = 0; i < spec.base_len; ++i) {
                int nid = new_node(prev, i);
                s.blocks.push_back(nid);
                prev = nid;
            }
            active_sessions++;
            if (!gpu_busy) start_prefill(ev.time, sid, ev.time);
            else {
                gpu_wait_q.emplace_back(sid, ev.time);
                if (ev.time >= T_POST_MEAS && gpu_wait_q.size() > max_q) max_q = gpu_wait_q.size();
            }
        } else if (ev.type == 1) {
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
            int sid = ev.sid;
            auto& s = sessions[sid];
            for (int u : s.blocks) pin_cnt[u]--;
            double ttft = ev.time - gpu_cur_arr;
            if (ev.time >= T_POST_MEAS) {
                post_ttfts.push_back(ttft);
                post_completed_turns++;
            }
            int completed_idx = s.turn_cur;
            s.turn_cur++;
            if (s.turn_cur < s.turns_total) {
                double think = trace[sid].thinks[completed_idx];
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
            cl_name(pol), lambda, pre_csr, post_csr, mean_ttft, p99_ttft,
            post_completed_turns / (T_END - T_POST_MEAS), max_q,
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

    struct TraceKey { int w; double lam; int seed_idx; bool burst; };
    std::vector<TraceKey> tkeys;
    std::vector<double> lams_hom = {0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8};
    std::vector<double> lams_het = {2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0};
    for (bool b : {true, false}) {
        for (double l : lams_hom) for (int s = 0; s < N_SEEDS; ++s) tkeys.push_back({0, l, s, b});
        for (double l : lams_het) for (int s = 0; s < N_SEEDS; ++s) tkeys.push_back({1, l, s, b});
    }

    // Pre-generate EVERY exogenous trace ONCE -> mathematically guaranteed identical across all 5 policies!
    std::vector<std::vector<PreGenSession>> traces(tkeys.size());
    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < tkeys.size(); ++i) {
        traces[i] = generate_trace(tkeys[i].w, tkeys[i].lam, Z_THINK, 1007ULL + tkeys[i].seed_idx * 97ULL, tkeys[i].burst);
    }

    struct Job { size_t tidx; CLPolicy p; };
    std::vector<Job> jobs;
    jobs.reserve(tkeys.size() * pols.size());
    for (size_t i = 0; i < tkeys.size(); ++i)
        for (auto p : pols) jobs.push_back({i, p});

    std::vector<SimMetrics> res(jobs.size());
    double t0 = omp_get_wtime();
    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < jobs.size(); ++i) {
        const auto& tk = tkeys[jobs[i].tidx];
        res[i] = run_closed_loop(tk.w, jobs[i].p, tk.lam, C, A, B, GPU_RATE, traces[jobs[i].tidx],
                                 1007ULL + tk.seed_idx * 97ULL);
    }
    std::cerr << "True-CRN closed-loop sweep (" << jobs.size() << " runs) finished in "
              << std::fixed << std::setprecision(1) << (omp_get_wtime() - t0) << "s\n";

    std::ofstream fout("results/closed_loop_v2_summary.csv");
    fout << "burst,workload,lambda,policy,collapse_count,n_seeds,collapse_prob,mean_pre_csr,mean_post_csr,mean_ttft,mean_p99_ttft,median_p99_ttft,mean_turn_rate,mean_max_q\n";
    std::ofstream fpair("results/closed_loop_paired_seeds.csv");
    fpair << "burst,workload,lambda,seed_idx,policy,collapsed,post_csr,mean_ttft,p99_ttft,turn_rate,max_q\n";

    for (size_t i = 0; i < jobs.size(); ++i) {
        const auto& tk = tkeys[jobs[i].tidx];
        if ((tk.w == 0 && (std::abs(tk.lam - 1.2) < 1e-6 || std::abs(tk.lam - 1.6) < 1e-6 || std::abs(tk.lam - 2.2) < 1e-6)) ||
            (tk.w == 1 && std::abs(tk.lam - 4.5) < 1e-6)) {
            fpair << (tk.burst ? "burst" : "noburst") << "," << res[i].workload << ","
                  << tk.lam << "," << tk.seed_idx << "," << res[i].policy << ","
                  << (res[i].collapsed ? 1 : 0) << "," << res[i].post_csr << ","
                  << res[i].post_mean_ttft << "," << res[i].post_p99_ttft << ","
                  << res[i].post_turn_rate << "," << res[i].max_queue_len << "\n";
        }
    }

    auto summarize = [&](bool b, int w, const std::vector<double>& lams) {
        std::string wname = (w == 0) ? "Homogeneous-Agents" : "Heterogeneous-Skew";
        std::string bname = b ? "burst" : "noburst";
        for (double l : lams) {
            for (auto p : pols) {
                std::string pn = cl_name(p);
                int coll = 0, cnt = 0;
                double pre = 0, post = 0, mtt = 0, p99 = 0, tr = 0, mq = 0;
                std::vector<double> p99s;
                for (size_t i = 0; i < jobs.size(); ++i) {
                    const auto& tk = tkeys[jobs[i].tidx];
                    if (tk.burst == b && tk.w == w && jobs[i].p == p && std::abs(tk.lam - l) < 1e-6) {
                        if (res[i].collapsed) coll++;
                        pre += res[i].pre_csr; post += res[i].post_csr;
                        mtt += res[i].post_mean_ttft; p99 += res[i].post_p99_ttft;
                        tr += res[i].post_turn_rate; mq += res[i].max_queue_len;
                        p99s.push_back(res[i].post_p99_ttft);
                        cnt++;
                    }
                }
                std::sort(p99s.begin(), p99s.end());
                double med_p99 = p99s[p99s.size() / 2];
                fout << bname << "," << wname << "," << l << "," << pn << ","
                     << coll << "," << cnt << "," << (double(coll)/cnt) << ","
                     << (pre/cnt) << "," << (post/cnt) << ","
                     << (mtt/cnt) << "," << (p99/cnt) << "," << med_p99 << ","
                     << (tr/cnt) << "," << (mq/cnt) << "\n";
            }
        }
    };
    for (bool b : {true, false}) { summarize(b, 0, lams_hom); summarize(b, 1, lams_het); }
    return 0;
}
