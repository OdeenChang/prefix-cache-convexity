#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <queue>
#include <vector>

// Exact verification of the Shared-System-Prompt Branching Tree Theorem 3A construction:
// Cache k = 2d. Shared root chain R = (0..d-1) of length d.
// m = d - 1 distinct deep leaves h_1..h_m attached to r_{d-1} (each at depth d, cost A + B*d).
// 2 shallow depth-0 blocks a, b (cost A each).
// Each phase: request b (or a), then (R, h_1), (R, h_2), ..., (R, h_m).
// OPT_PC keeps R + h_1..h_m forever and swaps a <-> b in 1 slot -> EXACT OPT = A per phase!
// Radix-LRU misses on b AND all m deep leaves -> EXACT cost = A + m*(A + B*d)!
// Ratio = d + (B/A)*d*(d-1) = k/2 + (B/4A)*k*(k-2) = Omega(k + (B/A)*k^2)!

struct HeapItem {
    double prio; uint64_t tie; int u; uint32_t gen;
    bool operator>(const HeapItem& o) const { return prio != o.prio ? prio > o.prio : tie > o.tie; }
};

double sim(int k, double A, double B, int mode, int n_phases) {
    // mode: 0=Radix-LRU, 1=Radix-RR, 2=Gap-S3FIFO, 3=Gap-SIEVE, 4=Radix-Landlord, 5=Gap-Landlord, 6=Gap-APL
    int d = k / 2;
    int m = d - 1;
    // Node IDs: 0..d-1 = R, d..d+m-1 = h_0..h_{m-1}, d+m = a, d+m+1 = b
    int id_a = d + m, id_b = d + m + 1;
    int N = d + m + 2;
    std::vector<int> parent(N, -1), depth(N, 0);
    for (int i = 0; i < d; ++i) { parent[i] = i - 1; depth[i] = i; }
    for (int j = 0; j < m; ++j) { parent[d + j] = d - 1; depth[d + j] = d; }
    parent[id_a] = -1; depth[id_a] = 0;
    parent[id_b] = -1; depth[id_b] = 0;

    std::vector<std::vector<int>> reqs;
    std::vector<int> R(d); std::iota(R.begin(), R.end(), 0);
    auto make_h = [&](int j) { auto v = R; v.push_back(d + j); return v; };
    // Warmup: h_0..h_{m-1}, then a
    for (int j = 0; j < m; ++j) reqs.push_back(make_h(j));
    reqs.push_back({id_a});
    int warmup = static_cast<int>(reqs.size());

    for (int ph = 0; ph < n_phases; ++ph) {
        int cur_s = (ph % 2 == 0) ? id_b : id_a;
        reqs.push_back({cur_s});
        for (int j = 0; j < m; ++j) reqs.push_back(make_h(j));
        reqs.push_back({cur_s}); // Hit for BOTH OPT & LRU; restores exact invariant!
    }

    std::vector<uint8_t> res(N, 0), vis(N, 0), unv(N, 1), in_gh(N, 0), s3_loc(N, 0), s3_f(N, 0);
    std::vector<int> rch(N, 0), pin(N, -1);
    std::vector<uint64_t> lacc(N, 0);
    std::vector<double> key(N, 0.0);
    std::vector<uint32_t> gen(N, 0);
    std::vector<uint16_t> hcnt(N, 0);
    std::deque<int> gh_q, s3_S, s3_M;
    std::vector<int> sv; int sv_h = 0;
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> hp;
    std::deque<std::pair<int, uint32_t>> rrq;

    bool is_radix = (mode == 0 || mode == 1 || mode == 4);
    int occ = 0; uint64_t aclk = 0; double L_clk = 0.0;
    double p_new = 0.5, p_ver = 0.9;
    const double eta = 1.0 / 2048.0, r_min = 0.08, M_max = 2.0;
    int S_cap = std::max(1, k / 10);

    auto gh_add = [&](int u) {
        if (in_gh[u]) return;
        if (static_cast<int>(gh_q.size()) >= k) { in_gh[gh_q.front()] = 0; gh_q.pop_front(); }
        gh_q.push_back(u); in_gh[u] = 1;
    };
    auto push_leaf = [&](int u) {
        if (!res[u] || rch[u] != 0) return;
        gen[u]++;
        if (mode == 1) rrq.emplace_back(u, gen[u]);
        else hp.push({mode == 0 ? static_cast<double>(lacc[u]) : key[u], lacc[u], u, gen[u]});
    };

    double tot_cost = 0.0;
    for (int ri = 0; ri < static_cast<int>(reqs.size()); ++ri) {
        const auto& blks = reqs[ri];
        int L = static_cast<int>(blks.size());
        double rt = 0, rs = 0; int hits = 0;
        if (is_radix) {
            int ph = 0; while (ph < L && res[blks[ph]]) ph++;
            hits = ph;
            for (int i = 0; i < L; ++i) { double c = A + B * i; rt += c; if (i < ph) rs += c; }
        } else {
            for (int i = 0; i < L; ++i) { double c = A + B * i; rt += c; if (res[blks[i]]) { hits++; rs += c; } }
        }
        if (ri >= warmup) tot_cost += (rt - rs);
        for (int u : blks) pin[u] = ri;
        int need = (occ + (L - hits)) - k;
        if (need > 0) {
            if (is_radix) {
                if (mode == 1) {
                    std::vector<std::pair<int, uint32_t>> def;
                    while (need > 0 && !rrq.empty()) {
                        auto [u, g] = rrq.front(); rrq.pop_front();
                        if (g != gen[u] || !res[u] || rch[u] != 0) continue;
                        if (pin[u] == ri) { def.emplace_back(u, g); continue; }
                        res[u] = 0; gen[u]++; occ--; need--;
                        int p = parent[u]; if (p != -1 && res[p]) { rch[p]--; if (rch[p] == 0) push_leaf(p); }
                    }
                    for (auto& it : def) if (it.second == gen[it.first] && res[it.first] && rch[it.first] == 0) rrq.push_front(it);
                } else {
                    std::vector<HeapItem> def;
                    while (need > 0 && !hp.empty()) {
                        auto top = hp.top(); hp.pop(); int u = top.u;
                        if (top.gen != gen[u] || !res[u] || rch[u] != 0) continue;
                        if (pin[u] == ri) { def.push_back(top); continue; }
                        if (mode == 4 && key[u] > L_clk) L_clk = key[u];
                        res[u] = 0; gen[u]++; occ--; need--;
                        int p = parent[u]; if (p != -1 && res[p]) { rch[p]--; if (rch[p] == 0) push_leaf(p); }
                    }
                    for (auto& it : def) if (it.gen == gen[it.u] && res[it.u] && rch[it.u] == 0) hp.push(it);
                }
            } else if (mode == 2) {
                while (need > 0) {
                    bool ev = false; int gd = 0;
                    while (!ev && !s3_S.empty() && (static_cast<int>(s3_S.size()) > S_cap || s3_M.empty()) && gd++ < k * 2) {
                        int u = s3_S.front(); s3_S.pop_front();
                        if (!res[u] || s3_loc[u] != 1) continue;
                        if (pin[u] == ri) { s3_S.push_back(u); continue; }
                        if (s3_f[u] > 0) { s3_f[u] = 0; s3_loc[u] = 2; s3_M.push_back(u); }
                        else { res[u] = 0; s3_loc[u] = 0; gh_add(u); occ--; need--; ev = true; }
                    }
                    gd = 0;
                    while (!ev && !s3_M.empty() && gd++ < k * 4) {
                        int u = s3_M.front(); s3_M.pop_front();
                        if (!res[u] || s3_loc[u] != 2) continue;
                        if (pin[u] == ri) { s3_M.push_back(u); continue; }
                        if (s3_f[u] > 0) { s3_f[u]--; s3_M.push_back(u); }
                        else { res[u] = 0; s3_loc[u] = 0; occ--; need--; ev = true; }
                    }
                    if (!ev) break;
                }
            } else if (mode == 3) {
                while (need > 0 && !sv.empty()) {
                    if (sv_h >= static_cast<int>(sv.size())) sv_h = 0;
                    int st = 0; bool ok = false;
                    while (st++ < static_cast<int>(sv.size()) * 3) {
                        int u = sv[sv_h];
                        if (pin[u] == ri) { sv_h = (sv_h + 1) % sv.size(); continue; }
                        if (vis[u]) { vis[u] = 0; sv_h = (sv_h + 1) % sv.size(); }
                        else { res[u] = 0; occ--; need--; sv.erase(sv.begin() + sv_h); if (sv_h >= static_cast<int>(sv.size())) sv_h = 0; ok = true; break; }
                    }
                    if (!ok) break;
                }
            } else {
                std::vector<HeapItem> def;
                while (need > 0 && !hp.empty()) {
                    auto top = hp.top(); hp.pop(); int u = top.u;
                    if (top.gen != gen[u] || !res[u]) continue;
                    if (pin[u] == ri) { def.push_back(top); continue; }
                    if (key[u] > L_clk) L_clk = key[u];
                    if (mode == 6) {
                        double rr = hcnt[u] >= 1 ? 1.0 : 0.0;
                        if (unv[u]) p_new = (1 - eta) * p_new + eta * rr;
                        else p_ver = (1 - eta) * p_ver + eta * rr;
                        gh_add(u);
                    }
                    res[u] = 0; gen[u]++; occ--; need--;
                }
                for (auto& it : def) if (it.gen == gen[it.u] && res[it.u]) hp.push(it);
            }
        }
        aclk++;
        double r_hat = std::clamp(p_new / std::max(0.05, p_ver), r_min, 1.0);
        for (int idx = 0; idx < L; ++idx) {
            int i = is_radix ? idx : (L - 1 - idx);
            int u = blks[i];
            bool was = res[u], ig = (!was && in_gh[u]);
            if (mode == 6 && ig) p_new = (1 - eta) * p_new + eta * 1.0;
            if (!was) {
                res[u] = 1; rch[u] = 0; hcnt[u] = 0; unv[u] = ig ? 0 : 1; occ++;
                if (is_radix) { int p = parent[u]; if (p != -1 && res[p]) { rch[p]++; gen[p]++; } }
                else if (mode == 2) { s3_f[u] = 0; if (ig) { s3_loc[u] = 2; s3_M.push_back(u); } else { s3_loc[u] = 1; s3_S.push_back(u); } }
                else if (mode == 3) { vis[u] = 0; sv.push_back(u); }
            } else {
                hcnt[u]++;
                if (mode == 2 && s3_f[u] < 3) s3_f[u]++;
                else if (mode == 3) vis[u] = 1;
            }
            lacc[u] = aclk;
            if (mode == 4 || mode == 5) {
                key[u] = L_clk + (A + B * i);
                if (!is_radix) { gen[u]++; hp.push({key[u], lacc[u], u, gen[u]}); }
            } else if (mode == 6) {
                double mult = (was || ig) ? std::min(M_max, 1.0 + 0.2 * std::log1p(hcnt[u])) : r_hat;
                key[u] = L_clk + mult * (A + B * i);
                gen[u]++; hp.push({key[u], lacc[u], u, gen[u]});
            }
        }
        if (is_radix && rch[blks[L - 1]] == 0) push_leaf(blks[L - 1]);
    }
    return tot_cost / (n_phases * A); // Divided by EXACT OPT_PC = n_phases * A!
}

int main() {
    std::cout << std::left << std::setw(5) << "k" << std::setw(6) << "B/A" << std::setw(10) << "ExactThm3A"
              << std::right << std::setw(11) << "Radix-LRU" << std::setw(11) << "Radix-RR"
              << std::setw(11) << "S3-FIFO" << std::setw(11) << "SIEVE"
              << std::setw(11) << "Radix-LL" << std::setw(11) << "Gap-LL" << std::setw(11) << "Gap-APL\n";
    for (int k : {32, 64, 128}) {
        for (double ba : {0.2, 1.0, 5.0}) {
            double th = k / 2.0 + (ba / 4.0) * k * (k - 2);
            std::cout << std::left << std::setw(5) << k << std::fixed << std::setprecision(1) << std::setw(6) << ba
                      << std::setw(10) << th;
            for (int m = 0; m < 7; ++m) {
                std::cout << std::right << std::fixed << std::setprecision(1) << std::setw(10) << sim(k, 1.0, ba, m, 40) << "x";
            }
            std::cout << "\n";
        }
    }
}
