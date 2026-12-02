#!/usr/bin/env python3
"""
Exact MILP Offline Solver v2 for Theorem 1 (Price of Prefix-Closure):
  1) 500 random prefix-tree unit-cost (beta=0) checks confirming OPT_PC == OPT_GT == Belady_Unit_PC.
  2) Uncapped Theorem 1 worst-case family (L in {4, 8, 12}, k = L+1) across beta/alpha.
  3) Real production multi-turn prefix-tree slices extracted from ALL FOUR traces:
     freeinference, chutes, Mooncake-Conv, Mooncake-Tool.
     On each fixed trace slice (tight capacity k forcing genuine multi-turn evictions),
     solves EXACT OPT_PC and EXACT OPT_GT across beta/alpha in [0, 5.0], plus BeladyC approx.
"""

import json
import math
import random
import struct
import subprocess
import time
from collections import defaultdict
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix


def solve_exact_offline(reqs, parents, depths, k, alpha, beta, prefix_closed=False, initial_cache=None):
    N = len(reqs)
    init_set = set(initial_cache) if initial_cache is not None else set()
    first_seen = {}
    last_seen = {}
    for u in init_set:
        first_seen[u] = -1
        last_seen[u] = -1
    for t, r in enumerate(reqs):
        for u in r:
            if u not in first_seen:
                first_seen[u] = t
            last_seen[u] = t

    total_cost = sum(alpha + beta * depths[u] for r in reqs for u in r)

    # First-request hits from initial_cache (t = 0)
    init_saved = sum(alpha + beta * depths[u] for u in reqs[0] if u in init_set)

    var_idx = {}
    var_list = []
    req_sets = [set(r) for r in reqs]

    for t in range(N - 1):
        for u, fs in first_seen.items():
            if fs <= t < last_seen[u]:
                var_idx[(t, u)] = len(var_list)
                var_list.append((t, u))

    n_vars = len(var_list)
    if n_vars == 0:
        opt_cost = total_cost - init_saved
        csr = (init_saved / total_cost) * 100.0 if total_cost > 0 else 0.0
        return opt_cost, total_cost, csr

    c = np.zeros(n_vars, dtype=np.float64)
    for t in range(N - 1):
        for u in reqs[t + 1]:
            idx = var_idx.get((t, u))
            if idx is not None:
                c[idx] -= (alpha + beta * depths[u])

    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.ones(n_vars, dtype=np.float64)
    for idx, (t, u) in enumerate(var_list):
        if u in req_sets[t]:
            lb[idx] = 1.0
            ub[idx] = 1.0

    rows, cols, vals, rhs_ub = [], [], [], []
    row_id = 0

    for t in range(N - 1):
        forced_dead = sum(1 for u in reqs[t] if last_seen[u] == t)
        cap_rem = k - forced_dead
        assert cap_rem >= 0, f"Req {t} len {len(reqs[t])} > k={k}"
        t_vars = [var_idx[(t, u)] for u in first_seen if (t, u) in var_idx]
        if t_vars:
            for col in t_vars:
                rows.append(row_id); cols.append(col); vals.append(1.0)
            rhs_ub.append(float(cap_rem))
            row_id += 1

    for idx, (t, u) in enumerate(var_list):
        if u not in req_sets[t]:
            if t == 0:
                # Can only be kept at t=0 if already in init_set (automatically true since fs <= 0 and u not in req_sets[0] => u in init_set)
                assert u in init_set
                continue
            prev_idx = var_idx[(t - 1, u)]
            rows.append(row_id); cols.append(idx); vals.append(1.0)
            rows.append(row_id); cols.append(prev_idx); vals.append(-1.0)
            rhs_ub.append(0.0)
            row_id += 1

    if prefix_closed:
        for idx, (t, u) in enumerate(var_list):
            p = parents[u]
            if p != -1:
                p_idx = var_idx[(t, p)]
                rows.append(row_id); cols.append(idx); vals.append(1.0)
                rows.append(row_id); cols.append(p_idx); vals.append(-1.0)
                rhs_ub.append(0.0)
                row_id += 1

    A = csc_matrix((vals, (rows, cols)), shape=(row_id, n_vars))
    constraints = LinearConstraint(A, -np.inf, np.array(rhs_ub, dtype=np.float64))
    res = milp(c=c, integrality=np.ones(n_vars, dtype=np.int8),
               bounds=Bounds(lb, ub), constraints=constraints,
               options={"disp": False, "mip_rel_gap": 0.0})
    if res.status != 0:
        raise RuntimeError(f"MILP failed: {res.status} {res.message}")

    saved = init_saved - float(res.fun)
    opt_cost = total_cost - saved
    csr = (saved / total_cost) * 100.0 if total_cost > 0 else 0.0
    return opt_cost, total_cost, csr


def belady_unit_pc(reqs, parents, depths, k, alpha, beta):
    N = len(reqs)
    occ = defaultdict(list)
    for t, r in enumerate(reqs):
        for u in r:
            occ[u].append(t)
    ptr = {u: 0 for u in occ}
    cache = set()
    total_cost, recomp_cost = 0.0, 0.0
    for t, r in enumerate(reqs):
        rset = set(r)
        for u in r:
            while ptr[u] < len(occ[u]) and occ[u][ptr[u]] <= t:
                ptr[u] += 1
        for u in cache:
            p = parents[u]
            assert p == -1 or p in cache
        for u in r:
            c = alpha + beta * depths[u]
            total_cost += c
            if u not in cache:
                recomp_cost += c
        need = len(cache | rset) - k
        if need > 0:
            cands = sorted(
                ((occ[u][ptr[u]] if ptr[u] < len(occ[u]) else N + 10, depths[u], u)
                 for u in cache if u not in rset),
                reverse=True,
            )
            for i in range(need):
                cache.remove(cands[i][2])
        cache |= rset
    return recomp_cost, total_cost, (1.0 - recomp_cost / total_cost) * 100.0


def belady_compute_approx(reqs, depths, k, alpha, beta):
    occ = defaultdict(list)
    for t, r in enumerate(reqs):
        for u in r:
            occ[u].append(t)
    ptr = {u: 0 for u in occ}
    cache = set()
    total_cost, recomp_cost = 0.0, 0.0
    for t, r in enumerate(reqs):
        rset = set(r)
        for u in r:
            while ptr[u] < len(occ[u]) and occ[u][ptr[u]] <= t:
                ptr[u] += 1
        for u in r:
            c = alpha + beta * depths[u]
            total_cost += c
            if u not in cache:
                recomp_cost += c
        need = len(cache | rset) - k
        if need > 0:
            cands = []
            for u in cache:
                if u in rset:
                    continue
                if ptr[u] < len(occ[u]):
                    score = (occ[u][ptr[u]] - t) / (alpha + beta * depths[u])
                else:
                    score = 1e18 + 1.0 / (alpha + beta * depths[u])
                cands.append((score, u))
            cands.sort(reverse=True)
            for i in range(need):
                cache.remove(cands[i][1])
        cache |= rset
    return recomp_cost, total_cost, (1.0 - recomp_cost / total_cost) * 100.0


def test_unit_cost_equality(n_trials=500):
    rng = random.Random(2026)
    mismatches = 0
    for _ in range(n_trials):
        parents, depths, nodes = {}, {}, []
        for r in range(rng.randint(2, 4)):
            parents[r] = -1; depths[r] = 0; nodes.append(r)
        n_total = rng.randint(12, 22)
        while len(nodes) < n_total:
            p = rng.choice(nodes)
            if depths[p] >= 6:
                continue
            nid = len(nodes)
            parents[nid] = p; depths[nid] = depths[p] + 1; nodes.append(nid)
        paths = {}
        for u in nodes:
            path, cur = [], u
            while cur != -1:
                path.append(cur); cur = parents[cur]
            paths[u] = list(reversed(path))
        max_len = max(len(p) for p in paths.values())
        k = rng.randint(max_len, max_len + 4)
        reqs = [paths[rng.choice(nodes)] for _ in range(rng.randint(18, 30))]
        opt_gt, _, _ = solve_exact_offline(reqs, parents, depths, k, 1.0, 0.0, False)
        opt_pc, _, _ = solve_exact_offline(reqs, parents, depths, k, 1.0, 0.0, True)
        bel_pc, _, _ = belady_unit_pc(reqs, parents, depths, k, 1.0, 0.0)
        if abs(opt_gt - opt_pc) > 1e-6 or abs(bel_pc - opt_gt) > 1e-6:
            mismatches += 1
    return n_trials, mismatches


def test_worst_case_family():
    """Uncapped Theorem 1 construction: M = 1 (k = L + 1), true warmup W = (P, a_0),
    followed by R rounds starting with missing block a_1 = L + M."""
    rows = []
    for L in [4, 8, 12]:
        k = L + 1
        M = 1
        parents = {i: i - 1 for i in range(L)}
        depths = {i: i for i in range(L)}
        for j in range(M + 1):
            parents[L + j] = -1
            depths[L + j] = 0
        P = list(range(L))
        S_warm = set(P) | {L + j for j in range(M)}  # Exact k-block warmed state: P + a_0..a_{M-1}
        for ratio in [0.0, 0.25, 0.5, 1.0, 2.0, 5.0]:
            alpha, beta = 1.0, ratio
            T = (M + 1) * (int(math.ceil(2 + beta * (L - 1) / alpha)) + 1)
            R = 5 if T <= 40 else 3
            # Post-warmup rounds starting with missing shallow block a_M (= L + M)
            rounds_reqs = []
            for _ in range(R):
                for t in range(T):
                    idx = (M + t) % (M + 1)
                    rounds_reqs.append([L + idx])
                rounds_reqs.append(P)
            # 1) Exact MILP from shared warmed state S_warm
            warm_gt, _, _ = solve_exact_offline(rounds_reqs, parents, depths, k, alpha, beta, False, initial_cache=S_warm)
            warm_pc, _, _ = solve_exact_offline(rounds_reqs, parents, depths, k, alpha, beta, True, initial_cache=S_warm)
            # 2) Exact MILP from empty cache S_0 = empty with explicit warmup W = (P, a_0..a_{M-1})
            full_reqs = [P] + [[L + j] for j in range(M)] + rounds_reqs
            full_gt, _, csr_gt = solve_exact_offline(full_reqs, parents, depths, k, alpha, beta, False)
            full_pc, _, csr_pc = solve_exact_offline(full_reqs, parents, depths, k, alpha, beta, True)
            c_warm = sum(alpha + beta * i for i in range(L)) + M * alpha
            # Verify empty-cache minus C_warm matches shared-warmed-state EXACTLY!
            assert abs((full_gt - c_warm) - warm_gt) < 1e-6, (full_gt - c_warm, warm_gt)
            assert abs((full_pc - c_warm) - warm_pc) < 1e-6, (full_pc - c_warm, warm_pc)
            lb = 1.0 + beta * (L - 1) / (2.0 * alpha)
            ub = 1.0 + beta * (L - 1) / alpha
            rows.append({
                "L": L, "k": k, "T": T, "R": R,
                "beta_over_alpha": ratio, "rho": beta * L / (2.0 * alpha),
                "c_warm": c_warm,
                "opt_gt_warm": warm_gt, "opt_pc_warm": warm_pc,
                "opt_gt_full": full_gt, "opt_pc_full": full_pc,
                "ratio_warm": warm_pc / warm_gt,
                "ratio_full": full_pc / full_gt,
                "lower_bound": lb, "upper_bound": ub,
                "csr_gt": csr_gt, "csr_pc": csr_pc,
            })
    return rows


def extract_mooncake_dense_slice(path, max_len=24, target_reqs=80):
    """Find a contiguous slice of real Mooncake requests with high multi-turn reuse."""
    all_reqs = []
    with open(path) as f:
        for line in f:
            h = json.loads(line)["hash_ids"]
            if 1 <= len(h) <= max_len:
                all_reqs.append(h)
            if len(all_reqs) >= 4000:
                break
    # Score sliding windows of target_reqs by reuse rate & max reused depth
    best_win = None
    best_score = -1.0
    for start in range(0, len(all_reqs) - target_reqs, 20):
        win = all_reqs[start:start + target_reqs]
        seen = defaultdict(int)
        for r in win:
            for u in r:
                seen[u] += 1
        reused_blks = sum(c - 1 for c in seen.values() if c > 1)
        tot_blks = sum(len(r) for r in win)
        reuse_ratio = reused_blks / max(1, tot_blks)
        # Check prefix tree validity
        par = {}
        ok = True
        for r in win:
            for i, u in enumerate(r):
                p = r[i - 1] if i > 0 else -1
                if u in par and par[u] != p:
                    ok = False; break
                par[u] = p
            if not ok:
                break
        if ok and reuse_ratio > best_score:
            best_score = reuse_ratio
            best_win = win
    parents, depths = {}, {}
    for r in best_win:
        for i, u in enumerate(r):
            parents[u] = r[i - 1] if i > 0 else -1
            depths[u] = i
    return best_win, parents, depths


def extract_lcp_dense_slice(zst_path, stride=1, max_len_coarsened=24, target_reqs=70, max_scan=6000):
    """
    Stream real Harvard .lcp.zst requests via zstdcat, optionally coarsening blocks
    by `stride` consecutive blocks (so a 24*stride-block real trajectory keeps exact
    real prefix-tree topology and relative depth while remaining MILP-tractable).
    """
    hdr_size = 8 * 13 + 32 * 32 + 8 * 861 + 8 * 21 + 8  # LcpHeader exact size = 8192 bytes
    req_fmt = "<qqqqqIIIiiii"
    req_sz = struct.calcsize(req_fmt)  # 68 bytes
    blk_fmt = "<Qq"
    blk_sz = struct.calcsize(blk_fmt)  # 16 bytes

    proc = subprocess.Popen(["zstdcat", zst_path], stdout=subprocess.PIPE)
    def read_exact(n):
        buf = bytearray()
        while len(buf) < n:
            chunk = proc.stdout.read(n - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    hdr = read_exact(hdr_size)
    assert hdr is not None and len(hdr) == hdr_size

    all_reqs = []
    for _ in range(max_scan):
        rb = read_exact(req_sz)
        if rb is None:
            break
        rec = struct.unpack(req_fmt, rb)
        n_blocks = rec[7]
        bb = read_exact(n_blocks * blk_sz)
        if bb is None:
            break
        if n_blocks == 0:
            continue
        # Coarsen consecutive stride blocks into super-blocks preserving exact prefix hash
        if stride == 1:
            if n_blocks > max_len_coarsened:
                continue
            blks = [struct.unpack_from(blk_fmt, bb, i * blk_sz)[0] for i in range(n_blocks)]
        else:
            n_sup = (n_blocks + stride - 1) // stride
            if n_sup > max_len_coarsened or n_sup < 2:
                continue
            raw = [struct.unpack_from(blk_fmt, bb, i * blk_sz)[0] for i in range(n_blocks)]
            # Super-block i is uniquely identified by the last block of chunk i (or tuple hash)
            blks = [hash((i, tuple(raw[i * stride:min(n_blocks, (i + 1) * stride)]))) for i in range(n_sup)]
        # Make strict tree node IDs keyed by full prefix so shared prefixes merge identically
        all_reqs.append(blks)
    proc.terminate()
    proc.wait()

    # Find highest-reuse contiguous window of target_reqs
    best_win = None
    best_score = -1.0
    for start in range(0, max(1, len(all_reqs) - target_reqs), 20):
        win = all_reqs[start:start + target_reqs]
        if len(win) < target_reqs:
            break
        # Remap to canonical prefix-tree node IDs
        node_map = {}
        mapped = []
        counts = defaultdict(int)
        for r in win:
            prev = -1
            mr = []
            for b in r:
                key = (prev, b)
                if key not in node_map:
                    node_map[key] = len(node_map)
                nid = node_map[key]
                mr.append(nid)
                counts[nid] += 1
                prev = nid
            mapped.append(mr)
        reused = sum(c - 1 for c in counts.values() if c > 1)
        tot = sum(len(r) for r in mapped)
        score = reused / max(1, tot)
        if score > best_score:
            best_score = score
            best_win = mapped

    parents, depths = {}, {}
    for r in best_win:
        for i, u in enumerate(r):
            parents[u] = r[i - 1] if i > 0 else -1
            depths[u] = i
    return best_win, parents, depths


def main():
    t0 = time.time()
    print("=== 1. 500-Trial Random Prefix-Tree Unit-Cost (beta=0) Equality Verification ===")
    n_tr, mism = test_unit_cost_equality(500)
    print(f"500 random prefix trees: mismatches = {mism}")
    assert mism == 0

    print("\n=== 2. Theorem 1 Uncapped Worst-Case Family Exact MILP ===")
    wc_rows = test_worst_case_family()
    print(f"{'L':>3} {'b/a':>5} {'rho':>5} {'T':>4} {'LB':>6} {'Full':>7} {'Warmed':>7} {'UB':>6}")
    for r in wc_rows:
        print(f"{r['L']:3d} {r['beta_over_alpha']:5.2f} {r['rho']:5.2f} {r['T']:4d} "
              f"{r['lower_bound']:6.2f} {r['ratio_full']:7.3f} {r['ratio_warm']:7.3f} {r['upper_bound']:6.2f}")
        assert r["ratio_full"] <= r["upper_bound"] + 1e-6
        assert r["ratio_warm"] <= r["upper_bound"] + 1e-6
        assert abs(r["ratio_warm"] - r["lower_bound"]) < 1e-6, (r["ratio_warm"], r["lower_bound"])

    print("\n=== 3. Real Production Prefix-Tree Slices: Exact MILP OPT_PC vs OPT_GT ===")
    slices = []
    # Mooncake-Conv & Tool (exact native blocks)
    mc_reqs, mc_p, mc_d = extract_mooncake_dense_slice(
        "data/conversation_trace.jsonl", max_len=24, target_reqs=80)
    slices.append(("Mooncake-Conv", mc_reqs, mc_p, mc_d))
    mt_reqs, mt_p, mt_d = extract_mooncake_dense_slice(
        "data/toolagent_trace.jsonl", max_len=24, target_reqs=80)
    slices.append(("Mooncake-Tool", mt_reqs, mt_p, mt_d))
    # Harvard freeinference (coarsened stride=16 -> 256-tok superblocks, up to 24 superblocks = 6K tok)
    fi_reqs, fi_p, fi_d = extract_lcp_dense_slice(
        "data/freeinference.lcp.zst", stride=16, max_len_coarsened=24, target_reqs=70)
    slices.append(("freeinference", fi_reqs, fi_p, fi_d))
    # Harvard chutes (coarsened stride=8 -> 128-tok superblocks, up to 24 superblocks = 3K tok)
    ch_reqs, ch_p, ch_d = extract_lcp_dense_slice(
        "data/chutes.lcp.zst", stride=4, max_len_coarsened=24, target_reqs=90, max_scan=12000)
    slices.append(("chutes", ch_reqs, ch_p, ch_d))

    real_rows = []
    for name, reqs, parents, depths in slices:
        L_max = max(len(r) for r in reqs)
        # Tight cache capacity k = max(L_max + 2, int(1.25 * L_max)) -> forces genuine multi-turn contention!
        k = max(L_max + 1, int(round(1.15 * L_max))) if name == "chutes" else max(L_max + 2, int(round(1.25 * L_max)))
        uniq = len(parents)
        tot_acc = sum(len(r) for r in reqs)
        reuse_pct = (1.0 - uniq / tot_acc) * 100.0
        print(f"\nSlice {name}: N={len(reqs)}, L_max={L_max}, k={k}, uniq={uniq}, tot_acc={tot_acc}, raw_reuse={reuse_pct:.1f}%")
        print(f"{'b/a':>5} {'rho':>6} {'OPT_GT':>10} {'OPT_PC':>10} {'PC/GT':>7} {'PC/GT(nc)':>9} {'CSR_GT':>7} {'CSR_PC':>7} {'Gap_pp':>7} {'BelC':>7}")
        # Cold-start cost (first occurrence of every unique block, unavoidable by both PC and GT)
        for ratio in [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]:
            alpha, beta = 1.0, ratio
            cold = sum(alpha + beta * depths[u] for u in parents)
            opt_gt, tot, csr_gt = solve_exact_offline(reqs, parents, depths, k, alpha, beta, False)
            opt_pc, _, csr_pc = solve_exact_offline(reqs, parents, depths, k, alpha, beta, True)
            bel_c, _, csr_bel = belady_compute_approx(reqs, depths, k, alpha, beta)
            ub = 1.0 + beta * (L_max - 1) / alpha
            rho_max = beta * L_max / (2.0 * alpha)
            pc_gt = opt_pc / opt_gt
            nc_gt = opt_gt - cold
            nc_pc = opt_pc - cold
            pc_gt_nc = (nc_pc / nc_gt) if nc_gt > 1e-6 else 1.0
            gap_pp = csr_gt - csr_pc
            print(f"{ratio:5.2f} {rho_max:6.2f} {opt_gt:10.1f} {opt_pc:10.1f} {pc_gt:7.4f} {pc_gt_nc:9.4f} "
                  f"{csr_gt:7.2f} {csr_pc:7.2f} {gap_pp:7.2f} {csr_bel:7.2f}")
            assert pc_gt <= ub + 1e-6
            if ratio == 0.0:
                assert abs(pc_gt - 1.0) < 1e-6
            real_rows.append({
                "trace": name, "N": len(reqs), "L_max": L_max, "k": k,
                "uniq": uniq, "tot_acc": tot_acc, "raw_reuse_pct": reuse_pct,
                "beta_over_alpha": ratio, "rho_Lmax": rho_max,
                "opt_gt": opt_gt, "opt_pc": opt_pc, "cold_cost": cold,
                "pc_over_gt": pc_gt, "pc_over_gt_noncold": pc_gt_nc,
                "upper_bound": ub, "csr_gt": csr_gt, "csr_pc": csr_pc,
                "csr_gap_pp": gap_pp, "belady_approx_csr": csr_bel,
                "belady_over_opt_gt": bel_c / opt_gt,
            })

    out = {
        "unit_cost_trials": n_tr,
        "unit_cost_mismatches": mism,
        "worst_case_family": wc_rows,
        "real_trace_sweeps": real_rows,
    }
    with open("results/exact_offline_thm1.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {time.time() - t0:.2f}s -> results/exact_offline_thm1.json")


if __name__ == "__main__":
    main()
