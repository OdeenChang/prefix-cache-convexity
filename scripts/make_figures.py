import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "paper/figures"
RES_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.2,
    "legend.fontsize": 7.6,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

COLORS = {
    "Radix-LRU": "#555555",
    "Radix-RR(16)": "#d62728",
    "Radix-RR": "#d62728",
    "Radix-APL": "#ff7f0e",
    "Gap-S3FIFO": "#9467bd",
    "Gap-SIEVE": "#8c564b",
    "Gap-GDSF-Comp": "#e377c2",
    "Gap-RandComp": "#1f77b4",
    "Gap-Landlord": "#17becf",
    "Gap-APL(noGh)": "#8bc34a",
    "Gap-APL": "#2ca02c",
    "Gap-BeladyComp": "#111111",
}


def load_merged_bench(mode):
    main_rows = list(csv.DictReader(open(f"{RES_DIR}/bench_{mode}.csv")))
    pd_rows = list(csv.DictReader(open(f"{RES_DIR}/bench_radix_pd_{mode}.csv")))
    pd_map = {(r["trace"], r["cache_size"], r["policy"]): r for r in pd_rows}
    merged = []
    zombie_ablation = []
    for r in main_rows:
        key = (r["trace"], r["cache_size"], r["policy"])
        if key in pd_map:
            zr = dict(r)
            zr["policy"] = r["policy"] + "-LeafReset"
            zombie_ablation.append((zr, pd_map[key]))
            merged.append(pd_map[key])
        else:
            merged.append(r)
    return merged, zombie_ablation


# ============================================================================
# Figure 1 (NEW HEADLINE): Exact MILP Verification of Theorem 1 (Price of Prefix-Closure)
# ============================================================================
def make_fig1():
    data = json.load(open(f"{RES_DIR}/exact_offline_thm1.json"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.45))

    # Panel (a): Worst-Case Family Exact MILP from Shared Warmed State S_warm (L=8, k=9)
    wc8 = [r for r in data["worst_case_family"] if r["L"] == 8]
    xs = [r["beta_over_alpha"] for r in wc8]
    lbs = [r["lower_bound"] for r in wc8]
    ubs = [r["upper_bound"] for r in wc8]
    wm = [r["ratio_warm"] for r in wc8]

    ax1.fill_between(xs, lbs, ubs, color="#1f77b4", alpha=0.13, label="Theorem 1 tight band $[\\mathrm{LB}, \\mathrm{UB}]$")
    ax1.plot(xs, ubs, "--", color="#d62728", lw=1.8, label="Upper bound $1 + \\frac{\\beta(L-1)}{\\alpha}$")
    ax1.plot(xs, lbs, ":", color="#1f77b4", lw=2.2, label="Lower bound $1 + \\frac{\\beta(L-1)}{2\\alpha}$")
    ax1.plot(xs, wm, "o", color="#2ca02c", markersize=6.0, zorder=5, label="Exact MILP from $S_{\\mathrm{warm}}$ ($L=8$)")
    ax1.scatter([0.0], [1.0], color="black", s=45, zorder=6)
    ax1.annotate("Exact $1.00\\times$ at $\\beta=0$\n(500/500 trees)", xy=(0.0, 1.0), xytext=(1.65, 2.2),
                 arrowprops=dict(arrowstyle="->", lw=0.9, color="black"), fontsize=7.5)
    ax1.set_xlabel("Depth-Cost Slope Ratio $\\beta / \\alpha$")
    ax1.set_ylabel("Warmed-State Ratio $\\mathrm{OPT}_{\\mathrm{PC}} / \\mathrm{OPT}_{\\mathrm{GT}}$")
    ax1.set_title("(a) Theorem 1: Tight Bounds & Warmed MILP ($L=8$)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel (b): Real Production Prefix-Tree Slices — Exact Non-Cold Capacity-Miss Ratio vs beta/alpha
    real_specs = [
        ("freeinference", "freeinference ($L_{\\max}=24, k=30$)", "o-", "#d62728"),
        ("Mooncake-Tool", "Mooncake-Tool ($L_{\\max}=20, k=25$)", "s-", "#1f77b4"),
        ("Mooncake-Conv", "Mooncake-Conv ($L_{\\max}=24, k=30$)", "^-", "#ff7f0e"),
    ]
    for tr, lbl, style, col in real_specs:
        sub = [r for r in data["real_trace_sweeps"] if r["trace"] == tr]
        bx = [r["beta_over_alpha"] for r in sub]
        by = [r["pc_over_gt_noncold"] for r in sub]
        ax2.plot(bx, by, style, color=col, lw=2.0, markersize=5.2, label=lbl)
    ax2.axhline(1.0, color="black", lw=0.9, ls="--", alpha=0.6)
    ax2.set_xlabel("Depth-Cost Slope Ratio $\\beta / \\alpha$ (Fixed Real Slice)")
    ax2.set_ylabel("Exact Offline Non-Cold Penalty\n$(\\mathrm{OPT}_{\\mathrm{PC}}-C_{\\mathrm{cold}})/(\\mathrm{OPT}_{\\mathrm{GT}}-C_{\\mathrm{cold}})$")
    ax2.set_title("(b) Exact MILP Penalty on Fixed Production Slices")
    ax2.set_ylim(0.85, 4.35)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/fig1_price_of_closure.pdf")
    fig.savefig(f"{OUT_DIR}/fig1_price_of_closure.png", dpi=200)
    plt.close(fig)


# ============================================================================
# Figure 2: Theorem 2 Analytical Concavity Penalty + Real RTX 5060 Calibration
# ============================================================================
def make_fig2():
    cal = json.load(open(f"{RES_DIR}/rtx5060_calibration.json"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.45))

    ms = np.arange(1, 33)
    for rho, ls, col in [(1.0, ":", "#7f7f7f"), (5.0, "--", "#d62728"), (18.9, "-", "#b2182b")]:
        tail_ratio = (1.0 + rho * (2.0 - 1.0 / ms)) / (1.0 + rho)
        ax1.plot(ms, tail_ratio, ls=ls, color=col, lw=2.0, label=f"Tail-RR / LRU ($\\rho={rho}$)")
    for rho, ls, col in [(5.0, "--", "#1f77b4"), (18.9, "-", "#2ca02c")]:
        head_ratio = (1.0 + rho / ms) / (1.0 + rho)
        ax1.plot(ms, head_ratio, ls=ls, color=col, lw=2.0, label=f"Head-RR / LRU ($\\rho={rho}$)")
    ax1.axhline(1.0, color="black", lw=1.0, alpha=0.6)
    ax1.axhline(2.0, color="#b2182b", lw=0.8, ls=":", alpha=0.5)
    ax1.text(19, 2.04, "$2\\times$ Concave-Tail Ceiling", fontsize=7.5, color="#b2182b")
    ax1.set_xlabel("Concurrent Idle Trajectories ($m$)")
    ax1.set_ylabel("Aggregate Prefill Compute / LRU")
    ax1.set_title("(a) Theorem 2: Tail Penalty vs. Head Reversal")
    ax1.set_ylim(0, 2.22)
    ax1.legend(loc="center right", frameon=True, framealpha=0.92, fontsize=7.4)

    ds = [r["depth_tokens"] / 1024.0 for r in cal["depth_sweep"]]
    ys = [r["pure_prefill_ms"] for r in cal["depth_sweep"]]
    fit = cal["linear_fit"]
    x_line = np.linspace(0, 16.5, 100)
    y_line = fit["alpha_ms"] + fit["beta_ms_per_token"] * (x_line * 1024.0)
    ax2.scatter(ds, ys, color="#1f77b4", s=36, zorder=5, label="Measured (RTX 5060, Qwen2.5-7B)")
    ax2.plot(x_line, y_line, color="#d62728", lw=1.8, ls="--",
             label=f"Linear fit ($R^2={fit['r_squared']:.5f}$)")
    ax2.set_xlabel("Cached Prefix Depth $d$ (K tokens)")
    ax2.set_ylabel("Marginal 256-Token Prefill Latency (ms)")
    ax2.set_title("(b) Real-GPU Depth-Linear Law (RTX 5060)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)

    t1 = cal["theorem1_gpu_8192"]
    ins = ax2.inset_axes([0.46, 0.11, 0.50, 0.40])
    bars = [t1["lru_total_ms"] / 1000.0, t1["tail_rr_total_ms"] / 1000.0, t1["head_rr_total_ms"] / 1000.0]
    bcols = ["#555555", "#d62728", "#2ca02c"]
    ins.bar([0, 1, 2], bars, color=bcols, width=0.55)
    ins.set_xticks([0, 1, 2])
    ins.set_xticklabels(["LRU", "Tail-RR", "Head-RR"])
    ins.set_ylabel("Est. Tot. (s)", fontsize=6.8)
    ins.set_title("GPU Est. Total ($L=8\\mathrm{K}, m=4$)", fontsize=7.0)
    ins.tick_params(labelsize=7)
    for idx, val in enumerate(bars):
        ins.text(idx, val + 0.18, f"{val:.2f}s", ha="center", fontsize=6.5, fontweight="bold")
    ins.set_ylim(0, 7.6)

    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/fig2_convexity_and_gpu.pdf")
    fig.savefig(f"{OUT_DIR}/fig2_convexity_and_gpu.png", dpi=200)
    plt.close(fig)


# ============================================================================
# Figure 3: All 4 Real Production Traces CSR vs Cache Capacity
# ============================================================================
def make_fig3(all_rows):
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.9))
    specs = [
        ("freeinference", [16384, 32768, 65536], "(a) Harvard freeinference (656M blks, 262K ctx)"),
        ("chutes", [16384, 32768, 65536], "(b) Harvard chutes (604M blks, chat/roleplay)"),
        ("Mooncake-Conv", [2048, 4096, 8192, 16384], "(c) Mooncake-Conv (126K ctx, 512 tok/blk)"),
        ("Mooncake-Tool", [2048, 4096, 8192, 16384], "(d) Mooncake-Tool (agentic tool-use)"),
    ]
    plot_pols = [
        ("Radix-LRU", "Radix-LRU", "o", "--"),
        ("Radix-RR(16)", "Radix-RR(16)", "v", ":"),
        ("Radix-APL", "Radix-APL", "s", "-"),
        ("Gap-S3FIFO", "Gap-S3FIFO", "d", ":"),
        ("Gap-RandComp", "Gap-RandComp", "^", "--"),
        ("Gap-APL", "Gap-APL", "*", "-"),
        ("Gap-BeladyComp", "BeladyC (Approx)", "x", "-."),
    ]
    for ax, (tr, cs, title) in zip(axes.flat, specs):
        xs = np.arange(len(cs))
        for p, lbl, mk, ls in plot_pols:
            ys = []
            for c in cs:
                match = [float(r["csr_pct"]) for r in all_rows if r["trace"] == tr and int(r["cache_size"]) == c and r["policy"] == p]
                ys.append(match[0] if match else np.nan)
            lw = 2.3 if "APL" in p else 1.45
            msz = 7.2 if p == "Gap-APL" else 4.8
            ax.plot(xs, ys, marker=mk, ls=ls, color=COLORS[p], lw=lw, markersize=msz, label=lbl)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{c//1024}k" for c in cs])
        ax.set_xlabel("Cache Capacity (KV blocks)")
        ax.set_ylabel("Compute-Saving Ratio (CSR %)")
        ax.set_title(title)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03), frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(f"{OUT_DIR}/fig3_main_benchmark.pdf")
    fig.savefig(f"{OUT_DIR}/fig3_main_benchmark.png", dpi=200)
    plt.close(fig)


# ============================================================================
# Figure 4: 20-Seed CRN Closed-Loop Metastable Phase Transition + No-Burst Control
# ============================================================================
def make_fig4():
    rows = list(csv.DictReader(open(f"{RES_DIR}/closed_loop_v2_summary.csv")))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.65))
    pols = [("Radix-LRU", "o", "--"), ("Radix-RR", "v", ":"), ("Radix-APL", "s", "-"),
            ("Gap-RandComp", "^", "--"), ("Gap-APL", "*", "-")]

    # Panel (a): Homogeneous Agents Post-Burst CSR% + Burst vs No-Burst Collapse Count Inset at lam=2.2
    for p, mk, ls in pols:
        sub = [r for r in rows if r["burst"] == "burst" and r["workload"] == "Homogeneous-Agents" and r["policy"] == p]
        xs = [float(r["lambda"]) for r in sub]
        ys = [float(r["mean_post_csr"]) for r in sub]
        ax1.plot(xs, ys, marker=mk, ls=ls, color=COLORS[p], lw=2.2 if "APL" in p else 1.5, label=p)
    ax1.set_xlabel("Session Arrival Rate $\\lambda_{\\mathrm{session}}$ (sessions/s)")
    ax1.set_ylabel("Post-Burst Steady-State CSR (%)")
    ax1.set_title("(a) Homogeneous Agents (20-Seed CRN)")

    ins1 = ax1.inset_axes([0.50, 0.48, 0.47, 0.45])
    cp_lbls = ["LRU", "RR", "R-APL", "RandC", "G-APL"]
    cp_cols = [COLORS["Radix-LRU"], COLORS["Radix-RR"], COLORS["Radix-APL"], COLORS["Gap-RandComp"], COLORS["Gap-APL"]]
    b_cnt = [int([r["collapse_count"] for r in rows if r["burst"] == "burst" and r["workload"] == "Homogeneous-Agents" and abs(float(r["lambda"]) - 2.2) < 1e-6 and r["policy"] == p][0]) for p, _, _ in pols]
    ins1.bar(np.arange(len(cp_lbls)), b_cnt, color=cp_cols, width=0.58)
    ins1.set_xticks(np.arange(len(cp_lbls)))
    ins1.set_xticklabels(cp_lbls)
    ins1.set_ylabel("Coll. / 20", fontsize=6.8)
    ins1.set_title("Burst @ $\\lambda_{\\mathrm{sess}}=2.2$ (No-Burst: 0/20 all)", fontsize=6.5)
    ins1.tick_params(labelsize=6.5)
    for idx, v in enumerate(b_cnt):
        ins1.text(idx, v + 0.6, f"{v}/20", ha="center", fontsize=6.0, fontweight="bold")
    ins1.set_ylim(0, 17)

    # Panel (b): Heterogeneous Skew + 45% Single-Turn Flood P99 TTFT + Collapse Inset at lam=4.5
    for p, mk, ls in pols:
        sub = [r for r in rows if r["burst"] == "burst" and r["workload"] == "Heterogeneous-Skew" and r["policy"] == p and float(r["lambda"]) <= 5.0]
        xs = [float(r["lambda"]) for r in sub]
        ys = [float(r["mean_p99_ttft"]) for r in sub]
        ax2.plot(xs, ys, marker=mk, ls=ls, color=COLORS[p], lw=2.2 if "APL" in p else 1.5, label=p)
    ax2.set_yscale("log")
    ax2.set_xlabel("Session Arrival Rate $\\lambda_{\\mathrm{session}}$ (sessions/s)")
    ax2.set_ylabel("Post-Burst End-to-End P99 TTFT (s, log)")
    ax2.set_title("(b) Heterogeneous Skew + 1-Turn Flood (20-Seed CRN)")

    ins2 = ax2.inset_axes([0.14, 0.51, 0.43, 0.41])
    b_het = [int([r["collapse_count"] for r in rows if r["burst"] == "burst" and r["workload"] == "Heterogeneous-Skew" and abs(float(r["lambda"]) - 4.5) < 1e-6 and r["policy"] == p][0]) for p, _, _ in pols]
    ins2.bar(np.arange(len(cp_lbls)), b_het, color=cp_cols, width=0.58)
    ins2.set_xticks(np.arange(len(cp_lbls)))
    ins2.set_xticklabels(cp_lbls)
    ins2.set_ylabel("Coll. / 20", fontsize=6.8)
    ins2.set_title("Burst @ $\\lambda_{\\mathrm{sess}}=4.5$ (No-Burst: 0/20 all)", fontsize=6.5)
    ins2.tick_params(labelsize=6.5)
    for idx, v in enumerate(b_het):
        ins2.text(idx, v + 0.5, f"{v}/20", ha="center", fontsize=6.0, fontweight="bold")
    ins2.set_ylim(0, 13.5)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.05), frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(f"{OUT_DIR}/fig4_closed_loop_metastability.pdf")
    fig.savefig(f"{OUT_DIR}/fig4_closed_loop_metastability.png", dpi=200)
    plt.close(fig)


# ============================================================================
# Figure 5: 3-Panel Adversarial & Ablations (Thm 3, APL Components, Zombie-Tail)
# ============================================================================
def make_fig5(all_rows, zombie_pairs):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.4, 3.25))

    # Panel (a): Exact Theorem 3 post-warmup steady-state blowup at k=128
    ba = [0.2, 1.0, 5.0]
    series = {
        "Radix-LRU": ([870.4, 4096.0, 20224.0], "o", "--"),
        "Radix-RR": ([870.4, 4096.0, 20224.0], "v", ":"),
        "Gap-S3FIFO": ([849.0, 3995.3, 19726.5], "d", "-."),
        "Gap-SIEVE": ([870.4, 4096.0, 20224.0], "^", ":"),
        "Gap-APL": ([1.0, 1.0, 1.0], "*", "-"),
    }
    for name, (vals, mk, ls) in series.items():
        lbl = "S3-FIFO (emp.)" if name == "Gap-S3FIFO" else ("Gap-APL (exact)" if name == "Gap-APL" else name)
        ax1.plot(ba, vals, marker=mk, ls=ls, color=COLORS[name], lw=2.2 if name == "Gap-APL" else 1.5,
                 markersize=7.5 if name == "Gap-APL" else 4.5, label=lbl)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_xticks(ba)
    ax1.set_xticklabels(["0.2", "1.0", "5.0"])
    ax1.set_ylim(0.5, 55000)
    ax1.set_xlabel("Cost Slope $\\beta / \\alpha$")
    ax1.set_ylabel("Post-Warmup Ratio ($k=128$, log)")
    ax1.set_title("(a) Thm. 3: $20{,}224\\times$ vs. $1.0\\times$")
    ax1.legend(loc="center left", fontsize=6.8)

    # Panel (b): 3-Stage APL Component Ablation (Delta CSR over Fixed Gap-Landlord m=1)
    comp_targets = [
        ("freeinference", 16384, "FI\n16k"),
        ("chutes", 16384, "CH\n16k"),
        ("chutes", 32768, "CH\n32k"),
        ("Mooncake-Conv", 2048, "MC-C\n2k"),
        ("Mooncake-Conv", 16384, "MC-C\n16k"),
        ("Mooncake-Tool", 16384, "MC-T\n16k"),
    ]
    def get_csr(tr, c, pol):
        m = [float(r["csr_pct"]) for r in all_rows if r["trace"] == tr and int(r["cache_size"]) == c and r["policy"] == pol]
        return m[0]
    d_ewma = [get_csr(tr, c, "Gap-APL(noGh)") - get_csr(tr, c, "Gap-Landlord") for tr, c, _ in comp_targets]
    d_full = [get_csr(tr, c, "Gap-APL") - get_csr(tr, c, "Gap-Landlord") for tr, c, _ in comp_targets]
    x2 = np.arange(len(comp_targets))
    w = 0.36
    ax2.bar(x2 - w/2, d_ewma, width=w, color="#8bc34a", label="+EWMA only (nG)")
    ax2.bar(x2 + w/2, d_full, width=w, color="#2ca02c", label="+EWMA + Ghost (APL)")
    ax2.axhline(0.0, color="black", lw=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([t[2] for t in comp_targets], fontsize=7.2)
    ax2.set_ylabel("$\\Delta$ CSR vs. Fixed Landlord (pp)")
    ax2.set_title("(b) APL Component Ablation")
    ax2.set_ylim(-1.75, 3.30)
    ax2.legend(loc="upper left", fontsize=6.8)

    # Panel (c): Zombie-Tail Ablation (Parallel-Decay vs Leaf-Reset Radix-APL)
    labels = ["MC-C\n16k", "MC-T\n16k", "FI\n32k", "FI\n64k", "CH\n16k", "CH\n32k"]
    targets = [
        ("Mooncake-Conv", "16384"), ("Mooncake-Tool", "16384"),
        ("freeinference", "32768"), ("freeinference", "65536"),
        ("chutes", "16384"), ("chutes", "32768"),
    ]
    z_vals, pd_vals = [], []
    for tr, cs in targets:
        for zr, pr in zombie_pairs:
            if zr["trace"] == tr and zr["cache_size"] == cs and pr["policy"] == "Radix-APL":
                z_vals.append(float(zr["csr_pct"]))
                pd_vals.append(float(pr["csr_pct"]))
                break
    x3 = np.arange(len(labels))
    ax3.bar(x3 - w/2, z_vals, width=w, color="#d62728", alpha=0.82, label="Leaf-Reset (Zombie)")
    ax3.bar(x3 + w/2, pd_vals, width=w, color="#ff7f0e", alpha=0.92, label="Parallel-Decay")
    for i, (zv, pv) in enumerate(zip(z_vals, pd_vals)):
        ax3.text(i + w/2, pv + 1.5, f"+{pv - zv:.1f}", ha="center", fontsize=6.4, color="#b34700", fontweight="bold")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(labels, fontsize=7.2)
    ax3.set_ylabel("CSR (%)")
    ax3.set_title("(c) Radix-APL: Zombie-Tail Fix")
    ax3.set_ylim(0, 108)
    ax3.legend(loc="upper left", fontsize=6.8)

    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/fig5_adversarial_and_ablation.pdf")
    fig.savefig(f"{OUT_DIR}/fig5_adversarial_and_ablation.png", dpi=200)
    plt.close(fig)


def main():
    all_rows, all_zombies = [], []
    for m in ["mooncake", "freeinference", "chutes"]:
        rows, z = load_merged_bench(m)
        all_rows.extend(rows)
        all_zombies.extend(z)
    # Include Gap-Landlord ablation rows cleanly!
    gl_rows = list(csv.DictReader(open(f"{RES_DIR}/ablation_gap_landlord.csv")))
    all_rows.extend(gl_rows)

    cols = ["trace","cache_size","regime","policy","total_blocks","hit_pct","csr_pct","mean_rec","p95_rec","p99_rec","turn_p99","p_new","elapsed_s","mops"]
    with open(f"{RES_DIR}/master_benchmark.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in all_rows:
            w.writerow(r)

    make_fig1()
    make_fig2()
    make_fig3(all_rows)
    make_fig4()
    make_fig5(all_rows, all_zombies)
    print("Generated all 5 v2 figures in", OUT_DIR, "and 196-row master CSV")


if __name__ == "__main__":
    main()
