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
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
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
    "Gap-APL": "#2ca02c",
    "Gap-BeladyComp": "#111111",
}

def load_merged_bench(mode):
    """Merge main 13-policy CSV with clean Parallel-Decay Radix CSV (replacing zombie-tail Radix-Landlord/APL)."""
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
# Figure 1: Theorem 1 Analytical Convexity Frontier + Real RTX 5060 Calibration
# ============================================================================
def make_fig1():
    cal = json.load(open(f"{RES_DIR}/rtx5060_calibration.json"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))

    # Panel (a): Analytical Theorem 1 (Aggregate FLOPs ratio vs m for rho = 1, 5, 20)
    ms = np.arange(1, 33)
    for rho, ls, col in [(1.0, ":", "#7f7f7f"), (5.0, "--", "#d62728"), (18.9, "-", "#b2182b")]:
        tail_ratio = (1.0 + rho * (2.0 - 1.0 / ms)) / (1.0 + rho)
        ax1.plot(ms, tail_ratio, ls=ls, color=col, lw=2.0, label=f"Tail-RR / LRU ($\\rho={rho}$)")
    for rho, ls, col in [(5.0, "--", "#1f77b4"), (18.9, "-", "#2ca02c")]:
        head_ratio = (1.0 + rho / ms) / (1.0 + rho)
        ax1.plot(ms, head_ratio, ls=ls, color=col, lw=2.0, label=f"Head-RR / LRU ($\\rho={rho}$)")
    ax1.axhline(1.0, color="black", lw=1.0, alpha=0.6)
    ax1.axhline(2.0, color="#b2182b", lw=0.8, ls=":", alpha=0.5)
    ax1.text(20, 2.03, "2x Convexity Ceiling", fontsize=7.5, color="#b2182b")
    ax1.set_xlabel("Concurrent Idle Trajectories ($m$)")
    ax1.set_ylabel("Aggregate Prefill Compute / LRU")
    ax1.set_title("(a) Theorem 1: Convexity Penalty vs. Reversal")
    ax1.set_ylim(0, 2.2)
    ax1.legend(loc="center right", frameon=True, framealpha=0.9, fontsize=7.5)

    # Panel (b): Real RTX 5060 Qwen2.5-7B-Instruct Prefill Calibration
    ds = [r["depth_tokens"] / 1024.0 for r in cal["depth_sweep"]]
    ys = [r["pure_prefill_ms"] for r in cal["depth_sweep"]]
    fit = cal["linear_fit"]
    x_line = np.linspace(0, 16.5, 100)
    y_line = fit["alpha_ms"] + fit["beta_ms_per_token"] * (x_line * 1024.0)
    ax2.scatter(ds, ys, color="#1f77b4", s=38, zorder=5, label="Measured (RTX 5060, Qwen2.5-7B)")
    ax2.plot(x_line, y_line, color="#d62728", lw=1.8, ls="--",
             label=f"Linear fit ($R^2={fit['r_squared']:.5f}$)")
    ax2.set_xlabel("Cached Prefix Depth $d$ (K tokens)")
    ax2.set_ylabel("Marginal 256-Token Prefill Latency (ms)")
    ax2.set_title("(b) Real-GPU Depth-Linear Law (RTX 5060)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.5)

    # Inset bar chart: Theorem 1 real GPU wall-clock s (L=8192, m=4, chunked prefill!)
    t1 = cal["theorem1_gpu_8192"]
    ins = ax2.inset_axes([0.46, 0.11, 0.50, 0.39])
    bars = [t1["lru_total_ms"] / 1000.0, t1["tail_rr_total_ms"] / 1000.0, t1["head_rr_total_ms"] / 1000.0]
    bcols = ["#555555", "#d62728", "#2ca02c"]
    ins.bar([0, 1, 2], bars, color=bcols, width=0.55)
    ins.set_xticks([0, 1, 2])
    ins.set_xticklabels(["LRU", "Tail-RR", "Head-RR"])
    ins.set_ylabel("Total (s)", fontsize=7)
    ins.set_title("GPU Total (L=8K, m=4)", fontsize=7.5)
    ins.tick_params(labelsize=7)
    for idx, val in enumerate(bars):
        ins.text(idx, val + 0.15, f"{val:.2f}s", ha="center", fontsize=6.5, fontweight="bold")
    ins.set_ylim(0, 7.6)

    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/fig1_convexity_and_gpu.pdf")
    fig.savefig(f"{OUT_DIR}/fig1_convexity_and_gpu.png", dpi=200)
    plt.close(fig)

# ============================================================================
# Figure 2: All 4 Real Production Traces CSR vs Cache Capacity
# ============================================================================
def make_fig2(all_rows):
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.2))
    specs = [
        ("freeinference", [16384, 32768, 65536], "(a) Harvard freeinference (656M blks, 262K ctx)"),
        ("chutes", [16384, 32768, 65536], "(b) Harvard chutes (604M blks, chat/roleplay)"),
        ("Mooncake-Conv", [2048, 4096, 8192, 16384], "(c) Mooncake-Conv (126K ctx, 512 tok/blk)"),
        ("Mooncake-Tool", [2048, 4096, 8192, 16384], "(d) Mooncake-Tool (agentic tool-use)"),
    ]
    plot_pols = [
        ("Radix-LRU", "o", "--"),
        ("Radix-RR(16)", "v", ":"),
        ("Radix-APL", "s", "-"),
        ("Gap-S3FIFO", "d", ":"),
        ("Gap-RandComp", "^", "--"),
        ("Gap-APL", "*", "-"),
        ("Gap-BeladyComp", "x", "-."),
    ]
    for ax, (tr, cs, title) in zip(axes.flat, specs):
        xs = np.arange(len(cs))
        for p, mk, ls in plot_pols:
            ys = []
            for c in cs:
                match = [float(r["csr_pct"]) for r in all_rows if r["trace"] == tr and int(r["cache_size"]) == c and r["policy"] == p]
                ys.append(match[0] if match else np.nan)
            lw = 2.4 if "APL" in p else 1.5
            msz = 7.5 if p == "Gap-APL" else 5.0
            ax.plot(xs, ys, marker=mk, ls=ls, color=COLORS[p], lw=lw, markersize=msz, label=p)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{c//1024}k" for c in cs])
        ax.set_xlabel("Cache Capacity (KV blocks)")
        ax.set_ylabel("Compute-Saving Ratio (CSR %)")
        ax.set_title(title)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03), frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(f"{OUT_DIR}/fig2_main_benchmark.pdf")
    fig.savefig(f"{OUT_DIR}/fig2_main_benchmark.png", dpi=200)
    plt.close(fig)

# ============================================================================
# Figure 3: 2D Throughput (CSR) vs Multi-Turn Tail Latency (TurnP99) Pareto
# ============================================================================
def make_fig3(all_rows):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.7))
    panels = [
        (ax1, "freeinference", 16384, "(a) freeinference (C=16k, 656M blocks)", 1e6, "M"),
        (ax2, "chutes", 16384, "(b) chutes (C=16k, 604M blocks)", 1e6, "M"),
    ]
    show = ["Radix-LRU", "Radix-RR(16)", "Radix-APL", "Gap-S3FIFO", "Gap-SIEVE", "Gap-GDSF-Comp", "Gap-RandComp", "Gap-APL", "Gap-BeladyComp"]
    offsets_fi = {
        "Radix-LRU": (6, -9), "Radix-RR(16)": (6, -3), "Radix-APL": (6, 6),
        "Gap-S3FIFO": (6, 4), "Gap-SIEVE": (-52, -10), "Gap-GDSF-Comp": (6, -9),
        "Gap-RandComp": (7, 5), "Gap-APL": (-48, 7), "Gap-BeladyComp": (-88, -3),
    }
    offsets_ch = {
        "Radix-LRU": (-48, 5), "Radix-RR(16)": (7, -2), "Radix-APL": (7, 5),
        "Gap-S3FIFO": (6, 5), "Gap-SIEVE": (7, -9), "Gap-GDSF-Comp": (7, -10),
        "Gap-RandComp": (7, -9), "Gap-APL": (-44, 7), "Gap-BeladyComp": (-88, -3),
    }
    for ax, tr, C, title, scale, unit in panels:
        offs = offsets_fi if tr == "freeinference" else offsets_ch
        xs_all = []
        for p in show:
            m = [r for r in all_rows if r["trace"] == tr and int(r["cache_size"]) == C and r["policy"] == p]
            if not m: continue
            r = m[0]
            x = float(r["turn_p99"]) / scale
            y = float(r["csr_pct"])
            xs_all.append(x)
            mk = "*" if p == "Gap-APL" else ("s" if p == "Radix-APL" else ("X" if "Belady" in p else "o"))
            sz = 145 if p == "Gap-APL" else (75 if p == "Radix-APL" else 55)
            ax.scatter(x, y, color=COLORS[p], marker=mk, s=sz, zorder=5, edgecolor="black", linewidth=0.5)
            ox, oy = offs.get(p, (5, 3))
            ax.annotate(p, (x, y), xytext=(ox, oy), textcoords="offset points", fontsize=7.3,
                        color=COLORS[p], fontweight="bold" if "APL" in p else "normal")
        ax.set_xlabel(f"Multi-Turn P99 Recomputation Cost ({unit} FLOP-units, lower better)")
        ax.set_ylabel("Compute-Saving Ratio (CSR %, higher better)")
        ax.set_title(title)
        pad = 0.08 * (max(xs_all) - min(xs_all))
        ax.set_xlim(max(xs_all) + pad, min(xs_all) - pad)  # Inverted cleanly with padding!
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/fig3_pareto_tail.pdf")
    fig.savefig(f"{OUT_DIR}/fig3_pareto_tail.png", dpi=200)
    plt.close(fig)

# ============================================================================
# Figure 4: 10-Seed Closed-Loop Metastable Phase Transition
# ============================================================================
def make_fig4():
    rows = list(csv.DictReader(open(f"{RES_DIR}/closed_loop_10seed.csv")))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.7))
    pols = [("Radix-LRU", "o", "--"), ("Radix-RR", "v", ":"), ("Radix-APL", "s", "-"),
            ("Gap-RandComp", "^", "--"), ("Gap-APL", "*", "-")]

    # Panel (a): Homogeneous Agents PostCSR% + Collapse cliff inset in clean upper-right whitespace!
    for p, mk, ls in pols:
        sub = [r for r in rows if r["workload"] == "Homogeneous-Agents" and r["policy"] == p]
        xs = [float(r["lambda"]) for r in sub]
        ys = [float(r["mean_post_csr"]) for r in sub]
        ax1.plot(xs, ys, marker=mk, ls=ls, color=COLORS[p], lw=2.2 if "APL" in p else 1.5, label=p)
    ax1.set_xlabel("Session Arrival Rate $\\lambda$ (req/s)")
    ax1.set_ylabel("Post-Burst Steady-State CSR (%)")
    ax1.set_title("(a) Homogeneous Agents (10-Seed Avg)")

    # Inset in clean empty upper-right quadrant!
    ins = ax1.inset_axes([0.52, 0.48, 0.45, 0.45])
    cp_vals = []
    cp_lbls = ["LRU", "RR", "R-APL", "RandC", "G-APL"]
    cp_cols = [COLORS["Radix-LRU"], COLORS["Radix-RR"], COLORS["Radix-APL"], COLORS["Gap-RandComp"], COLORS["Gap-APL"]]
    for p, _, _ in pols:
        m = [float(r["collapse_prob"]) * 100.0 for r in rows if r["workload"] == "Homogeneous-Agents" and abs(float(r["lambda"]) - 2.2) < 1e-6 and r["policy"] == p]
        cp_vals.append(m[0])
    ins.bar(np.arange(len(cp_lbls)), cp_vals, color=cp_cols, width=0.6)
    ins.set_xticks(np.arange(len(cp_lbls)))
    ins.set_xticklabels(cp_lbls)
    ins.set_ylabel("Coll. %", fontsize=7)
    ins.set_title("Collapse Prob @ $\\lambda=2.2$", fontsize=7.5)
    ins.tick_params(labelsize=6.5)
    for idx, v in enumerate(cp_vals):
        ins.text(idx, v + 3, f"{v:.0f}%", ha="center", fontsize=6.2, fontweight="bold")
    ins.set_ylim(0, 102)

    # Panel (b): Heterogeneous Skew End-to-End P99 TTFT (log scale)
    for p, mk, ls in pols:
        sub = [r for r in rows if r["workload"] == "Heterogeneous-Skew" and r["policy"] == p and float(r["lambda"]) <= 5.0]
        xs = [float(r["lambda"]) for r in sub]
        ys = [float(r["mean_p99_ttft"]) for r in sub]
        ax2.plot(xs, ys, marker=mk, ls=ls, color=COLORS[p], lw=2.2 if "APL" in p else 1.5, label=p)
    ax2.set_yscale("log")
    ax2.set_xlabel("Session Arrival Rate $\\lambda$ (req/s)")
    ax2.set_ylabel("Post-Burst End-to-End P99 TTFT (s, log)")
    ax2.set_title("(b) Heterogeneous Skew + 1-Turn Flood (10-Seed Avg)")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.05), frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(f"{OUT_DIR}/fig4_closed_loop_metastability.pdf")
    fig.savefig(f"{OUT_DIR}/fig4_closed_loop_metastability.png", dpi=200)
    plt.close(fig)

# ============================================================================
# Figure 5: Theorem 3 Competitive Blowup + Zombie-Tail & p_new Ablation
# ============================================================================
def make_fig5(all_rows, zombie_pairs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6))

    # Panel (a): Exact verified numbers from results/thm3a_exact_verified.txt (k=128, shared-root branching tree!)
    ba = [0.2, 1.0, 5.0]
    series = {
        "Radix-LRU": ([870.4, 4096.0, 20224.0], "o", "--"),
        "Radix-RR": ([870.4, 4096.0, 20224.0], "v", ":"),
        "Gap-S3FIFO": ([849.0, 3995.3, 19726.5], "d", "-."),
        "Gap-SIEVE": ([870.4, 4096.0, 20224.0], "^", ":"),
        "Gap-APL": ([2.0, 2.0, 2.0], "*", "-"),
    }
    for name, (vals, mk, ls) in series.items():
        ax1.plot(ba, vals, marker=mk, ls=ls, color=COLORS[name], lw=2.4 if name == "Gap-APL" else 1.6,
                 markersize=8.5 if name == "Gap-APL" else 5, label=name)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_xticks(ba)
    ax1.set_xticklabels(["0.2", "1.0", "5.0"])
    ax1.set_ylim(0.8, 50000)
    ax1.set_xlabel("Attention/FFN Cost Slope Ratio $\\beta / \\alpha$")
    ax1.set_ylabel("Exact Competitive Ratio ($k=128$, log)")
    ax1.set_title("(a) Theorem 3: $20{,}224\\times$ Blowup vs. $2.0\\times$ Gap-APL")
    ax1.legend(loc="center left", fontsize=7.5)

    # Panel (b): Zombie-Tail Ablation (Parallel-Decay vs Leaf-Reset Radix-APL)
    labels = ["MC-Conv\n(16k)", "MC-Tool\n(16k)", "freeinf.\n(32k)", "freeinf.\n(64k)", "chutes\n(16k)", "chutes\n(32k)"]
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
    x = np.arange(len(labels))
    w = 0.36
    ax2.bar(x - w/2, z_vals, width=w, color="#d62728", alpha=0.8, label="Leaf-Reset (Zombie-Tail)")
    ax2.bar(x + w/2, pd_vals, width=w, color="#2ca02c", alpha=0.9, label="Parallel-Decay (Ours)")
    for i, (zv, pv) in enumerate(zip(z_vals, pd_vals)):
        ax2.text(i + w/2, pv + 1.2, f"+{pv - zv:.1f}", ha="center", fontsize=7.0, color="#1b5e20", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.8)
    ax2.set_ylabel("Compute-Saving Ratio (CSR %)")
    ax2.set_title("(b) Radix-APL Ablation: Eliminating Zombie-Tail")
    ax2.set_ylim(0, 105)
    ax2.legend(loc="upper left", fontsize=7.5)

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

    # Save clean consolidated master CSV
    cols = ["trace","cache_size","regime","policy","total_blocks","hit_pct","csr_pct","mean_rec","p95_rec","p99_rec","turn_p99","p_new","elapsed_s","mops"]
    with open(f"{RES_DIR}/master_benchmark.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in all_rows:
            w.writerow(r)

    make_fig1()
    make_fig2(all_rows)
    make_fig3(all_rows)
    make_fig4()
    make_fig5(all_rows, all_zombies)
    print("Generated all 5 figures in", OUT_DIR, "and master CSV in", f"{RES_DIR}/master_benchmark.csv")

if __name__ == "__main__":
    main()
