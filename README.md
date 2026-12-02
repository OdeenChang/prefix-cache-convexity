# The Convexity Law of Prefix Caching

**Throughput–Tail-Latency Tradeoffs, the Price of Prefix-Closure, and Competitive Eviction for LLM Serving**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24739446.svg)](https://doi.org/10.5281/zenodo.24739446)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(9%20pages)-b31b1b.svg)](paper/main.pdf)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%20%2F%20OpenMP-00599C.svg)](#quick-start)

> **Author:** Yuyang Zhang (Chengdu University of Technology)  
> **Drop-in Policy:** [`include/apl_policy.hpp`](include/apl_policy.hpp) (header-only, zero-dependency, parameter-free C++20)

---

## Core Insight

In LLM prefix caching (vLLM, SGLang, Mooncake), recomputing a missing KV block at 0-based depth $d$ incurs Transformer prefill cost $c(d) = \alpha + \beta d$, making suffix recomputation **strictly convex (quadratic)** in prefix depth. Governed by the dimensionless **Quadratic Dominance Ratio** $\rho(L) = \frac{\beta L}{2\alpha}$, this single convexity property unifies three major 2026 findings:

1. **Theorem 1 — Convexity Conservation Law & Regime Reversal:**  
   In standard **Prefix-Closed** engines (vLLM, SGLang), uniform tail eviction (`RR-Evict`) minimizes single-request P99 TTFT at the exact mathematical price of **maximizing aggregate attention FLOPs**—paying up to **$(2 - 1/m)\times$ LRU** (which backfires even on end-to-end P99 TTFT in closed-loop queueing!). In **Gap-Tolerant** engines (`AsymCache` / `PrefixSim`), evicting shallow heads (`Head-RR`) flips the integral to **$(1/m)\times$ aggregate compute** and **$(1/m^2)\times$ P99**—a **$(2m-1)\times$ separation** in both metrics.
2. **Theorem 2 — Offline-Optimal Price of Prefix-Closure:**  
   Even for omniscient offline optimal policies, enforcing prefix-closure incurs an unavoidable $\ge 1 + \frac{\beta(L-1)}{2\alpha} = \Theta(1 + \rho(L))$ compute penalty over gap-tolerant caching—explaining why the empirical regime gap widens from **+1.25 pp** on short-context chat (`chutes`) to **+9.94 pp** on 262K coding agents (`freeinference`).
3. **Theorem 3 — Exact Quadratic Competitive Blowup ($\Omega(k + \frac{\beta}{\alpha}k^2)$):**  
   Using a shared-system-prompt branching tree, depth-oblivious policies (`Radix-LRU`, `Radix-RR`, `SIEVE`, `S3-FIFO`) blow up to **$20{,}224\times$** at $k=128, \beta/\alpha=5$.
4. **Theorem 4 — Adaptive-Prefix-Landlord (`APL`):**  
   A parameter-free primal-dual policy with a 2-float self-correcting reuse estimator $(\hat{p}_{\text{new}}, \hat{p}_{\text{ver}})$ and strictly bounded $O(k)$ ghost FIFO, proving a **cost-independent $\frac{M_{\max}}{r_{\min}}k$ competitive ratio** (strictly invariant to $\beta/\alpha$ and context length $L$, even under multi-block request pinning).

<p align="center">
  <img src="paper/figures/fig1_convexity_and_gpu.png" width="95%" alt="Theorem 1 and RTX 5060 real GPU verification">
</p>

---

## Key Verified Results (1.26 Billion Real Production KV Blocks)

Our streaming C++20/`libzstd` simulator matches Harvard `PrefixSim`'s published `LRU` baseline on 656M-block `freeinference` (`16k`, `qwen3coder30b_blksz_16`) **bit-for-bit to 4 decimal places** (`61.07%` Hit / `53.33%` CSR).

| Production Trace (Cap.) | `Radix-LRU` (vLLM/SGLang) | `Radix-RR(16)` (UCSD) | **`Radix-APL` (Ours)** | `Gap-S3FIFO` (SOSP'23) | `Gap-RandComp` (Harvard) | **`Gap-APL` (Ours)** | `BeladyComp` (Oracle) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`freeinference` 16k** (656M blks) | 53.33% | 51.60% | **55.18%** | 55.30% | 65.39% | **65.12%** *(noGh: **65.63%**)* | 72.70% |
| **`freeinference` 32k** (656M blks) | 82.31% | 78.02% | **83.96%** | 82.84% | 86.68% | **86.65%** *(noGh: **86.69%**)* | 90.64% |
| **`freeinference` 64k** (656M blks) | 92.59% | 90.21% | **92.99%** | 92.54% | 93.29% | **93.34%** *(TurnP99 -39.6%!)* | 94.58% |
| **`chutes` 16k** (604M blks) | 59.98% | 54.25% | **59.93%** | 57.30% | 60.65% | **61.18%** *(TurnP99 -28.5%!)* | 68.37% |
| **`chutes` 32k** (604M blks) | 66.82% | 62.34% | **66.30%** | 64.09% | 66.67% | **67.09%** *(sole policy > LRU!)* | 71.38% |
| **`chutes` 64k** (604M blks) | 69.35% | 66.71% | **69.17%** | 68.15% | 69.28% | **69.61%** *(sole policy > LRU!)* | 72.56% |
| **`Mooncake-Conv` 4k / 16k** | 4.91% / 21.72% | 6.37% / 19.77% | **9.48% / 23.92%** | 9.50% / 20.14% | 9.16% / 24.19% | **9.88% / 24.71%** | 28.96% / 32.81% |
| **`Mooncake-Tool` 4k / 16k** | 19.49% / 35.28% | 21.26% / 33.59% | **23.86% / 37.23%** | 23.93% / 33.68% | 23.92% / 37.19% | **24.34% / 37.73%** | 40.80% / 42.60% |

- **Real RTX 5060 GPU (`Qwen2.5-7B-Instruct`, 28 layers, bf16 SDPA):** Marginal 256-token prefill latency fits $T(d) = 194.614 + 0.013472\,d$ ms with **$R^2 = 0.99979$**; causal head-recompute + stitch yields **`0.999967`** logit cosine similarity and identical top-1 next token; at $L=8192$ ($m=4$), `Tail-RR` takes **`6,292.5 ms`** (`1.22x` LRU), `LRU` takes **`5,158.1 ms`**, and `Head-RR` takes **`3,950.5 ms`** (`0.77x` LRU total, `5.2x` faster P99).
- **10-Seed Closed-Loop Metastability (950 runs):** At collapse cliff $\lambda=2.2$, `Radix-RR` collapses in **80%** of runs and `Radix-LRU` in **70%**, while `Gap-APL` drops collapse risk to **30%**.
- **1,200 Red-Team Adversarial Prefix Trees:** `Gap-APL` ranks **#1 in mean ratio (`1.54x`)** and **#1 in worst-case ratio (`11.75x`)** against `BeladyCompute`.

<p align="center">
  <img src="paper/figures/fig2_main_benchmark.png" width="95%" alt="Multi-scale benchmark across 4 production traces">
</p>

<p align="center">
  <img src="paper/figures/fig5_adversarial_and_ablation.png" width="95%" alt="Theorem 3 exact verification and Zombie-Tail ablation">
</p>

---

## Quick Start

### 1. Build & Run Smoke Tests + Exact Theorem 3 Verifier (5 seconds)
Requires `g++` (C++20 + OpenMP) and `libzstd-dev`.
```bash
make test
```

### 2. Reproduce All 5 Paper Figures & Programmatic 140-Cell Table Audit
All verified raw CSV/JSON artifacts are included in [`results/`](results/):
```bash
make figures
make audit
```

### 3. Re-Run Full 4-Trace Production Benchmarks (1.26B Blocks)
```bash
bash scripts/download_traces.sh
./bin/full_benchmark mooncake
./bin/full_benchmark freeinference
./bin/full_benchmark chutes
./bin/radix_pd_benchmark freeinference
./bin/radix_pd_benchmark chutes
```

### 4. Drop-In Header-Only `APL` Policy
```cpp
#include "apl_policy.hpp"

// 16k KV blocks, Qwen3-Coder-30B cost model linear(865, 2)
prefix_convexity::AdaptivePrefixLandlord cache(/*capacity=*/16384, /*alpha=*/865.0, /*beta=*/2.0);
auto [hits, recompute_cost] = cache.serve_request(request_block_ids);
```

---

## Repository Structure

```text
├── include/apl_policy.hpp          # Header-only Adaptive-Prefix-Landlord (APL)
├── src/
│   ├── full_benchmark.cpp          # 13-policy streaming LCP & Mooncake benchmark
│   ├── radix_pd_benchmark.cpp      # Parallel-Decay Radix-APL benchmark
│   ├── closed_loop_10seed.cpp      # 10-seed Little's Law metastability simulator
│   └── verify_thm3a_exact.cpp      # Exact 20,224x Theorem 3 verifier
├── gpu/                            # RTX 5060 Qwen2.5-7B calibration & Head-Stitch scripts
├── scripts/                        # Trace downloader, figure generator, 140-cell audit
├── results/                        # Verified CSV/JSON/TXT artifacts
└── paper/                          # 9-page PDF, LaTeX source, BibTeX, 5 vector figures
```

## Citation

```bibtex
@misc{zhang2026convexityprefix,
  title     = {The Convexity Law of Prefix Caching: Throughput--Tail-Latency Tradeoffs, the Price of Prefix-Closure, and Competitive Eviction},
  author    = {Zhang, Yuyang},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24739446},
  url       = {https://doi.org/10.5281/zenodo.24739446}
}
```
