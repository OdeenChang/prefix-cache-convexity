# The Convexity Law of Prefix Caching

**The Price of Prefix-Closure, Throughput–Tail-Latency Tradeoffs, and Competitive Eviction for LLM Serving**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24739445.svg)](https://doi.org/10.5281/zenodo.24739445)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(13%20pages%2C%20v3)-b31b1b.svg)](paper/main.pdf)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%20%2F%20OpenMP-00599C.svg)](#quick-start)

> **Author:** Yuyang Zhang (Chengdu University of Technology)  
> **Drop-in Policy:** [`include/apl_policy.hpp`](include/apl_policy.hpp) (header-only, zero-dependency, single fixed default config C++20)

---

## Core Question & Theoretical Results

In LLM prefix caching (vLLM, SGLang, Mooncake), recomputing a missing KV block at 0-based depth $d$ incurs Transformer prefill cost $c(d) = \alpha + \beta d$: cumulative prefix cost $F(s) = \alpha s + \frac{\beta}{2}s^2$ is **strictly convex** in $s$, making missing-suffix recomputation $F(L) - F(s) = (\alpha + \beta L)x - \frac{\beta}{2}x^2$ **strictly concave** in $s$ and evicted tail length $x = L - s$. Governed by the dimensionless **Quadratic Dominance Ratio** $\rho(L) = \frac{\beta L}{2\alpha}$, this duality answers a foundational question:

> *Even if an eviction oracle knows the entire future request sequence, how much unavoidable recomputation cost does enforcing prefix-closure impose?*

1. **Theorem 1 — Tight Offline-Optimal Price of Prefix-Closure ($\Theta(1 + \rho(L))$):**  
   Under unit weights ($\beta = 0$), prefix-closed and gap-tolerant offline optima coincide identically ($\mathrm{OPT}_{\mathrm{PC}} = \mathrm{OPT}_{\mathrm{GT}}$, verified with **0/500 mismatches** via exact MILP). For $\beta > 0$, enforcing prefix-closure incurs an unavoidable recomputation penalty tightly bounded to within a factor of 2:
   $$1 + \frac{\beta(L - 1)}{2\alpha} - \varepsilon \;\le\; \max_{\sigma}\frac{\mathrm{OPT}_{\mathrm{PC}}(\sigma)}{\mathrm{OPT}_{\mathrm{GT}}(\sigma)} \;\le\; 1 + \frac{\beta(L_{\max} - 1)}{\alpha}.$$
2. **Theorem 2 — Concave-Tail Conservation Law & Head Reversal:**  
   Under Prefix-Closure ($\beta > 0, B \in (0, mL)$), uniform tail eviction (`Tail-RR` / `RR-Evict`) uniquely minimizes maximum per-return recomputation $C_{\max}$ while uniquely **maximizing aggregate compute**—approaching **$(2 - 1/m)\times$ LRU** in the attention-dominated limit ($\rho \to \infty$). Under Gap-Tolerant caching (`AsymCache` / `PrefixSim`), evicting shallow heads (`Head-RR`) reverses both metrics to **$(1/m)\times$ aggregate compute** and **$(1/m^2)\times C_{\max}$** as $\rho \to \infty$ (a $(2m-1)\times$ separation against `Tail-RR`).
3. **Theorem 3 — Exact Per-Policy Quadratic Competitive Blowup ($\Omega(k + \frac{\beta}{\alpha}k^2)$):**  
   On a shared-system-prompt branching tree, we give explicit state-invariant proofs of exact post-warmup blowup $\frac{k}{2} + \frac{\beta}{4\alpha}k(k-2)$ for `Radix-LRU`, hit-refreshed `Radix-RR`, and canonical `SIEVE` (2-phase periodic invariant), hitting **$20{,}224.0\times$** at $k=128, \beta/\alpha=5$ (with `S3-FIFO` empirically reaching **$19{,}726.5\times$**).
4. **Theorem 4 — Cost-Independent Competitiveness of Exact-Min `Gap-APL`:**  
   With a single fixed default configuration (2-float EWMA reuse estimator + bounded $O(k)$ ghost FIFO, $m_u \in [0.08, 2.0]$), exact-min `Gap-APL` achieves a **cost-independent $\frac{M_{\max}}{r_{\min}}k$ competitive ratio** invariant to $(\alpha, \beta)$ and $L$, even under multi-block serving pinning and batch eviction.

<p align="center">
  <img src="paper/figures/fig1_price_of_closure.png" width="95%" alt="Exact MILP verification of Theorem 1 (Price of Prefix-Closure)">
</p>

---

## Key Verified Results

- **Exact MILP Direct Verification of Theorem 1 ([`scripts/exact_offline_milp.py`](scripts/exact_offline_milp.py)):** 0/500 mismatches at $\beta = 0$; on fixed real production slices sweeping $\beta/\alpha \in [0, 5]$, exact offline non-cold capacity-miss penalty climbs monotonically from **$1.00\times$** to **$3.92\times$** (`freeinference`), **$2.33\times$** (`Mooncake-Tool`), and **$1.55\times$** (`Mooncake-Conv`).
- **Bit-Exact 1.26B-Block Production Benchmark:** Matches Harvard `PrefixSim`'s published `LRU` baseline on 656M-block `freeinference` (`16k`, `qwen3coder30b_blksz_16`) **bit-for-bit to 4 decimal places** (`61.07%` Hit / `53.33%` CSR).

| Production Trace (Cap.) | `Radix-LRU` (vLLM/SGLang) | `Radix-RR(16)` (UCSD) | **`Radix-APL` (Ours)** | `Gap-S3FIFO` (SOSP'23) | `Gap-RandComp` (Harvard) | **`Gap-APL(nG)`** | **`Gap-APL` (Ours)** | `BeladyC*` (Approx.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`freeinference` 16k** (656M blks) | 53.33% | 51.60% | **55.18%** | 55.30% | 65.39% | **65.63%** | **65.12%** *(+11.79 pp)* | 72.70% |
| **`freeinference` 32k** (656M blks) | 82.31% | 78.02% | **83.96%** | 82.84% | 86.68% | **86.69%** | **86.65%** | 90.64% |
| **`freeinference` 64k** (656M blks) | 92.59% | 90.21% | **92.99%** | 92.54% | 93.29% | 93.34% | **93.34%** *(TurnP99 -39.6%)* | 94.58% |
| **`chutes` 16k** (604M blks) | 59.98% | 54.25% | 59.93% | 57.30% | 60.65% | 60.59% | **61.18%** *(TurnP99 -28.5%)* | 68.37% |
| **`chutes` 32k** (604M blks) | 66.82% | 62.34% | 66.30% | 64.09% | 66.67% | 67.01% | **67.09%** *(> LRU)* | 71.38% |
| **`chutes` 64k** (604M blks) | 69.35% | 66.71% | 69.17% | 68.15% | 69.28% | 69.61% | **69.61%** *(> LRU)* | 72.56% |
| **`Mooncake-Conv` 4k / 16k** | 4.91% / 21.72% | 6.37% / 19.77% | **9.48% / 23.92%** | 9.50% / 20.14% | 9.16% / 24.19% | 10.56% / 22.81% | **9.88% / 24.71%** | 28.96% / 32.81% |
| **`Mooncake-Tool` 4k / 16k** | 19.49% / 35.28% | 21.26% / 33.59% | **23.86% / 37.23%** | 23.93% / 33.68% | 23.92% / 37.19% | 24.99% / 36.19% | **24.34% / 37.73%** | 40.80% / 42.60% |

- **3-Stage Component Ablation:** Full `Gap-APL` beats fixed-multiplier `Gap-Landlord` ($m\equiv 1$) on **14/14** settings and `LRU` on **14/14** settings; EWMA suppresses single-turn floods (`+1.30 pp` on `freeinference 16k`, `+1.69 pp` on `MC-Conv 2k`), while bounded ghost rescue eliminates EWMA over-filtering (`+1.91 pp` on `MC-Conv 16k`, `+1.54 pp` on `MC-Tool 16k`, `+0.60 pp` on `chutes 16k`).
- **20-Seed True-CRN Closed-Loop Metastability + No-Burst Control (3,800 runs, pre-generated exogenous trace + exact Algorithm 1):** On homogeneous agents at $\lambda_{\mathrm{session}} = 0.8$ (`3.64 turns/s`), `Radix-RR` loses `-13.1 pp` CSR and reverses P99 TTFT (`0.130s` vs. `0.113s` LRU); at $\lambda_{\mathrm{session}} = 2.2$, no-burst collapse is **0/20** for all five policies vs. **9/20** post-burst. On heterogeneous skew + 45% single-turn floods at $\lambda_{\mathrm{session}} = 4.5$ (no-burst **0/20** all), `Gap-APL` lowers collapse to **9/20 (45%)** vs. **11/20 (55%)** for all four baselines while retaining `15.0%` CSR (`12.0x` LRU) and cutting P99 TTFT (`2.89s` vs. `3.56s` LRU).
- **Real RTX 5060 GPU (`Qwen2.5-7B-Instruct`, 28 layers, 4-bit NF4 / bf16 SDPA):** Marginal 256-token prefill across all 9 measured depths fits $T(d) = 194.614 + 0.013472\,d$ ms ($R^2 = 0.99979$); head-recompute stitching yields mean KV rel-$L_2 = 0.0075$, logit cosine `0.999967`, identical top-1 next token on the tested 2048-token prompt; at $L=8192$ ($m=4$), estimated aggregate time (`4x` representative return median) is **`6,292.5 ms`** for `Tail-RR` (`1.22x` LRU, `1,573.1 ms` per return), **`5,158.1 ms`** for `LRU`, and **`3,950.5 ms`** for `Head-RR` (`0.77x` LRU, `987.6 ms` per return).

<p align="center">
  <img src="paper/figures/fig5_adversarial_and_ablation.png" width="98%" alt="Theorem 3 verification, APL 3-stage component ablation, and Zombie-Tail fix">
</p>

---

## Quick Start

### 1. Build & Run Smoke Tests + Exact Theorem 3 Verifier (5 seconds)
Requires `g++` (C++20 + OpenMP) and `libzstd-dev`.
```bash
make test
```

### 2. Reproduce All 5 Paper Figures & Programmatic Audit
All verified raw CSV/JSON artifacts are included in [`results/`](results/):
```bash
make figures
make audit
```

### 3. Re-Run Exact MILP Theorem 1 Verification & 20-Seed CRN Closed-Loop Sweep
```bash
python3 scripts/exact_offline_milp.py
make closed-loop-crn
```

### 4. Drop-In Header-Only `APL` Policy
```cpp
#include "apl_policy.hpp"

// 16k KV blocks, Qwen3-Coder-30B cost model linear(865, 2)
prefix_convexity::AdaptivePrefixLandlord cache(/*capacity=*/16384, /*alpha=*/865.0, /*beta=*/2.0);
auto [hits, recompute_cost] = cache.serve_request(request_block_ids);
```

---

## Citation

```bibtex
@misc{zhang2026convexityprefix,
  title     = {The Convexity Law of Prefix Caching: The Price of Prefix-Closure, Throughput--Tail-Latency Tradeoffs, and Competitive Eviction},
  author    = {Zhang, Yuyang},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24739445},
  url       = {https://doi.org/10.5281/zenodo.24739445}
}
```
