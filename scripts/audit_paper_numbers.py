import csv, json, re

tex = open("paper/main.tex").read()

# 1. Abstract character count check (arXiv strict limit: 1,920 chars)
m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
abs_raw = m.group(1).strip()
# Clean LaTeX formatting roughly to estimate plain-text abstract length for arXiv submission box
abs_plain = re.sub(r"\\(textbf|emph|texttt)\{([^}]*)\}", r"\2", abs_raw)
abs_plain = re.sub(r"\s+", " ", abs_plain).strip()
print(f"[1] Abstract length: raw={len(abs_raw)} chars, plain={len(abs_plain)} chars (arXiv limit: 1920)")
if len(abs_plain) > 1920:
    print("  WARNING: Abstract exceeds arXiv 1920-char limit! Must trim slightly.")

# 2. Programmatically verify EVERY cell of Table 1 against results/master_benchmark.csv!
mb = list(csv.DictReader(open("results/master_benchmark.csv")))
by_key = {(r["trace"], int(r["cache_size"]), r["policy"]): r for r in mb}

trace_map = {"freeinf.": "freeinference", "chutes": "chutes", "MC-Conv": "Mooncake-Conv", "MC-Tool": "Mooncake-Tool"}
cap_map = {"2k": 2048, "4k": 4096, "8k": 8192, "16k": 16384, "32k": 32768, "64k": 65536}
pol_cols = ["Radix-LRU", "Radix-RR(16)", "Radix-APL", "Gap-S3FIFO", "Gap-SIEVE",
            "Gap-GDSF-Comp", "Gap-RandComp", "Gap-APL(noGh)", "Gap-APL", "Gap-BeladyComp"]

cur_trace = None
checked_cells = 0
errors = 0
in_tab = False
for line in tex.splitlines():
    if "\\label{tab:main}" in line:
        in_tab = True
    if in_tab and "\\end{tabular}" in line:
        break
    if not in_tab:
        continue
    tm = re.search(r"\\multirow\{\d+\}\{\*\}\{\\texttt\{([^}]+)\}\}", line)
    if tm:
        cur_trace = trace_map[tm.group(1)]
        continue
    if line.strip().startswith("& ") and " / " in line:
        parts = [p.strip() for p in line.split("&")]
        cap_str = parts[1].strip()
        C = cap_map[cap_str]
        cells = parts[2:]
        assert len(cells) == len(pol_cols), f"Expected {len(pol_cols)} cols, got {len(cells)} in {line}"
        for pol, cell in zip(pol_cols, cells):
            clean = re.sub(r"\\(textbf|underline)\{([^}]*)\}", r"\2", cell)
            clean = re.sub(r"\\(textbf|underline)\{([^}]*)\}", r"\2", clean)
            clean = clean.replace("\\\\", "").strip()
            csr_s, p99_s = [x.strip() for x in clean.split("/")]
            csr_tex = float(csr_s)
            r = by_key[(cur_trace, C, pol)]
            csr_csv = round(float(r["csr_pct"]), 2)
            # Check TurnP99 formatting
            p99_csv = float(r["turn_p99"])
            if p99_s.endswith("M"):
                p99_tex = float(p99_s[:-1]) * 1e6
                tol = 0.06e6 if "." in p99_s and len(p99_s.split(".")[1]) == 2 else 0.006e6
            elif p99_s.endswith("k"):
                p99_tex = float(p99_s[:-1]) * 1e3
                tol = 0.06e3
            else:
                p99_tex = float(p99_s)
                tol = 1.0
            checked_cells += 1
            if abs(csr_tex - csr_csv) > 0.011:
                print(f"  CSR MISMATCH: {cur_trace} {C} {pol}: tex={csr_tex} vs csv={csr_csv}")
                errors += 1
            if abs(p99_tex - p99_csv) > tol:
                print(f"  P99 MISMATCH: {cur_trace} {C} {pol}: tex={p99_s} ({p99_tex:.0f}) vs csv={p99_csv:.0f}")
                errors += 1

print(f"[2] Table 1 cell-by-cell audit: checked {checked_cells} cells (14 rows x 10 cols = 140), errors = {errors}")

# 3. Verify RTX 5060 numbers in prose against rtx5060_calibration.json
cal = json.load(open("results/rtx5060_calibration.json"))
checks = [
    ("192.82", f"{cal['depth_sweep'][0]['pure_prefill_ms']:.2f}"),
    ("414.13", f"{cal['depth_sweep'][-1]['pure_prefill_ms']:.2f}"),
    ("0.99979", f"{cal['linear_fit']['r_squared']:.5f}"),
    ("0.999967", f"{cal['head_stitch_verification']['logit_cosine_similarity']:.6f}"),
    ("5,158.1", f"{cal['theorem1_gpu_8192']['lru_total_ms']:,.1f}"),
    ("6,292.5", f"{cal['theorem1_gpu_8192']['tail_rr_total_ms']:,.1f}"),
    ("3,950.5", f"{cal['theorem1_gpu_8192']['head_rr_total_ms']:,.1f}"),
    ("987.6", f"{cal['theorem1_gpu_8192']['head_rr_max_ms']:.1f}"),
]
gpu_err = 0
for s_tex, s_json in checks:
    if s_tex not in tex or s_tex != s_json:
        print(f"  GPU MISMATCH: expected {s_json} in tex, found={s_tex in tex}")
        gpu_err += 1
print(f"[3] RTX 5060 GPU calibration audit: checked {len(checks)} numbers, errors = {gpu_err}")
