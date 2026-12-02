import json
import os
import time
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from transformers.cache_utils import DynamicCache

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# Disable warmup allocator spike on 8GB GPU
if hasattr(transformers.modeling_utils, "caching_allocator_warmup"):
    transformers.modeling_utils.caching_allocator_warmup = lambda *args, **kwargs: None

MODEL_ID = "/home/odeen/01-projects/zhike/models/Qwen2.5-7B-Instruct"

def cuda_time_ms(fn, warmup=2, repeats=8):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return float(np.median(times)), float(np.std(times))

def make_dummy_kv(model, seq_len, device, dtype):
    """Build a valid DynamicCache of length seq_len for Qwen2.5-7B-Instruct (GQA: 4 KV heads, head_dim=128)."""
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_kv_heads = cfg.num_key_value_heads
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    cache = DynamicCache()
    for layer_idx in range(n_layers):
        k = torch.randn((1, n_kv_heads, seq_len, head_dim), device=device, dtype=dtype)
        v = torch.randn((1, n_kv_heads, seq_len, head_dim), device=device, dtype=dtype)
        cache.update(k, v, layer_idx)
    return cache

def get_kv_tensors(cache, layer_idx):
    if hasattr(cache, "layers"):
        lay = cache.layers[layer_idx]
        return lay.keys, lay.values
    return cache.key_cache[layer_idx], cache.value_cache[layer_idx]

def clone_kv_prefix(cache, prefix_len):
    new_c = DynamicCache()
    n_layers = len(cache.layers) if hasattr(cache, "layers") else len(cache.key_cache)
    for layer_idx in range(n_layers):
        k, v = get_kv_tensors(cache, layer_idx)
        new_c.update(k[:, :, :prefix_len, :].contiguous(), v[:, :, :prefix_len, :].contiguous(), layer_idx)
    return new_c

def main():
    device = "cuda"
    dtype = torch.bfloat16
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
    )
    print(f"Loading {MODEL_ID} (local_files_only=True, 4-bit NF4 + bf16 SDPA)...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_cfg,
        device_map="cuda:0",
        local_files_only=True,
        attn_implementation="sdpa",
    )
    model.eval()
    print(f"Loaded. Allocated VRAM: {torch.cuda.memory_allocated()/1024**2:.0f} MiB")

    # 1. Measure marginal recomputation latency of a 256-token block at prefix depths d = 0 .. 16384
    chunk = 256
    depths = [0, 512, 1024, 2048, 4096, 6144, 8192, 12288, 16384]
    depth_results = []
    print("\n=== Part 1: Marginal 256-Token Block Prefill Latency vs Prefix Depth (Qwen2.5-7B on RTX 5060) ===")
    with torch.inference_mode():
        for d in depths:
            inp = torch.randint(100, 10000, (1, chunk), device=device)
            pos_ids = torch.arange(d, d + chunk, device=device).unsqueeze(0)
            if d == 0:
                def run_fn():
                    _ = model(input_ids=inp, position_ids=pos_ids, use_cache=True, logits_to_keep=1)
                med_ms, std_ms = cuda_time_ms(run_fn, warmup=2, repeats=8)
                clone_ms = 0.0
            else:
                base_kv = make_dummy_kv(model, d, device, dtype)
                def run_fn():
                    base_kv.crop(d)
                    _ = model(input_ids=inp, position_ids=pos_ids, past_key_values=base_kv, use_cache=True, logits_to_keep=1)
                med_ms, std_ms = cuda_time_ms(run_fn, warmup=2, repeats=8)
                clone_ms = 0.0
                del base_kv
                torch.cuda.empty_cache()
            pure_ms = max(0.01, med_ms - clone_ms)
            depth_results.append({
                "depth_tokens": d,
                "chunk_tokens": chunk,
                "total_ms": round(med_ms, 3),
                "clone_ms": round(clone_ms, 3),
                "pure_prefill_ms": round(pure_ms, 3),
                "std_ms": round(std_ms, 3),
            })
            print(f"  depth={d:5d} tok | pure_prefill={pure_ms:7.2f} ms (raw={med_ms:.2f}, clone={clone_ms:.2f})")

    # Linear fit: pure_prefill_ms = alpha_ms + beta_ms * depth_tokens
    xs = np.array([r["depth_tokens"] for r in depth_results], dtype=np.float64)
    ys = np.array([r["pure_prefill_ms"] for r in depth_results], dtype=np.float64)
    beta_tok, alpha_ms = np.polyfit(xs, ys, 1)
    y_pred = alpha_ms + beta_tok * xs
    ss_res = np.sum((ys - y_pred) ** 2)
    ss_tot = np.sum((ys - np.mean(ys)) ** 2)
    r2 = 1.0 - ss_res / ss_tot
    crossover_tok = alpha_ms / max(1e-12, beta_tok)
    print(f"\nLinear Fit (256-tok block): T(d) = {alpha_ms:.3f} + {beta_tok:.6f} * d  (R^2 = {r2:.5f}, crossover = {crossover_tok:.0f} tokens)")

    # 2. Real-GPU Wall-Clock Verification of Theorem 1 (m=4 trajectories, L=4096 tokens, evict B=4096 total)
    #    - LRU: 1 full prefill [0..4096]
    #    - Tail-RR: 4 suffix prefills [3072..4096] attending to cached [0..3072]
    #    - Head-RR: 4 head prefills [0..1024] (causal independence check!)
    print("\n=== Part 2: Real-GPU Wall-Clock Verification of Theorem 1 (m=4, L=4096, B=4096) ===")
    L = 4096
    m = 4
    seg = L // m  # 1024 tokens
    with torch.inference_mode():
        full_ids = torch.randint(100, 10000, (1, L), device=device)
        # Verify causal KV exactness for Head-RR: KV of [0..1024] computed alone == KV of [0..1024] inside full [0..4096]
        out_full = model(input_ids=full_ids, use_cache=True, logits_to_keep=1)
        out_head = model(input_ids=full_ids[:, :seg], use_cache=True, logits_to_keep=1)
        max_kv_diff = 0.0
        n_layers = len(out_full.past_key_values.layers) if hasattr(out_full.past_key_values, "layers") else len(out_full.past_key_values.key_cache)
        for li in range(n_layers):
            kf, vf = get_kv_tensors(out_full.past_key_values, li)
            kh, vh = get_kv_tensors(out_head.past_key_values, li)
            diff = max((kf[:, :, :seg, :] - kh).abs().max().item(),
                       (vf[:, :, :seg, :] - vh).abs().max().item())
            max_kv_diff = max(max_kv_diff, diff)
        print(f"  Causal Head-Recompute KV Equivalence Check (bf16, all 28 layers): max |diff| = {max_kv_diff:.6f}")

        # Time LRU (1 full prefill 0 -> 4096)
        lru_1_ms, _ = cuda_time_ms(lambda: model(input_ids=full_ids, use_cache=True, logits_to_keep=1), warmup=2, repeats=6)
        lru_tot_ms = lru_1_ms
        lru_max_ms = lru_1_ms

        # Time Tail-RR (4 suffix prefills 3072 -> 4096 against cached 0..3072)
        prefix_3072 = clone_kv_prefix(out_full.past_key_values, L - seg)
        tail_ids = full_ids[:, L - seg:]
        tail_pos = torch.arange(L - seg, L, device=device).unsqueeze(0)
        def run_tail():
            prefix_3072.crop(L - seg)
            _ = model(input_ids=tail_ids, position_ids=tail_pos,
                      past_key_values=prefix_3072, use_cache=True, logits_to_keep=1)
        tail_1_ms, _ = cuda_time_ms(run_tail, warmup=2, repeats=6)
        tail_tot_ms = m * tail_1_ms
        tail_max_ms = tail_1_ms

        # Time Head-RR (4 head prefills 0 -> 1024)
        head_ids = full_ids[:, :seg]
        head_1_ms, _ = cuda_time_ms(lambda: model(input_ids=head_ids, use_cache=True, logits_to_keep=1), warmup=2, repeats=6)
        head_tot_ms = m * head_1_ms
        head_max_ms = head_1_ms

        print(f"  LRU (wipe 1x 4096):           Total = {lru_tot_ms:7.2f} ms | Max(P99) = {lru_max_ms:7.2f} ms")
        print(f"  Tail-RR (4x [3072..4096]):    Total = {tail_tot_ms:7.2f} ms ({tail_tot_ms/lru_tot_ms:.2f}x LRU!) | Max(P99) = {tail_max_ms:7.2f} ms")
        print(f"  Head-RR (4x [0..1024]):       Total = {head_tot_ms:7.2f} ms ({head_tot_ms/lru_tot_ms:.2f}x LRU!) | Max(P99) = {head_max_ms:7.2f} ms")
        print(f"  Real-GPU Price of Prefix-Closure (Tail-RR / Head-RR): Total = {tail_tot_ms/head_tot_ms:.2f}x | Max = {tail_max_ms/head_max_ms:.2f}x")

    out_json = {
        "gpu": torch.cuda.get_device_name(0),
        "model": MODEL_ID,
        "quantization": "4-bit NF4 weights, bf16 SDPA attention",
        "depth_sweep": depth_results,
        "linear_fit": {
            "chunk_tokens": chunk,
            "alpha_ms": round(float(alpha_ms), 4),
            "beta_ms_per_token": round(float(beta_tok), 7),
            "r_squared": round(float(r2), 6),
            "crossover_tokens": round(float(crossover_tok), 1),
        },
        "theorem1_gpu_verification": {
            "L_tokens": L,
            "m_trajectories": m,
            "evict_per_traj_tokens": seg,
            "causal_kv_max_abs_diff_bf16": round(float(max_kv_diff), 6),
            "lru_total_ms": round(lru_tot_ms, 3),
            "lru_max_ms": round(lru_max_ms, 3),
            "tail_rr_total_ms": round(tail_tot_ms, 3),
            "tail_rr_max_ms": round(tail_max_ms, 3),
            "tail_rr_over_lru_total": round(tail_tot_ms / lru_tot_ms, 4),
            "head_rr_total_ms": round(head_tot_ms, 3),
            "head_rr_max_ms": round(head_max_ms, 3),
            "head_rr_over_lru_total": round(head_tot_ms / lru_tot_ms, 4),
            "tail_over_head_ratio": round(tail_tot_ms / head_tot_ms, 4),
        },
    }
    out_path = "/home/odeen/01-projects/prefix-cache-theory/results/rtx5060_calibration.json"
    with open(out_path, "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"\nSaved hardware calibration to {out_path}")

if __name__ == "__main__":
    main()
