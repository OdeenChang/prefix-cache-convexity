import json, os
import numpy as np
import torch, transformers
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from transformers.cache_utils import DynamicCache

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
if hasattr(transformers.modeling_utils, "caching_allocator_warmup"):
    transformers.modeling_utils.caching_allocator_warmup = lambda *args, **kwargs: None

MODEL_ID = "/home/odeen/01-projects/zhike/models/Qwen2.5-7B-Instruct"

def get_kv(cache, li):
    if hasattr(cache, "layers"):
        return cache.layers[li].keys, cache.layers[li].values
    return cache.key_cache[li], cache.value_cache[li]

def clone_kv_slice(cache, lo, hi):
    c = DynamicCache()
    n = len(cache.layers) if hasattr(cache, "layers") else len(cache.key_cache)
    for li in range(n):
        k, v = get_kv(cache, li)
        c.update(k[:, :, lo:hi, :].contiguous(), v[:, :, lo:hi, :].contiguous(), li)
    return c

def concat_kv(c1, c2):
    c = DynamicCache()
    n = len(c1.layers) if hasattr(c1, "layers") else len(c1.key_cache)
    for li in range(n):
        k1, v1 = get_kv(c1, li)
        k2, v2 = get_kv(c2, li)
        c.update(torch.cat([k1, k2], dim=2).contiguous(),
                 torch.cat([v1, v2], dim=2).contiguous(), li)
    return c

def cuda_time_ms(fn, warmup=2, repeats=6):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(repeats):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return float(np.median(ts))

def main():
    device, dtype = "cuda", torch.bfloat16
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=bnb, device_map="cuda:0",
        local_files_only=True, attn_implementation="sdpa"
    ).eval()

    out = {}
    with torch.inference_mode():
        # 1. Exact End-to-End Logit Equivalence Check for Gap-Tolerant Head-Eviction & Recompute!
        L_chk, seg_chk = 2048, 512
        ids = torch.randint(100, 10000, (1, L_chk + 1), device=device)
        full_out = model(input_ids=ids[:, :L_chk], use_cache=True, logits_to_keep=1)
        # Recompute ONLY head [0..seg_chk], keep tail [seg_chk..L_chk] from full_out, stitch them!
        head_out = model(input_ids=ids[:, :seg_chk], use_cache=True, logits_to_keep=1)
        n_layers = len(full_out.past_key_values.layers) if hasattr(full_out.past_key_values, "layers") else len(full_out.past_key_values.key_cache)
        rel_l2_list = []
        for li in range(n_layers):
            kf, vf = get_kv(full_out.past_key_values, li)
            kh, vh = get_kv(head_out.past_key_values, li)
            num = ((kf[:, :, :seg_chk, :] - kh).float().pow(2).sum() + (vf[:, :, :seg_chk, :] - vh).float().pow(2).sum()).sqrt().item()
            den = (kf[:, :, :seg_chk, :].float().pow(2).sum() + vf[:, :, :seg_chk, :].float().pow(2).sum()).sqrt().item()
            rel_l2_list.append(num / max(1e-12, den))
        # Stitch recomputed head + cached tail and run next-token decode!
        tail_kv = clone_kv_slice(full_out.past_key_values, seg_chk, L_chk)
        stitched_kv = concat_kv(head_out.past_key_values, tail_kv)
        full_kv_copy = clone_kv_slice(full_out.past_key_values, 0, L_chk)
        next_tok = ids[:, L_chk:L_chk+1]
        next_pos = torch.tensor([[L_chk]], device=device)
        logits_full = model(input_ids=next_tok, position_ids=next_pos, past_key_values=full_kv_copy, use_cache=True).logits
        logits_stitched = model(input_ids=next_tok, position_ids=next_pos, past_key_values=stitched_kv, use_cache=True).logits
        top1_match = bool(logits_full.argmax(-1).item() == logits_stitched.argmax(-1).item())
        cos_sim = float(torch.nn.functional.cosine_similarity(logits_full.flatten().float(), logits_stitched.flatten().float(), dim=0).item())
        max_logit_diff = float((logits_full - logits_stitched).abs().max().item())
        print(f"Head-Evict + Stitch Exactness: mean_rel_L2={np.mean(rel_l2_list):.6f}, max_rel_L2={np.max(rel_l2_list):.6f}, "
              f"next_token_top1_match={top1_match}, logit_cos_sim={cos_sim:.8f}, max_logit_diff={max_logit_diff:.5f}")
        out["head_stitch_verification"] = {
            "L_tokens": L_chk, "head_recompute_tokens": seg_chk,
            "mean_kv_rel_l2": round(float(np.mean(rel_l2_list)), 6),
            "max_kv_rel_l2": round(float(np.max(rel_l2_list)), 6),
            "next_token_top1_match": top1_match,
            "logit_cosine_similarity": round(cos_sim, 8),
            "max_logit_abs_diff": round(max_logit_diff, 5),
        }
        del full_out, head_out, tail_kv, stitched_kv, full_kv_copy
        torch.cuda.empty_cache()

        # 2. Theorem 1 Real-GPU Wall-Clock Verification at L=8192 (m=4, seg=2048) via vLLM/SGLang 2048-token Chunked Prefill
        L, m = 8192, 4
        seg = L // m  # 2048
        full_ids = torch.randint(100, 10000, (1, L), device=device)
        def run_lru_chunked():
            kv = DynamicCache()
            for off in range(0, L, seg):
                pos = torch.arange(off, off + seg, device=device).unsqueeze(0)
                _ = model(input_ids=full_ids[:, off:off+seg], position_ids=pos,
                          past_key_values=kv, use_cache=True, logits_to_keep=1)
        lru_ms = cuda_time_ms(run_lru_chunked, warmup=1, repeats=4)
        # Build prefix KV of length 6144 chunked
        base = DynamicCache()
        for off in range(0, L - seg, seg):
            pos = torch.arange(off, off + seg, device=device).unsqueeze(0)
            _ = model(input_ids=full_ids[:, off:off+seg], position_ids=pos,
                      past_key_values=base, use_cache=True, logits_to_keep=1)
        tail_ids = full_ids[:, L - seg:]
        tail_pos = torch.arange(L - seg, L, device=device).unsqueeze(0)
        def run_tail():
            base.crop(L - seg)
            _ = model(input_ids=tail_ids, position_ids=tail_pos, past_key_values=base, use_cache=True, logits_to_keep=1)
        tail_1_ms = cuda_time_ms(run_tail, warmup=1, repeats=4)
        del base
        torch.cuda.empty_cache()
        head_1_ms = cuda_time_ms(lambda: model(input_ids=full_ids[:, :seg], use_cache=True, logits_to_keep=1), warmup=1, repeats=4)
        tail_tot, head_tot = m * tail_1_ms, m * head_1_ms
        print(f"L=8192 (m=4): LRU={lru_ms:.1f}ms | Tail-RR={tail_tot:.1f}ms ({tail_tot/lru_ms:.2f}x LRU, max={tail_1_ms:.1f}ms) | "
              f"Head-RR={head_tot:.1f}ms ({head_tot/lru_ms:.2f}x LRU, max={head_1_ms:.1f}ms) | Tail/Head={tail_tot/head_tot:.2f}x")
        out["theorem1_gpu_8192"] = {
            "L_tokens": L, "m_trajectories": m, "seg_tokens": seg,
            "lru_total_ms": round(lru_ms, 2), "lru_max_ms": round(lru_ms, 2),
            "tail_rr_total_ms": round(tail_tot, 2), "tail_rr_max_ms": round(tail_1_ms, 2),
            "tail_rr_over_lru": round(tail_tot / lru_ms, 4),
            "head_rr_total_ms": round(head_tot, 2), "head_rr_max_ms": round(head_1_ms, 2),
            "head_rr_over_lru": round(head_tot / lru_ms, 4),
            "tail_over_head_ratio": round(tail_tot / head_tot, 4),
        }

    # Merge into rtx5060_calibration.json
    p = "/home/odeen/01-projects/prefix-cache-theory/results/rtx5060_calibration.json"
    d = json.load(open(p))
    d.update(out)
    json.dump(d, open(p, "w"), indent=2)
    print("Updated", p)

if __name__ == "__main__":
    main()
