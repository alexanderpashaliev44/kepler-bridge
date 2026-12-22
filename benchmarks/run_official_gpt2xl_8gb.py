"""
KeplerBridge Official 8 GB Dual-Die LLM Benchmark: OpenAI GPT-2 XL (1.56B FP32 = ~6.2 GB)
Proves genuine 8 GB combined VRAM utilization across BOTH 4 GB GK104 dies (kepler:0 + kepler:1)
running modern PyTorch 2.16.0 + HuggingFace Transformers on NVIDIA GRID K2!

Impossible on any single 4 GB GK104 die (~6.24 GB FP32 weights).
Shards cleanly:
  - kepler:0 (Die 0, 4 GB): wte + wpe + Transformer blocks 0..22  (~3.16 GB)
  - kepler:1 (Die 1, 4 GB): Transformer blocks 23..47 + ln_f      (~3.08 GB)
"""
import gc
import json
import os
import sys
import time

# Respect user's standard HuggingFace cache (~/.cache/huggingface or HF_HOME env var)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))

import torch
import torch_kepler
from transformers import AutoModelForCausalLM, AutoTokenizer


def run_gpt2xl_8gb(prompt: str = "NVIDIA Kepler GK104 architecture features", max_new_tokens: int = 16):
    assert torch_kepler.is_available(), "No NVIDIA Kepler (sm_3x) GPU detected"
    ndev = torch_kepler.device_count()
    total_vram_gb = sum(torch_kepler.total_vram_mb(i) for i in range(ndev)) / 1024.0
    assert total_vram_gb >= 6.5, (
        f"GPT-2 XL (~6.24 GB FP32) requires >= 6.5 GB combined Kepler VRAM (detected {ndev} GPU(s), {total_vram_gb:.2f} GB)"
    )

    torch_kepler.empty_cache()
    torch_kepler.reset_op_counters()

    print("=== Loading Official OpenAI GPT-2 XL (1.56B FP32, ~6.2 GB) ===")
    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2-xl")
    model = AutoModelForCausalLM.from_pretrained(
        "openai-community/gpt2-xl", dtype=torch.float32, attn_implementation="eager"
    )
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Loaded {total_params/1e9:.2f}B params ({total_params*4/(1024**3):.2f} GB FP32) in {time.perf_counter()-t_load0:.1f}s")

    # Keep CPU copy of wte/wpe for fast O(1) lookup (avoids 322 MB fallback copy per token)
    # while keeping full wte.weight on kepler:0 for GPU lm_head projection!
    wte_cpu = model.transformer.wte.weight.detach().clone()
    wpe_cpu = model.transformer.wpe.weight.detach().clone()

    d0 = torch.device("kepler:0")
    d1 = torch.device("kepler:1") if ndev >= 2 else d0
    split = 23 if ndev >= 2 else len(model.transformer.h)

    print(f"  Sharding across BOTH GK104 dies: [wte,wpe,h.0..{split-1}] -> kepler:0 | [h.{split}..47,ln_f] -> kepler:1")
    model.transformer.wte.to(d0)
    model.transformer.wpe.to(d0)
    for i in range(split):
        model.transformer.h[i].to(d0)
    for i in range(split, len(model.transformer.h)):
        model.transformer.h[i].to(d1)
    model.transformer.ln_f.to(d1)
    gc.collect()

    vram0 = torch_kepler.memory_allocated(0) / (1024**3)
    vram1 = (torch_kepler.memory_allocated(1) / (1024**3)) if ndev >= 2 else 0.0
    vram_tot = vram0 + vram1
    print(f"  LIVE VRAM ALLOCATED: kepler:0 = {vram0:.2f} GB | kepler:1 = {vram1:.2f} GB | TOTAL = {vram_tot:.2f} GB")
    assert vram_tot > 5.5, f"Expected >5.5 GB allocated across Kepler VRAM, got {vram_tot:.2f} GB"

    def forward_sharded(input_ids_cpu: torch.Tensor) -> torch.Tensor:
        bsz, seqlen = input_ids_cpu.shape
        pos_ids = torch.arange(seqlen, dtype=torch.long).unsqueeze(0)
        # Fast CPU O(1) table lookup -> upload tiny [1, seq, 1600] (~100 KB) to kepler:0
        h = (torch.nn.functional.embedding(input_ids_cpu, wte_cpu) +
             torch.nn.functional.embedding(pos_ids, wpe_cpu)).to(d0)
        for i in range(split):
            h = model.transformer.h[i](h)[0]
        # Cross PLX PEX8747 dual-GPU fabric (kepler:0 -> kepler:1)
        h = h.to(d1)
        for i in range(split, len(model.transformer.h)):
            h = model.transformer.h[i](h)[0]
        h = model.transformer.ln_f(h)
        # Final logits projection via wte.weight.T on kepler:0 (zero duplicate 322 MB lm_head!)
        h_last = h[:, -1, :].to(d0)
        logits = torch.mm(h_last, model.transformer.wte.weight.t())
        return logits.cpu()

    ids = tok.encode(prompt, return_tensors="pt")
    generated = ids.clone()
    t_gen0 = time.perf_counter()
    with torch.no_grad():
        for step in range(max_new_tokens):
            t_s = time.perf_counter()
            logits = forward_sharded(generated)
            next_id = torch.argmax(logits, dim=-1, keepdim=True)
            generated = torch.cat([generated, next_id], dim=-1)
            tok_txt = tok.decode(next_id[0])
            t1_str = f" T1={torch_kepler.temperature_c(1)}C" if ndev >= 2 else ""
            print(f"    step {step+1:2d}/{max_new_tokens}: {(time.perf_counter()-t_s)*1000:6.1f} ms | token={tok_txt!r} | T0={torch_kepler.temperature_c(0)}C{t1_str}")

    torch_kepler.synchronize()
    dt = time.perf_counter() - t_gen0
    tps = max_new_tokens / dt
    text = tok.decode(generated[0])
    cnt = torch_kepler.op_counters()

    print(f"\n  OUTPUT: {text}")
    print(f"  SPEED : {tps:.2f} tok/s ({dt:.2f}s for {max_new_tokens} tokens, uncached full-context)")
    print(f"  OPS   : {cnt}")

    res = {
        "model": "openai-community/gpt2-xl",
        "params_billions": round(total_params / 1e9, 3),
        "vram_die0_gb": round(vram0, 3),
        "vram_die1_gb": round(vram1, 3),
        "vram_total_gb": round(vram_tot, 3),
        "tokens_generated": max_new_tokens,
        "elapsed_s": round(dt, 2),
        "tokens_per_sec": round(tps, 2),
        "op_counters": cnt,
        "output_text": text,
    }
    out_path = os.path.join(ROOT, "results", "gpt2xl_8gb_live.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"  Saved -> {out_path}")
    return res


if __name__ == "__main__":
    run_gpt2xl_8gb()
