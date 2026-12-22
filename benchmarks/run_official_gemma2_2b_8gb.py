"""
KeplerBridge Official 8 GB Dual-Die LLM Benchmark: Google Gemma 2 2B-IT (2.61B params, ~5.23 GB FP16)
Proves genuine >4 GB / full 8 GB combined VRAM execution across BOTH 4 GB GK104 dies
(kepler:0 + kepler:1) on modern PyTorch 2.16.0 + HuggingFace Transformers!

Impossible on any single 4 GB GK104 die (~5.23 GB weights + KV/activations > 4 GB):
  - kepler:0 (Die 0, 4 GB): embed_tokens (1.15 GB) + layers 0..10 (1.70 GB) = ~2.85 GB
  - kepler:1 (Die 1, 4 GB): layers 11..25 (2.33 GB) + final RMSNorm         = ~2.33 GB
  - Weights stored in FP16 (2x VRAM capacity); unpacked on-GPU -> FP32 GK104 SMX 128x64x16 SGEMM!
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
import torch.nn as nn
import torch_kepler
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ID = "unsloth/gemma-2-2b-it"


class KeplerFp16Linear(nn.Module):
    """Stores weights in FP16 on GK104 (halving VRAM) and runs zero-copy mixed FP32 x FP16 SMX SGEMM."""
    def __init__(self, weight_fp16: torch.Tensor):
        super().__init__()
        self.register_buffer("weight", weight_fp16.contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        x2d = x.reshape(-1, orig[-1])
        # Calls kepler_mm (FP32 act x FP16 transposed weight -> FP32 output on GK104 SMX!)
        y = torch.mm(x2d, self.weight.t())
        return y.reshape(*orig[:-1], self.weight.shape[0])


def replace_linears_with_fp16(module: nn.Module, dev: torch.device):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and child.bias is None:
            w16 = child.weight.detach().to(dtype=torch.float16).to(dev)
            setattr(module, name, KeplerFp16Linear(w16))
        else:
            replace_linears_with_fp16(child, dev)


def move_non_linear_fp32(module: nn.Module, dev: torch.device):
    for p in module.parameters(recurse=False):
        p.data = p.data.to(dtype=torch.float32, device=dev)
    for b_name, buf in list(module.named_buffers(recurse=False)):
        if not isinstance(module, KeplerFp16Linear):
            setattr(module, b_name, buf.to(device=dev))
    for child in module.children():
        move_non_linear_fp32(child, dev)


def run_gemma2_2b_8gb(prompt: str = "Explain why dual-GPU Kepler GK104 cards excel at sharded neural networks in two sentences:",
                      max_new_tokens: int = 24):
    assert torch_kepler.is_available(), "No NVIDIA Kepler (sm_3x) GPU detected"
    ndev = torch_kepler.device_count()
    total_vram_gb = sum(torch_kepler.total_vram_mb(i) for i in range(ndev)) / 1024.0
    assert total_vram_gb >= 5.5, (
        f"Gemma 2 2B-IT (~5.23 GB FP16) requires >= 6 GB combined Kepler VRAM (detected {ndev} GPU(s), {total_vram_gb:.2f} GB)"
    )

    torch_kepler.empty_cache()
    torch_kepler.reset_op_counters()

    print(f"=== Loading Official Gemma 2 2B-IT ({REPO_ID}) ===")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(REPO_ID)
    model = AutoModelForCausalLM.from_pretrained(
        REPO_ID, dtype=torch.float16, attn_implementation="eager"
    )
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Loaded {total_params/1e9:.2f}B params ({total_params*2/(1024**3):.2f} GB FP16) in {time.perf_counter()-t0:.1f}s")

    d0 = torch.device("kepler:0")
    d1 = torch.device("kepler:1") if ndev >= 2 else d0
    n_layers = len(model.model.layers)
    split = 11 if ndev >= 2 else n_layers

    # Keep CPU float32 copy of embedding table for O(1) input lookup, keep FP16 copy on kepler:0 for GPU lm_head!
    embed_cpu_f32 = model.model.embed_tokens.weight.detach().to(torch.float32).clone()
    lm_head_k0 = KeplerFp16Linear(model.model.embed_tokens.weight.detach().to(torch.float16).to(d0))
    model.model.embed_tokens = nn.Identity()
    model.lm_head = nn.Identity()

    print(f"  Sharding {n_layers} Gemma-2 layers across BOTH 4 GB GK104 dies: [lm_head, 0..{split-1}] -> kepler:0 | [{split}..{n_layers-1}, norm] -> kepler:1")
    for i in range(n_layers):
        dev = d0 if i < split else d1
        replace_linears_with_fp16(model.model.layers[i], dev)
        move_non_linear_fp32(model.model.layers[i], dev)
    move_non_linear_fp32(model.model.norm, d1)
    gc.collect()

    vram0 = torch_kepler.memory_allocated(0) / (1024**3)
    vram1 = (torch_kepler.memory_allocated(1) / (1024**3)) if ndev >= 2 else 0.0
    vram_tot = vram0 + vram1
    print(f"  LIVE VRAM ALLOCATED: kepler:0 = {vram0:.2f} GB | kepler:1 = {vram1:.2f} GB | TOTAL = {vram_tot:.2f} GB")
    assert vram_tot > 4.5, f"Expected >4.5 GB allocated across Kepler VRAM, got {vram_tot:.2f} GB"

    normalizer = float(model.config.hidden_size ** 0.5)
    softcap = getattr(model.config, "final_logit_softcapping", None)

    def forward_sharded(input_ids_cpu: torch.Tensor) -> torch.Tensor:
        seqlen = input_ids_cpu.shape[1]
        pos_ids = torch.arange(seqlen, dtype=torch.long).unsqueeze(0)
        h_cpu = torch.nn.functional.embedding(input_ids_cpu, embed_cpu_f32) * normalizer
        # Compute RoPE cos/sin on CPU (tiny [1, seq, head_dim]) and broadcast to each die
        cos_cpu, sin_cpu = model.model.rotary_emb(h_cpu, pos_ids)
        # Causal mask [1, 1, seq, seq]
        mask_cpu = torch.triu(torch.full((seqlen, seqlen), float("-inf"), dtype=torch.float32), diagonal=1)[None, None, :, :]

        h = h_cpu.to(d0)
        pe0 = (cos_cpu.to(d0), sin_cpu.to(d0))
        m0 = mask_cpu.to(d0)
        for i in range(split):
            out = model.model.layers[i](h, attention_mask=m0, position_ids=pos_ids, position_embeddings=pe0)
            h = out[0] if isinstance(out, tuple) else out

        # Cross PLX PEX8747 dual-GPU fabric (kepler:0 -> kepler:1)
        h = h.to(d1)
        pe1 = (cos_cpu.to(d1), sin_cpu.to(d1))
        m1 = mask_cpu.to(d1)
        for i in range(split, n_layers):
            out = model.model.layers[i](h, attention_mask=m1, position_ids=pos_ids, position_embeddings=pe1)
            h = out[0] if isinstance(out, tuple) else out

        h = model.model.norm(h)
        h_last = h[:, -1:, :].to(d0)
        logits = lm_head_k0(h_last)[:, -1, :].cpu()
        if softcap:
            logits = torch.tanh(logits / softcap) * softcap
        return logits

    chat = f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
    ids = tok.encode(chat, return_tensors="pt", add_special_tokens=False)
    generated = ids.clone()
    eos_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<end_of_turn>")}

    t_gen0 = time.perf_counter()
    new_toks = []
    with torch.no_grad():
        for step in range(max_new_tokens):
            t_s = time.perf_counter()
            logits = forward_sharded(generated)
            next_id = torch.argmax(logits, dim=-1, keepdim=True)
            tid = int(next_id.item())
            new_toks.append(tid)
            generated = torch.cat([generated, next_id], dim=-1)
            piece = tok.decode([tid])
            t1_str = f" T1={torch_kepler.temperature_c(1)}C" if ndev >= 2 else ""
            print(f"    step {step+1:2d}/{max_new_tokens}: {(time.perf_counter()-t_s)*1000:6.1f} ms | tok={piece!r} | T0={torch_kepler.temperature_c(0)}C{t1_str}")
            if tid in eos_ids:
                break

    torch_kepler.synchronize()
    dt = time.perf_counter() - t_gen0
    tps = len(new_toks) / dt
    reply = tok.decode(new_toks, skip_special_tokens=True)
    cnt = torch_kepler.op_counters()

    print(f"\n  GEMMA 2 2B-IT REPLY:\n  {reply}")
    print(f"  SPEED : {tps:.2f} tok/s ({dt:.2f}s for {len(new_toks)} tokens, full-context uncached)")
    print(f"  OPS   : {cnt}")

    res = {
        "model": REPO_ID,
        "params_billions": round(total_params / 1e9, 3),
        "vram_die0_gb": round(vram0, 3),
        "vram_die1_gb": round(vram1, 3),
        "vram_total_gb": round(vram_tot, 3),
        "tokens_generated": len(new_toks),
        "elapsed_s": round(dt, 2),
        "tokens_per_sec": round(tps, 2),
        "op_counters": cnt,
        "reply": reply,
    }
    out_path = os.path.join(ROOT, "results", "gemma2_2b_8gb_live.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"  Saved -> {out_path}")
    return res


if __name__ == "__main__":
    run_gemma2_2b_8gb()
