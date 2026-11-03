#!/usr/bin/env python3
"""Check an HF -> Megatron -> HF round trip of Qwen2.5-0.5B (1 GPU: torchrun --nproc-per-node 1).

  * weights: original vs re-exported HF safetensors (bit-exact expected)
  * logits on Japanese + English sentences: original HF vs re-exported HF vs the Megatron model
    loaded from the imported checkpoint (in --dtype everywhere)
"""
import argparse

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from megatron.bridge import AutoBridge

TEXTS = [
    "日本の首都は東京であり、政治・経済・文化の中心地として知られている。",
    "大規模言語モデルの継続事前学習では、破滅的忘却を抑えることが重要な課題となる。",
    "The quick brown fox jumps over the lazy dog, and then it runs into the forest.",
    "Continued pretraining adapts a base language model to a new domain or language.",
]


def hf_logits(path, batch, dtype):
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype).cuda().eval()
    with torch.no_grad():
        out = [model(input_ids=ids).logits.float() for ids in batch]
    del model
    torch.cuda.empty_cache()
    return out


def megatron_logits(hf_path, megatron_path, batch, dtype):
    bridge = AutoBridge.from_hf_pretrained(hf_path)
    provider = bridge.to_megatron_provider(load_weights=False)
    provider.tensor_model_parallel_size = 1
    provider.pipeline_model_parallel_size = 1
    provider.pipeline_dtype = dtype
    provider.params_dtype = dtype
    provider.bf16 = dtype == torch.bfloat16
    provider.finalize()
    provider.initialize_model_parallel(seed=0)
    model = bridge.load_megatron_model(megatron_path, wrap_with_ddp=False)[0].cuda().to(dtype).eval()
    out = []
    with torch.no_grad():
        for ids in batch:
            pos = torch.arange(ids.shape[1], device="cuda").unsqueeze(0)
            out.append(model(input_ids=ids, position_ids=pos, attention_mask=None).float())
    return out


def report(name, refs, others):
    for ref, other in zip(refs, others):
        other = other[..., : ref.shape[-1]]  # Megatron may pad the vocab
        d = (ref - other).abs()
        kl = F.kl_div(other.log_softmax(-1), ref.log_softmax(-1), log_target=True, reduction="none").sum(-1).mean()
        top1 = (ref.argmax(-1) == other.argmax(-1)).float().mean()
        print(f"{name:28s} T={ref.shape[1]:3d} max|d|={d.max():7.4f} mean|d|={d.mean():.5f} "
              f"KL(ref||x)={kl:.2e} top1-agree={top1:.3f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hf", required=True, help="original HF model dir")
    p.add_argument("--megatron", required=True, help="imported Megatron checkpoint dir")
    p.add_argument("--hf-export", required=True, help="re-exported HF model dir")
    p.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    args = p.parse_args()

    a, b = load_file(f"{args.hf}/model.safetensors"), load_file(f"{args.hf_export}/model.safetensors")
    key_diff = sorted(set(a) ^ set(b))
    mismatched = [k for k in sorted(set(a) & set(b)) if not torch.equal(a[k], b[k])]
    print(f"weights: {len(a)} orig / {len(b)} exported tensors, key diff {key_diff}, "
          f"value mismatches {len(mismatched)} {mismatched[:5]}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.hf)
    batch = [torch.tensor([tok(t)["input_ids"]], device="cuda") for t in TEXTS]
    dtype = getattr(torch, args.dtype)
    ref = hf_logits(args.hf, batch, dtype)
    report(f"[{args.dtype}] HF orig vs HF exported", ref, hf_logits(args.hf_export, batch, dtype))
    report(f"[{args.dtype}] HF orig vs Megatron", ref, megatron_logits(args.hf, args.megatron, batch, dtype))


if __name__ == "__main__":
    main()
