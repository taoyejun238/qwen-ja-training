#!/usr/bin/env python3
"""vLLM generation throughput for a model shape with random weights (load_format="dummy").

Speed does not depend on the weight values, so only config.json + tokenizer are needed. Every sequence generates
exactly --max-tokens tokens (ignore_eos), i.e. the RL rollout cost without the long-tail effect of uneven lengths.
Reports generated tokens/s for several numbers of concurrent sequences.

    python scripts/bench_vllm.py --model models/Qwen2.5-7B --tp 1 --seqs 32,128,512
"""
import argparse
import json
import random
import time

from vllm import LLM, SamplingParams


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/Qwen2.5-7B")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--seqs", default="32,128,512", help="comma-separated numbers of concurrent sequences")
    p.add_argument("--n", type=int, default=8, help="samples per prompt (GRPO group size)")
    p.add_argument("--prompt-len", type=int, default=200)
    p.add_argument("--max-tokens", type=int, default=400)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    llm = LLM(model=args.model, load_format="dummy", tensor_parallel_size=args.tp, max_model_len=2048,
              gpu_memory_utilization=0.85, seed=0)
    rng = random.Random(0)
    sp = SamplingParams(n=args.n, max_tokens=args.max_tokens, ignore_eos=True, temperature=1.0, seed=0)

    def prompts(k):
        return [{"prompt_token_ids": [rng.randrange(1000, 100000) for _ in range(args.prompt_len)]} for _ in range(k)]

    llm.generate(prompts(max(1, 32 // args.n)), sp, use_tqdm=False)  # warm-up (CUDA graphs, allocator)
    res = []
    for s in [int(x) for x in args.seqs.split(",")]:
        t = time.time()
        out = llm.generate(prompts(max(1, s // args.n)), sp, use_tqdm=False)
        dt = time.time() - t
        gen = sum(len(o.token_ids) for r in out for o in r.outputs)
        res.append({"tp": args.tp, "seqs": s, "generated_tokens": gen, "seconds": dt, "tokens_per_s": gen / dt})
        print(f"tp={args.tp} seqs={s}: {gen} tokens in {dt:.1f}s = {gen / dt:,.0f} tokens/s", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
