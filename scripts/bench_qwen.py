#!/usr/bin/env python3
"""Training throughput of Qwen2.5-7B / 32B with Megatron Bridge on mock data (parallel-topology experiments).

Model shapes come from the Megatron Bridge recipes (qwen25_7b / qwen25_32b); the real Qwen2.5 vocabulary (152,064)
is used so the logits layer costs what it costs in real training. Throughput only: no checkpoints, no eval.

    torchrun --nnodes 2 --nproc-per-node 8 ... scripts/bench_qwen.py --size 7b --tp 4 --sp --mbs 1 --gbs 128
"""
import argparse
import importlib

import torch

from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain

QWEN25_VOCAB = 152064


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--size", choices=["7b", "32b"], default="7b")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--pp", type=int, default=1)
    p.add_argument("--cp", type=int, default=1)
    p.add_argument("--sp", action="store_true", help="sequence parallelism (needs tp > 1)")
    p.add_argument("--mbs", type=int, default=1)
    p.add_argument("--gbs", type=int, default=128)
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--recompute", choices=["none", "selective", "full"], default="none")
    p.add_argument("--iters", type=int, default=15)
    p.add_argument("--overlap", action="store_true",
                   help="overlap the data-parallel grad reduce-scatter / param all-gather with compute (recipe: off)")
    p.add_argument("--no-nan-check", action="store_true", help="skip the recipe's per-step NaN check of the gradients")
    p.add_argument("--nsys", default=None, metavar="START:END:NRANKS",
                   help="mark steps START..END for nsys (cudaProfilerStart/Stop) on global ranks 0..NRANKS-1; "
                        "run under nsys profile --capture-range=cudaProfilerApi")
    args = p.parse_args()

    recipe = importlib.import_module(f"megatron.bridge.recipes.qwen.qwen25_{args.size}")
    cfg = recipe.pretrain_config(mock=True, tensor_parallelism=args.tp, pipeline_parallelism=args.pp,
                                 context_parallelism=args.cp, sequence_parallelism=args.sp,
                                 pipeline_parallelism_dtype=torch.bfloat16 if args.pp > 1 else None,
                                 train_iters=args.iters, global_batch_size=args.gbs, micro_batch_size=args.mbs,
                                 seq_length=args.seq, lr_warmup_iters=1)
    cfg.tokenizer.vocab_size = QWEN25_VOCAB
    if args.recompute == "full":
        cfg.model.recompute_granularity, cfg.model.recompute_method, cfg.model.recompute_num_layers = "full", "uniform", 1
    elif args.recompute == "selective":
        cfg.model.recompute_granularity = "selective"
    if args.overlap:
        cfg.ddp.overlap_grad_reduce = True
        cfg.ddp.overlap_param_gather = True
    if args.no_nan_check:
        cfg.ddp.check_for_nan_in_grad = False
    cfg.train.eval_interval = 10**6
    cfg.train.eval_iters = 0
    cfg.checkpoint.save = None
    cfg.checkpoint.load = None
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.logger.tensorboard_dir = None
    if args.nsys:
        from megatron.bridge.training.config import ProfilingConfig
        start, end, nranks = (int(x) for x in args.nsys.split(":"))
        cfg.profiling = ProfilingConfig(use_nsys_profiler=True, profile_step_start=start, profile_step_end=end,
                                        profile_ranks=list(range(nranks)))

    pretrain(config=cfg, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
