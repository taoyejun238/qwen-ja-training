#!/usr/bin/env python3
"""Phase 6: Megatron Bridge throughput of a GPT-3 6.7B-shaped model with TP=8 on one node, SP on vs off.

Same shape as llm.c-parallel's `gpt3:c4096` benchmark: 32 layers, d_model 4096, 32 heads, MLP 4x (GELU), LayerNorm,
biases, learned position embeddings, tied embeddings, vocab 50257 padded to 50304, T=1024, DP=1 (one micro-batch
of B sequences per step), no activation recomputation, mock data. Throughput only (no checkpoints, no eval).

    torchrun --nproc-per-node 8 scripts/bench_gpt3_6p7b.py --batch 8 --sp
"""
import argparse

from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.bridge.recipes.gpt.gpt3_175b import pretrain_config
from megatron.bridge.training.comm_overlap import CommOverlapConfig
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=8, help="sequences per step (= micro batch, DP=1)")
    p.add_argument("--sp", action="store_true", help="sequence parallelism on top of TP=8")
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--tb-dir", default=None)
    args = p.parse_args()

    # base: the GPT-3 recipe (bf16 mixed precision, distributed fused Adam, mock data); TP comm overlap off
    # (its userbuffer config is for H100 / TP=4 / hidden 12288)
    cfg = pretrain_config(mock=True, tensor_parallelism=8, pipeline_parallelism=1, pipeline_parallelism_dtype=None,
                          virtual_pipeline_parallelism=None, sequence_parallelism=args.sp, train_iters=args.iters,
                          global_batch_size=args.batch, micro_batch_size=args.batch, seq_length=1024,
                          lr=3e-4, lr_warmup_iters=1, comm_overlap_config=CommOverlapConfig(tp_comm_overlap=False))
    cfg.model = GPTModelProvider(
        num_layers=32, hidden_size=4096, ffn_hidden_size=16384, num_attention_heads=32, seq_length=1024,
        hidden_dropout=0.0, attention_dropout=0.0, bias_activation_fusion=True, bias_dropout_fusion=True,
        make_vocab_size_divisible_by=16,  # 50257 -> 50304 (padding unit = 16 x TP 8 = 128), as in llm.c
        tensor_model_parallel_size=8, sequence_parallel=args.sp,
    )
    cfg.tokenizer.vocab_size = 50257
    cfg.train.eval_interval = 10**6
    cfg.train.eval_iters = 0
    cfg.checkpoint.save = None
    cfg.checkpoint.load = None
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.logger.tensorboard_dir = args.tb_dir

    pretrain(config=cfg, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
