#!/usr/bin/env python3
"""Qwen2.5-0.5B / 7B training entry point (Megatron Bridge 0.1.0rc4, NeMo 25.09.02 container).

Modeled on /opt/Megatron-Bridge/examples/recipes/llama/pretrain_llama3_8b.py:
base config from the qwen25_500m / qwen25_7b recipe (--size) -> optional YAML (--config-file) -> Hydra-style CLI overrides.

    torchrun --nproc-per-node 8 scripts/pretrain_qwen.py --config-file configs/cpt_base.yaml \
        --data 0.8,data/megatron/wiki_ja_train_text_document,0.2,data/megatron/fineweb_train_text_document \
        train.train_iters=100 logger.wandb_exp_name=R1
"""
import argparse
import importlib
import logging
import os

from omegaconf import OmegaConf

from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain
from megatron.bridge.training.utils.omegaconf_utils import (
    apply_overrides,
    create_omegaconf_dict_config,
    parse_hydra_overrides,
)

logger = logging.getLogger(__name__)
A100_BF16_PEAK_TFLOPS = 312.0


def patch_wandb(full_config: dict, tokens_per_step: int) -> None:
    """Make the WandB run complete: Bridge 0.1.0rc4 logs a config with only `_target_`/`_call_`, and logs
    memory only to TensorBoard. Wrap wandb.init / wandb.log to add the full merged config, tokens/s, MFU and memory."""
    import torch
    import wandb

    orig_init = wandb.init

    def init(*args, **kwargs):
        kwargs["config"] = full_config
        run = orig_init(*args, **kwargs)
        wrap_log(wandb.log)  # wandb.init rebinds the module-level wandb.log to run.log, so wrap it afterwards
        return run

    def wrap_log(orig_log):
        def log(data, *args, **kwargs):
            data = dict(data)
            if "iteration-time" in data:
                tps = tokens_per_step / data["iteration-time"]
                free, total = torch.cuda.mem_get_info()
                data.update({
                    "tokens-per-sec": tps,
                    "tokens-per-sec-per-gpu": tps / int(os.environ.get("WORLD_SIZE", 1)),
                    "mem-max-allocated-GiB": torch.cuda.max_memory_allocated() / 2**30,
                    "mem-reserved-GiB": torch.cuda.memory_reserved() / 2**30,
                    "mem-device-used-GiB": (total - free) / 2**30,
                })
            if "throughput" in data:
                data["mfu"] = data["throughput"] / A100_BF16_PEAK_TFLOPS
            return orig_log(data, *args, **kwargs)

        wandb.log = log

    wandb.init = init


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=["500m", "7b"], default="500m", help="Megatron Bridge recipe qwen25_<size>")
    parser.add_argument("--config-file", type=str, default=None, help="YAML override file")
    parser.add_argument("--mock", action="store_true", help="use mock data (sanity / throughput tests)")
    parser.add_argument("--data", default=None,
                        help="comma-separated Megatron data prefixes, optionally weighted: 0.8,PREFIX_JA,0.2,PREFIX_EN")
    parser.add_argument("--sft", default=None,
                        help="SFT instead of pretraining: a directory with training.jsonl / validation.jsonl of "
                             "{input, output} lines (scripts/build_sft_data.py); loss on output only")
    args, cli_overrides = parser.parse_known_args()

    pretrain_config = importlib.import_module(f"megatron.bridge.recipes.qwen.qwen25_{args.size}").pretrain_config
    cfg: ConfigContainer = pretrain_config(mock=args.mock or bool(args.sft),
                                           data_paths=args.data.split(",") if args.data else None)
    merged, excluded = create_omegaconf_dict_config(cfg)
    if args.config_file:
        merged = OmegaConf.merge(merged, OmegaConf.load(args.config_file))
    if cli_overrides:
        merged = parse_hydra_overrides(merged, cli_overrides)
    resolved = OmegaConf.to_container(merged, resolve=True)
    apply_overrides(cfg, resolved, excluded)

    if args.sft:
        # Chat-formatted prompt and answer are concatenated as-is ("{input}{output}", no space in between); the
        # prompt is cut from the right if the pair exceeds seq_length; EOS is appended after the answer.
        from megatron.bridge.training.config import FinetuningDatasetConfig
        cfg.dataset = FinetuningDatasetConfig(
            dataset_root=args.sft, seq_length=cfg.model.seq_length, seed=1234, do_test=False, num_workers=1,
            dataloader_type="single",
            # Without this the dataset is read once in file order and the loader raises StopIteration after one
            # epoch (the first 4 SFT runs died at step 230 of 462); with it, samples are drawn shuffled across epochs.
            max_train_samples=cfg.train.train_iters * cfg.train.global_batch_size,
            dataset_kwargs={"prompt_template": "{input}{output}", "label_key": "output", "truncation_field": "input",
                            "answer_only_loss": True, "add_eos": True,
                            # fixed shapes: with per-batch lengths inductor recompiled every step, and its compile
                            # threads pushed the node past the 2048-thread limit (ulimit -u, hard) -> crash
                            "pad_to_max_length": True})

    if cfg.logger.wandb_project:
        tokens_per_step = cfg.train.global_batch_size * cfg.model.seq_length  # SFT: upper bound (padding included)
        resolved["run"] = {"data": args.data, "tokens_per_step": tokens_per_step,
                           "total_tokens": tokens_per_step * cfg.train.train_iters,
                           "container": "nvcr.io/nvidia/nemo:25.09.02", "cli_overrides": cli_overrides}
        patch_wandb(resolved, tokens_per_step)

    cfg.to_yaml()
    if args.sft:
        from megatron.bridge.training.finetune import finetune
        finetune(config=cfg, forward_step_func=forward_step)
    else:
        pretrain(config=cfg, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
