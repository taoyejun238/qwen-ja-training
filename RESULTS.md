# Results

Qwen2.5-0.5B, continual pre-training for 300M tokens on Japanese Wikipedia, with 0% / 5% / 20% English (FineWeb)
replay. Setup and reproduction steps: [README.md](README.md).

## Main table

| Run | Data | JA PPL | EN PPL | HellaSwag acc_norm (0-shot) | JCommonsenseQA acc (3-shot) | final train loss |
|-----|------|-------:|-------:|----------------------------:|----------------------------:|-----------------:|
| R0  | base model          | 14.61 | 20.45 | 0.522 | 0.354 | - |
| R1  | JA 100%             | **8.81** (-39.7%) | 22.79 (**+11.4%**) | 0.505 | **0.412** | 2.16 |
| R2  | JA 80% + EN 20%     | 9.02 (-38.3%) | **19.98** (-2.3%) | 0.505 | 0.397 | 2.34 |
| R3  | JA 95% + EN 5%      | 8.86 (-39.3%) | 20.50 (+0.2%) | 0.505 | 0.403 | 2.25 |

- PPL: 5M-token held-out sets (JA: 3,272 Wikipedia articles, EN: 7,502 FineWeb documents), never seen in training
  (overlap with the training split checked: 0 documents). Non-overlapping 2048-token windows, bf16.
- Standard errors: HellaSwag +-0.005, JCommonsenseQA +-0.015 (1,119 questions).
- Train loss is on each run's own data mix, so it is not comparable across runs.

![forgetting curve](results/forgetting_curve.png)

Per-checkpoint numbers: [results/ppl_table.csv](results/ppl_table.csv).

## Verdict

**Hypothesis 1, JA CPT lowers JA PPL but causes English forgetting: confirmed.**
R1 cuts JA PPL from 14.61 to 8.81 (NLL -0.506 nats/token) and JCommonsenseQA rises from 35.4% to 41.2%
(+5.8 points, about 4 standard errors). English PPL rises from 20.45 to 22.79 (+11.4%). About 60% of that rise
(20.45 -> 21.89) happens in the first 100 steps (52M tokens), when the learning rate is highest; after step 300
it is almost flat.

**Hypothesis 2, 20% EN replay prevents the forgetting: confirmed for perplexity, not for HellaSwag.**
- R2 (20% EN) ends with EN PPL 19.98, slightly *below* the base model, while keeping 95% of R1's JA NLL
  reduction (JA PPL 9.02 vs 8.81).
- R3 (5% EN) is enough to hold EN PPL at the base level (20.50 vs 20.45) and keeps 99% of R1's JA gain
  (8.86). For this budget, 5% replay is the better trade-off.
- HellaSwag drops by about 1.7 points in **every** run (0.522 -> 0.505, about 3.5 standard errors), with or without
  replay. Replay protects English language modelling on FineWeb-like text but not this downstream ability.
  Likely contributors: the EN replay set is web text rather than the data the base model was tuned on, and the
  learning rate (5e-5 peak) moves the model regardless of the mix.

**Caveats.**
- The EN held-out set comes from the same FineWeb shard as the EN replay data (different documents). R2's
  improvement below the base model is partly in-distribution adaptation to FineWeb, so EN PPL somewhat favours
  the replay runs. HellaSwag is the out-of-distribution check, and it shows no benefit from replay.
- One seed per run. The JA PPL differences between R1 and R3 (8.81 vs 8.86) are small; the EN PPL differences
  (22.79 vs 20.50) and the HellaSwag drop are large relative to the noise.
- 300M tokens on a 0.5B model is a small CPT. Qwen2.5 already knows Japanese, so this measures adaptation to
  Japanese Wikipedia more than learning a new language.

## Throughput (Phase 3)

Same node, Megatron Bridge, GBS 256 x 2048, bf16, distributed optimizer, 50 steps each (steady-state average).
MFU = achieved TFLOP/s per GPU / 312 (A100 bf16 dense peak).

| Parallelism | MBS | s/step | tokens/s (8 GPU) | TFLOP/s/GPU | MFU | peak memory (nvidia-smi / max allocated) |
|---|---:|---:|---:|---:|---:|---|
| **TP1, DP8**    | 4  | **1.786** | **293.6k** | **118.4** | **37.9%** | 34.6 / 24.4 GiB |
| TP1, DP8        | 2  | 1.99  | 263.3k | 106.2 | 34.0% | 21.9 / 13.9 GiB |
| TP1, DP8        | 8  | OOM   |        |       |       | |
| TP2 + SP, DP4   | 8  | 2.02  | 259.3k | 104.6 | 33.5% | 33.2 / 22.9 GiB |
| TP2 + SP, DP4   | 16 | OOM   |        |       |       | |

- TP1 MBS4 was used for R1-R3. All three runs ran on different nodes at the same speed: 1.79 s/step,
  118 TFLOP/s/GPU, about 17.5 minutes of training each (plus about 1 minute of startup).
- TP2 is slower for a model this small: with hidden size 896 the GEMMs are already small, TP2 halves them, and
  each layer adds TP all-gather / reduce-scatter on the critical path. TP only pays off when the model or
  activations do not fit with TP1.
- Memory is dominated by the fp32 logits, not the weights: MBS x 2048 x 151,936 vocab x 4 bytes / TP
  = 9.3 GiB at MBS 8 with TP1, plus its gradient. This is why MBS 8 OOMs with TP1 and why TP2 (which splits the
  vocabulary) fits MBS 8 but not 16.
- The 100-step smoke run (R2 mix, from the converted checkpoint) went from loss 2.75 to 2.45. A checkpoint is
  6.5 GB and saved in 17 s.

## Correctness checks

- **Checkpoint conversion** (Megatron Bridge AutoBridge): HF -> Megatron -> HF gives 290/290 bit-identical tensors
  and identical logits. HF vs Megatron forward on the same input: fp32 KL 3e-6 to 1e-5 with top-1 agreement 1.0;
  bf16 KL about 1e-3 (top-1 0.88-1.0), i.e. only bf16 kernel differences.
- **GPU sanity**: bf16 matmul 208 TFLOP/s, Transformer Engine and Triton kernels work, NCCL all-reduce bus
  bandwidth 190 GB/s on 8 GPUs, mock training with checkpoint save and resume works.
- **Data**: every document ends with the EOD token (151643); held-out/train document overlap 0.

| Split | Documents | Qwen tokens |
|---|---:|---:|
| wiki_ja train    | 1,292,611 | 1.970B |
| wiki_ja held-out | 3,272     | 5.00M  |
| FineWeb train    | 1,040,886 | 709M   |
| FineWeb held-out | 7,502     | 5.00M  |

(Japanese Wikipedia: 1,389,467 raw articles, 1,295,883 kept after the 200-character filter. Each run uses at most
300M tokens, so no data is repeated.)

## Problems and fixes

| Problem | Cause | Fix |
|---|---|---|
| Singularity: "Failed to enter in shared mount namespace" on compute nodes | the cluster needs a job-level flag | `#PJM -L jobenv=singularity` |
| Training hung at the first checkpoint save, then NCCL timeout ("can't start new thread") | `ulimit -u` 2048 counts threads; TorchInductor compile workers per rank exhausted it | `TORCHINDUCTOR_COMPILE_THREADS=1`, raise soft limit to hard limit |
| Weight decay was 0.033 instead of 0.1 | the recipe's scheduler config overrides the optimizer's wd | set `scheduler.start_weight_decay` / `end_weight_decay` |
| `pjsub -x DATA=0.8,JA,0.2,EN` broke the blend | `pjsub -x` splits values on commas | `:` as separator, converted inside the job |
| `lm_eval --model hf` not available | the container ships NVIDIA's lm_eval fork with API backends only | upstream lm_eval 0.4.8 in a separate `pylibs/` on `PYTHONPATH` for eval jobs only |
| JCommonsenseQA on HF needs a remote loading script (blocked offline) | dataset format | official JGLUE v1.2 JSON + local task with the same prompt as `ja_leaderboard_jcommonsenseqa` |
| WandB run had no full config and no memory/MFU curves | Megatron logs only its own scalars | wrap `wandb.init` (full resolved config) and `wandb.log` (tokens/s, MFU, memory) in `pretrain_qwen.py` |
| `wandb sync` printed "done" but nothing appeared | the container's wandb 0.23.0 crashes against the current server; the API key had been pasted twice; wrong entity name | wandb 0.31.0 in `pylibs_wandb/` for uploading only, fixed `.netrc`, correct entity |
| One node was 17% slower (2.09 vs 1.79 s/step) in a test job | node variance | jobs log hostname and clocks; all R runs happened to run at 1.79 s/step |

## Logs

WandB (project `cpt-ja-qwen0.5b`; 572 steps each with loss, LR, grad norm, tokens/s, MFU, memory, full config):

- R1: https://forge.coreweave.com/wandb/taoyejun238-the-university-of-tokyo/cpt-ja-qwen0.5b/runs/n2366sz1
- R2: https://forge.coreweave.com/wandb/taoyejun238-the-university-of-tokyo/cpt-ja-qwen0.5b/runs/zzfmlet9
- R3: https://forge.coreweave.com/wandb/taoyejun238-the-university-of-tokyo/cpt-ja-qwen0.5b/runs/2xihcp8g

## Compute used

About 1.2 node-hours for R1-R3 (three 1-node jobs in parallel), about 0.5 node-hours for smoke/throughput and
sanity, plus shared-node jobs (1-4 GPUs) for data preparation, conversion and evaluation.
