# Results

Two parts. Setup and reproduction: [README.md](README.md).

- **Part 1 (this section down to *Compute used*):** Qwen2.5-0.5B, continual pre-training for 300M tokens on Japanese
  Wikipedia, with 0% / 5% / 20% English (FineWeb) replay, plus two controls to explain the HellaSwag drop (R4:
  English only, R5: Japanese only at a 5x lower learning rate), and a Megatron vs llm.c-parallel throughput
  comparison at 6.7B scale.
- **[Part 2](#part-2-qwen25-7b-cpt--sft--grpo-and-7b--32b-parallel-layouts):** Qwen2.5-7B through CPT, synthetic-data
  SFT and GRPO on Japanese math, the parallel-layout sweeps for 7B (2 nodes) and 32B (4 and 8 nodes), and Nsight
  Systems time breakdowns.

## Main table

| Run | Data | Peak LR | JA PPL | EN PPL, FineWeb | EN PPL, Wikipedia | HellaSwag acc_norm | JCommonsenseQA acc |
|-----|------|--------:|-------:|----------------:|------------------:|-------------------:|-------------------:|
| R0  | base model      | -    | 14.61 | 20.45 | 12.36 | 52.24 | 35.39 |
| R1  | JA 100%         | 5e-5 | **8.81** (-39.7%) | 22.79 (**+11.4%**) | 12.87 (+4.1%) | 50.50 | **41.20** |
| R2  | JA 80% + EN 20% | 5e-5 | 9.02 (-38.3%) | 19.98 (-2.3%) | 12.34 (-0.2%) | 50.46 | 39.68 |
| R3  | JA 95% + EN 5%  | 5e-5 | 8.86 (-39.3%) | 20.50 (+0.2%) | 12.47 (+0.9%) | 50.54 | 40.30 |
| R4  | EN 100%         | 5e-5 | 15.37 (+5.2%) | 19.14 (-6.4%) | 13.52 (**+9.4%**) | 51.28 | 34.76 |
| R5  | JA 100%         | 1e-5 | 10.41 (-28.7%) | 21.22 (+3.7%) | 12.22 (-1.1%) | **51.76** | 38.07 |

- Everything except the data mix (and R5's learning rate) is identical: 572 steps x 256 x 2048 tokens, cosine to 10%
  of peak, same seed, same base checkpoint.
- PPL: 5M-token held-out sets, never seen in training (document overlap with the training splits checked: 0).
  - JA: 3,272 Japanese Wikipedia articles.
  - EN FineWeb: 7,502 documents from the *same* FineWeb shard as the replay data (different documents).
  - EN Wikipedia: 4,274 English Wikipedia articles (20231101.en, first shard), unrelated to all training data.
  - Non-overlapping 2048-token windows, bf16.
- HellaSwag: 0-shot, 10,042 questions, unpaired SE of one score about 0.50 points. JCommonsenseQA v1.2: 3-shot,
  1,119 questions, SE about 1.45 points. lm-evaluation-harness 0.4.8.

![curves](results/forgetting_curve.png)

Per-checkpoint numbers: [results/ppl_table.csv](results/ppl_table.csv),
[results/hellaswag_steps.csv](results/hellaswag_steps.csv). R5 step 400 is missing on purpose (corrupted
checkpoint, see *Problems*).

## Which differences are real

All runs answer the same questions, so differences between two models are tested per question
(`scripts/hellaswag_analysis.py`): d_i = correct_A(i) - correct_B(i), SE = std(d) / sqrt(n). Paired SEs are about
half the unpaired 0.5 points (most questions are answered identically by both models). Differences in points,
+- paired SE, with z = difference / SE ([results/paired_tests.json](results/paired_tests.json)):

| Run | HellaSwag vs R0 | z | vs R1 | z | JCQA vs R0 | z | vs R1 | z |
|-----|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 | -1.74 +- 0.24 | -7.2 | - | - | +5.81 +- 1.29 | +4.5 | - | - |
| R2 | -1.78 +- 0.25 | -7.1 | -0.04 +- 0.26 | -0.2 | +4.29 +- 1.25 | +3.4 | -1.52 +- 0.61 | -2.5 |
| R3 | -1.70 +- 0.24 | -7.1 | +0.04 +- 0.24 | +0.2 | +4.92 +- 1.27 | +3.9 | -0.89 +- 0.54 | -1.7 |
| R4 | -0.96 +- 0.25 | -3.8 | +0.79 +- 0.28 | +2.8 | -0.63 +- 1.00 | -0.6 | -6.43 +- 1.33 | -4.8 |
| R5 | -0.48 +- 0.18 | -2.6 | +1.26 +- 0.19 | +6.6 | +2.68 +- 1.09 | +2.5 | -3.13 +- 1.07 | -2.9 |

- **Beyond noise:** every run's HellaSwag drop vs R0 (|z| >= 2.6); R4 and R5 being better than R1 on HellaSwag;
  R1-R3's JCommonsenseQA gains vs R0; R4 and R5 being worse than R1 on JCommonsenseQA.
- **Within noise:** R1 vs R2 vs R3 on HellaSwag (+-0.04 points, z 0.2), i.e. replay has no measurable effect on
  HellaSwag; R4 vs R0 on JCommonsenseQA; R3 vs R1 on JCommonsenseQA (z -1.7).
- PPL differences are on 5M tokens and far larger than their sampling noise; the remaining uncertainty there is
  one seed per run, not the evaluation.

## Verdict

**Hypothesis 1, JA CPT lowers JA PPL but causes English forgetting: confirmed, but the size of the forgetting
depends on the English test set.** R1 cuts JA PPL from 14.61 to 8.81 (NLL -0.506 nats/token) and raises
JCommonsenseQA by 5.8 points. English PPL rises 11.4% on FineWeb but only 4.1% on English Wikipedia. Most of the
FineWeb rise (20.45 -> 21.89, about 60%) happens in the first 100 steps, when the learning rate is highest.

**Hypothesis 2, 20% EN replay prevents the forgetting: confirmed for perplexity, also on an English set unrelated to
the replay data; not for HellaSwag.**
- R2 keeps 95% of R1's JA NLL reduction and holds English at the base level on both sets (FineWeb -2.3%,
  Wikipedia -0.2%). The earlier caveat, that the FineWeb held-out set favours replay because it shares a shard with
  the replay data, is real (R2 improves *below* the base model on FineWeb) but does not change the conclusion:
  on English Wikipedia R2 is also at the base level, while R1 is +4.1%.
- R3 (5% EN) keeps 99% of the JA gain and removes most of the forgetting (FineWeb +0.2%, Wikipedia +0.9%).
- HellaSwag drops by the same 1.7-1.8 points in R1, R2 and R3; replay does not change it.

**Why HellaSwag drops in every run: mostly the continued training at this learning rate, not the switch to
Japanese.**
- R4 (English only, same LR) also loses HellaSwag: -1.5 points at step 100, recovering to -0.96 at the end as the
  learning rate decays. More than half of R1's final drop happens without any Japanese data.
- R5 (Japanese only, 5x lower LR) loses only 0.48 points, and its English PPL stays near the base level
  (Wikipedia -1.1%, FineWeb +3.7%). The cost is a smaller Japanese gain: 67% of R1's JA NLL reduction, and
  JCommonsenseQA +2.7 instead of +5.8.
- R4 also shows that "English" data is not automatically safe: 300M FineWeb tokens raise English *Wikipedia* PPL by
  9.4% and Japanese PPL by 5.2%. Moving the model towards one distribution costs on others; what matters is how far
  the CPT data is from what the base model was trained on, and the learning rate sets how far each step moves.
- Interpretation: re-warming the learning rate to 5e-5 on a model that finished pre-training at a small learning
  rate perturbs it, and a mix of 5-20% English is not enough to undo that for HellaSwag. Lower LR (or longer warmup,
  or a replay set closer to the original pre-training data) is the lever, at the price of slower adaptation.

**Caveats.** One seed per run. 300M tokens on a 0.5B model is a small CPT, and Qwen2.5 already knows Japanese, so
this measures adaptation to Japanese Wikipedia more than learning a new language. The English Wikipedia set is
Wikipedia, so it is closer in style to the Japanese training data than FineWeb is, which may be why R5 ends slightly
below the base model on it.

## Throughput, Qwen2.5-0.5B (Phase 3)

Same node, Megatron Bridge, GBS 256 x 2048, bf16, distributed optimizer, 50 steps each (steady-state average).
MFU = achieved TFLOP/s per GPU (Megatron's count) / 312 (A100 bf16 dense peak).

| Parallelism | MBS | s/step | tokens/s (8 GPU) | TFLOP/s/GPU | MFU | peak memory (nvidia-smi / max allocated) |
|---|---:|---:|---:|---:|---:|---|
| **TP1, DP8**    | 4  | **1.786** | **293.6k** | **118.4** | **37.9%** | 34.6 / 24.4 GiB |
| TP1, DP8        | 2  | 1.99  | 263.3k | 106.2 | 34.0% | 21.9 / 13.9 GiB |
| TP1, DP8        | 8  | OOM   |        |       |       | |
| TP2 + SP, DP4   | 8  | 2.02  | 259.3k | 104.6 | 33.5% | 33.2 / 22.9 GiB |
| TP2 + SP, DP4   | 16 | OOM   |        |       |       | |

- TP1 MBS4 was used for all CPT runs. All five ran at the same speed on different nodes: 1.79 s/step,
  118 TFLOP/s/GPU, about 17.5 minutes of training each.
- TP2 is slower for a model this small: with hidden size 896 the GEMMs are already small, TP2 halves them, and
  each layer adds TP all-gather / reduce-scatter on the critical path. TP only pays off when the model or
  activations do not fit with TP1.
- Memory is dominated by the fp32 logits, not the weights: MBS x 2048 x 151,936 vocab x 4 bytes / TP
  = 9.3 GiB at MBS 8 with TP1, plus its gradient. This is why MBS 8 OOMs with TP1 and why TP2 (which splits the
  vocabulary) fits MBS 8 but not 16.

## Megatron vs llm.c-parallel at 6.7B, TP=8 with and without SP (Phase 6)

GPT-3 6.7B shape (32 layers, d_model 4096, 32 heads, GELU MLP 4x, LayerNorm, biases, learned position embeddings,
tied embeddings, vocab 50304), T=1024, TP=8 on one node, DP=1 (B sequences per step, no accumulation), no activation
recomputation, mock data; 30 steps, steps 11-30 averaged. Same layout as the sequence-parallelism benchmark in
[llm.c-parallel](https://github.com/taoyejun238/llm.c-parallel) (its README, "Sequence parallelism" memory table).
MFU uses llm.c's formula for both: flops/token = 6N + 6LCT with N = 6.66B (all parameters), each TP rank doing 1/8
of the B x T tokens' flops, A100 bf16 peak 312 TFLOP/s. (`scripts/phase6_summary.py`; checked against llm.c's own
B=8 number: 377.8 ms -> 35.4%, as in its README.)

| B | SP | Megatron ms/step | tokens/s | MFU | peak memory | llm.c ms/step | tokens/s | MFU | memory | Megatron speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8  | off | 358.7 | 22,837 | 37.3% | 30.3 GB | 377.8 | 21,683 | 35.4% | 31.1 GB | 1.05x |
| 8  | on  | 356.2 | 22,997 | 37.6% | 22.1 GB | 383.3 | 21,372 | 34.9% | 24.0 GB | 1.08x |
| 12 | off | 500.3 | 24,560 | 40.1% | 36.7 GB | 534.7 | 22,981 | 37.5% | 37.9 GB | 1.07x |
| 12 | on  | 489.9 | 25,083 | 41.0% | 25.1 GB | 536.3 | 22,913 | 37.4% | 27.2 GB | 1.09x |
| 16 | off | OOM   |        |       |         | -     | -      | -     | (est. max B 13) | |
| 16 | on  | 634.6 | 25,820 | 42.2% | 27.4 GB | 724.0 | 22,630 | 37.0% | 30.4 GB | 1.14x |

- **SP's memory effect is the same in both implementations**: at B=12 it cuts peak memory from 36.7 to 25.1 GB
  (llm.c: 37.9 -> 27.2), and B=16 only fits with SP (B=16 without SP is OOM in Megatron; llm.c estimated its
  maximum at B=13).
- **SP's speed effect differs slightly**: in Megatron SP is 1-2% *faster* (356 vs 359 ms at B=8, 490 vs 500 at
  B=12); in llm.c it was 0.3-1.5% slower. Megatron's SP replaces each all-reduce with a reduce-scatter +
  all-gather pair of the same total volume and runs LayerNorm / dropout / residual on 1/8 of the tokens, which
  saves work and memory traffic; llm.c's hand-written version adds extra backward all-gathers.
- **Megatron is 5-14% faster**, and the gap grows with B (llm.c's throughput saturates around B=12, Megatron's
  keeps rising to 42% MFU at B=16). Not profiled; the likely contributors are Transformer Engine's fused kernels
  (bias-GELU, LayerNorm, fused attention).
- Peak memory is the nvidia-smi maximum during the run (Megatron's "max allocated" log line is printed after
  iteration 1 and misses the activation peak with SP).
- **Correction: the comparison is not like for like.** "No activation recomputation" holds for the Megatron runs only.
  The llm.c-parallel numbers were measured with its default `recompute=1` (part of the activations recomputed in
  the backward pass) and a build without cuDNN (no cuDNN fused attention). Both favour Megatron,
  so the 5-14% gap is an upper bound on what the framework itself contributes; a fair rerun of llm.c (recompute 0,
  cuDNN on) has not been done.

## Correctness checks

- **Checkpoint conversion** (Megatron Bridge AutoBridge): HF -> Megatron -> HF gives 290/290 bit-identical tensors
  and identical logits. HF vs Megatron forward on the same input: fp32 KL 3e-6 to 1e-5 with top-1 agreement 1.0;
  bf16 KL about 1e-3 (top-1 0.88-1.0), i.e. only bf16 kernel differences.
- **Exported checkpoints**: every tensor of all 30 exports compared with the base model (norm ratio and finiteness,
  `scripts/check_exports.py`, [results/export_check.json](results/export_check.json)): all within 0.5% of the base
  norms except R5 step 400 (below).
- **GPU sanity**: bf16 matmul 208 TFLOP/s, Transformer Engine and Triton kernels work, NCCL all-reduce bus
  bandwidth 190 GB/s on 8 GPUs, mock training with checkpoint save and resume works.
- **Data**: every document ends with the EOD token (151643); held-out/train document overlap 0 for all sources.

| Split | Documents | Qwen tokens |
|---|---:|---:|
| wiki_ja train    | 1,292,611 | 1.970B |
| wiki_ja held-out | 3,272     | 5.00M  |
| FineWeb train    | 1,040,886 | 709M   |
| FineWeb held-out | 7,502     | 5.00M  |
| wiki_en held-out | 4,274     | 5.00M  |

(Japanese Wikipedia: 1,389,467 raw articles, 1,295,883 kept after the 200-character filter. Each run uses at most
300M tokens from each source, so no data is repeated. English Wikipedia: 156,289 articles in the shard, 153,343 kept;
only the held-out split is tokenized.)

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
| R5 step 400: PPL 3,000,000 and HellaSwag 25.7% (chance), while steps 300 and 500 were normal and the training loss at step 400 was 2.30 | the saved Megatron checkpoint itself was corrupted: 6 MLP weights (layers 0, 1, 2, 7) held ~1e-38 garbage instead of weights of norm ~40; no error was logged at save time. A re-export was bit-identical, so it was not the export. Training was unaffected (it continued from the in-memory weights) | point excluded and kept in `results/invalid/`; added `scripts/check_exports.py` (norm vs base model for every tensor of every export): no other checkpoint affected. Lesson: verify saved checkpoints, do not trust a silent save |
| First version of the export check found nothing | it tested for exact zeros; the corrupted values were tiny but non-zero | compare norms against the base model instead |
| Phase 6 benchmark failed at start-up | `bias_dropout_add_fusion` exists only on the 175B provider subclass; the base class calls it `bias_dropout_fusion` | renamed; config now validated with a dry run before using a node |
| One node was 17% slower (2.09 vs 1.79 s/step) in a test job | node variance | jobs log hostname and clocks; all CPT runs happened to run at 1.79 s/step |

## Logs

WandB project `cpt-ja-qwen0.5b` (572 steps each with loss, LR, grad norm, tokens/s, MFU, memory, full config). The
project is currently **private** (the team only allows private projects), so these links open only for its members:

- R1: https://forge.coreweave.com/wandb/taoyejun238-the-university-of-tokyo/cpt-ja-qwen0.5b/runs/n2366sz1
- R2: https://forge.coreweave.com/wandb/taoyejun238-the-university-of-tokyo/cpt-ja-qwen0.5b/runs/zzfmlet9
- R3: https://forge.coreweave.com/wandb/taoyejun238-the-university-of-tokyo/cpt-ja-qwen0.5b/runs/2xihcp8g

R4 and R5 were logged offline (in `runs/R4`, `runs/R5`) and not uploaded.

## Compute used

About 1.7 node-hours for the five CPT runs (1-node jobs, partly in parallel), about 0.8 node-hours for
smoke/throughput, sanity and the Phase 6 benchmark, plus shared-node jobs (1-4 GPUs) for data preparation,
conversion and evaluation.

---

# Part 2: Qwen2.5-7B CPT → SFT → GRPO, and 7B / 32B parallel layouts

Same cluster as Part 1: A100-SXM4-40GB x 8 per node, InfiniBand between nodes. Training and the throughput sweeps use the
NeMo 25.09.02 container (Megatron Bridge); GRPO uses NeMo-RL v0.6.0 (Megatron policy + vLLM generation). All
models are Qwen2.5-7B **base** (not Instruct) unless stated. One seed per run throughout.

## Headline: Japanese math through the pipeline

| Model | Stage | MGSM-ja (250) | GSM8K-ja test (1,317) | truncated (GSM8K-ja) | HellaSwag | JCommonsenseQA |
|---|---|---:|---:|---:|---:|---:|
| 7B_R0 | base model | 46.0 | 55.05 | 353 | 78.90 | 88.38 |
| 7B_R3 | CPT (JA 95% + EN 5%, 300M tokens) | 28.4 | 29.99 | 565 | 78.00 | 86.68 |
| S1_dolly_R3 | SFT on dolly-15k-ja, from 7B_R3 | 38.8 | 49.51 | 250 | 77.90 | 84.18 |
| **S2_synth_R3** | SFT on synthetic data, from 7B_R3 | 71.2 | 79.27 | 8 | 78.76 | 84.72 |
| S3_mix_R3 | SFT on half dolly + half synthetic, from 7B_R3 | 66.0 | 79.57 | 12 | 78.38 | 85.88 |
| S4_synth_R0 | SFT on synthetic data, from the base model | 70.0 | 76.92 | 7 | 79.35 | 85.52 |
| G1_S2 step 75 | GRPO from S2 | 74.8 | 82.54 | 9 | - | - |
| **G1_S2 step 100** | GRPO from S2 | 73.6 | **83.68** | 10 | - | - |

- Math: `scripts/eval_math.py`, vLLM, greedy, up to 1,024 new tokens, chat template, answer in `\boxed{}`; the score
  takes the number in the last `\boxed{}` (or the last number). GSM8K-ja is the GSM8K test set translated by
  Qwen2.5-32B-Instruct, keeping only problems whose translated `#### N` matched (1,319 -> 1,317). MGSM-ja is the
  human translation of 250 of those test problems. Files: `results/math/*.json`.
- HellaSwag (0-shot `acc_norm`) and JCommonsenseQA (3-shot `acc`) as in Part 1 (`results/lm_eval/`). The SFT rows
  are not paired-tested on these two.
- **The base and CPT scores are partly a stopping problem, not arithmetic.** A base model does not stop after the
  answer: it writes `\boxed{8}`, then invents a new problem and answers it, until the length limit, and the last
  `\boxed{}` is scored. 353 of 1,317 base answers (565 after CPT) hit the limit; after SFT, 7-12 do. Part of the
  46 -> 71 gain is learning the answer format and stopping.
- **GRPO vs SFT, paired per question on GSM8K-ja:** step 100 vs S2: +4.4 points, z = 4.7.
- **MGSM-ja is optimistic for GRPO:** it was the GRPO validation set and picks the checkpoint
  (`checkpointing.metric_name: val:accuracy`), so 74.8 (step 75) is the best of four evaluations. GSM8K-ja took no
  part in selection; quote that number.
- SFT costs some general Japanese commonsense: JCommonsenseQA 86.7 (7B_R3) -> 84.2-85.9 after SFT.

## Parallel layouts: 7B on 2 nodes (16 GPUs)

`jobs/stage1_7b_topo.sh` -> `scripts/bench_qwen.py`: mock data, seq 2048, GBS 128, bf16, distributed optimizer,
steady state of steps 5-15, one run per configuration. MFU = TFLOP/s / 312. Memory = PyTorch reserved peak.

| Layout | TFLOP/s/GPU | MFU | s/step | memory |
|---|---:|---:|---:|---:|
| **TP4 + SP, MBS 4, overlap** | **171** | **55%** | **4.18** | 28 GB |
| TP4 + SP, MBS 4, overlap, selective recompute | 168 | 54% | 4.25 | 28 GB |
| TP2 + PP2 + SP, MBS 2, overlap | 161 | 51% | 4.45 | 24 GB |
| TP4 + SP, MBS 2, overlap | 157 | 50% | 4.56 | 20 GB |
| TP4 (no SP), MBS 2, overlap | 157 | 50% | 4.56 | 23 GB |
| TP2 + PP2 + SP, MBS 1, overlap | 153 | 49% | 4.68 | 20 GB |
| TP4 + SP, MBS 2, no overlap | 149 | 48% | 4.80 | 22 GB |
| TP1 + PP4, MBS 1, overlap | 146 | 47% | 4.90 | 26 GB |
| TP4 + PP2 + SP, MBS 2, overlap | 145 | 46% | 4.95 | 14 GB |
| TP4 + SP, MBS 1, overlap | 136 | 43% | 5.28 | 17 GB |
| TP2 + SP, MBS 1, overlap | 128 | 41% | 5.57 | 31 GB |
| TP4 + SP, MBS 2, overlap, full recompute | 121 | 39% | 5.90 | 17 GB |

("overlap" = DP gradient reduce-scatter / parameter all-gather overlapped with compute.)

- **Micro-batch size matters most:** TP4 MBS 1 -> 2 -> 4 gives 136 -> 157 -> 171. Larger GEMMs keep the GPU busy and
  amortise communication and kernel launches.
- **SP changes memory, not speed** at MBS 2 (157 both, 23 -> 20 GB). With SP each TP all-reduce becomes a
  reduce-scatter + all-gather, plus one extra all-gather in the backward pass; here it is hidden. MBS 4 without SP
  was not measured, so whether SP is *needed* for MBS 4 is open.
- **DP overlap:** +5% (149 -> 157). **Selective recompute:** -2% and no memory saved (FlashAttention already avoids
  storing the attention matrix). **Full recompute:** -23%; used only where memory forces it (the GRPO policy).
  Full recompute with a larger MBS was not tried.
- **PP does not pay at 7B:** at MBS 2, TP4 + PP2 (145) is slower than TP4 (157) (bubble, smaller DP); TP2 + PP2 (161)
  is within noise of TP4.
- The chosen layout (TP4 + SP, MBS 4, overlap) ran the 7B CPT at 172-173 TFLOP/s/GPU.

## Parallel layouts: 32B on 4 and 8 nodes

`jobs/stage1_32b.sh`: mock data, seq 2048, GBS 256 on both sizes (strong scaling), steps 5-10, SP and overlap on.
TP is 4 or 8 (40 heads, 8 KV heads); about 18 bytes of training state per parameter need PP >= 2 on 40 GB GPUs.

| Layout | 4 nodes TFLOP/s/GPU | 4 nodes s/step | 8 nodes TFLOP/s/GPU | 8 nodes s/step | 4 -> 8 efficiency | memory (4 / 8 nodes) |
|---|---:|---:|---:|---:|---:|---:|
| **TP4 + PP4, MBS 1** | **161** | **19.9** | **128** | **12.5** | 79% | 31 / 25 GB |
| TP8 + PP2, MBS 2 | 151 | 21.3 | 119 | 13.5 | 79% | 30 / 24 GB |
| TP8 + PP2, MBS 1 | 124 | 25.9 | 103 | 15.6 | 83% | 25 / 20 GB |
| TP4 + PP4, MBS 2 | OOM | - | OOM | - | - | > 40 GB |

- The best split changes with size: at 32B, TP4 + PP4 beats TP8 + PP2 by 30% at the same MBS (7% against TP8's
  MBS 2). TP8 cuts the 5120-wide GEMMs into 640-wide slices and doubles the per-layer TP traffic; PP4 with 128
  micro-batches per pipeline has a bubble of about 3/128 = 2%.
- TP4 + PP4 at MBS 2 runs out of memory: with 1F1B the first stage holds the activations of 4 micro-batches.
- Memory estimate vs measurement: weights + gradients + optimizer state are 24.5 GB per GPU (Megatron's theoretical
  figure, 24,548 MB), activations of 16 layers x 4 in-flight micro-batches about 5.7 GB, total about 30 GB vs about
  31 GB measured. The same estimate for 7B (16.3 GB static + about 7 GB activations + about 2.5 GB logits) matches
  the 27.3 GB max allocated.
- 4 -> 8 nodes: with GBS fixed, compute per GPU halves while each GPU's DP gradient traffic does not, and micro-batches
  per pipeline drop from 128 to 64 (bubble about 2% -> 5%).

**vLLM generation (stage 0, 7B shape, 400 tokens per answer):** one TP1 engine per GPU reaches 9.8k tokens/s; TP2
on two GPUs saturates at 13.8k, below two TP1 engines (19.6k). RL generation therefore uses TP1 engines.

## Where the time goes: Nsight Systems

`jobs/profile_nsys.sh` + `jobs/nsys_node.sh` record node rank 0 (8 GPUs) for 2 steps of `bench_qwen.py` (mock
data); `scripts/nsys_breakdown.py` splits each GPU's step into compute, communication hidden under compute,
communication exposed (no compute running), and idle. Reports and per-GPU tables: `runs/profile/` (not in git).

| Run | s/step | compute | comm exposed | idle |
|---|---:|---:|---:|---:|
| 7B, 2 nodes, TP4 + SP, MBS 4 | 4.2 | about 82% | about 15.5% | about 2% |
| 32B, 4 nodes, TP4 + PP4, MBS 1 | 20.07 | about 74% | about 24% | about 2% |
| 32B, 8 nodes, TP4 + PP4, MBS 1 | 10.85 | about 68% | about 30% | about 2% |

- 7B: the exposed part is mostly the per-layer TP all-gather / reduce-scatter on the default stream; the inter-node
  DP reduce-scatter runs on separate streams and is largely hidden. Mapping streams to TP / DP is inferred from
  the timeline, not confirmed.
- Kernel counts agree with the SP pattern of 6 all-gathers + 4 reduce-scatters per layer and micro-batch: 2 steps x
  8 micro-batches x 28 layers predict about 2,688 / 1,792; the report has 2,802 all-gathers and 1,824 bf16
  reduce-scatters on GPU 0.
- 32B: the extra exposed time is mostly pipeline SendRecv (about 2.0 s per step on 4 nodes, 1.5 s on 8, including
  waiting for neighbouring stages). From 4 to 8 nodes compute time halves (about 14.9 -> 7.4 s) but exposed
  communication only falls from about 4.8 to 3.2 s, which is why scaling stays below 100%.
- **Open:** the 8-node profile ran at 10.85 s/step, the sweep at 12.5 s/step (79% vs about 92% scaling). Different
  jobs, possibly different nodes or network load; not resolved. Profiling has not yet been followed by an
  optimisation (virtual pipeline stages, TP communication overlap).

## 7B CPT (7B_R3)

`configs/cpt_7b.yaml`: JA Wikipedia 95% + EN FineWeb 5%, 300M tokens (572 steps x 256 x 2048, as in Part 1), peak
LR 2e-5 cosine to 2e-6, TP4 + SP, MBS 4, 2 nodes. 82 minutes; loss 1.98 -> 1.84, no NaN or skipped steps.

| Checkpoint | JA PPL | EN PPL, FineWeb | EN PPL, Wikipedia | HellaSwag |
|---|---:|---:|---:|---:|
| base (7B_R0) | 7.07 | 11.75 | 7.06 | 78.90 |
| step 100 | 6.29 | 11.57 | 6.91 | 78.34 |
| step 300 | 6.03 | 11.55 | 6.92 | 78.17 |
| **step 572 (7B_R3)** | **5.94 (-16%)** | **11.53 (-2%)** | **6.92 (-2%)** | **78.00** |

- Paired vs base: HellaSwag -0.90 +- 0.16 (z -5.5), JCommonsenseQA 88.38 -> 86.68, -1.70 +- 0.68 (z -2.5)
  ([results/paired_tests_7B_R3_vs_7B_R0.json](results/paired_tests_7B_R3_vs_7B_R0.json)). All 6 checkpoints pass the
  export check (norm ratio 0.999-1.000).
- Unlike 0.5B, English did not get worse, but the benchmarks did. The JA PPL drop is mostly adaptation to Wikipedia
  (same source as the test set). Qwen2.5-7B was trained on 18T tokens and is already strong in Japanese; 300M tokens
  of one domain add no new ability. Public Japanese CPTs of this size use tens of billions of tokens.
- After SFT the CPT start barely matters: S2 (from CPT) 71.2 vs S4 (from base) 70.0 on MGSM-ja, 79.27 vs 76.92 on
  GSM8K-ja (not paired-tested).

## Synthetic data

Teacher: Qwen2.5-32B-Instruct with vLLM, two TP4 engines on one node, each producing half (`scripts/gen_synth.py`,
`jobs/gen_synth.sh`, about 18 minutes).

- **SFT data:** 14 categories x 105 topics, 15 user requests each (22,029 requests), then one answer per request;
  truncated answers dropped; dedup, length checks, Japanese ratio >= 30%, refusals removed
  (`scripts/build_sft_data.py`). The three SFT sets have the same size, 14,765 examples: the size of
  databricks-dolly-15k-ja minus 250 held out. Answers were not checked for correctness.
- **RL data:** GSM8K train translated to Japanese, kept only if the translated `#### N` equals the original answer
  (7,473 -> 7,453); the test set the same way (1,319 -> 1,317) (`scripts/build_rl_data.py`).
- **Contamination:** no math problems in the SFT data; RL trains on GSM8K train only. No n-gram check of training
  data against the test problems was run, and the teacher or base model may have seen GSM8K in pre-training.

## SFT

`configs/sft_7b.yaml`: full-parameter, one node, TP4 + SP, DP2, MBS 2, GBS 64, 2 epochs (462 steps x 4.43 s, about
34 minutes per run), LR 1e-5, loss on the answer only, samples padded to 2,048 tokens.

- Data source: synthetic (S2) >> dolly (S1) on math; the mix (S3) is in between on MGSM-ja and equal on GSM8K-ja.
- Start point: from CPT (S2) vs from base (S4) is a small difference (see above).
- MBS 4 runs out of memory here: DP 2 instead of CPT's DP 4 doubles each GPU's optimizer shard.
- Fixed-length padding is deliberate: with per-batch lengths TorchInductor recompiled at every new shape, and its
  compile threads crossed the 2,048-thread limit. Packing would remove the wasted compute.

## GRPO (G1_S2)

`configs/grpo_7b_ja.yaml`, `jobs/grpo7b_2node.sh`: start from S2; 64 GSM8K-ja training problems x 8 answers = 512
answers per step; reward 1 if the number in the last `\boxed{}` equals the answer, else 0; LR 1e-6, KL penalty 0.01
to the reference policy, max 1,024 tokens (prompt about 150 + answer); sequence packing. 100 steps, about 35 s per
step, about 1 hour.

- **Two nodes, not colocated:** node 0 trains (Megatron TP4 + SP x DP2, full activation recompute), node 1 generates
  (8 vLLM TP1 engines); weights go to node 1 over NCCL after every step. Colocated on one node, 8 vLLM + 8 Megatron
  workers + Ray exceeded the per-user limit of 2,048 threads (`pthread_create failed` in NCCL). The header of
  `configs/grpo_7b_ja.yaml` still describes the colocated 1-node setup it was first written for.
- **Step time (step 51, 37 s):** training 13.7 s (37%), generation 12.3 s (33%), reference / policy log-probs
  10.3 s (28%), reward < 0.1 s. Generation and log-probs take about 60%, while the training node waits.
- Mean reward per 20 steps: 0.776 -> 0.782 -> 0.815 -> 0.826 -> 0.807. Validation (MGSM-ja, NeMo-RL sampling, so not
  the same as the greedy table above): 61.6 at start -> 70.0 (25) -> 68.4 (50) -> 76.8 (75) -> 73.2 (100).
- Logged to TensorBoard: WandB's system monitor alone held 74 threads.
- Not done: the planned 200 steps, a second start point, asynchronous generation, a colocated comparison, evaluation
  beyond math, and the fraction of answers cut at 1,024 tokens during training.

## Problems and fixes (Part 2)

| Problem | Cause | Fix |
|---|---|---|
| Multi-node training 4x slower than expected | `mpiexec` bound each node's launcher to one CPU core | `--bind-to none`; 1 -> 2 nodes then scaled at about 98% |
| NeMo-RL container: Python and `/opt/nemo-rl` unreadable | directories in the image are root-only (700) | extract them and bind-mount a readable copy / squashfs (`jobs/extract_nemo_rl_*.sh`, `jobs/pack_nemo_rl_root.sh`) |
| vLLM TP2 benchmark hung until the time limit | container HOME on compute nodes is a small RAM disk; the compile cache filled it | cache on /work, timeouts on every benchmark |
| 6 parallel 7B exports: 5 processes vanished without a Python error | node memory exhausted, processes killed | export serially, evaluate in parallel |
| SFT out of memory at step 3 | one node: DP 2, so twice the optimizer state per GPU | MBS 4 -> 2 |
| SFT crashed with "can't start new thread" | variable sample lengths -> TorchInductor recompiled each step -> thread limit | pad to a fixed 2,048 tokens; no in-run validation (new shapes) |
| SFT stopped at step 230 of 462 with StopIteration | the dataset was read once in file order | set the total sample count so samples are drawn shuffled across epochs |
| A crashed SFT job kept the node for 16 minutes | output piped through a filter that did not exit | log directly to a file; timeouts |
| GRPO on one node: Ray / vLLM / NCCL failed to create threads | 2,048-thread limit per user per node | thread pools set to 1, Ray started by hand, then the 2-node split |

## Compute used (Part 2)

| Stage | Nodes | GPUs | Wall time |
|---|---:|---:|---|
| 7B layout sweep | 2 | 16 | a few minutes per layout |
| 32B layout sweep | 4 / 8 | 32 / 64 | a few minutes per layout (mock data, speed only) |
| 7B CPT | 2 | 16 | 82 min |
| Synthetic data | 1 | 8 | about 18 min |
| SFT (4 runs) | 1 | 8 | about 34 min each |
| GRPO | 2 | 16 | about 1 h |

The 8-node / 64-GPU jobs were throughput measurements only; actual training used at most 2 nodes.
