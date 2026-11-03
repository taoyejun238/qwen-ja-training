# Results

Qwen2.5-0.5B, continual pre-training for 300M tokens on Japanese Wikipedia, with 0% / 5% / 20% English (FineWeb)
replay, plus two controls to explain the HellaSwag drop (R4: English only, R5: Japanese only at a 5x lower learning
rate), and a Megatron vs llm.c-parallel throughput comparison at 6.7B scale. Setup and reproduction:
[README.md](README.md).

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
