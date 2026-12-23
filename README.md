# Japanese training of Qwen2.5 with Megatron Bridge and NeMo-RL: 0.5B CPT study, 7B CPT → SFT → GRPO, 7B / 32B parallel layouts

**Part 2 (7B / 32B).** Qwen2.5-7B taken through continual pre-training, SFT on synthetic Japanese data from
Qwen2.5-32B-Instruct, and GRPO on Japanese math (GSM8K-ja 55.05 -> 79.27 after SFT -> 83.68 after GRPO, paired z = 4.7
for GRPO vs SFT), with parallel-layout sweeps for 7B on 2 nodes and 32B on 4 and 8 nodes and Nsight Systems time
breakdowns. Results: [RESULTS.md, Part 2](RESULTS.md#part-2-qwen25-7b-cpt--sft--grpo-and-7b--32b-parallel-layouts);
how to run it: [below](#part-2-7b--32b).

## Results at a glance

**Japanese math, Qwen2.5-7B base through the pipeline** (greedy, `\boxed{}` answers; one seed per run)

| Stage | MGSM-ja (250) | GSM8K-ja test (1,317) |
|---|---:|---:|
| Base model | 46.0 | 55.05 |
| CPT (JA Wikipedia 95% + EN 5%, 300M tokens) | 28.4 | 29.99 |
| SFT on dolly-15k-ja (public, human-written) | 38.8 | 49.51 |
| SFT on synthetic data from Qwen2.5-32B-Instruct | 71.2 | 79.27 |
| **+ GRPO, 100 steps** | **73.6** | **83.68** |

- GRPO vs SFT, paired per question on GSM8K-ja: **+4.4 points, z = 4.7**.
- Synthetic data beats the public dataset of the same size by about 30 points; CPT before SFT barely matters
  (71.2 with CPT vs 70.0 without).
- Part of the base model's low score is that it does not stop after answering (353 of 1,317 answers hit the length
  limit); after SFT, 7-12 do.

**Training throughput, best vs worst parallel layout** (mock data, seq 2048, A100 40GB; MFU = TFLOP/s / 312)

| Model | GPUs | Best layout | TFLOP/s/GPU (MFU) | Worst layout | TFLOP/s/GPU | Gain |
|---|---:|---|---:|---|---:|---:|
| 7B | 16 (2 nodes) | TP4 + SP, MBS 4, DP overlap | 171 (55%) | TP4 + SP, MBS 2, full recompute | 121 | +41% |
| 32B | 32 (4 nodes) | TP4 + PP4 + SP, MBS 1 | 161 (52%) | TP8 + PP2 + SP, MBS 1 | 124 | +30% |

- Micro-batch size mattered most at 7B (MBS 1 -> 4: +26%); full recompute cost 23%; SP saved memory but not time.
- The best split changes with size: at 7B adding PP is slower, at 32B TP4 + PP4 beats TP8 + PP2.
- 32B from 4 to 8 nodes: 79% scaling efficiency. Nsight Systems shows exposed communication growing from about 24%
  to 30% of the step: compute halves, exposed communication (mostly pipeline send/recv, including waiting on
  neighbouring stages) does not.
- GRPO step (37 s on 2 nodes): training 37%, generation 33%, log-probs 28%.

**0.5B CPT study (Part 1):** Japanese CPT cuts Japanese perplexity by 40% and costs 11% on English (FineWeb);
5% English replay keeps 99% of the Japanese gain and removes most of the forgetting.

Full tables, paired tests, open issues and caveats: [RESULTS.md](RESULTS.md).

**Part 1 (0.5B).** A small controlled experiment: does continual pre-training (CPT) on Japanese text lower Japanese perplexity at
the cost of English ("forgetting"), does replaying a little English data during CPT prevent that, and why does
HellaSwag drop in every run?

| Run | Data (300M tokens each)         | Peak LR |
|-----|---------------------------------|--------:|
| R0  | none (base `Qwen/Qwen2.5-0.5B`) | -       |
| R1  | JA 100%                         | 5e-5    |
| R2  | JA 80% + EN 20%                 | 5e-5    |
| R3  | JA 95% + EN 5%                  | 5e-5    |
| R4  | EN 100% (control: no language switch) | 5e-5 |
| R5  | JA 100% (control: lower LR)     | 1e-5    |

JA = Japanese Wikipedia (`wikimedia/wikipedia` 20231101.ja), EN = FineWeb (`sample/10BT`, one shard).
Everything except the data blend (and R5's learning rate) is identical across R1-R5. A separate benchmark
(Phase 6) compares Megatron's TP=8 throughput with and without sequence parallelism on a GPT-3 6.7B-shaped model
against the hand-written C/CUDA implementation in
[llm.c-parallel](https://github.com/taoyejun238/llm.c-parallel). Results and the verdict are in
[RESULTS.md](RESULTS.md).

## Setup

- A university GPU cluster (PJM scheduler), 1 node = 8 x A100-SXM4-40GB, NVIDIA driver 535.54.
- Container `nvcr.io/nvidia/nemo:25.09.02` run with Singularity: CUDA 12.9.1 (on driver 535 via CUDA
  minor-version compatibility), PyTorch 2.8, Megatron-Bridge 0.1.0rc4, megatron-core 0.14.1, Transformer Engine 2.7.
- Training: Megatron Bridge `qwen25_500m` recipe + [configs/cpt_base.yaml](configs/cpt_base.yaml):
  seq 2048, GBS 256 (524k tokens/step), 572 steps = 300M tokens, LR 5e-5, 2% warmup, cosine to 10% of peak,
  AdamW (beta2 0.95, wd 0.1), grad clip 1.0, bf16, distributed optimizer, TP=1 / DP=8, MBS 4, seed 1234.
  Each run starts from the base checkpoint converted to Megatron format (weights only; optimizer and iteration reset).
- Evaluation: perplexity on 5M-token held-out sets (Japanese Wikipedia, English FineWeb, and English Wikipedia,
  which is unrelated to the replay data; documents disjoint from training), HellaSwag 0-shot `acc_norm`,
  JCommonsenseQA v1.2 3-shot `acc` (lm-evaluation-harness 0.4.8), with paired per-question comparisons.

## Layout

```
configs/cpt_base.yaml        shared CPT config (merged on top of the Megatron Bridge recipe)
scripts/
  download.sh                model + corpora at pinned HF revisions, JCQA JSON, lm_eval into pylibs/, HellaSwag cache
  gpu_sanity.py              bf16 matmul / TE / Triton / NCCL check
  compare_roundtrip.py       HF vs Megatron vs re-exported HF: weights and logits
  prepare_data.py            clean (NFKC for JA, >= 200 chars) and split into train / held-out JSONL (seed 1234)
  data_stats.py              token counts, EOD check, held-out/train overlap check
  pretrain_qwen.py           training entry point (recipe + YAML + CLI overrides, extra WandB metrics)
  eval_ppl.py                held-out PPL of an HF model (--sets ja,en,en_wiki)
  check_exports.py           every tensor of every export vs the base model (catches corrupted checkpoints)
  hellaswag_analysis.py      HellaSwag per checkpoint + paired tests between runs (HellaSwag, JCQA)
  plot_curves.py             results/forgetting_curve.png + results/ppl_table.csv
  bench_gpt3_6p7b.py         Phase 6: GPT-3 6.7B-shaped TP=8 throughput, SP on/off, mock data
  phase6_summary.py          Phase 6 table with llm.c-parallel's MFU formula
  wandb_sync.sh              upload the offline WandB runs (login node)
  wandb_dump.py              decode an offline .wandb file (debugging)
jobs/                        PJM job scripts (all heavy work runs on compute nodes)
  env.sh                     shared container / env settings
  pull_container.sh          docker -> SIF
  sanity_8gpu.sh             GPU sanity + mock training with save/resume
  convert_roundtrip.sh       HF -> Megatron -> HF + comparison
  prep_data.sh               data pipeline -> Megatron .bin/.idx
  prep_wiki_en.sh            English Wikipedia held-out set (evaluation only)
  smoke_8gpu.sh              100-step smoke run + TP1 vs TP2 throughput sweep
  cpt_run.sh                 one CPT run (R1-R5)
  eval.sh                    PPL + lm_eval for one HF model (used for R0)
  export_eval.sh             export every checkpoint of a run to HF, PPL + HellaSwag for each, full eval on the last
  check_exports.sh           runs scripts/check_exports.py
  recheck_export.sh          re-export one checkpoint and compare (used to diagnose R5 step 400)
  phase6_tp8.sh              Phase 6 benchmark, 6 configurations on one node
  *_probe.sh, compare_fp32.sh, wandb_check.sh   one-off environment / debugging jobs
lm_eval_tasks/               JCommonsenseQA task reading the local JSON (same prompt as ja_leaderboard_jcommonsenseqa)
results/                     PPL json per checkpoint, lm_eval outputs, paired tests, Phase 6, figure, csv,
                             math/ (Part 2 math accuracy per model)
```

Part 2 adds:

```
configs/
  cpt_7b.yaml                7B CPT (TP4 + SP, MBS 4, 2 nodes)
  sft_7b.yaml                7B full-parameter SFT (TP4 + SP, DP 2, 1 node)
  grpo_7b_ja.yaml            NeMo-RL GRPO on Japanese math (+ rl_prompt_ja.txt, rl_system_ja.txt)
scripts/
  download_7b.sh, download_stage2.sh, download_32b_parallel.sh   7B base, 32B-Instruct, GSM8K, MGSM, dolly-15k-ja
  parquet_to_jsonl.py        GSM8K / MGSM parquet -> jsonl
  bench_qwen.py              7B / 32B training throughput on mock data (layout sweeps; --nsys for profiling)
  bench_vllm.py              vLLM generation throughput (TP1 vs TP2)
  nsys_breakdown.py          per-GPU compute / exposed comm / hidden comm / idle from an nsys SQLite export
  gen_synth.py               synthetic SFT data and GSM8K translation with Qwen2.5-32B-Instruct (two TP4 vLLM engines)
  build_sft_data.py          filter the synthetic data; build the dolly / synth / mix SFT sets (same size)
  build_rl_data.py           GRPO training set (GSM8K train, translated) and the evaluation sets
  eval_math.py               MGSM-ja + GSM8K-ja accuracy with vLLM (greedy, \boxed{} answers)
jobs/
  torchrun_node.sh           per-node torchrun launcher for multi-node jobs (mpiexec -npernode 1 --bind-to none)
  stage0_7b_1node.sh, stage0_7b_2node.sh, stage0_vllm.sh         first 7B / vLLM speed checks
  stage1_7b_topo.sh, stage1_32b.sh                               layout sweeps (7B: 2 nodes; 32B: 4 or 8 nodes)
  profile_nsys.sh, nsys_node.sh                                  Nsight Systems on node rank 0
  convert_7b.sh, cpt7b_run.sh, eval7b.sh                         7B checkpoint conversion, CPT, evaluation
  gen_synth.sh, gen_synth_smoke.sh                               synthetic data generation
  sft7b_run.sh, eval_sft.sh                                      SFT runs and their evaluation
  extract_nemo_rl_root.sh, extract_nemo_rl_src.sh, pack_nemo_rl_root.sh   make the NeMo-RL container usable without root
  rl_env.sh, grpo7b_2node.sh, ray_worker_node.sh, grpo7b_run.sh  GRPO (2-node split; grpo7b_run.sh is the 1-node colocated version)
  eval_rl.sh                                                     GRPO checkpoints -> HF -> eval_math.py
```

Large directories are not in git: `containers/`, `models/`, `data/`, `checkpoints/`, `runs/`, `exports/`,
`hf_home/`, `pylibs/`, `pylibs_wandb/`, `logs/`, `wandb/`, and the per-question evaluation logs
(`samples_*.jsonl`, `results/math/*_samples.jsonl`).

## Reproduce from scratch

Every `pjsub` line is a compute-node job; only downloads and the WandB upload run on the login node. Submit all
jobs from the repository root: the job scripts take the repository path from `PJM_O_WORKDIR` (set by `pjsub`), and
the Python scripts and configs use paths relative to it. Cluster-specific settings that remain:

- `GROUP`: your PJM group, passed with `pjsub -g` (not written in the scripts).
- `BIND` (default `/work`): the host directory that contains the repository, mounted into the container.
- `SITE_MODULES` (the base environment module, set in `jobs/site.local.sh`, which is not in git; see `jobs/modules.sh`) and the resource groups (`short-a`, `share-short`, ...) are specific to the cluster used here.

Wall times are what the jobs took here.

```bash
cd cpt-ja && mkdir -p logs
GROUP=<your-pjm-group>

# 0. container (~27 min) and downloads (~4 GB JA + 2 GB EN + 1 GB model)
pjsub -g $GROUP -o logs/pull_container.out jobs/pull_container.sh
bash scripts/download.sh                          # login node, network only; needs the SIF for the pip step

# 1. environment check and checkpoint conversion (the converted checkpoint is the CPT starting point)
pjsub -g $GROUP -o logs/sanity_8gpu.out jobs/sanity_8gpu.sh                   # debug-a, ~10 min
pjsub -g $GROUP -o logs/convert_roundtrip.out jobs/convert_roundtrip.sh

# 2. data: clean + split + tokenize (CPU only, fits in the 2 h limit), then the English Wikipedia held-out set
pjsub -g $GROUP -o logs/prep_data.out jobs/prep_data.sh
pjsub -g $GROUP -o logs/prep_wiki_en.out jobs/prep_wiki_en.sh                 # ~5 min

# 3. smoke run + throughput sweep (~20 min, 1 node)
pjsub -g $GROUP -o logs/smoke_8gpu.out jobs/smoke_8gpu.sh

# 4. the five CPT runs (~20 min each, 1 node each). DATA uses ":" because pjsub -x splits on ","
pjsub -g $GROUP -x NAME=R1,DATA=1.0:JA          -o logs/R1.out jobs/cpt_run.sh
pjsub -g $GROUP -x NAME=R2,DATA=0.8:JA:0.2:EN   -o logs/R2.out jobs/cpt_run.sh
pjsub -g $GROUP -x NAME=R3,DATA=0.95:JA:0.05:EN -o logs/R3.out jobs/cpt_run.sh
pjsub -g $GROUP -x NAME=R4,DATA=1.0:EN          -o logs/R4.out jobs/cpt_run.sh
pjsub -g $GROUP -x NAME=R5,DATA=1.0:JA,LR=1e-5  -o logs/R5.out jobs/cpt_run.sh

# 5. evaluation (1 GPU each, ~45 min per run) and a check of every exported checkpoint
pjsub -g $GROUP -x NAME=R0,MODEL=models/Qwen2.5-0.5B -o logs/eval_R0.out jobs/eval.sh
for r in R1 R2 R3 R4 R5; do pjsub -g $GROUP -x NAME=$r -o logs/export_eval_$r.out jobs/export_eval.sh; done
pjsub -g $GROUP -o logs/check_exports.out jobs/check_exports.sh

# 6. paired tests, figure + tables (CPU only; inside the container)
singularity exec -B /work containers/nemo_25.09.02.sif python scripts/hellaswag_analysis.py
singularity exec -B /work containers/nemo_25.09.02.sif python scripts/plot_curves.py

# 7. Phase 6: GPT-3 6.7B shape, TP=8, SP on/off (~10 min, 1 node), then the table
pjsub -g $GROUP -o logs/phase6_tp8.out jobs/phase6_tp8.sh
singularity exec -B /work containers/nemo_25.09.02.sif python scripts/phase6_summary.py

# 8. optional: upload the offline WandB runs (needs `wandb login` once; see notes in RESULTS.md)
WANDB_ENTITY=<your-wandb-entity> bash scripts/wandb_sync.sh
```

R1-R3 were evaluated before the English Wikipedia set and the per-checkpoint HellaSwag existed; they were brought up
to date with `pjsub -x NAME=R1,SETS=en_wiki jobs/export_eval.sh` (and `SETS=en_wiki` for R0 with `jobs/eval.sh`),
which adds the new set to the existing result files. A fresh run of the commands above produces the same files.

## Part 2 (7B / 32B)

Same conventions as above (`GROUP`, run from the repository root). Multi-node jobs start one `jobs/torchrun_node.sh`
per node through `mpiexec --bind-to none`. GRPO, vLLM and the math evaluation run in the NeMo-RL v0.6.0 container,
which first needs its root-only directories extracted (`jobs/extract_nemo_rl_root.sh`, `jobs/extract_nemo_rl_src.sh`,
`jobs/pack_nemo_rl_root.sh`).

```bash
# 0. downloads (login node, network only)
bash scripts/download_7b.sh; bash scripts/download_stage2.sh     # + scripts/download_32b_parallel.sh if slow

# 1. layout sweeps (mock data) and profiling
pjsub -g $GROUP -o logs/stage1_7b_topo.out jobs/stage1_7b_topo.sh                     # 2 nodes
pjsub -g $GROUP -o logs/stage1_32b_4n.out jobs/stage1_32b.sh                          # 4 nodes
pjsub -g $GROUP -L node=8 -o logs/stage1_32b_8n.out jobs/stage1_32b.sh                # 8 nodes
pjsub -g $GROUP -x NAME=7b_2n_best,SIZE=7b,GBS=128,ARGS=--tp:4:--sp:--mbs:4:--overlap -o logs/prof_7b_2n.out jobs/profile_nsys.sh

# 2. 7B CPT (2 nodes, 82 min) and evaluation
pjsub -g $GROUP -o logs/convert_7b.out jobs/convert_7b.sh
pjsub -g $GROUP -x NAME=7B_R3,DATA=0.95:JA:0.05:EN -o logs/7B_R3.out jobs/cpt7b_run.sh
pjsub -g $GROUP -x NAME=7B_R3,BASE=1 -o logs/eval7b_7B_R3.out jobs/eval7b.sh

# 3. synthetic data (1 node, ~18 min), then scripts/build_sft_data.py and scripts/build_rl_data.py
pjsub -g $GROUP -o logs/gen_synth.out jobs/gen_synth.sh

# 4. SFT (1 node, ~34 min each): DATA = dolly | synth | mix, START = R3 (CPT) | R0 (base); then evaluate all four
pjsub -g $GROUP -x NAME=S2_synth_R3,DATA=synth,START=R3 -o logs/S2_synth_R3.out jobs/sft7b_run.sh
pjsub -g $GROUP -o logs/eval_sft.out jobs/eval_sft.sh

# 5. GRPO from S2 (2 nodes, ~1 h for 100 steps), then evaluate the saved steps
pjsub -g $GROUP -x NAME=G1_S2,MODEL=exports/S2_synth_R3/final -o logs/G1_S2.out jobs/grpo7b_2node.sh
pjsub -g $GROUP -x RUNNAME=G1_S2,STEPS=75:100 -o logs/eval_rl_G1_S2.out jobs/eval_rl.sh
```

## Cluster notes

- Compute-node jobs need `#PJM -L jobenv=singularity`, otherwise Singularity fails with
  "Failed to enter in shared mount namespace".
- The per-user process limit (`ulimit -u` 2048, threads included) is low enough that TorchInductor's compile
  workers exhaust it at the first checkpoint save. `jobs/env.sh` sets `TORCHINDUCTOR_COMPILE_THREADS=1` and the
  training jobs raise the soft limit to the hard limit.
- HF and WandB run offline on compute nodes
  (`HF_HUB_OFFLINE=1`, `WANDB_MODE=offline`).
