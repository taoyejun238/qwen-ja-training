#!/usr/bin/env python3
"""Japanese math accuracy with vLLM, greedy, chat template: MGSM-ja (250) and the translated GSM8K test set.

The model is asked to put the final answer in \\boxed{}, the format NeMo-RL's math environment (math_verify) rewards
in GRPO, and the same instruction is the RL prompt (configs/rl_prompt_ja.txt), so evaluation and training ask the
same thing. The score takes the number in the last \\boxed{}, or else the last number in the reply, and compares it
with the reference as a float.

    python -I scripts/eval_math.py --model exports/S2_synth_R3/final --name S2_synth_R3 [--tp 1]
-> results/math/NAME.json (accuracy per set) and results/math/NAME_samples.jsonl (every reply)
"""
import argparse
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYSTEM = "あなたは誠実で有能な日本語アシスタントです。"
INSTRUCTION = "次の問題を日本語で順を追って解いてください。最終的な答えは \\boxed{} の中に数値だけで書いてください。"
NUM = r"-?\d[\d,]*(?:\.\d+)?"


def build_messages(question):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"{INSTRUCTION}\n\n{question}"}]


def extract(text):
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    src = boxed[-1] if boxed else text
    nums = re.findall(NUM, src.replace("，", ","))
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


def correct(text, gold):
    v = extract(text)
    return v is not None and abs(v - float(gold)) < 1e-6


def load_sets():
    sets = {}
    p = f"{ROOT}/data/raw/mgsm/ja_test.jsonl"
    rows = [json.loads(l) for l in open(p)]
    sets["mgsm_ja"] = [(r["question"], r["answer_number"]) for r in rows]
    p = f"{ROOT}/data/synth/gsm8k_test_ja.jsonl"
    if os.path.exists(p):
        rows = [json.loads(l) for l in open(p)]
        sets["gsm8k_ja_test"] = [(r["question"], r["answer"]) for r in rows]
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max_tokens", type=int, default=1024)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, tensor_parallel_size=args.tp, dtype="bfloat16", max_model_len=2048,
              gpu_memory_utilization=0.85, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    os.makedirs(f"{ROOT}/results/math", exist_ok=True)
    res, samples = {}, []
    for name, items in load_sets().items():
        outs = llm.chat([build_messages(q) for q, _ in items], sp, use_tqdm=False)
        ok = [correct(o.outputs[0].text, g) for o, (_, g) in zip(outs, items)]
        res[name] = {"n": len(items), "accuracy": round(100 * sum(ok) / len(items), 2),
                     "truncated": sum(o.outputs[0].finish_reason == "length" for o in outs)}
        samples += [{"set": name, "i": i, "gold": g, "ok": k, "reply": o.outputs[0].text}
                    for i, ((_, g), o, k) in enumerate(zip(items, outs, ok))]
        print(name, res[name], flush=True)
    json.dump(res, open(f"{ROOT}/results/math/{args.name}.json", "w"), indent=1)
    with open(f"{ROOT}/results/math/{args.name}_samples.jsonl", "w") as fo:
        for s in samples:
            fo.write(json.dumps(s, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
