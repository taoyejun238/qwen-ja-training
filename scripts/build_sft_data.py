#!/usr/bin/env python3
"""Filter the synthetic data, then build the three SFT datasets in Megatron Bridge's finetuning format.

Synthetic (data/synth/shard*/sft.jsonl), after filtering:
  - exact and near duplicates of the request (same text after removing spaces and punctuation, or same first
    40 characters) are dropped, keeping the first
  - response 20-6000 characters; request and response at least 30% Japanese characters (except the translation
    and programming categories, which may be mostly English or code)
  - responses that refuse or talk about being an AI are dropped
Public: databricks-dolly-15k-ja (instruction + optional input as the user turn, output as the answer).

Datasets, each the same number of training examples N = min(len(synth), len(dolly)) after 250 of each are held
out for validation, so only the source differs:
  data/sft/dolly/   N from dolly          data/sft/synth/   N from synth
  data/sft/mix/     N/2 from each
Each has training.jsonl and validation.jsonl (250 + 250 held out from both sources, shared by all three).
A line is {"input": <Qwen chat prompt up to "assistant\\n">, "output": <answer><|im_end|>}; loss on output only.

    python scripts/build_sft_data.py
"""
import glob
import json
import os
import random
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYSTEM = "あなたは誠実で有能な日本語アシスタントです。"
JA = re.compile(r"[぀-ヿ一-鿿]")
REFUSAL = re.compile(r"AIアシスタントとして|AI言語モデル|私はAIです|申し訳ありませんが、(私|その|この)")


def ja_ratio(s):
    s = re.sub(r"\s", "", s)
    return len(JA.findall(s)) / max(1, len(s))


def norm(s):
    return re.sub(r"[\s\W_]+", "", s)


def prompt(user):
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n")


def item(user, answer, src):
    return {"input": prompt(user.strip()), "output": answer.strip() + "<|im_end|>", "source": src}


def load_synth():
    rows = []
    for f in sorted(glob.glob(f"{ROOT}/data/synth/shard*/sft.jsonl")):
        rows += [json.loads(l) for l in open(f)]
    seen_full, seen_head, kept, why = set(), set(), [], {}
    for r in rows:
        q, a = r["instruction"], r["response"]
        k1, k2 = norm(q), norm(q)[:40]
        loose = r["category"] in ("翻訳", "プログラミング")
        reason = ("duplicate" if k1 in seen_full or k2 in seen_head else
                  "length" if not 20 <= len(a) <= 6000 else
                  "not_japanese" if not loose and (ja_ratio(q) < 0.3 or ja_ratio(a) < 0.3) else
                  "refusal" if REFUSAL.search(a) else None)
        seen_full.add(k1); seen_head.add(k2)
        if reason:
            why[reason] = why.get(reason, 0) + 1
            continue
        kept.append(item(q, a, "synth"))
    print(f"synth: {len(rows)} generated, {len(kept)} kept, dropped {why}")
    return kept


def load_dolly():
    rows = json.load(open(f"{ROOT}/data/raw/dolly_ja/databricks-dolly-15k-ja.json"))
    out = []
    for r in rows:
        user = r["instruction"] + (f"\n\n{r['input']}" if r.get("input", "").strip() else "")
        if r.get("output", "").strip():
            out.append(item(user, r["output"], "dolly"))
    print(f"dolly: {len(rows)} rows, {len(out)} kept")
    return out


def write(name, rows):
    d = f"{ROOT}/data/sft/{name}"
    os.makedirs(d, exist_ok=True)
    for split, rs in rows.items():
        with open(f"{d}/{split}.jsonl", "w") as fo:
            for r in rs:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{d}: " + ", ".join(f"{k} {len(v)}" for k, v in rows.items()))


def main():
    rng = random.Random(0)
    synth, dolly = load_synth(), load_dolly()
    rng.shuffle(synth); rng.shuffle(dolly)
    if not synth:  # before the synthetic data exists: dolly alone, for SFT smoke tests
        write("dolly", {"training": dolly[250:], "validation": dolly[:250]})
        return
    val = synth[:250] + dolly[:250]
    synth, dolly = synth[250:], dolly[250:]
    n = min(len(synth), len(dolly))
    mix = synth[: n // 2] + dolly[: n - n // 2]
    rng.shuffle(mix)
    for name, tr in [("dolly", dolly[:n]), ("synth", synth[:n]), ("mix", mix)]:
        write(name, {"training": tr, "validation": val})


if __name__ == "__main__":
    main()
