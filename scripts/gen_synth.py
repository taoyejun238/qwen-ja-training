#!/usr/bin/env python3
"""Synthetic Japanese data with Qwen2.5-32B-Instruct and vLLM (one engine per shard; run 2 shards of TP4 on a node).

Three tasks, each written to data/synth/shard{i}/:
  gsm8k   GSM8K train + test translated to Japanese (question, worked solution, final answer unchanged).
          Kept only if the translated "#### N" equals the original answer. -> gsm8k_{train,test}_ja.jsonl
  instr   Japanese user requests: for each (category, topic) pair, K requests in one call. -> instr.jsonl
  resp    An answer for every request from `instr`; answers cut off at max_tokens are dropped. -> sft.jsonl
Shard i takes every n-th item of each task. Deduplication and filtering across shards: scripts/filter_synth.py.

    python -I scripts/gen_synth.py --shard 0 --nshards 2 --tp 4 [--limit 20]
"""
import argparse
import json
import os
import re
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CATEGORIES = [
    ("説明", "ある事柄の仕組みや理由を説明してもらう"),
    ("要約", "依頼文の中に載せた文章を要約してもらう"),
    ("文章作成", "メール・案内文・紹介文・スピーチ原稿などを書いてもらう"),
    ("書き換え", "依頼文の中の文章を敬語・やさしい日本語・箇条書きなどに書き換えてもらう"),
    ("分類", "いくつかの項目を基準に沿って分類してもらう"),
    ("情報抽出", "依頼文の中の文章から人名・日付・数値などを抜き出してもらう"),
    ("アイデア出し", "企画・名前・解決策などのアイデアを複数出してもらう"),
    ("相談", "仕事・勉強・生活の悩みについて助言を求める"),
    ("比較", "二つ以上の選択肢の長所と短所を比べてもらう"),
    ("手順", "何かのやり方を手順で教えてもらう"),
    ("論理・推論", "条件から結論を導く問題やなぞなぞを解いてもらう"),
    ("計算", "日常の数量や割合の計算をしてもらう（途中式つき）"),
    ("翻訳", "英語と日本語の間で文章を翻訳してもらう"),
    ("プログラミング", "Python などの短いコードを書いたり説明したりしてもらう"),
]

TOPICS = """料理と献立 家計と節約 引っ越し 就職活動 職場の人間関係 リモートワーク 会議の進め方 プレゼンテーション
語学学習 受験勉強 子育て 高齢の家族の介護 健康診断 睡眠 運動習慣 ダイエットと栄養 花粉症 防災と備蓄 地震
台風 天気と気候 季節の行事 お正月 お盆 年賀状 冠婚葬祭のマナー 敬語 日本語の文法 漢字の読み方 ことわざ
日本の歴史 戦国時代 江戸時代 明治維新 世界史 地理 都道府県 鉄道 旅行の計画 温泉 観光地 海外旅行 外国人観光客
日本の伝統工芸 和食 茶道 俳句と短歌 小説 漫画とアニメ 映画 音楽 美術館 写真 ゲーム スポーツ観戦 野球 サッカー
将棋と囲碁 園芸 ペットの飼い方 動物 植物 宇宙と天文 物理 化学 生物 地球環境 リサイクル エネルギー 電気自動車
スマートフォン パソコンの使い方 インターネットの安全 プログラミング学習 データ分析 人工知能 表計算ソフト
小さな店の経営 マーケティング 顧客対応 契約と書類 税金の基礎 年金 保険 銀行と振込 投資の基礎知識 不動産
自治体の手続き 選挙の仕組み 法律の基礎 医療機関の受診 薬の飲み方 ボランティア 地域のイベント 図書館
学校行事 部活動 大学の研究 論文の書き方 統計の基礎 数学の勉強 算数の文章題 時間の管理 習慣づくり 趣味探し""".split()

SYS_TRANSLATE = "あなたはプロの翻訳者です。英語の算数の文章題を、日本の小中学生向けの自然な日本語に翻訳します。"
USER_TRANSLATE = """次の算数の文章題とその解答を日本語に翻訳してください。
- 数値・計算式・最終的な答えは変えない（単位のドルやセントなどもそのまま訳す）
- 人名はそのままカタカナにする
- 解答の最後の行は「#### 数値」の形のまま残す
- 下の形式だけを出力する

[問題]
（翻訳した問題）
[解答]
（翻訳した解答）

---
[問題]
{q}
[解答]
{a}"""

USER_INSTR = """日本語のAIアシスタントを訓練するために、ユーザーが実際に送りそうな依頼文を{k}個作ってください。
種類: {cat}（{desc}）
話題: {topic}
条件:
- 1つずつ内容・長さ・言い回し・相手の立場を変える
- 要約・書き換え・抽出などの場合は、対象となる文章やデータも依頼文の中に書く
- 依頼文だけを書き、答えは書かない
- 番号付きリスト（1. 2. 3. …）で出力する"""

SYS_RESP = "あなたは誠実で有能な日本語アシスタントです。ユーザーの依頼に、正確で分かりやすい自然な日本語で答えてください。"

ANS = re.compile(r"####\s*([-\d,\.]+)")


def final_number(s):
    m = ANS.findall(s or "")
    return m[-1].replace(",", "").rstrip(".") if m else None


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


def write_jsonl(p, rows):
    with open(p, "w") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")


def split_numbered(text):
    """'1. foo\\n  bar\\n2. baz' -> ['foo\\n  bar', 'baz']; requests may span several lines."""
    parts = re.split(r"(?m)^\s*\d{1,2}[\.．、)]\s*", text)
    return [p.strip() for p in parts[1:] if len(p.strip()) >= 8]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--tp", type=int, default=4)
    p.add_argument("--model", default=f"{ROOT}/models/Qwen2.5-32B-Instruct")
    p.add_argument("--k", type=int, default=15, help="requests per (category, topic)")
    p.add_argument("--limit", type=int, default=0, help="items per task, for a smoke test")
    p.add_argument("--tasks", default="gsm8k,instr,resp")
    p.add_argument("--out", default=f"{ROOT}/data/synth")
    args = p.parse_args()

    from vllm import LLM, SamplingParams

    out = f"{args.out}/shard{args.shard}"
    os.makedirs(out, exist_ok=True)
    mine = lambda xs: xs[args.shard::args.nshards][: args.limit or None]
    llm = LLM(model=args.model, tensor_parallel_size=args.tp, dtype="bfloat16", max_model_len=4096,
              gpu_memory_utilization=0.90, enable_prefix_caching=True, seed=1234 + args.shard)
    stats = {}

    def chat(convs, sp, name):
        t = time.time()
        res = llm.chat(convs, sp, use_tqdm=False)
        n_out = sum(len(r.outputs[0].token_ids) for r in res)
        dt = time.time() - t
        stats[name] = {"requests": len(convs), "out_tokens": n_out, "seconds": round(dt, 1),
                       "tokens_per_s": round(n_out / dt)}
        print(f"[{name}] {len(convs)} requests, {n_out} output tokens in {dt:.0f}s = {n_out / dt:,.0f} tokens/s",
              flush=True)
        return [r.outputs[0] for r in res]

    tasks = args.tasks.split(",")
    if "gsm8k" in tasks:
        sp = SamplingParams(temperature=0.0, max_tokens=1024)
        for split in ["train", "test"]:
            rows = mine(read_jsonl(f"{ROOT}/data/raw/gsm8k/{split}.jsonl"))
            convs = []
            for r in rows:
                a = re.sub(r"<<[^>]*>>", "", r["answer"])  # drop GSM8K's calculator annotations
                convs.append([{"role": "system", "content": SYS_TRANSLATE},
                              {"role": "user", "content": USER_TRANSLATE.format(q=r["question"], a=a)}])
            outs = chat(convs, sp, f"gsm8k_{split}")
            kept, bad = [], 0
            for r, o in zip(rows, outs):
                m = re.search(r"\[問題\]\s*(.*?)\s*\[解答\]\s*(.*)", o.text, re.S)
                gold = final_number(r["answer"])
                if not m or o.finish_reason != "stop" or final_number(m.group(2)) != gold:
                    bad += 1
                    continue
                kept.append({"id": r["id"], "question": m.group(1).strip(), "solution": m.group(2).strip(),
                             "answer": gold, "question_en": r["question"]})
            write_jsonl(f"{out}/gsm8k_{split}_ja.jsonl", kept)
            stats[f"gsm8k_{split}"].update(kept=len(kept), dropped=bad)

    if "instr" in tasks:
        pairs = [(c, d, t) for c, d in CATEGORIES for t in TOPICS]
        pairs = mine(pairs)
        convs = [[{"role": "user", "content": USER_INSTR.format(k=args.k, cat=c, desc=d, topic=t)}] for c, d, t in pairs]
        outs = chat(convs, SamplingParams(temperature=0.9, top_p=0.95, max_tokens=3000), "instr")
        rows = []
        for (c, _, t), o in zip(pairs, outs):
            for q in split_numbered(o.text)[: args.k]:
                rows.append({"category": c, "topic": t, "instruction": q})
        write_jsonl(f"{out}/instr.jsonl", rows)
        stats["instr"]["kept"] = len(rows)

    if "resp" in tasks:
        rows = read_jsonl(f"{out}/instr.jsonl")
        convs = [[{"role": "system", "content": SYS_RESP}, {"role": "user", "content": r["instruction"]}] for r in rows]
        outs = chat(convs, SamplingParams(temperature=0.7, top_p=0.9, max_tokens=1536), "resp")
        kept = [{**r, "response": o.text.strip()} for r, o in zip(rows, outs) if o.finish_reason == "stop"]
        write_jsonl(f"{out}/sft.jsonl", kept)
        stats["resp"].update(kept=len(kept), dropped=len(rows) - len(kept))

    with open(f"{out}/stats.json", "w") as fo:
        json.dump(stats, fo, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
