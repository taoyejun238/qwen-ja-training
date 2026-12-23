#!/usr/bin/env python3
"""Per-GPU time breakdown of an nsys report exported to SQLite (nsys export --type sqlite).

For every GPU in the report, over the recorded window (first to last kernel):
  compute        time with at least one non-NCCL kernel running
  comm_hidden    NCCL kernel time that overlaps compute (hidden by overlap)
  comm_exposed   NCCL kernel time with no compute running (GPU waits on communication)
  idle           no kernel at all (pipeline bubbles, CPU/launch overhead, waiting for data)
plus NCCL kernel time per collective type and stream (TP / DP / PP communicators use different streams).
    python scripts/nsys_breakdown.py report.sqlite [--steps 2] [--json out.json]
"""
import argparse
import collections
import json
import re
import sqlite3


def union(iv):
    """Sorted, merged intervals."""
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def length(iv):
    return sum(e - s for s, e in iv)


def intersect(a, b):
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if s < e:
            out.append([s, e])
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def coll(name):
    m = re.search(r"(AllReduce|ReduceScatter|AllGather|SendRecv|Send|Recv|Broadcast|AllToAll)", name)
    return m.group(1) if m else "other"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("db")
    p.add_argument("--steps", type=int, default=2, help="training steps inside the recorded window")
    p.add_argument("--json", default=None)
    a = p.parse_args()
    con = sqlite3.connect(a.db)
    rows = con.execute("SELECT k.deviceId, k.start, k.end, k.streamId, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                       "JOIN StringIds s ON k.shortName = s.id").fetchall()
    per = collections.defaultdict(lambda: {"comp": [], "comm": [], "nccl": collections.Counter()})
    for dev, s, e, stream, name in rows:
        d = per[dev]
        if "nccl" in name.lower():
            d["comm"].append((s, e))
            d["nccl"][f"{coll(name)}@stream{stream}"] += e - s
        else:
            d["comp"].append((s, e))
    res = {}
    print(f"{'GPU':>3} {'window/step s':>13} {'compute':>8} {'comm hidden':>11} {'comm exposed':>12} {'idle':>6}")
    for dev in sorted(per):
        d = per[dev]
        comp, comm = union(d["comp"]), union(d["comm"])
        t0 = min(x[0] for x in comp + comm)
        t1 = max(x[1] for x in comp + comm)
        win = t1 - t0
        hidden = length(intersect(comp, comm))
        busy = length(union(comp + comm))
        r = {"window_s_per_step": win / a.steps / 1e9, "compute": length(comp) / win, "comm_hidden": hidden / win,
             "comm_exposed": (length(comm) - hidden) / win, "idle": (win - busy) / win,
             "nccl_s_per_step": {k: v / a.steps / 1e9 for k, v in d["nccl"].most_common()}}
        res[dev] = r
        print(f"{dev:>3} {r['window_s_per_step']:>13.2f} {r['compute']:>8.1%} {r['comm_hidden']:>11.1%} "
              f"{r['comm_exposed']:>12.1%} {r['idle']:>6.1%}")
    print("\nNCCL kernel seconds per step (GPU", min(per), "):")
    for k, v in res[min(per)]["nccl_s_per_step"].items():
        print(f"  {k:<28} {v:7.3f}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
