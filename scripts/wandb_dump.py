#!/usr/bin/env python3
"""Print the config keys, tags and last history row of an offline WandB run file (run-*.wandb)."""
import json
import sys

from wandb.proto import wandb_internal_pb2 as pb
from wandb.sdk.internal import datastore

ds = datastore.DataStore()
ds.open_for_scan(sys.argv[1])
config, tags, last, rows = {}, [], {}, 0
while (data := ds.scan_data()) is not None:
    r = pb.Record()
    r.ParseFromString(data)
    kind = r.WhichOneof("record_type")
    if kind in ("run", "config"):
        for item in r.run.config.update if kind == "run" else r.config.update:
            config[item.key] = json.loads(item.value_json)
        tags = list(r.run.tags) if kind == "run" else tags
    elif kind == "history":
        rows += 1
        last.update({i.key or "/".join(i.nested_key): json.loads(i.value_json) for i in r.history.item})
print("tags:", tags)
print("config sections:", sorted(config))
for sec in ("optimizer", "scheduler", "train", "run"):
    if sec in config:
        print(f"  {sec}:", {k: v for k, v in config[sec].items() if not isinstance(v, (dict, list))} if sec != "run" else config[sec])
print(f"history rows: {rows}; last values:")
for k in sorted(last):
    print(f"  {k}: {last[k]}")
