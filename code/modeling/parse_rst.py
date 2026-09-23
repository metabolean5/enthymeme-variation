#!/usr/bin/env python
"""Parse every tweet in full_dataset.csv into an RST tree using isanlp_rst (rstdt).

Output: rst_trees.jsonl  (one JSON object per tweet)
  { id, tweet_text, n_edus, edus, error, rst_tree }
where rst_tree is a nested dict: {id, relation, nuclearity, start, end, text, left, right}
(matching RACE's tree_to_dict serialization). Leaves (single EDU) have relation=None
and left=right=None.
"""
import argparse
import csv
import json
import os
import signal
import sys

from tqdm import tqdm
from isanlp_rst.parser import Parser


class ParseTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise ParseTimeout()


def tree_to_dict(node):
    """Recursively convert a DiscourseUnit into a JSON-serializable dict."""
    if node is None:
        return None
    d = {
        "id": getattr(node, "id", None),
        "relation": getattr(node, "relation", None),
        "nuclearity": getattr(node, "nuclearity", None),
        "start": getattr(node, "start", None),
        "end": getattr(node, "end", None),
        "text": getattr(node, "text", None),
    }
    left = getattr(node, "left", None)
    right = getattr(node, "right", None)
    d["left"] = tree_to_dict(left) if left else None
    d["right"] = tree_to_dict(right) if right else None
    return d


def collect_edus(node, out):
    """Collect leaf EDU texts left-to-right."""
    if node is None:
        return
    left = getattr(node, "left", None)
    right = getattr(node, "right", None)
    if not left and not right:
        out.append(getattr(node, "text", None))
        return
    collect_edus(left, out)
    collect_edus(right, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="full_dataset.csv")
    ap.add_argument("--output", default="rst_trees.jsonl")
    ap.add_argument("--text_col", default="tweet_text")
    ap.add_argument("--id_col", default="id")
    ap.add_argument("--version", default="rstdt")
    ap.add_argument("--cuda_device", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--per_item_timeout", type=int, default=60,
                    help="seconds per tweet before skipping (0 = no watchdog)")
    args = ap.parse_args()
    if args.per_item_timeout:
        signal.signal(signal.SIGALRM, _alarm_handler)

    with open(args.input, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[: args.limit]
    print(f"Loaded {len(rows)} rows from {args.input}", flush=True)

    print(f"Initializing RST parser ({args.version})...", flush=True)
    parser = Parser(
        hf_model_name="tchewik/isanlp_rst_v3",
        hf_model_version=args.version,
        cuda_device=args.cuda_device,
    )
    print("Parser ready.", flush=True)

    n_ok = n_err = n_single = 0
    with open(args.output, "w", encoding="utf-8") as out:
        for row in tqdm(rows, dynamic_ncols=True):
            rid = row[args.id_col]
            text = (row.get(args.text_col) or "").strip()
            rec = {"id": rid, "tweet_text": text, "n_edus": 0,
                   "edus": [], "error": None, "rst_tree": None}
            if not text:
                rec["error"] = "empty_text"
                n_err += 1
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue
            try:
                if args.per_item_timeout:
                    signal.alarm(args.per_item_timeout)
                res = parser(text)
                if res and res.get("rst"):
                    root = res["rst"][0]
                    rec["rst_tree"] = tree_to_dict(root)
                    edus = []
                    collect_edus(root, edus)
                    rec["edus"] = edus
                    rec["n_edus"] = len(edus)
                    if rec["n_edus"] <= 1:
                        n_single += 1
                    n_ok += 1
                else:
                    rec["error"] = "no_rst_output"
                    n_err += 1
            except ParseTimeout:
                rec["error"] = f"timeout>{args.per_item_timeout}s"
                n_err += 1
                print(f"[warn] id={rid}: {rec['error']}", file=sys.stderr, flush=True)
            except Exception as e:  # noqa: BLE001
                rec["error"] = f"{type(e).__name__}: {e}"
                n_err += 1
                print(f"[warn] id={rid}: {rec['error']}", file=sys.stderr, flush=True)
            finally:
                if args.per_item_timeout:
                    signal.alarm(0)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()

    print(f"DONE  ok={n_ok}  single_edu={n_single}  errors={n_err}  "
          f"total={len(rows)}  -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
