#!/usr/bin/env python3
"""Count decision-point margins from margin.jsonl and cross-tabulate with BFCL score."""
import argparse
import json
import re


def decision_margins(tokens: list[dict]) -> list[float]:
    """Extract margins at decision positions:
    - first token of function name (after "name": " or <function= or similar)
    - first token of each argument value (after ": " inside arguments)
    Falls back to all non-whitespace/punctuation tokens if no JSON/tool pattern matched.
    """
    if not tokens:
        return []

    text_so_far = ""
    margins = []
    # Track simple state: after `"name": "` or `"arguments":` key-value pairs
    for i, t in enumerate(tokens):
        tok = t.get("token", "")
        prev = text_so_far
        text_so_far += tok

        # Match JSON-like `"name": "` or `<function=`
        if re.search(r'"name"\s*:\s*"$', prev) or re.search(r'<function=$', prev):
            margins.append(t["margin"])
            continue
        # Match argument value start inside JSON: `": "` or `": ` (number/bool/array/object)
        if re.search(r'"[^"]+"\s*:\s*"?$', prev) and not re.search(r'"(name|arguments|type|function|id)"\s*:\s*"?$', prev):
            if tok.strip() and tok.strip() not in ('"', '{', '[', ':'):
                margins.append(t["margin"])
                continue

    if not margins:
        # Fallback: first non-empty token
        for t in tokens:
            if t.get("token", "").strip():
                margins.append(t["margin"])
                break
    return margins


def load_scores(score_path: str) -> dict[int, bool]:
    """Load BFCL score jsonl (returns {idx: passed})."""
    passed_map: dict[int, bool] = {}
    if not score_path:
        return passed_map
    # BFCL score files list failed entries (with id) or all entries with valid/error
    rows = [json.loads(l) for l in open(score_path, encoding="utf-8") if l.strip()]
    for idx, r in enumerate(rows):
        if "valid" in r:
            passed_map[idx] = bool(r["valid"])
        elif "error" in r:
            passed_map[idx] = False
    return passed_map


def print_table(records: list[dict], passed_map: dict[int, bool], threshold: float):
    hit_uncertain = hit_certain = miss_uncertain = miss_certain = 0
    for r in records:
        idx = r["req_idx"]
        ms = decision_margins(r.get("tokens") or [])
        min_m = min(ms) if ms else 1.0
        uncertain = min_m < threshold
        passed = passed_map.get(idx, True)  # if score only lists errors, missing = passed
        if passed:
            if uncertain:
                hit_uncertain += 1
            else:
                hit_certain += 1
        else:
            if uncertain:
                miss_uncertain += 1
            else:
                miss_certain += 1

    total_miss = miss_uncertain + miss_certain
    total_uncertain = hit_uncertain + miss_uncertain
    miss_uncertain_rate = (miss_uncertain / total_miss * 100) if total_miss else 0.0
    uncertain_miss_rate = (miss_uncertain / total_uncertain * 100) if total_uncertain else 0.0

    print(f"=== threshold < {threshold} ===")
    print(f"当たり×迷った: {hit_uncertain} | 当たり×迷っていない: {hit_certain}")
    print(f"外れ  ×迷った: {miss_uncertain} | 外れ  ×迷っていない: {miss_certain}")
    print(f"外れのうち迷った割合: {miss_uncertain}/{total_miss} ({miss_uncertain_rate:.1f}%)")
    print(f"迷った問いのうち外れた割合: {miss_uncertain}/{total_uncertain} ({uncertain_miss_rate:.1f}%)")
    print(f"迷った問いの数（枝分かれ上限）: {total_uncertain}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin", default="margin.jsonl")
    ap.add_argument("--score", default="")
    args = ap.parse_args()

    records = [json.loads(l) for l in open(args.margin, encoding="utf-8") if l.strip()]
    has_lp = sum(1 for r in records if r.get("has_logprobs"))
    print(f"requests={len(records)}, has_logprobs={has_lp}")
    if records and has_lp == 0:
        print("WARNING: llama-server returned no logprobs")
        return

    passed_map = load_scores(args.score)
    for th in (0.1, 0.2, 0.3):
        print_table(records, passed_map, th)


if __name__ == "__main__":
    main()
