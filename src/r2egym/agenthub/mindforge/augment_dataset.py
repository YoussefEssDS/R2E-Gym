"""Augment the original mindforge parquet with images/specs from a complete parquet.

The original file (``fi_mindforgeFtr_...``) has rows whose ``meta`` lacks a docker
``image`` (and ``spec_dict``); the complete file (``..._1067_plus_ftr_1437_...``) carries
the image + eval spec for those same instances. This script joins on the ``id`` column and,
for every original row missing an image, overlays the complete row's ``meta`` (new keys win)
while preserving the original ``id`` and ``prompt`` (the problem statements we evaluate).

Usage:
    uv run python -m r2egym.agenthub.mindforge.augment_dataset \
        --original data/fi_mindforgeFtr_..._seed20260531.parquet \
        --source   data/20260518_mindforge_1067_plus_ftr_1437_filtered_r2egym.parquet \
        --out      data/fi_mindforgeFtr_..._seed20260531_augmented.parquet
"""

import argparse
import json

import pandas as pd


def _meta(s):
    return json.loads(s) if isinstance(s, str) else s


def _iid(m, rid):
    return m.get("instance_id") or m.get("extra_info", {}).get("instance_id") or rid


def augment(original: str, source: str, out: str):
    do = pd.read_parquet(original)
    dn = pd.read_parquet(source)
    src_metas = [_meta(m) for m in dn["meta"]]

    # build lookup from the complete source: by row id, and by instance_id as a fallback
    by_id, by_iid = {}, {}
    for i in range(len(dn)):
        rid = dn.iloc[i]["id"]
        m = src_metas[i]
        by_id[rid] = m
        by_iid[_iid(m, rid)] = m

    metas = list(do["meta"])
    filled, already, unresolved = 0, 0, []
    for i in range(len(do)):
        m = _meta(do.iloc[i]["meta"])
        if m.get("image"):
            already += 1
            continue
        rid = do.iloc[i]["id"]
        src = by_id.get(rid) or by_iid.get(_iid(m, rid))
        if not src or not src.get("image"):
            unresolved.append(rid)
            continue
        merged = {**m, **src}  # source keys (image, spec, reward, ...) take precedence
        metas[i] = json.dumps(merged)
        filled += 1

    do_out = do.copy()
    do_out["meta"] = metas  # id + prompt columns untouched
    do_out.to_parquet(out, index=False)

    print(f"original rows         : {len(do)}")
    print(f"already had image     : {already}")
    print(f"filled from source    : {filled}")
    print(f"unresolved (left bare): {len(unresolved)}")
    if unresolved:
        print("  e.g.:", unresolved[:5])
    print(f"written to            : {out}")
    return len(unresolved) == 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", required=True, help="parquet to augment (the ~953-row file)")
    p.add_argument("--source", required=True, help="complete parquet providing images/specs")
    p.add_argument("--out", required=True, help="output parquet path")
    args = p.parse_args()
    augment(args.original, args.source, args.out)


if __name__ == "__main__":
    main()
