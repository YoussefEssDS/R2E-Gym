"""Verify mindforge instances are well-formed: tests fail at base, pass after the gold fix.

For each sampled instance we boot the image (checked out at ``base_commit``) and run the
test suite twice:

  PRE  : base_commit + gold ``test_patch`` (no solution)  -> FAIL_TO_PASS must FAIL
  POST : base_commit + gold ``patch`` + gold ``test_patch`` -> all F2P and P2P must PASS

A healthy instance has PRE reward 0 (with the F2P tests failing) and POST reward 1. Anything
else is flagged so you can spot data bugs (gold patch doesn't apply / doesn't fix, the issue
is already fixed at base, flaky PASS_TO_PASS, etc.).

Usage:
    uv run python -m r2egym.agenthub.mindforge.verify_data \
        --parquet data/<file>.parquet --k 6 --seed 0
    uv run python -m r2egym.agenthub.mindforge.verify_data \
        --parquet data/<file>.parquet --ids inst-a inst-b
"""

import argparse
import json
import random
import shlex
import traceback

import pandas as pd

from r2egym.agenthub.environment.env import EnvArgs
from r2egym.agenthub.mindforge.adapter import row_to_ds, is_runnable
from r2egym.agenthub.mindforge.env import MindforgeRepoEnv
from r2egym.agenthub.mindforge.runtime import MindforgeRuntime


def _ok_code(code) -> bool:
    return code in (0, "0", None)


def _scoped_test_cmd(ds) -> str:
    """A pytest command scoped to just the F2P+P2P test files (lighter than the full suite).

    Running only the relevant test files avoids OOM on large suites and is sufficient for
    grading, which filters by node id anyway. File paths are normalized to be relative to
    the working dir (the data sometimes stores absolute /workspace/... ids)."""
    files = sorted({n.split("::")[0] for n in list(ds["FAIL_TO_PASS"]) + list(ds["PASS_TO_PASS"])})
    files = [MindforgeRuntime._repo_rel(f) for f in files]
    return (
        "python -m pytest -p no:cacheprovider --tb=short "
        "--json-report --json-report-file=/pass_report.json "
        "-W ignore::DeprecationWarning --continue-on-collection-errors "
        + " ".join(shlex.quote(f) for f in files)
    )


def _grade_after(rt, patches, timeout):
    """Reset to base, apply the given patch strings in order, run target tests, grade."""
    rt._reset_to_base()
    apply_codes = []
    for patch in patches:
        if patch and patch.strip():
            _out, code = rt.apply_patch(patch)
            apply_codes.append(_ok_code(code))
        else:
            apply_codes.append(None)
    rt.run(_scoped_test_cmd(rt.ds), timeout=timeout)
    raw, _ = rt.run("cat /pass_report.json")
    reward, detail = rt._grade_report(raw)
    return reward, detail, apply_codes


def _remove_image(image: str):
    """Reclaim disk by deleting the instance's docker image (multi-GB each)."""
    import subprocess
    try:
        subprocess.run(["docker", "image", "rm", "-f", image],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
    except Exception:
        pass


def verify_one(row, timeout, verbose, rm_image=False) -> dict:
    ds = row_to_ds(row)
    res = {
        "id": ds["id"],
        "repo": ds["repo"],
        "n_f2p": len(ds["FAIL_TO_PASS"]),
        "n_p2p": len(ds["PASS_TO_PASS"]),
    }
    env = None
    try:
        env = MindforgeRepoEnv(EnvArgs(ds=ds), backend="docker", verbose=verbose, reward_timeout=timeout)
        rt = env.runtime
        # PRE: base + test_patch only (the solution is absent)
        pre_reward, pre_detail, pre_codes = _grade_after(rt, [ds["test_patch"]], timeout)
        # POST: base + gold solution + test_patch
        post_reward, post_detail, post_codes = _grade_after(rt, [ds["patch"], ds["test_patch"]], timeout)

        pre_f2p_failed = len(pre_detail.get("f2p_failed", []))
        pre_p2p_failed = len(pre_detail.get("p2p_failed", []))
        post_f2p_failed = len(post_detail.get("f2p_failed", []))
        post_p2p_failed = len(post_detail.get("p2p_failed", []))

        gold_applied = post_codes[0] is True
        test_applied = (post_codes[1] is True) or (post_codes[1] is None)

        notes = []
        if not gold_applied:
            notes.append("gold patch did NOT apply")
        if not test_applied:
            notes.append("test patch did NOT apply")
        if post_reward != 1:
            notes.append(f"POST not all-pass (f2p_fail={post_f2p_failed}, p2p_fail={post_p2p_failed})")
        if pre_reward == 1:
            notes.append("PRE already passes (issue fixed at base / F2P not gated by fix)")
        elif pre_f2p_failed == 0:
            notes.append("PRE: no FAIL_TO_PASS actually failed (test doesn't gate the fix)")
        if pre_p2p_failed > 0:
            notes.append(f"PRE: {pre_p2p_failed} PASS_TO_PASS failing at base (env/flaky?)")

        # Healthy iff: tests applied, F2P all fail pre, everything passes post.
        healthy = (
            gold_applied
            and test_applied
            and pre_reward == 0
            and pre_f2p_failed == res["n_f2p"]
            and post_reward == 1
        )
        res.update({
            "verdict": "OK" if healthy else "CHECK",
            "pre_reward": pre_reward,
            "post_reward": post_reward,
            "pre_f2p_failed": pre_f2p_failed,
            "pre_p2p_failed": pre_p2p_failed,
            "post_f2p_failed": post_f2p_failed,
            "post_p2p_failed": post_p2p_failed,
            "gold_applied": gold_applied,
            "test_applied": test_applied,
            "notes": notes,
        })
    except Exception as e:
        res.update({"verdict": "ERROR", "error": f"{repr(e)}\n{traceback.format_exc()}"})
    finally:
        try:
            if env is not None:
                env.close()
        except Exception:
            pass
        if rm_image:
            _remove_image(ds["docker_image"])
    return res


def select(df, k, seed, ids):
    rows = [df.iloc[i].to_dict() for i in range(len(df))]
    rows = [r for r in rows if is_runnable(json.loads(r["meta"]) if isinstance(r["meta"], str) else r["meta"])]
    if ids:
        idset = set(ids)
        return [r for r in rows if r["id"] in idset]
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:k]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parquet", required=True)
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ids", nargs="*", default=None, help="verify these instance ids instead of sampling")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--out", default="logs/verify_results.jsonl", help="incremental results JSONL")
    p.add_argument("--rm_image", action="store_true", default=False,
                   help="delete each instance's docker image after grading (keeps disk flat)")
    p.add_argument("--verbose", action="store_true", default=False)
    args = p.parse_args()

    df = pd.read_parquet(args.parquet)
    sample = select(df, args.k, args.seed, args.ids)
    print(f"[verify] verifying {len(sample)} instance(s) from {args.parquet}\n")

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out_fh = open(args.out, "w")

    results = []
    for n, row in enumerate(sample, 1):
        print(f"[verify] ({n}/{len(sample)}) {row['id']} ...")
        r = verify_one(row, args.timeout, args.verbose, rm_image=args.rm_image)
        results.append(r)
        out_fh.write(json.dumps({k: v for k, v in r.items() if k != "error"}
                                | ({"error": r["error"].splitlines()[0]} if r.get("error") else {})) + "\n")
        out_fh.flush()
        if r["verdict"] == "ERROR":
            print(f"   ERROR: {r['error'].splitlines()[0]}")
        else:
            print(f"   {r['verdict']} | PRE reward={r['pre_reward']} "
                  f"(F2P failed {r['pre_f2p_failed']}/{r['n_f2p']}, P2P failed {r['pre_p2p_failed']}/{r['n_p2p']}) "
                  f"-> POST reward={r['post_reward']} "
                  f"(F2P failed {r['post_f2p_failed']}, P2P failed {r['post_p2p_failed']})")
            for note in r["notes"]:
                print(f"      ! {note}")
        print()

    ok = [r for r in results if r["verdict"] == "OK"]
    check = [r for r in results if r["verdict"] == "CHECK"]
    err = [r for r in results if r["verdict"] == "ERROR"]
    print("========== VERIFY SUMMARY ==========")
    print(f"total : {len(results)}")
    print(f"OK    : {len(ok)}  (tests fail at base, all pass after gold fix)")
    print(f"CHECK : {len(check)}  -> {[r['id'] for r in check]}")
    print(f"ERROR : {len(err)}  -> {[r['id'] for r in err]}")


if __name__ == "__main__":
    main()
