"""Run the R2E-Gym editing agent over a mindforge parquet and record solve rate + steps.

Usage (run from the repo root so the config's relative tool paths resolve, and inside a
shell that can reach the docker socket, e.g. ``sg docker -c "..."``):

    uv run python -m r2egym.agenthub.mindforge.run_smoke \
        --parquet data/<file>.parquet --k 3 --mock

    uv run python -m r2egym.agenthub.mindforge.run_smoke \
        --parquet data/<file>.parquet --k 3 --llm_name claude-sonnet-4-5

For each instance it records: id, repo, solved, reward, num_steps, exit_reason, patch_size.
"""

import argparse
import json
import statistics
from pathlib import Path

import pandas as pd

from r2egym.agenthub.environment.env import EnvArgs
from r2egym.agenthub.agent.agent import Agent, AgentArgs
from r2egym.agenthub.mindforge.adapter import row_to_ds, is_self_contained
from r2egym.agenthub.mindforge.env import MindforgeRepoEnv
from r2egym.agenthub.mindforge.mock_llm import mock_llm

DEFAULT_CONFIG = "src/r2egym/agenthub/config/r2egym/edit_fn_calling.yaml"


def _meta(row):
    m = row["meta"]
    return json.loads(m) if isinstance(m, str) else m


def select_rows(df: pd.DataFrame, start_idx: int, k: int):
    """Return the first ``k`` self-contained rows (have image + test spec) from start_idx."""
    selected, skipped = [], 0
    for i in range(len(df)):
        row = df.iloc[i].to_dict()
        if is_self_contained(_meta(row)):
            selected.append(row)
        else:
            skipped += 1
    return selected[start_idx:start_idx + k], len(selected), skipped


def _remove_image(image: str):
    """Reclaim disk by deleting the instance's docker image (multi-GB each)."""
    import subprocess
    try:
        subprocess.run(["docker", "image", "rm", "-f", image],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
    except Exception:
        pass


def run_one(row, args) -> dict:
    ds = row_to_ds(row)
    record = {
        "id": ds["id"],
        "repo": ds["repo"],
        "instance_id": ds["instance_id"],
        "image": ds["docker_image"],
    }
    env = None
    try:
        env = MindforgeRepoEnv(
            EnvArgs(ds=ds),
            backend=args.backend,
            step_timeout=args.step_timeout,
            reward_timeout=args.reward_timeout,
            verbose=args.verbose,
        )
        agent_args = AgentArgs.from_yaml(Path(args.config))
        agent_args.llm_name = args.llm_name
        agent = Agent(name="EditingAgent", args=agent_args)

        use_fn = args.use_fn_calling and not args.mock
        run_kwargs = dict(
            env=env,
            max_steps=args.max_steps,
            max_steps_absolute=args.max_steps_absolute,
            use_fn_calling=use_fn,
            temperature=args.temperature,
        )
        if args.mock:
            with mock_llm():
                traj = agent.run(**run_kwargs)
        else:
            traj = agent.run(**run_kwargs)

        # Grade the agent's solution with the mindforge reward.
        reward = env.compute_reward()
        traj.reward = reward

        record.update(
            {
                "solved": bool(reward == 1),
                "reward": reward,
                "num_steps": traj.num_steps,
                "exit_reason": traj.exit_reason,
                "patch_size": len(traj.output_patch or ""),
                "output_patch": traj.output_patch,
                "error": None,
            }
        )
        if args.save_trajectories:
            traj_path = Path(args.out_dir) / f"{ds['id']}.traj.json"
            traj_path.write_text(traj.model_dump_json())
            record["trajectory_file"] = str(traj_path)
    except Exception as e:
        import traceback
        record.update({"solved": False, "reward": None, "num_steps": None,
                       "error": f"{repr(e)}\n{traceback.format_exc()}"})
    finally:
        try:
            if env is not None:
                env.close()
        except Exception:
            pass
        if getattr(args, "rm_image", False):
            _remove_image(ds["docker_image"])
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parquet", required=True)
    p.add_argument("--k", type=int, default=3, help="number of self-contained instances to run")
    p.add_argument("--start_idx", type=int, default=0)
    p.add_argument("--llm_name", default="mock", help="litellm model name; ignored when --mock")
    p.add_argument("--mock", action="store_true", help="use the scripted mock LLM (no API key)")
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--backend", default="docker", choices=["docker", "kubernetes"])
    p.add_argument("--max_steps", type=int, default=40)
    p.add_argument("--max_steps_absolute", type=int, default=50)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--step_timeout", type=int, default=90)
    p.add_argument("--reward_timeout", type=int, default=600)
    p.add_argument("--use_fn_calling", action="store_true", default=True)
    p.add_argument("--no_fn_calling", dest="use_fn_calling", action="store_false")
    p.add_argument("--out_dir", default="traj/mindforge_smoke")
    p.add_argument("--rm_image", action="store_true", default=False,
                   help="delete each instance's docker image after grading (keeps disk flat on long runs)")
    p.add_argument("--save_trajectories", action="store_true", default=True)
    p.add_argument("--verbose", action="store_true", default=False)
    args = p.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.parquet)
    selected, n_self_contained, n_skipped = select_rows(df, args.start_idx, args.k)
    print(f"[mindforge] total rows={len(df)} self-contained={n_self_contained} "
          f"skipped(no image/spec)={n_skipped} running={len(selected)}")

    results = []
    results_path = Path(args.out_dir) / "results.jsonl"
    with results_path.open("w") as fh:
        for n, row in enumerate(selected, 1):
            print(f"\n[mindforge] === ({n}/{len(selected)}) {row.get('id')} ===")
            rec = run_one(row, args)
            results.append(rec)
            fh.write(json.dumps({k: v for k, v in rec.items() if k != "output_patch"}) + "\n")
            fh.flush()
            status = "ERROR" if rec.get("error") else ("SOLVED" if rec["solved"] else "unsolved")
            print(f"[mindforge] {row.get('id')}: {status} | steps={rec.get('num_steps')} "
                  f"| reward={rec.get('reward')} | patch_size={rec.get('patch_size')}")
            if rec.get("error"):
                print(f"[mindforge] error: {rec['error'].splitlines()[0]}")

    # summary
    graded = [r for r in results if r.get("reward") is not None]
    solved = [r for r in graded if r["solved"]]
    steps = [r["num_steps"] for r in results if r.get("num_steps") is not None]
    print("\n========== SUMMARY ==========")
    print(f"instances run     : {len(results)}")
    print(f"graded (no error) : {len(graded)}")
    print(f"solved            : {len(solved)}")
    if graded:
        print(f"solve rate        : {len(solved)/len(graded):.1%}")
    if steps:
        print(f"steps avg/median  : {statistics.mean(steps):.1f} / {statistics.median(steps):.1f}")
    print(f"results written to : {results_path}")


if __name__ == "__main__":
    main()
