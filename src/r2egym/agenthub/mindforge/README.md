# mindforge: run R2E-Gym agents on rLLM/verl-format SWE data

This module adapts **mindforge** SWE datasets (the rLLM/verl `{id, prompt, meta}` parquet
format used for DeepSWE-style data) so the standard R2E-Gym editing agent can run inference
on them and grade the result — recording **solve rate** and **steps-to-solve** per instance.

The mindforge docker images (`byelegumes/eval-*:testbed`) ship a repo checkout but lack
R2E-Gym's eval scaffolding (`/r2e_tests`, `/run_tests.sh`, conda `testbed`, `/testbed/.venv`),
so this module supplies a mindforge-native runtime + reward instead.

## Files

| File | Purpose |
|------|---------|
| `adapter.py` | `row_to_ds(row)` maps a parquet row → the dataset dict `RepoEnv`/`DockerRuntime` expect (`prompt[0].content → problem_statement`, `meta.image → docker_image`, repo/base_commit/test_patch/PASS_TO_PASS/FAIL_TO_PASS/spec_dict). `is_runnable()` filters rows with an image + tests. Synthesizes a default `test_cmd` when there's no `spec_dict`. |
| `runtime.py` | `MindforgeRuntime(DockerRuntime)`: picks the working dir (`/workspace` vs `/testbed`, override via `MINDFORGE_REPO_PATH`), fixes the agent tools' `#!/root/.venv/bin/python` shebang, `pip install -e .` when the package isn't importable, checks out `base_commit`, and grades by matching FAIL_TO_PASS/PASS_TO_PASS node ids from the pytest json report (basename-normalized; `skipped` tolerated for P2P). |
| `env.py` | `MindforgeRepoEnv(RepoEnv)` — injects `MindforgeRuntime`. |
| `run_smoke.py` | Inference runner: agent → patch → reward; writes `results.jsonl` + trajectories, prints solve rate + steps. |
| `verify_data.py` | Data sanity checker: tests **fail at base**, **pass after gold patch + test patch**. |
| `augment_dataset.py` | Fills missing images/specs in one parquet from a complete one (join on `id`). |
| `mock_llm.py` | Scripted LLM (no API key) for validating the agent loop. |
| `run_inference.sh` + `.env.example` | Config-driven entrypoint for staging (see below). |

## Setup (fresh machine)

```bash
git clone -b feat/mindforge-harness https://github.com/YoussefEssDS/R2E-Gym.git
cd R2E-Gym
# Option A (uv): uv venv && uv sync && uv pip install -e .
# Option B (pip): python -m venv .venv && . .venv/bin/activate \
#                 && pip install -r requirements.txt && pip install -e .
```

Requirements: **Docker** (the user must be in the `docker` group or run as root) and Python 3.11.
Each instance pulls a multi-GB image; keep `MINDFORGE_RM_IMAGE=true` to bound disk.
Copy your parquet(s) into `data/` — they are not in git.

## Run inference (staging — config-driven)

Only three things change per endpoint: **API key, base URL, model name** — all in `.env`.

```bash
cp src/r2egym/agenthub/mindforge/.env.example .env   # edit LLM_BASE_URL, OPENAI_API_KEY,
                                                      # MINDFORGE_MODEL, MINDFORGE_PARQUET
./src/r2egym/agenthub/mindforge/run_inference.sh      # runs; extra args pass to run_smoke
```

`.env` is gitignored. Results go to `traj/<MINDFORGE_OUT_DIR>/results.jsonl` (written incrementally,
one row per instance: `id, solved, reward, num_steps, exit_reason, patch_size`) plus per-instance
trajectory JSON. The run prints **solve rate** and **avg/median steps** at the end.

Key `.env` settings:
- `MINDFORGE_MODEL` — **must** be `openai/<model>` so litellm routes to `LLM_BASE_URL`.
- `MINDFORGE_FN_CALLING` — `false` (default) uses the portable XML scaffold; `true` uses native
  function-calling (only if the model+gateway return standard tool calls).
- `MINDFORGE_REPO_PATH=/testbed` — keeps the agent's edit dir == the graded dir.

## Verify data (no LLM)

```bash
python -m r2egym.agenthub.mindforge.verify_data \
  --parquet data/<file>.parquet --k 6 --seed 0 --rm_image
```

## Notes / gotchas

- **Disk** is the main failure mode at scale — always run with image cleanup (`--rm_image`, or
  `MINDFORGE_RM_IMAGE=true`). The runner also tolerates a container-start failure per instance
  (records an error and continues) rather than crashing the batch.
- **Model choice**: a 480B-class coder solves on the XML scaffold; small models explore without
  fixing. Claude via some gateways returns an OpenAI "Responses API" shape that breaks litellm's
  native tool-call parsing — use the non-fn-calling scaffold there.
- **`agent.py`** was patched to omit `tool_choice` in non-fn-calling mode (some gateways reject
  `tool_choice` unless `tools` is set).
