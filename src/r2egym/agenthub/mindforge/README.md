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
| `adapter.py` | `row_to_ds(row)` maps a parquet row → the dataset dict `RepoEnv`/`DockerRuntime` expect (`prompt[0].content → problem_statement`, `meta.image → docker_image`, repo/base_commit/test_patch/PASS_TO_PASS/FAIL_TO_PASS/spec_dict). `is_runnable()` filters rows that have an image + tests. Synthesizes a default `test_cmd` for rows without a `spec_dict`. |
| `runtime.py` | `MindforgeRuntime(DockerRuntime)`: picks the working dir (`/workspace` vs `/testbed`, override via `MINDFORGE_REPO_PATH`), fixes the agent tools' `#!/root/.venv/bin/python` shebang, `pip install -e .` when the package isn't importable, checks out `base_commit`, and grades by running the tests and matching FAIL_TO_PASS/PASS_TO_PASS node ids from the pytest json report (basename-normalized; `skipped` tolerated for P2P). |
| `env.py` | `MindforgeRepoEnv(RepoEnv)` — injects `MindforgeRuntime`. |
| `run_smoke.py` | Inference runner: agent → patch → reward; writes `results.jsonl` + trajectories, prints solve rate + steps. |
| `verify_data.py` | Data sanity checker: confirms tests **fail at base** and **pass after gold patch + test patch**. `--rm_image` keeps disk flat. |
| `augment_dataset.py` | Fills missing images/specs in one parquet from a complete one (join on `id`). |
| `mock_llm.py` | Scripted LLM (no API key) for validating the agent loop. |

## Quickstart

```bash
# data verification (no LLM): tests fail at base, pass after gold fix
python -m r2egym.agenthub.mindforge.verify_data \
  --parquet data/<file>.parquet --k 6 --seed 0 --rm_image

# inference with an OpenAI-compatible endpoint (e.g. a model gateway)
LLM_BASE_URL="http://<host>:<port>/v1" OPENAI_API_KEY="<key>" MINDFORGE_REPO_PATH=/testbed \
python -m r2egym.agenthub.mindforge.run_smoke \
  --parquet data/<file>.parquet --k 1 \
  --llm_name "openai/<model>" \
  --config src/r2egym/agenthub/config/r2egym/edit_non_fn_calling.yaml --no_fn_calling \
  --max_steps 40
```

Notes:
- Docker is required; each instance pulls a multi-GB image. Use `--rm_image` (verify) to bound disk.
- For inference, pin `MINDFORGE_REPO_PATH=/testbed` so the dir the agent edits matches the dir
  that gets graded.
- Some OpenAI-compatible gateways reject `tool_choice` without `tools`; `agent.py` was patched to
  omit it in non-function-calling mode. Native function-calling through a gateway may also need the
  gateway to return standard (non-Responses-API) tool calls — the non-fn-calling scaffold
  (`edit_non_fn_calling.yaml` + `--no_fn_calling`) is the most portable.
