#!/usr/bin/env bash
# Run mindforge inference using config from a .env file.
#
#   cp src/r2egym/agenthub/mindforge/.env.example .env   # then edit key/url/model/parquet
#   ./src/r2egym/agenthub/mindforge/run_inference.sh      # extra args are passed to run_smoke
#
# Requires: docker access (be in the `docker` group or run as root), and the project
# installed (uv sync && uv pip install -e .  OR  pip install -r requirements.txt && pip install -e .).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$REPO_ROOT"

ENV_FILE="${ENV_FILE:-$REPO_ROOT/.env}"
if [[ ! -f "$ENV_FILE" ]]; then
  echo "ERROR: $ENV_FILE not found." >&2
  echo "       cp src/r2egym/agenthub/mindforge/.env.example .env  and fill it in." >&2
  exit 1
fi
set -a; source "$ENV_FILE"; set +a

# required
: "${LLM_BASE_URL:?set LLM_BASE_URL in .env}"
: "${OPENAI_API_KEY:?set OPENAI_API_KEY in .env}"
: "${MINDFORGE_MODEL:?set MINDFORGE_MODEL in .env}"
: "${MINDFORGE_PARQUET:?set MINDFORGE_PARQUET in .env}"

# defaults
export MINDFORGE_REPO_PATH="${MINDFORGE_REPO_PATH:-/testbed}"
PYTHON="${PYTHON:-python}"

# scaffold selection
if [[ "${MINDFORGE_FN_CALLING:-false}" == "true" ]]; then
  CONFIG="${MINDFORGE_CONFIG:-src/r2egym/agenthub/config/r2egym/edit_fn_calling.yaml}"
  FN_FLAG=""                      # native function-calling
else
  CONFIG="${MINDFORGE_CONFIG:-src/r2egym/agenthub/config/r2egym/edit_non_fn_calling.yaml}"
  FN_FLAG="--no_fn_calling"       # portable XML scaffold
fi

RM_FLAG=""
[[ "${MINDFORGE_RM_IMAGE:-true}" == "true" ]] && RM_FLAG="--rm_image"

echo "[run_inference] model=$MINDFORGE_MODEL endpoint=$LLM_BASE_URL parquet=$MINDFORGE_PARQUET k=${MINDFORGE_K:-5}"
exec "$PYTHON" -u -m r2egym.agenthub.mindforge.run_smoke \
  --parquet "$MINDFORGE_PARQUET" \
  --llm_name "$MINDFORGE_MODEL" \
  --config "$CONFIG" $FN_FLAG \
  --k "${MINDFORGE_K:-5}" \
  --start_idx "${MINDFORGE_START_IDX:-0}" \
  --max_steps "${MINDFORGE_MAX_STEPS:-40}" \
  --out_dir "${MINDFORGE_OUT_DIR:-traj/mindforge_run}" \
  $RM_FLAG \
  "$@"
