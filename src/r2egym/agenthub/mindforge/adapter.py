"""Convert a mindforge parquet row into the dataset dict consumed by RepoEnv/DockerRuntime.

The parquet has columns ``id``, ``prompt`` (a 1-element list of ``{role, content}``) and
``meta`` (a JSON string). Only "self-contained" rows -- those carrying their own docker
``image`` plus the SWE-bench-style fields -- are runnable; ~418/953 rows only have data
nested under ``extra_info`` with no image and are skipped.
"""

import json
from typing import Any, Dict

# A minimal, valid ParsedCommit serialization. DockerRuntime.__init__ builds
# ``self.commit = ParsedCommit(**json.loads(ds["parsed_commit_content"]))`` and Agent.run
# calls ``runtime.commit.get_patch(...)`` (line ~351). The editing config does not use the
# returned gt_patch, so an empty parsed commit is sufficient and avoids having to parse the
# raw unified diff into a ParsedCommit.
EMPTY_PARSED_COMMIT = json.dumps(
    {
        "file_diffs": [],
        "old_commit_hash": "0" * 40,
        "new_commit_hash": "0" * 40,
        "commit_message": "",
        "commit_date": "2025-01-01T00:00:00",
        "metadata": {},
    }
)


def _load_meta(row: Dict[str, Any]) -> Dict[str, Any]:
    meta = row["meta"]
    if isinstance(meta, str):
        meta = json.loads(meta)
    return meta


def _prompt_text(row: Dict[str, Any]) -> str:
    """Extract the single user-message problem statement from the ``prompt`` column."""
    prompt = row["prompt"]
    # pandas may hand us a numpy array; normalize to a list of dicts.
    try:
        first = prompt[0]
    except Exception:
        first = prompt
    if isinstance(first, dict):
        return first.get("content", "")
    return str(first)


def _as_list(value: Any) -> list:
    if value is None:
        return []
    # numpy arrays / tuples -> list
    return list(value)


# The generic test command the "ftr" rows ship in their spec_dict. Rows that carry an
# image but no spec_dict (the "mindforge 1067" subset) are graded with this same default:
# it runs the whole suite and writes a pytest json report to /pass_report.json, which is
# then filtered by FAIL_TO_PASS / PASS_TO_PASS node ids. The mindforge images already have
# pytest + pytest-json-report installed and the package installed editable, so no per-repo
# install/python is needed beyond checking out base_commit.
DEFAULT_TEST_CMD = (
    "python -m pytest --tb=short --json-report --json-report-file=/pass_report.json "
    "-W ignore::DeprecationWarning --continue-on-collection-errors"
)


def _extra(meta: Dict[str, Any]) -> Dict[str, Any]:
    ei = meta.get("extra_info")
    return ei if isinstance(ei, dict) else {}


def is_runnable(meta: Dict[str, Any]) -> bool:
    """True when the row has a docker image and test targets (FAIL_TO_PASS).

    A ``spec_dict`` is NOT required -- rows without one are graded with DEFAULT_TEST_CMD.
    Rows with neither an image nor test targets cannot be built/graded from the parquet.
    """
    if not meta.get("image"):
        return False
    reward_args = meta.get("reward", {}).get("args", {})
    return bool(meta.get("FAIL_TO_PASS") or reward_args.get("FAIL_TO_PASS"))


# Back-compat alias (older callers used is_self_contained).
is_self_contained = is_runnable


def row_to_ds(row: Dict[str, Any]) -> Dict[str, Any]:
    """Map a parquet row to the ds dict that MindforgeRepoEnv/DockerRuntime consume.

    Raises ValueError if the row has no image or no test targets (not runnable).
    """
    meta = _load_meta(row)
    if not is_runnable(meta):
        raise ValueError(
            f"Row {row.get('id')!r} is not runnable (missing image or FAIL_TO_PASS); skip it."
        )

    reward_args = meta.get("reward", {}).get("args", {})
    extra = _extra(meta)
    image = meta["image"]
    repo = meta.get("repo") or extra.get("repo")
    # spec_dict may be absent (mindforge 1067 subset) -> synthesize one with a default
    # test command so grading works uniformly.
    spec_dict = dict(meta.get("spec_dict") or reward_args.get("spec_dict") or {})
    if not spec_dict.get("test_cmd"):
        spec_dict["test_cmd"] = DEFAULT_TEST_CMD
    fail_to_pass = _as_list(meta.get("FAIL_TO_PASS") or reward_args.get("FAIL_TO_PASS"))
    pass_to_pass = _as_list(meta.get("PASS_TO_PASS") or reward_args.get("PASS_TO_PASS"))

    return {
        # image: byelegumes/eval-* is neither "swebench" nor "swesmith", so DockerRuntime
        # takes the native branch (uses repo_name + parsed_commit_content).
        "docker_image": image,
        "image_name": image,
        "repo": repo,
        "repo_name": repo,
        "problem_statement": _prompt_text(row),
        "base_commit": meta.get("base_commit") or extra.get("base_commit"),
        "instance_id": meta.get("instance_id") or extra.get("instance_id") or row.get("id"),
        # gold reference patches: ``patch`` (solution, unused) and ``test_patch`` (the tests
        # that define FAIL_TO_PASS; applied during grading).
        "patch": meta.get("patch") or extra.get("patch") or "",
        "test_patch": meta.get("test_patch") or extra.get("test_patch") or "",
        "PASS_TO_PASS": pass_to_pass,
        "FAIL_TO_PASS": fail_to_pass,
        "spec_dict": spec_dict,
        # satisfies DockerRuntime.__init__ / Agent.run line ~351 without a real parsed commit.
        "parsed_commit_content": EMPTY_PARSED_COMMIT,
        "id": row.get("id"),
    }
