"""Adapter + runtime for running the R2E-Gym agent on mindforge (rLLM/verl-format) SWE data.

The mindforge parquet stores rows as ``{id, prompt, meta}`` where ``meta`` is a JSON
string carrying SWE-bench-style fields and a custom ``byelegumes/eval-*`` docker image
that lacks R2E-Gym's eval scaffolding. This package adapts those rows to the dataset dict
``RepoEnv``/``DockerRuntime`` expect and supplies a mindforge-native reward (run the
spec's ``test_cmd`` and grade FAIL_TO_PASS / PASS_TO_PASS from the pytest json report).
"""

from r2egym.agenthub.mindforge.adapter import row_to_ds, is_runnable, is_self_contained
from r2egym.agenthub.mindforge.runtime import MindforgeRuntime
from r2egym.agenthub.mindforge.env import MindforgeRepoEnv

__all__ = [
    "row_to_ds",
    "is_runnable",
    "is_self_contained",
    "MindforgeRuntime",
    "MindforgeRepoEnv",
]
