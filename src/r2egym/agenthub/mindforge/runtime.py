"""DockerRuntime specialization for mindforge ``byelegumes/eval-*`` images.

These images put the repo at ``/testbed`` (git checkout, package installed editable) with
``python3``/``pytest`` at ``/usr/local/bin`` -- but they lack R2E-Gym's scaffolding
(``/testbed/.venv``, ``/r2e_tests``, ``/run_tests.sh``, conda ``testbed`` env). So we
override exactly the two image-coupled steps:

* ``setup_env``  -- make the agent tools' ``#!/root/.venv/bin/python`` shebang resolvable
  and start the repo from ``base_commit`` (the pre-feature state).
* ``_calculate_reward`` -- grade the agent's patch the mindforge way: reset to
  ``base_commit``, apply the agent patch + the gold ``test_patch``, run the spec's
  ``test_cmd``, and check FAIL_TO_PASS / PASS_TO_PASS from the pytest json report.

Everything else (container lifecycle, tool exec, ``get_patch``) is inherited unchanged.
"""

import json
import os

from r2egym.agenthub.runtime.docker import DockerRuntime


class MindforgeRuntime(DockerRuntime):
    @staticmethod
    def _norm_nodeid(nid: str) -> str:
        """Canonicalize a pytest node id so different path roots compare equal.

        mindforge stores node ids with varying file-path prefixes (relative ``tests/x.py``,
        absolute ``/workspace/tests/x.py``), while pytest reports them relative to whatever
        it picks as rootdir -- which can be the repo root *or* a ``tests/`` subdir that holds
        a ``pytest.ini`` (yielding ``x.py::...`` with no ``tests/``). Matching on the file
        basename + test id is invariant to all of these."""
        nid = nid.replace("\\", "/")
        path, sep, rest = nid.partition("::")
        base = path.rstrip("/").split("/")[-1]
        return f"{base}::{rest}" if sep else base

    @staticmethod
    def _repo_rel(path: str) -> str:
        """Make a file path repo-relative (strip a leading /workspace//testbed root).

        Unlike _norm_nodeid this KEEPS the directory structure, so the path stays valid for
        pytest to locate the file (e.g. ``tests/x.py``, not just ``x.py``)."""
        path = path.replace("\\", "/")
        for pre in ("/workspace/", "/testbed/"):
            if path.startswith(pre):
                return path[len(pre):]
        return path.lstrip("/")

    def _detect_repo_path(self) -> str:
        """Pick the working dir that actually holds the repo at base_commit.

        Mindforge images ship the repo at /workspace (their canonical WORK_DIR) and/or
        /testbed, and the live importable package differs per image. Prefer /workspace
        when it is a git work tree containing base_commit, else fall back to /testbed.

        Override via env MINDFORGE_REPO_PATH -- inference pins this to /testbed (where the
        agent edits, per its prompt), so the agent's edits are graded via cwd-based import.
        """
        forced = os.environ.get("MINDFORGE_REPO_PATH")
        if forced:
            return forced
        base = self.ds.get("base_commit")
        for cand in ("/workspace", "/testbed"):
            self.run(f"git config --global --add safe.directory {cand}", workdir="/")
            out, _ = self.run(f"git -C {cand} rev-parse --is-inside-work-tree", workdir="/")
            if "true" not in out:
                continue
            if base:
                typ, _ = self.run(f"git -C {cand} cat-file -t {base}", workdir="/")
                if "commit" not in typ:
                    continue
            return cand
        return self.repo_path

    # ----- environment setup ------------------------------------------------
    def setup_env(self):
        try:
            base_commit = self.ds.get("base_commit")

            # The R2E-Gym tools (file_editor, execute_bash, ...) are scripts with the
            # shebang ``#!/root/.venv/bin/python``. Mindforge images have no /root/.venv,
            # so point that interpreter at the system python the image ships.
            self.run("mkdir -p /root/.venv/bin")
            self.run("ln -sf /usr/local/bin/python3 /root/.venv/bin/python")
            self.run("ln -sf /usr/local/bin/python3 /root/.venv/bin/python3")

            # tool dependency used by execute_bash for decoding output
            self.run("/usr/local/bin/python3 -m pip install -q chardet", timeout=300)

            # choose the working dir that holds the repo at base_commit, and operate there
            self.run("git config --global user.email 'agent@r2e.gym'")
            self.run("git config --global user.name 'r2e-agent'")
            self.repo_path = self._detect_repo_path()
            self.logger.info(f"[mindforge] working dir = {self.repo_path}")
            if base_commit:
                self.run(f"git reset --hard {base_commit}", timeout=120)
                self.run("git clean -fd", timeout=120)
            self._ensure_installed()
        except Exception as e:  # mirror base setup_env: log, don't crash construction
            self.logger.error(f"[mindforge] Error setting up environment: {repr(e)}")

    def _ensure_installed(self):
        """Make the package-under-test importable.

        Some mindforge images ship the repo source but never installed the package (no
        install step / no spec_dict), so its tests fail at collection with
        ModuleNotFoundError. Detect that by collecting a target test file and, if the import
        fails, run the install (spec_dict.install, else ``pip install -e .``) in the repo."""
        f2p = list(self.ds.get("FAIL_TO_PASS", []))
        if not f2p:
            return
        testfile = self._repo_rel(f2p[0].split("::")[0])
        out, _ = self.run(f"python -m pytest --collect-only -q {testfile}", timeout=180)
        if any(s in out for s in ("ModuleNotFoundError", "ImportError", "INTERNALERROR")):
            install_cmd = (self.ds.get("spec_dict") or {}).get("install") or "pip install -e ."
            self.logger.info(f"[mindforge] package not importable; running: {install_cmd}")
            self.run(install_cmd, timeout=900)

    # ----- reward -----------------------------------------------------------
    def _reset_to_base(self):
        base_commit = self.ds["base_commit"]
        self.run(f"git reset --hard {base_commit}", timeout=120)
        self.run("git clean -fd", timeout=120)

    def _grade_report(self, report_raw: str) -> tuple[float, dict]:
        """Parse the pytest-json-report and require every F2P and P2P nodeid to pass."""
        start = report_raw.find("{")
        if start == -1:
            return 0.0, {"error": "no json report found", "raw_head": report_raw[:500]}
        data = json.loads(report_raw[start:])
        # mindforge stores node ids inconsistently: some relative ("tests/x.py::t"),
        # some absolute ("/workspace/tests/x.py::t"). pytest always reports relative ids,
        # so normalize both sides (strip a leading /workspace//testbed root) before matching.
        outcomes = {self._norm_nodeid(t["nodeid"]): t.get("outcome") for t in data.get("tests", [])}

        f2p = list(self.ds.get("FAIL_TO_PASS", []))
        p2p = list(self.ds.get("PASS_TO_PASS", []))

        def status(ids):
            return {i: outcomes.get(self._norm_nodeid(i), "MISSING") for i in ids}

        f2p_status = status(f2p)
        p2p_status = status(p2p)
        # FAIL_TO_PASS must actually run and pass. PASS_TO_PASS may also be ``skipped``/
        # ``xfailed`` in this image (e.g. version-gated tests) -- that is not a patch
        # regression, so treat it as acceptable for P2P.
        P2P_OK = {"passed", "skipped", "xfailed"}
        f2p_ok = all(v == "passed" for v in f2p_status.values())
        p2p_ok = all(v in P2P_OK for v in p2p_status.values())
        reward = 1.0 if (f2p_ok and p2p_ok) else 0.0
        detail = {
            "f2p_ok": f2p_ok,
            "p2p_ok": p2p_ok,
            "outcome_counts": {o: sum(1 for v in {**f2p_status, **p2p_status}.values() if v == o)
                               for o in set(list(f2p_status.values()) + list(p2p_status.values()))},
            "f2p_failed": [f"{k}={v}" for k, v in f2p_status.items() if v != "passed"],
            "p2p_failed": [f"{k}={v}" for k, v in p2p_status.items() if v not in P2P_OK],
            "summary": data.get("summary"),
        }
        return reward, detail

    def _calculate_reward(self, get_test_output=False, timeout: int = 300) -> float:
        """Grade the current /testbed state (the agent's solution) against the gold tests."""
        # 1. snapshot the agent's solution diff (cwd defaults to /testbed)
        model_patch = self.get_patch()

        # 2. reset to a clean base_commit so grading sees only diff + gold tests
        self._reset_to_base()

        # 3. apply the agent's patch, then the gold test patch
        apply_info = {"model_patch_applied": True, "test_patch_applied": True}
        if model_patch.strip():
            out, code = self.apply_patch(model_patch)
            apply_info["model_patch_applied"] = (code in (0, "0", None))
            apply_info["model_patch_out"] = out
        test_patch = self.ds.get("test_patch") or ""
        if test_patch.strip():
            out, code = self.apply_patch(test_patch)
            apply_info["test_patch_applied"] = (code in (0, "0", None))
            apply_info["test_patch_out"] = out

        # 4. run the spec's test command -> writes /pass_report.json
        test_cmd = self.ds["spec_dict"]["test_cmd"]
        test_output, _ = self.run(test_cmd, timeout=timeout)

        # 5. read & grade the json report
        report_raw, _ = self.run("cat /pass_report.json")
        try:
            reward, detail = self._grade_report(report_raw)
        except Exception as e:
            reward, detail = 0.0, {"error": f"grade failed: {repr(e)}"}
        detail.update(apply_info)
        self.logger.info(f"[mindforge] reward={reward} detail={detail}")

        if get_test_output:
            return reward, test_output
        return reward
