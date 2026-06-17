"""RepoEnv that drives mindforge images via MindforgeRuntime.

``RepoEnv`` hard-codes ``DockerRuntime`` at construction and in ``reset``; this subclass
swaps in ``MindforgeRuntime`` and otherwise reuses every method (``add_commands``,
``step``, ``compute_reward``, ``get_stats`` ...) unchanged.
"""

import logging

from r2egym.agenthub.environment.env import RepoEnv
from r2egym.agenthub.agent.commands import ParseCommandBash
from r2egym.agenthub.utils.log import get_logger
from r2egym.agenthub.mindforge.runtime import MindforgeRuntime


class MindforgeRepoEnv(RepoEnv):
    def __init__(
        self,
        args,
        logger=None,
        backend: str = "docker",
        verbose: bool = True,
        step_timeout: int = 90,
        reward_timeout: int = 300,
    ):
        self.logger = logger if logger is not None else get_logger("MindforgeRepoEnv")
        if not verbose:
            self.logger.setLevel(logging.CRITICAL)

        self.runtime = MindforgeRuntime(
            ds=args.ds, command=["/bin/bash", "-l"], logger=self.logger, backend=backend
        )

        self.args = args
        self.done = False
        self.observation = None
        self.state = None
        self.cmd_parser = ParseCommandBash()
        self.backend = backend
        self.step_timeout = step_timeout
        self.reward_timeout = reward_timeout
        self.logger.info(
            f"Initialized MindforgeEnv: {self.runtime.repo_name} with image: {self.runtime.docker_image}"
        )

    def reset(self):
        self.logger.info("Resetting MindforgeRepoEnv ...")
        self.runtime.close()
        self.observation = "Environment reset"
        self.state = None
        self.done = False
        self.runtime = MindforgeRuntime(
            ds=self.args.ds, command=["/bin/bash", "-l"], logger=self.logger, backend=self.backend
        )
        return self.observation
