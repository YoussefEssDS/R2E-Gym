"""A no-API mock LLM for validating the agent loop end-to-end.

It monkeypatches ``Agent.model_query`` to return a fixed sequence of assistant turns
(in the r2egym non-fn-calling ``<function=...>`` format), so we can confirm container
boot, tool execution (the ``/root/.venv`` shebang fix), step counting and ``output_patch``
capture without any model credentials.
"""

import contextlib
from types import SimpleNamespace

from r2egym.agenthub.agent.agent import Agent

# A short scripted trajectory: explore, make a visible change (so the output patch is
# non-empty), then submit.
DEFAULT_SCRIPT = [
    "<think>Explore the repo.</think>\n"
    "<function=execute_bash>\n<parameter=cmd>ls /testbed</parameter>\n</function>",
    "<think>Make a small change to validate patch capture.</think>\n"
    "<function=execute_bash>\n<parameter=cmd>echo '# mock agent change' > /testbed/MOCK_AGENT_NOTE.txt</parameter>\n</function>",
    "<think>Done, submit.</think>\n"
    "<function=finish>\n<parameter=command>submit</parameter>\n</function>",
]


def _fake_response(content: str):
    usage = SimpleNamespace(prompt_tokens=0, completion_tokens=0, total_tokens=0,
                            prompt_tokens_details=None)
    message = SimpleNamespace(content=content)
    choice = SimpleNamespace(message=message)
    return SimpleNamespace(choices=[choice], usage=usage)


@contextlib.contextmanager
def mock_llm(script=None):
    """Context manager that patches Agent.model_query to replay ``script`` then submit."""
    script = list(script if script is not None else DEFAULT_SCRIPT)
    counter = {"i": 0}

    def fake_model_query(self, messages, temperature):
        i = counter["i"]
        counter["i"] += 1
        content = script[i] if i < len(script) else script[-1]
        return _fake_response(content), 0.0

    original = Agent.model_query
    Agent.model_query = fake_model_query
    try:
        yield
    finally:
        Agent.model_query = original
