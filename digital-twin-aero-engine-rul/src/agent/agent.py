"""Agent entry point.  OWNER: Jayanth (tasks J4, J7).

run_agent(state, previous_status=None, use_llm=False) -> list of executed actions (each with tool name, args, result).
use_llm=False: execute rules.decide(state, previous_status).
use_llm=True (optional, needs an API key in .env, NEVER committed): send a short summary of `state` to an LLM with the four tools
(function calling); execute only tools from config.AGENT_TOOLS; if the call fails or returns an unknown tool, fall back to rules.decide.
"""


def run_agent(state: dict, previous_status: str | None = None, use_llm: bool = False) -> list:
    raise NotImplementedError
