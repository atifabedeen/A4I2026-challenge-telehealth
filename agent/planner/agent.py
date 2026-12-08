"""Main DeltaCare Planner ADK root agent definition."""

from __future__ import annotations

from typing import Any, Sequence

from google.adk.agents import LlmAgent

from .config import PlannerConfig
from .prompts import PLANNER_DESCRIPTION, PLANNER_INSTRUCTION
from .registry import get_default_sub_agents, get_default_tools


def build_planner_agent(
    config: PlannerConfig | None = None,
    *,
    tools: Sequence[Any] | None = None,
    sub_agents: Sequence[Any] | None = None,
    extra_tools: Sequence[Any] = (),
    extra_sub_agents: Sequence[Any] = (),
) -> LlmAgent:
    """Construct the main DeltaCare planner orchestrator agent.

    Args:
        config: Optional `PlannerConfig`. Defaults to `PlannerConfig.from_env()`.
        tools: Explicit tool list overriding `get_default_tools()`.
        sub_agents: Explicit subagent list overriding `get_default_sub_agents()`.
        extra_tools: Additional tools or MCP toolsets to append.
        extra_sub_agents: Additional subagents to append.

    Returns:
        Configured `LlmAgent` instance ready for ADK Web or in-process execution.
    """
    cfg = config or PlannerConfig.from_env()
    resolved_tools = list(get_default_tools() if tools is None else tools)
    resolved_tools.extend(extra_tools)

    resolved_sub_agents = list(
        get_default_sub_agents() if sub_agents is None else sub_agents
    )
    resolved_sub_agents.extend(extra_sub_agents)

    return LlmAgent(
        name=cfg.agent_name,
        model=cfg.model,
        description=PLANNER_DESCRIPTION,
        instruction=PLANNER_INSTRUCTION,
        tools=resolved_tools,
        sub_agents=resolved_sub_agents,
    )


# Module-level root_agent for `adk web agent` discovery and in-process imports.
root_agent = build_planner_agent()
