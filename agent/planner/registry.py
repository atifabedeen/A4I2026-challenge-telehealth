"""Pluggable registries for subagents and tools attached to the main planner.

Teammates building additional subagents or the Google-managed MCP toolset can
register them here without modifying the core orchestrator or Streamlit bridge.
"""

from __future__ import annotations

from typing import Any


def get_default_sub_agents() -> list[Any]:
    """Return subagents wired into the main planner by default.

    Keeps the existing Data-lane agent (`agent/agent.py`) intact as a subagent.
    If that agent is later moved into a subdirectory (e.g. `agent/sub_agents/`),
    update only the import path below.
    """
    from agent.agent import root_agent as budget_optimizer_agent

    return [
        budget_optimizer_agent,
        # TODO(teammates): Register additional specialized subagents here.
    ]


def get_default_tools() -> list[Any]:
    """Return tools and MCP toolsets attached directly to the main planner.

    TODO(teammate-mcp): Append the Google-managed MCP server toolset here
    (e.g., `McpToolset(connection_params=StreamableHTTPConnectionParams(...))`).
    TODO(teammate-ml): Append the custom ML wrapper tool here once ready.
    """
    from .memo_tool import format_grant_board_memo

    return [
        format_grant_board_memo,
    ]
