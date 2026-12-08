# DeltaCare Main Planner Agent (`agent/planner/`)

Top-level ADK orchestrator agent for **Mississippi, Track 1 (After a Facility Closure)**.
It interfaces with the user (via `adk web` or the unified Streamlit container in `app/`), delegates specialized work to subagents, and invokes connected tools/MCP toolsets.

## Structure

```text
agent/planner/
├── __init__.py   # Exports `agent` (for ADK discovery), `root_agent`, `ask_planner`
├── config.py     # Env-backed `PlannerConfig` (model, project, dataset, state)
├── prompts.py    # DeltaCare orchestrator instructions & MS Track 1 guardrails
├── registry.py   # Pluggable subagent & tool/MCP registration hooks
├── agent.py      # `build_planner_agent()` factory + `root_agent`
└── runner.py     # In-process `PlannerSessionRunner` / `ask_planner` for Streamlit
```

## Wiring Subagents & MCP Tools

1. **Existing Budget Optimizer Subagent:** `registry.py` imports `agent.agent.root_agent` as-is so `agent/agent.py` and `agent/budget_optimizer.py` remain untouched. When that agent moves into a subdirectory (e.g. `agent/sub_agents/`), update the single import in `registry.py`.
2. **Additional Subagents:** Append new `LlmAgent` instances inside `get_default_sub_agents()` in `registry.py`.
3. **Google-Managed MCP Server / Custom Tools:** Append your `McpToolset(...)` or Python function tools inside `get_default_tools()` in `registry.py`.

## Running Locally

```bash
# ADK Web Dev UI (discovers `planner` under `agent/`)
adk web agent
```

## Unified Streamlit Integration (`app/app.py`)

```python
from agent.planner import PlannerSessionRunner

runner = PlannerSessionRunner()
result = runner.ask(
    "Allocate $1.8M across Leflore and Coahoma with at least 2 mobile vans.",
    session_id="streamlit-session-1",
    ui_context={
        "selected_counties": ["Leflore", "Coahoma"],
        "closure_radius_km": 25,
        "total_budget_usd": 1800000,
    },
)
print(result.text)
print(result.sub_agents_invoked, result.tool_calls)
```
