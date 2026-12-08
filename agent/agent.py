from google.adk.agents import LlmAgent
from google.adk.tools.agent_tool import AgentTool

from .bigquery_agent import bigquery_data_agent
from .budget_optimizer import optimize_intervention_budget

root_agent = LlmAgent(
    name="telehealth_budget_tester",
    model="gemini-2.5-flash",
    description="Test root agent: budget optimizer tool + BigQuery MCP data agent.",
    instruction=(
        "You are a rural telehealth and broadband grant planning assistant. "
        "For budget allocation, scenarios, or tract priorities, call "
        "`optimize_intervention_budget`. Summarize funded tracts, spend by "
        "intervention, top ML.EXPLAIN_PREDICT barrier drivers, the Equity Audit, "
        "and data caveats. For questions about what data exists or quick lookups "
                "and data caveats. Call `bigquery_data_agent` for: what data exists, lookups "
        "of a tract/county/clinic/closure, ad-hoc SQL, and explaining the model's "
        "main factors (ML.EXPLAIN_PREDICT) for one or a few specific tracts. "
        "Use `optimize_intervention_budget` only when money or allocation is involved. "
        "If the user names a tool, use that tool."
    ),
    tools=[optimize_intervention_budget, AgentTool(agent=bigquery_data_agent)],
)