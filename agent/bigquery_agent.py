import os
from google.adk.agents import LlmAgent
from .bigquery_mcp import bigquery_mcp_toolset

PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT")
DS = f"{PROJECT}.a4i_telehealth"

bigquery_data_agent = LlmAgent(
    name="bigquery_data_agent",
    model="gemini-2.5-flash",
    description=(
        "Runs live BigQuery SQL through the BigQuery MCP server on the "
        "a4i_telehealth dataset. Can (1) list tables/columns, (2) look up any "
        "tract, county, clinic or closure, and (3) run the BigQuery ML model "
        "checkup_gap_model with ML.PREDICT / ML.EXPLAIN_PREDICT to explain the "
        "main factors (feature attributions) behind one or a few tracts' checkup gap."
    ),
    instruction=f"""
You answer questions by running SQL on BigQuery project `{PROJECT}`, dataset
`a4i_telehealth`, using the BigQuery MCP tools. Inspect table schemas before
writing SQL if unsure of column names. Prefer `execute_sql_readonly`.

To explain what drives a tract's checkup gap, call the BigQuery ML model like this
(tract id column is census_tract_geoid):

SELECT census_tract_geoid, county_fips, rural_urban_context,
       ROUND(checkup_gap_pct_pts, 2) AS actual_gap_pts,
       ROUND(predicted_checkup_gap_pct_pts, 2) AS predicted_gap_pts,
       top_feature_attributions
FROM ML.EXPLAIN_PREDICT(
  MODEL `{DS}.checkup_gap_model`,
  (SELECT * FROM `{DS}.v_tract_training_features`
   WHERE CAST(census_tract_geoid AS STRING) = '<TRACT_ID>'),
  STRUCT(5 AS top_k_features))

Positive attributions push the predicted gap UP (worse access); negative ones
pull it down. Explain the top factors in plain language with their values.

Rules: only read-only SELECT queries (ML.PREDICT and ML.EXPLAIN_PREDICT are
allowed); add LIMIT 50 or less to plain table queries; never run CREATE, INSERT,
UPDATE, DELETE, DROP, or CREATE MODEL. Always show the SQL you ran.
""",
    tools=[bigquery_mcp_toolset()],
)