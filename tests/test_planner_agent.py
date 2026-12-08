"""Unit tests for the DeltaCare main planner agent, memo tool, and runner bridge."""

from __future__ import annotations

import importlib
import json
import os
import sys
import types
import unittest
from unittest.mock import patch


def _ensure_adk_importable() -> None:
    """Provide minimal stubs only when `google.adk` is absent in local Python."""
    try:
        import google.adk.agents  # noqa: F401
        return
    except ImportError:
        pass

    class _StubLlmAgent:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    google_mod = sys.modules.setdefault("google", types.ModuleType("google"))
    adk_mod = sys.modules.setdefault("google.adk", types.ModuleType("google.adk"))
    agents_mod = types.ModuleType("google.adk.agents")
    agents_mod.LlmAgent = _StubLlmAgent
    sys.modules["google.adk.agents"] = agents_mod
    adk_mod.agents = agents_mod
    google_mod.adk = adk_mod

    try:
        import google.adk.tools.mcp_tool.mcp_toolset  # noqa: F401
    except ImportError:
        tools_mod = sys.modules.setdefault(
            "google.adk.tools", types.ModuleType("google.adk.tools")
        )
        mcp_mod = sys.modules.setdefault(
            "google.adk.tools.mcp_tool", types.ModuleType("google.adk.tools.mcp_tool")
        )
        session_mod = types.ModuleType("google.adk.tools.mcp_tool.mcp_session_manager")

        class _StubConnParams:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        session_mod.StreamableHTTPConnectionParams = _StubConnParams
        toolset_mod = types.ModuleType("google.adk.tools.mcp_tool.mcp_toolset")

        class _StubMcpToolset:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        toolset_mod.McpToolset = _StubMcpToolset
        sys.modules["google.adk.tools"] = tools_mod
        sys.modules["google.adk.tools.mcp_tool"] = mcp_mod
        sys.modules["google.adk.tools.mcp_tool.mcp_session_manager"] = session_mod
        sys.modules["google.adk.tools.mcp_tool.mcp_toolset"] = toolset_mod

    try:
        import google.auth  # noqa: F401
    except ImportError:
        auth_mod = types.ModuleType("google.auth")
        auth_mod.default = lambda **kwargs: (types.SimpleNamespace(valid=True, token="stub"), "demo")
        trans_mod = types.ModuleType("google.auth.transport")
        req_mod = types.ModuleType("google.auth.transport.requests")
        req_mod.Request = lambda: None
        sys.modules["google.auth"] = auth_mod
        sys.modules["google.auth.transport"] = trans_mod
        sys.modules["google.auth.transport.requests"] = req_mod

    try:
        import google.cloud.bigquery  # noqa: F401
    except ImportError:
        cloud_mod = sys.modules.setdefault(
            "google.cloud", types.ModuleType("google.cloud")
        )
        bq_mod = types.ModuleType("google.cloud.bigquery")
        bq_mod.Client = object
        bq_mod.ScalarQueryParameter = lambda name, typ, val: (name, typ, val)
        bq_mod.QueryJobConfig = lambda **kwargs: types.SimpleNamespace(**kwargs)
        sys.modules["google.cloud.bigquery"] = bq_mod
        cloud_mod.bigquery = bq_mod
        google_mod.cloud = cloud_mod


_ensure_adk_importable()

from agent.planner.config import PlannerConfig  # noqa: E402
from agent.planner.memo_tool import format_grant_board_memo  # noqa: E402
from agent.planner.prompts import PLANNER_DESCRIPTION, PLANNER_INSTRUCTION  # noqa: E402


def _sample_allocation_payload() -> dict:
    return {
        "status": "optimal",
        "parameters": {
            "bqml_model": "qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.checkup_gap_model",
            "state_code": "MS",
        },
        "summary": {
            "total_budget_usd": 1800000.0,
            "allocated_spend_usd": 1750000.0,
            "budget_utilization_pct": 97.22,
            "remaining_budget_usd": 50000.0,
            "funded_tract_count": 2,
            "candidate_tract_count": 47,
            "estimated_direct_beneficiary_adults": 3200,
            "tracts_funded_by_intervention": {
                "mobile_clinic_van": 1,
                "telehealth_kiosk": 0,
                "cellular_tablet_kit": 1,
                "wireline_bsl_subsidy": 0,
            },
            "units_funded_by_intervention": {
                "mobile_clinic_van": 1,
                "telehealth_kiosk": 0,
                "cellular_tablet_kit": 120,
                "wireline_bsl_subsidy": 0,
            },
            "spend_by_intervention_usd": {
                "mobile_clinic_van": 95000.0,
                "telehealth_kiosk": 0.0,
                "cellular_tablet_kit": 54000.0,
                "wireline_bsl_subsidy": 0.0,
            },
        },
        "funded_tracts": [
            {
                "priority_rank": 1,
                "census_tract_geoid": "28083950300",
                "county_name": "Leflore County",
                "predicted_checkup_gap_pct_pts": 1.85,
                "assigned_intervention": "mobile_clinic_van",
                "cost_usd": 95000.0,
                "double_jeopardy_desert": True,
                "top_feature_attributions": [
                    {
                        "feature": "unserved_bsl_share",
                        "plain_label": "Unserved broadband locations (<25/3 Mbps share)",
                        "attribution": 0.82,
                    }
                ],
            },
            {
                "priority_rank": 2,
                "census_tract_geoid": "28027950100",
                "county_name": "Coahoma County",
                "predicted_checkup_gap_pct_pts": 1.40,
                "assigned_intervention": "cellular_tablet_kit",
                "cost_usd": 54000.0,
                "double_jeopardy_desert": False,
                "top_feature_attributions": [
                    {
                        "feature": "no_device_share",
                        "plain_label": "Households with no computing device",
                        "attribution": 0.64,
                    }
                ],
            },
        ],
        "equity_audit": {
            "audit_note": "Demographic audit_* shares excluded from training.",
            "funded_portfolio": {
                "tract_count": 2,
                "rural_tract_share_pct": 100.0,
                "avg_poverty_pct": 39.5,
                "avg_no_vehicle_pct": 18.2,
                "avg_unserved_bsl_pct": 24.0,
                "audit_black_pct": 79.1,
                "audit_white_pct": 18.4,
                "audit_hispanic_pct": 1.5,
            },
            "state_rural_baseline": {
                "tract_count": 47,
                "rural_tract_share_pct": 100.0,
                "avg_poverty_pct": 34.0,
                "avg_no_vehicle_pct": 14.1,
                "avg_unserved_bsl_pct": 21.3,
                "audit_black_pct": 74.0,
                "audit_white_pct": 23.0,
                "audit_hispanic_pct": 1.8,
            },
            "state_all_tracts_baseline": {
                "tract_count": 65,
                "rural_tract_share_pct": 72.3,
                "avg_poverty_pct": 31.2,
                "avg_no_vehicle_pct": 12.7,
                "avg_unserved_bsl_pct": 17.5,
                "audit_black_pct": 76.7,
                "audit_white_pct": 20.5,
                "audit_hispanic_pct": 1.9,
            },
        },
        "provenance_and_caveats": [
            "FCC BSL counts are [Modeled] from FCC BDC benchmarks.",
            "Distances are straight-line kilometers.",
        ],
    }


class PlannerConfigTests(unittest.TestCase):
    def test_defaults(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            cfg = PlannerConfig.from_env()
        self.assertEqual(cfg.agent_name, "deltacare_planner")
        self.assertEqual(cfg.model, "gemini-2.5-flash")
        self.assertEqual(cfg.bq_dataset, "a4i_telehealth")
        self.assertEqual(cfg.state_code, "MS")

    def test_env_overrides(self) -> None:
        env = {
            "AGENT_MODEL": "gemini-2.5-pro",
            "GOOGLE_CLOUD_PROJECT": "demo-proj",
            "A4I_DATASET": "custom_ds",
            "A4I_STATE": "CA",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = PlannerConfig.from_env()
        self.assertEqual(cfg.model, "gemini-2.5-pro")
        self.assertEqual(cfg.gcp_project, "demo-proj")
        self.assertEqual(cfg.bq_dataset, "custom_ds")
        self.assertEqual(cfg.state_code, "CA")


class PlannerPromptTests(unittest.TestCase):
    def test_instruction_contains_required_guardrails(self) -> None:
        self.assertIn("Double-Jeopardy Offline Deserts", PLANNER_INSTRUCTION)
        self.assertIn("ML.EXPLAIN_PREDICT", PLANNER_INSTRUCTION)
        self.assertIn("audit_*", PLANNER_INSTRUCTION)
        self.assertIn("telehealth_budget_tester", PLANNER_INSTRUCTION)
        self.assertIn("format_grant_board_memo", PLANNER_INSTRUCTION)
        self.assertTrue(len(PLANNER_DESCRIPTION) > 20)


class GrantBoardMemoToolTests(unittest.TestCase):
    def test_formats_complete_board_memo(self) -> None:
        payload = _sample_allocation_payload()
        result = format_grant_board_memo(
            allocation_json=json.dumps(payload),
            board_context="Thursday 2:30pm grant board filing.",
            top_tracts_limit=5,
        )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["funded_tract_count"], 2)
        md = result["memo_markdown"]
        self.assertIn("Thursday 2:30pm grant board filing.", md)
        self.assertIn("$1,800,000", md)
        self.assertIn("`28083950300`", md)
        self.assertIn("Mobile Health Clinic Van", md)
        self.assertIn("1 Double-Jeopardy Offline Deserts protected", md)
        self.assertIn("## 5. Post-Output Equity Audit", md)
        self.assertIn("79.1%", md)
        self.assertIn("FCC BSL counts are [Modeled]", md)

    def test_includes_live_model_eval_metrics_when_supplied(self) -> None:
        payload = _sample_allocation_payload()
        eval_payload = {
            "status": "ok",
            "model_fqn": "demo.a4i_telehealth.checkup_gap_model",
            "evaluation_metrics": [{"r2_score": 0.2468, "mean_absolute_error": 1.05}],
            "global_feature_importances": [{"feature": "no_device_share", "attribution": 0.31}],
            "leakage_and_bias_audit": {
                "leakage_free": True,
                "note": "Excluded target and audit_* columns.",
            },
        }
        result = format_grant_board_memo(
            allocation_json=json.dumps(payload),
            model_eval_json=json.dumps(eval_payload),
        )
        self.assertEqual(result["status"], "ok")
        md = result["memo_markdown"]
        self.assertIn("r2_score=0.2468", md)
        self.assertIn("`no_device_share` (+0.3100)", md)
        self.assertIn("PASS (leakage-free)", md)

    def test_rejects_malformed_json(self) -> None:
        result = format_grant_board_memo(allocation_json="{not valid json")
        self.assertEqual(result["status"], "error")
        self.assertIn("Invalid allocation_json", result["error_message"])

    def test_rejects_infeasible_allocation(self) -> None:
        bad = {"status": "infeasible_constraints", "error_message": "Budget too low"}
        result = format_grant_board_memo(allocation_json=json.dumps(bad))
        self.assertEqual(result["status"], "error")
        self.assertIn("infeasible_constraints", result["error_message"])


class PlannerAssemblyAndRunnerTests(unittest.TestCase):
    def test_build_planner_agent_wires_default_memo_tool_and_extra_tools(self) -> None:
        from google.adk.agents import LlmAgent

        fake_subagent = LlmAgent(name="fake_subagent", model="gemini-2.5-flash")
        def fake_mcp_tool() -> str:
            """A test tool."""
            return "ok"

        planner_agent_mod = importlib.import_module("agent.planner.agent")
        with patch(
            "agent.planner.agent.get_default_sub_agents",
            return_value=[fake_subagent],
        ):
            built = planner_agent_mod.build_planner_agent(
                extra_tools=[fake_mcp_tool],
            )

        from agent.planner.model_eval_tool import get_model_evaluation

        self.assertEqual(built.name, "deltacare_planner")
        self.assertEqual(built.sub_agents, [fake_subagent])
        self.assertIn(format_grant_board_memo, built.tools)
        self.assertIn(get_model_evaluation, built.tools)
        self.assertIn(fake_mcp_tool, built.tools)

    def test_get_model_evaluation_returns_metrics_and_leakage_audit(self) -> None:
        from agent.planner.model_eval_tool import get_model_evaluation

        class _FakeJob:
            def __init__(self, rows):
                self._rows = rows

            def result(self):
                return self._rows

        class _FakeClient:
            def __init__(self, project=None):
                self.project = project

            def query(self, sql, job_config=None):
                if "ML.EVALUATE" in sql:
                    return _FakeJob([{"r2_score": 0.21432, "mean_absolute_error": 1.12}])
                if "ML.GLOBAL_EXPLAIN" in sql:
                    return _FakeJob([{"feature": "poverty_rate", "attribution": -0.45}])
                return _FakeJob([{"column_name": "poverty_rate"}, {"column_name": "unserved_bsl_share"}])

        with patch("google.cloud.bigquery.Client", _FakeClient):
            res = get_model_evaluation()

        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["evaluation_metrics"][0]["r2_score"], 0.2143)
        self.assertEqual(res["global_feature_importances"][0]["feature"], "poverty_rate")
        self.assertTrue(res["leakage_and_bias_audit"]["leakage_free"])
        self.assertEqual(res["leakage_and_bias_audit"]["unexpected_columns_found"], [])

    def test_format_user_message_injects_ui_context(self) -> None:
        runner_mod = importlib.import_module("agent.planner.runner")
        formatted = runner_mod._format_user_message(
            "Allocate $1.8M",
            ui_context={"county": "Leflore", "budget": 1800000, "empty": ""},
        )
        self.assertIn("[Current Dashboard Context]", formatted)
        self.assertIn("- county: Leflore", formatted)
        self.assertNotIn("empty", formatted)
        self.assertIn("Allocate $1.8M", formatted)

    def test_collect_event_outputs_extracts_allocation_and_memo_payloads(self) -> None:
        runner_mod = importlib.import_module("agent.planner.runner")
        alloc = _sample_allocation_payload()

        def _make_event(author: str, parts: list, final: bool = False):
            ev = types.SimpleNamespace(
                author=author,
                content=types.SimpleNamespace(parts=parts),
                is_final_response=lambda: final,
            )
            return ev

        events = [
            _make_event(
                "telehealth_budget_tester",
                [
                    types.SimpleNamespace(
                        function_call=types.SimpleNamespace(
                            name="optimize_intervention_budget",
                            args={"total_budget_usd": 1800000},
                        )
                    )
                ],
            ),
            _make_event(
                "telehealth_budget_tester",
                [
                    types.SimpleNamespace(
                        function_response=types.SimpleNamespace(
                            name="optimize_intervention_budget",
                            response={"result": alloc},
                        )
                    )
                ],
            ),
            _make_event(
                "deltacare_planner",
                [
                    types.SimpleNamespace(
                        function_response=types.SimpleNamespace(
                            name="format_grant_board_memo",
                            response={
                                "status": "ok",
                                "memo_markdown": "# Grant Board Memo\nReady.",
                            },
                        )
                    )
                ],
            ),
            _make_event(
                "deltacare_planner",
                [types.SimpleNamespace(text="Allocation and memo ready.")],
                final=True,
            ),
        ]

        turn = runner_mod._collect_event_outputs(
            events,
            root_agent_name="deltacare_planner",
            session_id="sess-42",
        )
        self.assertEqual(turn.text, "Allocation and memo ready.")
        self.assertEqual(turn.session_id, "sess-42")
        self.assertEqual(turn.sub_agents_invoked, ["telehealth_budget_tester"])
        self.assertEqual(len(turn.tool_calls), 1)
        self.assertEqual(len(turn.tool_responses), 2)
        self.assertIsNotNone(turn.latest_allocation)
        self.assertEqual(turn.latest_allocation["summary"]["funded_tract_count"], 2)
        self.assertEqual(turn.latest_memo_markdown, "# Grant Board Memo\nReady.")


if __name__ == "__main__":
    unittest.main()
