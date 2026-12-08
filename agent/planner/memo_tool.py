"""Deterministic Grant Board Memo formatter tool for the DeltaCare planner.

Turns `optimize_intervention_budget` output into a board-ready Markdown
Intervention Allocation Plan so required rubric sections (ranked tracts,
`ML.EXPLAIN_PREDICT` attributions, Double-Jeopardy guardrails, post-output
`audit_*` Equity Audit, and empirical-vs-modeled provenance caveats) are
never omitted and can be downloaded directly from the Streamlit UI.
"""

from __future__ import annotations

import json
from typing import Any

from .config import PlannerConfig
from .model_eval_tool import get_model_evaluation


INTERVENTION_DISPLAY_NAMES: dict[str, str] = {
    "mobile_clinic_van": "Mobile Health Clinic Van",
    "telehealth_kiosk": "Fixed Telehealth Kiosk",
    "cellular_tablet_kit": "Cellular Tablet Lending Kit",
    "wireline_bsl_subsidy": "Wireline Broadband Subsidy",
}


def _fmt_usd(amount: Any) -> str:
    try:
        return f"${float(amount):,.0f}"
    except (TypeError, ValueError):
        return "$0"


def _fmt_pct(value: Any) -> str:
    try:
        return f"{float(value):.1f}%"
    except (TypeError, ValueError):
        return "0.0%"


def _format_top_drivers(attributions: list[dict[str, Any]]) -> str:
    if not attributions:
        return "N/A"
    parts: list[str] = []
    for attr in attributions[:3]:
        label = (
            attr.get("plain_label")
            or attr.get("feature")
            or "unknown"
        )
        val = attr.get("attribution")
        try:
            sign = "+" if float(val) >= 0 else ""
            parts.append(f"{label} ({sign}{float(val):.2f})")
        except (TypeError, ValueError):
            parts.append(str(label))
    return "; ".join(parts)


def _parse_json_or_dict(raw: Any) -> dict[str, Any] | None:
    if not raw:
        return None
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except (TypeError, json.JSONDecodeError):
        return None


def _resolve_model_eval(
    model_eval_json: Any,
    bqml_model_fqn: str,
) -> dict[str, Any] | None:
    """Use supplied model evaluation JSON or query live `get_model_evaluation`."""
    parsed = _parse_json_or_dict(model_eval_json)
    if parsed and parsed.get("status") == "ok":
        return parsed
    model_name = bqml_model_fqn.rsplit(".", 1)[-1] or "checkup_gap_model"
    try:
        live = get_model_evaluation(model_name=model_name)
        if isinstance(live, dict) and live.get("status") == "ok":
            return live
    except Exception:
        return None
    return None


def format_grant_board_memo(
    allocation_json: str,
    scenario_title: str = "Intervention Allocation Plan",
    board_context: str = "",
    top_tracts_limit: int = 10,
    model_eval_json: str = "",
) -> dict[str, Any]:
    """Formats an allocation optimization result into a board-ready Markdown memo.

    Call this tool after `optimize_intervention_budget` completes whenever the
    planner asks for a grant board justification memo, executive brief, or
    downloadable allocation report. Pulls live BigQuery ML evaluation metrics,
    global feature importances, and leakage-audit checks from
    `get_model_evaluation` (or `model_eval_json` if provided).

    Args:
        allocation_json: JSON string returned by `optimize_intervention_budget`
            (must contain `summary`, `funded_tracts`, and `equity_audit`).
        scenario_title: Title for the grant board brief.
        board_context: Optional framing note from the planner (e.g., filing
            deadline, county focus, or board constraints).
        top_tracts_limit: Maximum number of top-ranked funded tracts to show in
            the priority table (clamped between 1 and 25).
        model_eval_json: Optional JSON string returned by `get_model_evaluation`.
            If omitted, queries live BigQuery ML evaluation metadata.

    Returns:
        Dictionary with `status`, `scenario_title`, `memo_markdown`,
        `funded_tract_count`, and `sections_included`.
    """
    if isinstance(allocation_json, dict):
        data = allocation_json
    else:
        try:
            data = json.loads(allocation_json)
        except (TypeError, json.JSONDecodeError) as exc:
            return {
                "status": "error",
                "error_message": f"Invalid allocation_json payload: {exc}",
            }

    if not isinstance(data, dict) or data.get("status") not in ("optimal", None):
        return {
            "status": "error",
            "error_message": (
                f"Cannot draft board memo from allocation status "
                f"{data.get('status')!r}: {data.get('error_message', 'no details')}"
            ),
        }

    summary = data.get("summary") or {}
    params = data.get("parameters") or {}
    funded_tracts: list[dict[str, Any]] = list(data.get("funded_tracts") or [])
    equity_audit = data.get("equity_audit") or {}
    caveats: list[str] = list(data.get("provenance_and_caveats") or [])

    limit = max(1, min(int(top_tracts_limit), 25))
    total_budget = float(summary.get("total_budget_usd") or 0.0)
    allocated_spend = float(summary.get("allocated_spend_usd") or 0.0)
    remaining_budget = float(summary.get("remaining_budget_usd") or 0.0)
    utilization_pct = float(summary.get("budget_utilization_pct") or 0.0)
    funded_count = int(summary.get("funded_tract_count") or len(funded_tracts))
    candidate_count = int(summary.get("candidate_tract_count") or funded_count)
    est_beneficiaries = int(summary.get("estimated_direct_beneficiary_adults") or 0)

    cfg = PlannerConfig.from_env()
    state_code = str(params.get("state_code") or cfg.state_code)
    bqml_model_fqn = str(
        params.get("bqml_model")
        or f"{cfg.gcp_project}.{cfg.bq_dataset}.checkup_gap_model"
    )
    eval_data = _resolve_model_eval(model_eval_json, bqml_model_fqn)

    dj_tracts = [t for t in funded_tracts if t.get("double_jeopardy_desert")]

    lines: list[str] = [
        f"# {scenario_title}",
        "",
        f"**State / Track:** {state_code} — Track 1 (After a Facility Closure)  ",
        f"**BigQuery ML Model:** `{bqml_model_fqn}`",
        "",
    ]

    if board_context.strip():
        lines.extend([f"> {board_context.strip()}", ""])

    # 1. Executive Summary
    lines.extend(
        [
            "## 1. Executive Summary",
            f"- **Total Grant Budget:** {_fmt_usd(total_budget)}",
            f"- **Allocated Spend:** {_fmt_usd(allocated_spend)} ({_fmt_pct(utilization_pct)} utilized; {_fmt_usd(remaining_budget)} remaining)",
            f"- **Tracts Funded:** {funded_count} of {candidate_count} eligible tracts ({len(dj_tracts)} Double-Jeopardy Offline Deserts protected)",
            f"- **Estimated Direct Beneficiary Adults:** {est_beneficiaries:,}",
            "",
        ]
    )

    # 2. Spend & Coverage by Intervention
    tracts_by_type = summary.get("tracts_funded_by_intervention") or {}
    units_by_type = summary.get("units_funded_by_intervention") or {}
    spend_by_type = summary.get("spend_by_intervention_usd") or {}
    lines.extend(
        [
            "## 2. Allocation by Intervention Type",
            "| Intervention | Tracts Funded | Units Funded | Spend (USD) | Share of Spend |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for key, label in INTERVENTION_DISPLAY_NAMES.items():
        t_cnt = int(tracts_by_type.get(key) or 0)
        u_cnt = int(units_by_type.get(key) or 0)
        s_usd = float(spend_by_type.get(key) or 0.0)
        share = (s_usd / allocated_spend * 100.0) if allocated_spend > 0 else 0.0
        lines.append(
            f"| {label} | {t_cnt} | {u_cnt:,} | {_fmt_usd(s_usd)} | {_fmt_pct(share)} |"
        )
    lines.append("")

    # 3. Ranked Priority Tracts & Attributions
    lines.extend(
        [
            f"## 3. Top {min(limit, len(funded_tracts))} Priority Tracts & `ML.EXPLAIN_PREDICT` Drivers",
            "| Rank | Tract GEOID | County | Pred. Gap (pts) | Intervention | Cost | Double-Jeopardy | Top ML Drivers |",
            "|---:|---|---|---:|---|---:|---|---|",
        ]
    )
    for tract in funded_tracts[:limit]:
        rank = tract.get("priority_rank", "-")
        geoid = tract.get("census_tract_geoid", "")
        county = tract.get("county_name", "")
        pred_gap = float(tract.get("predicted_checkup_gap_pct_pts") or 0.0)
        interv_key = str(tract.get("assigned_intervention") or "")
        interv_label = INTERVENTION_DISPLAY_NAMES.get(interv_key, interv_key)
        cost = _fmt_usd(tract.get("cost_usd"))
        dj_flag = "Yes" if tract.get("double_jeopardy_desert") else "No"
        drivers = _format_top_drivers(tract.get("top_feature_attributions") or [])
        lines.append(
            f"| {rank} | `{geoid}` | {county} | {pred_gap:+.2f} | {interv_label} | {cost} | {dj_flag} | {drivers} |"
        )
    lines.append("")

    # 4. Clinical & Connectivity Guardrails
    lines.extend(
        [
            "## 4. Clinical & Connectivity Guardrails",
            f"- **Double-Jeopardy Offline Deserts:** {len(dj_tracts)} funded tract(s) sit near recent closures or far from safety-net clinics while lacking broadband and vehicles. Cellular tablet kits are strictly blocked in these dead zones.",
            "- **Limits of Virtual Care:** Telehealth cannot replace emergency or inpatient hospital care following a rural hospital closure when households also lack vehicles; mobile clinic vans and physical safety-net coordination are required.",
            "",
        ]
    )

    # 5. Post-Output Equity Audit
    funded_eq = equity_audit.get("funded_portfolio") or {}
    rural_eq = equity_audit.get("state_rural_baseline") or {}
    state_eq = equity_audit.get("state_all_tracts_baseline") or {}
    lines.extend(
        [
            "## 5. Post-Output Equity Audit (`audit_*` Excluded From Training)",
            f"*{equity_audit.get('audit_note') or 'Demographic audit_* columns were excluded from model training and joined strictly post-output.'}*",
            "",
            "| Cohort | Tracts | Rural % | Poverty % | No-Vehicle % | Unserved BSL % | Black % | White % | Hispanic % |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    unfunded_eq = equity_audit.get("unfunded_candidates") or {}
    for cohort_label, group in (
        ("Funded Portfolio", funded_eq),
        ("Unfunded Candidates", unfunded_eq),
        ("State Rural Baseline", rural_eq),
        ("All State Tracts", state_eq),
    ):
        if not group:
            continue
        lines.append(
            f"| {cohort_label} | {int(group.get('tract_count') or 0)} "
            f"| {_fmt_pct(group.get('rural_tract_share_pct'))} "
            f"| {_fmt_pct(group.get('avg_poverty_pct'))} "
            f"| {_fmt_pct(group.get('avg_no_vehicle_pct'))} "
            f"| {_fmt_pct(group.get('avg_unserved_bsl_pct'))} "
            f"| {_fmt_pct(group.get('audit_black_pct'))} "
            f"| {_fmt_pct(group.get('audit_white_pct'))} "
            f"| {_fmt_pct(group.get('audit_hispanic_pct'))} |"
        )
    lines.append("")

    # 6. Model Honesty & Data Provenance Caveats
    lines.append("## 6. Model Discipline & Data Provenance Caveats")
    if eval_data:
        metrics_list = eval_data.get("evaluation_metrics") or []
        if metrics_list:
            m = metrics_list[0]
            metric_parts = [
                f"{k}={v}"
                for k, v in m.items()
                if v is not None
            ]
            lines.append(
                f"- **Live `ML.EVALUATE` (`{eval_data.get('model_fqn', bqml_model_fqn)}`):** "
                + ", ".join(metric_parts)
            )
        global_imp = eval_data.get("global_feature_importances") or []
        if global_imp:
            top_g = ", ".join(
                f"`{g.get('feature')}` ({float(g.get('attribution') or 0.0):+.4f})"
                for g in global_imp[:5]
            )
            lines.append(f"- **Top `ML.GLOBAL_EXPLAIN` Drivers:** {top_g}")
        audit_info = eval_data.get("leakage_and_bias_audit") or {}
        leak_status = "PASS (leakage-free)" if audit_info.get("leakage_free") else "WARNING (forbidden columns detected)"
        lines.append(
            f"- **Leakage & Bias Exclusion Audit:** {leak_status} — {audit_info.get('note', '')}"
        )
    else:
        lines.append(
            f"- **Model Reference:** `{bqml_model_fqn}` (run `get_model_evaluation` for live `ML.EVALUATE` and `ML.GLOBAL_EXPLAIN` metrics)."
        )

    for caveat in caveats:
        lines.append(f"- {caveat}")
    lines.append("")

    memo_md = "\n".join(lines)
    return {
        "status": "ok",
        "scenario_title": scenario_title,
        "funded_tract_count": funded_count,
        "sections_included": [
            "executive_summary",
            "allocation_by_intervention",
            "priority_tracts_and_attributions",
            "clinical_and_connectivity_guardrails",
            "post_output_equity_audit",
            "model_discipline_and_provenance",
        ],
        "memo_markdown": memo_md,
    }
