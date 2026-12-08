"""In-process ADK runner bridge for the unified Streamlit + Agent container."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Iterable

from .agent import root_agent
from .config import PlannerConfig


@dataclass
class PlannerTurnResult:
    """Structured output returned from one conversational turn.

    In addition to `text`, exposes `tool_responses`, `latest_allocation`, and
    `latest_memo_markdown` so Streamlit (`app/app.py`) can live-update maps,
    KPIs, tables, and memo download buttons directly from tool outputs.
    """

    text: str
    session_id: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_responses: list[dict[str, Any]] = field(default_factory=list)
    sub_agents_invoked: list[str] = field(default_factory=list)
    latest_allocation: dict[str, Any] | None = None
    latest_memo_markdown: str | None = None


def _format_user_message(
    message: str,
    ui_context: dict[str, Any] | None = None,
) -> str:
    """Prefix optional Streamlit sidebar state so the planner sees live filters."""
    cleaned = (message or "").strip()
    if not ui_context:
        return cleaned

    context_lines = [
        f"- {key}: {value}"
        for key, value in ui_context.items()
        if value is not None and value != ""
    ]
    if not context_lines:
        return cleaned

    context_block = "\n".join(context_lines)
    return (
        "[Current Dashboard Context]\n"
        f"{context_block}\n\n"
        f"[Planner Request]\n{cleaned}"
    )


def _normalize_response_payload(raw_response: Any) -> dict[str, Any]:
    """Coerce ADK function_response payloads into a plain dictionary."""
    if raw_response is None:
        return {}
    if isinstance(raw_response, dict):
        # Some ADK versions wrap return values under {"result": {...}}
        inner = raw_response.get("result")
        if isinstance(inner, dict) and len(raw_response) == 1:
            return inner
        return dict(raw_response)
    return {"value": raw_response}


def _collect_event_outputs(
    events: Iterable[Any],
    *,
    root_agent_name: str,
    session_id: str,
) -> PlannerTurnResult:
    """Extract final text, tool calls/responses, and UI payloads from ADK events."""
    final_chunks: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    tool_responses: list[dict[str, Any]] = []
    sub_agents_invoked: list[str] = []
    latest_allocation: dict[str, Any] | None = None
    latest_memo_markdown: str | None = None

    for event in events:
        author = getattr(event, "author", None)
        if (
            author
            and author not in ("user", root_agent_name)
            and author not in sub_agents_invoked
        ):
            sub_agents_invoked.append(author)

        event_content = getattr(event, "content", None)
        parts = getattr(event_content, "parts", None) or []
        for part in parts:
            fn_call = getattr(part, "function_call", None)
            if fn_call is not None:
                tool_calls.append(
                    {
                        "name": getattr(fn_call, "name", ""),
                        "args": dict(getattr(fn_call, "args", None) or {}),
                        "author": author,
                    }
                )

            fn_resp = getattr(part, "function_response", None)
            if fn_resp is not None:
                resp_name = str(getattr(fn_resp, "name", "") or "")
                payload = _normalize_response_payload(
                    getattr(fn_resp, "response", None)
                )
                tool_responses.append(
                    {
                        "name": resp_name,
                        "response": payload,
                        "author": author,
                    }
                )
                if (
                    resp_name == "optimize_intervention_budget"
                    or "funded_tracts" in payload
                ) and payload.get("status") in ("optimal", None):
                    if "funded_tracts" in payload:
                        latest_allocation = payload
                if (
                    resp_name == "format_grant_board_memo"
                    or "memo_markdown" in payload
                ) and isinstance(payload.get("memo_markdown"), str):
                    latest_memo_markdown = payload["memo_markdown"]

            text = getattr(part, "text", None)
            if text and getattr(event, "is_final_response", lambda: False)():
                final_chunks.append(text)

    return PlannerTurnResult(
        text="\n".join(final_chunks).strip(),
        session_id=session_id,
        tool_calls=tool_calls,
        tool_responses=tool_responses,
        sub_agents_invoked=sub_agents_invoked,
        latest_allocation=latest_allocation,
        latest_memo_markdown=latest_memo_markdown,
    )


class PlannerSessionRunner:
    """Stateful in-process ADK runner suitable for Streamlit (`st.session_state`)."""

    def __init__(
        self,
        agent: Any | None = None,
        config: PlannerConfig | None = None,
    ) -> None:
        from google.adk.runners import InMemoryRunner

        self._config = config or PlannerConfig.from_env()
        self._agent = agent or root_agent
        self._runner = InMemoryRunner(
            agent=self._agent,
            app_name=self._config.app_name,
        )
        self._known_sessions: set[tuple[str, str]] = set()

    async def _ensure_session(self, user_id: str, session_id: str) -> None:
        key = (user_id, session_id)
        if key in self._known_sessions:
            return
        await self._runner.session_service.create_session(
            app_name=self._config.app_name,
            user_id=user_id,
            session_id=session_id,
        )
        self._known_sessions.add(key)

    async def ask_async(
        self,
        message: str,
        *,
        session_id: str = "default",
        user_id: str = "planner",
        ui_context: dict[str, Any] | None = None,
    ) -> PlannerTurnResult:
        """Send one user message asynchronously and collect response + payloads."""
        from google.genai import types

        await self._ensure_session(user_id=user_id, session_id=session_id)
        prompt = _format_user_message(message, ui_context=ui_context)
        content = types.Content(
            role="user",
            parts=[types.Part.from_text(text=prompt)],
        )

        collected_events: list[Any] = []
        async for event in self._runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=content,
        ):
            collected_events.append(event)

        return _collect_event_outputs(
            collected_events,
            root_agent_name=self._config.agent_name,
            session_id=session_id,
        )

    def ask(
        self,
        message: str,
        *,
        session_id: str = "default",
        user_id: str = "planner",
        ui_context: dict[str, Any] | None = None,
    ) -> PlannerTurnResult:
        """Synchronous convenience wrapper for Streamlit callbacks."""
        return asyncio.run(
            self.ask_async(
                message,
                session_id=session_id,
                user_id=user_id,
                ui_context=ui_context,
            )
        )


_DEFAULT_RUNNER: PlannerSessionRunner | None = None


def ask_planner(
    message: str,
    *,
    session_id: str = "default",
    user_id: str = "planner",
    ui_context: dict[str, Any] | None = None,
) -> PlannerTurnResult:
    """Module-level helper for one-line Streamlit integration."""
    global _DEFAULT_RUNNER
    if _DEFAULT_RUNNER is None:
        _DEFAULT_RUNNER = PlannerSessionRunner()
    return _DEFAULT_RUNNER.ask(
        message,
        session_id=session_id,
        user_id=user_id,
        ui_context=ui_context,
    )
