"""Configuration for the DeltaCare main planner agent."""

from __future__ import annotations

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class PlannerConfig:
    """Runtime settings for the main planner agent and its ADK runner."""

    app_name: str = "deltacare_planner"
    agent_name: str = "deltacare_planner"
    model: str = "gemini-2.5-flash"
    gcp_project: str = "qwiklabs-gcp-00-a985f8f0e84d"
    bq_dataset: str = "a4i_telehealth"
    bq_model_id: str = "checkup_gap_model"
    state_code: str = "MS"

    @classmethod
    def from_env(cls) -> "PlannerConfig":
        """Build configuration from environment variables with repo defaults."""
        return cls(
            app_name=os.environ.get("AGENT_APP_NAME", cls.app_name),
            agent_name=os.environ.get("AGENT_NAME", cls.agent_name),
            model=os.environ.get("AGENT_MODEL", cls.model),
            gcp_project=(
                os.environ.get("GOOGLE_CLOUD_PROJECT")
                or os.environ.get("DEVSHELL_PROJECT_ID")
                or cls.gcp_project
            ),
            bq_dataset=os.environ.get("A4I_DATASET", cls.bq_dataset),
            bq_model_id=os.environ.get("A4I_MODEL_ID", cls.bq_model_id),
            state_code=os.environ.get("A4I_STATE", cls.state_code),
        )
