"""Model Registry helpers — register a champion run and walk it through stages.

Brief-mandated workflow: None -> Staging -> Production -> Archived.

We use MLflow's *stages* API rather than the newer *aliases* API because the
assignment brief specifies stages by name. In a real production system at this
date we'd prefer aliases (more flexible, multiple co-existing) and we mention
that tradeoff in the report. The CLI here is intentionally narrow:

    register_champion(client, run_id, model_name, threshold)  # registers v_N
    transition(client, model_name, version, stage)            # moves stages

The chosen decision threshold is stored as a model-version tag named
`chosen_threshold`. Serving reads this tag, so the operating point ships
with the model — there's no separate "threshold config" to drift out of sync.
"""

from __future__ import annotations

from dataclasses import dataclass

from mlflow.entities.model_registry import ModelVersion
from mlflow.tracking import MlflowClient

VALID_STAGES = ("None", "Staging", "Production", "Archived")
THRESHOLD_TAG = "chosen_threshold"
SOURCE_RUN_TAG = "source_run_id"
CHAMPION_RUN_TAG = "champion_run_id"


@dataclass(frozen=True)
class RegistrationResult:
    name: str
    version: str
    source_run_id: str
    threshold: float


def register_champion(
    client: MlflowClient,
    model_run_id: str,
    model_name: str,
    threshold: float,
    champion_run_id: str | None = None,
) -> RegistrationResult:
    """Register the model artifact stored under runs:/{model_run_id}/model.

    `champion_run_id` is the *tuned* run that selected the threshold (separate
    from the run that holds the fitted model). Stored as a tag for traceability.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")

    # Ensure the registered model exists (idempotent).
    try:
        client.create_registered_model(model_name)
    except Exception:
        pass  # already exists — fine

    version: ModelVersion = client.create_model_version(
        name=model_name,
        source=f"runs:/{model_run_id}/model",
        run_id=model_run_id,
    )

    client.set_model_version_tag(model_name, version.version, THRESHOLD_TAG, str(threshold))
    client.set_model_version_tag(model_name, version.version, SOURCE_RUN_TAG, model_run_id)
    if champion_run_id is not None:
        client.set_model_version_tag(
            model_name, version.version, CHAMPION_RUN_TAG, champion_run_id
        )

    return RegistrationResult(
        name=model_name,
        version=version.version,
        source_run_id=model_run_id,
        threshold=threshold,
    )


def transition(
    client: MlflowClient,
    model_name: str,
    version: str,
    stage: str,
    archive_existing: bool = True,
) -> None:
    """Move a version to a stage. By default archives whatever currently
    occupies the target stage so there's only one Production model at a time."""
    if stage not in VALID_STAGES:
        raise ValueError(f"stage must be one of {VALID_STAGES}, got {stage!r}")
    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage=stage,
        archive_existing_versions=archive_existing,
    )


def get_production_version(client: MlflowClient, model_name: str) -> ModelVersion | None:
    """Return the current Production version, or None if there isn't one."""
    versions = client.get_latest_versions(model_name, stages=["Production"])
    return versions[0] if versions else None


def read_threshold(client: MlflowClient, model_name: str, version: str) -> float:
    """Read the chosen_threshold tag back from the registry."""
    mv = client.get_model_version(model_name, version)
    if THRESHOLD_TAG not in mv.tags:
        raise RuntimeError(
            f"model version {model_name}/{version} has no {THRESHOLD_TAG} tag"
        )
    return float(mv.tags[THRESHOLD_TAG])
