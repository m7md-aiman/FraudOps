"""Export the current Production model + threshold to a local directory
that ARTIFACT_SOURCE=local can load. Used by the Docker build for ACI.

Why this exists: ACI containers in our setup do not reach back to a
laptop-hosted MLflow tracking server. Instead, we snapshot the registry's
current Production version into the image at build time. Re-running this
script picks up whatever is currently Production — so the same Docker
build pipeline serves whichever model the registry promotes.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn

from fraudops.config import CONFIG
from fraudops.registry.promote import read_threshold

OUT_DIR = Path("deploy/azure/model_artifacts")


def main() -> int:
    mlflow.set_tracking_uri(CONFIG.mlflow_tracking_uri)
    client = mlflow.tracking.MlflowClient()

    latest = client.get_latest_versions(CONFIG.model_name, stages=[CONFIG.model_stage])
    if not latest:
        raise SystemExit(
            f"no version of {CONFIG.model_name} at stage {CONFIG.model_stage}"
        )
    mv = latest[0]
    threshold = read_threshold(client, CONFIG.model_name, mv.version)

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    # Download into a staging dir, then move the inner "model" tree to OUT_DIR/model.
    # (download_artifacts places the artifact under <dst>/<basename-of-uri>/.)
    staging = OUT_DIR / "_staging"
    staging.mkdir()
    model_uri = f"models:/{CONFIG.model_name}/{CONFIG.model_stage}"
    local_path = Path(
        mlflow.artifacts.download_artifacts(artifact_uri=model_uri, dst_path=str(staging))
    )
    dst = OUT_DIR / "model"
    shutil.move(str(local_path), str(dst))
    if staging.exists():
        shutil.rmtree(staging)

    metadata = {
        "model_name": CONFIG.model_name,
        "model_version": str(mv.version),
        "model_stage": mv.current_stage,
        "threshold": float(threshold),
        "exported_at": __import__("datetime").datetime.utcnow().isoformat() + "Z",
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))

    print(f"exported {CONFIG.model_name} v{mv.version} @ {mv.current_stage}")
    print(f"  threshold: {threshold}")
    print(f"  out_dir:   {OUT_DIR.resolve()}")
    print(f"  files:     {sorted(p.name for p in (OUT_DIR / 'model').iterdir())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
