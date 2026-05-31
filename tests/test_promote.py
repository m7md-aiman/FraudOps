"""Registry promote.py logic tests — MlflowClient is mocked.

We don't spin up a real MLflow server in tests; the helpers wrap the client
in narrow, easily-mocked calls. This catches API misuse and the
threshold/stage validation paths without touching the disk.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from fraudops.registry.promote import (
    register_champion,
    transition,
    THRESHOLD_TAG,
    SOURCE_RUN_TAG,
    CHAMPION_RUN_TAG,
    VALID_STAGES,
)


def _mock_client_with_version(version: str = "1"):
    client = MagicMock()
    mv = MagicMock(); mv.version = version; mv.tags = {}
    client.create_model_version.return_value = mv
    return client


def test_register_rejects_out_of_range_threshold():
    client = _mock_client_with_version()
    with pytest.raises(ValueError):
        register_champion(client, "run123", "m", threshold=1.5)
    with pytest.raises(ValueError):
        register_champion(client, "run123", "m", threshold=-0.01)


def test_register_creates_version_and_tags():
    client = _mock_client_with_version("3")
    result = register_champion(
        client, model_run_id="abc", model_name="fraudops",
        threshold=0.42, champion_run_id="ch1",
    )
    assert result.version == "3"
    client.create_model_version.assert_called_once()
    src_kwarg = client.create_model_version.call_args.kwargs["source"]
    assert src_kwarg == "runs:/abc/model"

    # Tags written
    tag_calls = client.set_model_version_tag.call_args_list
    written = {(call.args[2], call.args[3]) for call in tag_calls}
    assert (THRESHOLD_TAG, "0.42") in written
    assert (SOURCE_RUN_TAG, "abc") in written
    assert (CHAMPION_RUN_TAG, "ch1") in written


def test_register_swallows_already_exists():
    """create_registered_model raises on conflict; register_champion must keep going."""
    client = _mock_client_with_version()
    client.create_registered_model.side_effect = Exception("already exists")
    result = register_champion(client, "r", "m", 0.5)
    assert result.version == "1"


@pytest.mark.parametrize("bad_stage", ["staging", "PROD", "Live", ""])
def test_transition_rejects_invalid_stage(bad_stage):
    with pytest.raises(ValueError):
        transition(MagicMock(), "m", "1", bad_stage)


@pytest.mark.parametrize("stage", VALID_STAGES)
def test_transition_calls_mlflow(stage):
    client = MagicMock()
    transition(client, "m", "1", stage, archive_existing=True)
    client.transition_model_version_stage.assert_called_once_with(
        name="m", version="1", stage=stage, archive_existing_versions=True,
    )
