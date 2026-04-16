"""Regression tests for NaN beta values in AggressiveAgent and LinearAgent.

These tests reproduce the issues fixed in PR #1:
  - update() with raw pixel-scale features caused unbounded beta growth
    eventually overflowing to Inf/NaN.
  - save() persisted NaN/Inf values to disk, corrupting the JSON file.
  - load() accepted NaN/Inf values from disk, propagating corruption
    across sessions.

On the original (unfixed) code these tests fail. On the fixed code they pass.
"""

import json
import os
import tempfile

import numpy as np
import pytest

from AggressiveAgent import AggressiveAgent
from linear_agent import LinearAgent


AGENT_CLASSES = [AggressiveAgent, LinearAgent]


@pytest.fixture
def tmp_save_file(tmp_path):
    """Provide a throwaway JSON save file path that does not exist yet."""
    return str(tmp_path / "agent.json")


def _make_agent(agent_cls, save_file, lr=0.001):
    """Construct an agent with a guaranteed-clean starting state.

    Because the constructors auto-load from disk when the file exists, we
    point each agent at a unique tmp path and then overwrite the betas to
    a known zero vector for deterministic tests.
    """
    agent = agent_cls(n_features=2, lr=lr, save_file=save_file)
    agent.beta = [0.0, 0.0, 0.0]
    return agent


@pytest.mark.parametrize("agent_cls", AGENT_CLASSES)
def test_update_with_large_pixel_features_does_not_produce_nan(
    agent_cls, tmp_save_file
):
    """Repeated updates with realistic pixel-scale dx/dy must not blow up.

    The game feeds raw pixel distances (up to ~1200) into update(). Without
    input normalisation and beta clipping, gradients quickly overflow to
    Inf and then NaN. This is the primary bug reported in the repo.
    """
    agent = _make_agent(agent_cls, tmp_save_file, lr=0.001)

    # Simulate the worst-case scenario: the two players are on opposite
    # corners of the 1200x700 map, producing maximum-magnitude features.
    # With the unfixed update(), after enough iterations the betas overflow.
    large_feature = [1200.0, 700.0]
    for _ in range(200):
        agent.update(large_feature, 1)

    assert not np.any(np.isnan(agent.beta)), (
        f"{agent_cls.__name__}.beta contains NaN after training on "
        f"pixel-scale features: {agent.beta}"
    )
    assert not np.any(np.isinf(agent.beta)), (
        f"{agent_cls.__name__}.beta contains Inf after training on "
        f"pixel-scale features: {agent.beta}"
    )


@pytest.mark.parametrize("agent_cls", AGENT_CLASSES)
def test_update_keeps_beta_bounded(agent_cls, tmp_save_file):
    """Betas must stay within a reasonable bound even under many updates.

    Without a magnitude cap, the betas can grow to extremely large finite
    values long before they overflow to Inf, which still breaks gameplay.
    """
    agent = _make_agent(agent_cls, tmp_save_file, lr=0.01)

    for _ in range(500):
        agent.update([1200.0, 700.0], 1)
        agent.update([-1200.0, -700.0], 0)

    beta_arr = np.asarray(agent.beta, dtype=float)
    assert np.all(np.isfinite(beta_arr)), (
        f"{agent_cls.__name__}.beta must remain finite; got {agent.beta}"
    )
    # The fix clips betas to [-10, 10]. We assert a looser bound here so
    # the test stays meaningful even if the clip value is tuned later, but
    # still catches the original unbounded-growth behaviour.
    assert np.max(np.abs(beta_arr)) <= 1e3, (
        f"{agent_cls.__name__}.beta grew unbounded: max |beta| = "
        f"{np.max(np.abs(beta_arr))}"
    )


@pytest.mark.parametrize("agent_cls", AGENT_CLASSES)
def test_save_refuses_to_persist_nan(agent_cls, tmp_save_file):
    """save() must not write NaN/Inf values to disk.

    The original bug produced JSON files containing ``{"beta": [NaN, NaN, NaN]}``
    which is not valid JSON and corrupted every subsequent session.
    """
    agent = _make_agent(agent_cls, tmp_save_file)
    agent.beta = [float("nan"), float("nan"), float("nan")]
    agent.save()

    if not os.path.exists(tmp_save_file):
        # Acceptable: the fix may choose to skip writing entirely.
        return

    with open(tmp_save_file, "r") as f:
        raw = f.read()

    # A valid JSON file must not contain the token "NaN" (JSON spec has
    # no NaN literal; Python's json module emits it but other parsers
    # reject it).
    assert "NaN" not in raw, (
        f"{agent_cls.__name__}.save() wrote NaN to disk: {raw!r}"
    )
    assert "Infinity" not in raw, (
        f"{agent_cls.__name__}.save() wrote Infinity to disk: {raw!r}"
    )

    # And the persisted betas, if any, must be finite numbers.
    data = json.loads(raw)
    assert all(np.isfinite(b) for b in data["beta"]), (
        f"{agent_cls.__name__}.save() persisted non-finite betas: {data}"
    )


@pytest.mark.parametrize("agent_cls", AGENT_CLASSES)
def test_load_rejects_nan_from_json(agent_cls, tmp_path):
    """load() must not accept NaN/Inf values from a corrupt save file.

    The repo shipped with ``aggressive_agent.json`` and
    ``LinearAgent_agent.json`` both containing ``[NaN, NaN, NaN]``. ``main.py``
    calls ``agent.load()`` directly after construction, so even if the
    constructor's post-load NaN check rejects the corrupt file, a direct
    ``load()`` call will overwrite valid betas with NaN on the unfixed code.
    """
    # Construct an agent with a clean state (no file yet) so its betas are
    # finite.
    clean_path = str(tmp_path / "clean.json")
    agent = agent_cls(n_features=2, save_file=clean_path)
    assert np.all(np.isfinite(agent.beta)), "precondition: starting betas finite"

    # Now point the agent at a corrupt file mimicking what the repo shipped
    # with, and call load() directly (as main.py does).
    corrupt_path = str(tmp_path / "corrupt.json")
    with open(corrupt_path, "w") as f:
        f.write('{"beta": [NaN, NaN, NaN]}')
    agent.save_file = corrupt_path
    agent.load()

    assert not np.any(np.isnan(agent.beta)), (
        f"{agent_cls.__name__}.load() accepted NaN betas from a corrupt "
        f"JSON file: {agent.beta}"
    )
    assert not np.any(np.isinf(agent.beta)), (
        f"{agent_cls.__name__}.load() accepted Inf betas from a corrupt "
        f"JSON file: {agent.beta}"
    )


@pytest.mark.parametrize("agent_cls", AGENT_CLASSES)
def test_predict_after_heavy_training_returns_finite(agent_cls, tmp_save_file):
    """predict() must return a finite number after heavy training.

    This is an end-to-end check: if any of the above safeguards are
    missing, predict() eventually returns NaN and the game logic breaks.
    """
    agent = _make_agent(agent_cls, tmp_save_file, lr=0.001)
    for _ in range(300):
        agent.update([1200.0, 700.0], 1)

    prediction = agent.predict([600.0, 350.0])
    assert np.isfinite(prediction), (
        f"{agent_cls.__name__}.predict() returned non-finite value: "
        f"{prediction}"
    )


@pytest.mark.parametrize(
    "filename",
    ["aggressive_agent.json", "LinearAgent_agent.json"],
)
def test_committed_weights_file_is_valid(filename):
    """The JSON weight files committed to the repo must contain finite betas.

    Previously these files contained ``{"beta": [NaN, NaN, NaN]}`` which
    meant a fresh clone of the repo immediately started with corrupted
    agents.
    """
    path = os.path.join(os.path.dirname(__file__), filename)
    with open(path, "r") as f:
        raw = f.read()

    assert "NaN" not in raw, f"{filename} still contains NaN: {raw!r}"
    assert "Infinity" not in raw, f"{filename} still contains Infinity: {raw!r}"

    data = json.loads(raw)
    assert "beta" in data, f"{filename} is missing 'beta' key"
    assert all(np.isfinite(b) for b in data["beta"]), (
        f"{filename} contains non-finite betas: {data}"
    )
