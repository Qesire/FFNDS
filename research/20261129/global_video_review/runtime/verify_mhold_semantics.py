"""Small CPU state-lifecycle checks; optional eager-Torch device formula check.

The synthetic recurrence is deliberately not presented as a UniPC simulation.
It tests the candidate's own history, scheduled refreshes, and expert reset.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np

from mhold_history import MHoldHistory

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
FROZEN = REPO / "research/20261129/native40_synthesis/evidence/source"


class NumpyOps:
    def float32(self, value):
        return np.asarray(value, dtype=np.float32)

    def copy(self, value):
        return np.array(value, copy=True)

    def scalar(self, value, like):
        return np.asarray(value, dtype=np.float32)

    def cast(self, value, dtype):
        return value.astype(dtype)

    def finite(self, value):
        return bool(np.isfinite(value).all())


def settings():
    contract = json.loads((FROZEN / "NATIVE40_CONTRACT.json").read_text())
    schedule = json.loads((FROZEN / "SCHEDULES.json").read_text())["S18"]
    return contract, schedule


def reject(operation):
    try:
        operation()
    except ValueError:
        return
    raise AssertionError("An invalid lifecycle operation was accepted")


def synthetic_trajectory(perturb=False):
    contract, schedule = settings()
    native = set(schedule["native_steps"])
    history = MHoldHistory(native, ops=NumpyOps())
    z = np.linspace(-1, 1, 37, dtype=np.float32)
    previous = np.zeros_like(z)
    own_observations, skips, anchors = {}, [], []
    for step, expert in enumerate(contract["expert_schedule"]):
        history.select(expert)
        sigma = np.float32(contract["solver_sigmas_FP32"][step])
        if perturb and step == 4:
            z = z + np.float32(.125)
        proposal, info = history.predict(step, sigma, z)
        if step in native:
            # Native flow depends on this candidate's current state.
            flow = (np.float32(.07)*z*z + np.sin(z).astype(np.float32)
                    + sigma*np.float32(.2) + np.float32(expert == "low"))
            own_observations[step] = (z.copy(), flow.copy())
            history.observe(step, sigma, z, flow)
            expected = z - sigma*flow
            assert np.array_equal(history.anchor, expected)
        else:
            assert proposal is not None
            flow = proposal
            anchor_step = max(s for s in native if s < step and contract["expert_schedule"][s] == expert)
            za, va = own_observations[anchor_step]
            ma = za - np.float32(contract["solver_sigmas_FP32"][anchor_step])*va
            expected = (z - ma) / sigma
            assert np.array_equal(proposal, expected)
            assert info["anchor_step"] == anchor_step
            skips.append(step)
            anchors.append(anchor_step)
            reject(lambda: history.observe(step, sigma, z, flow))
        # Surrogate only: a cheap recurrence that makes own-history dependence observable.
        z = z - np.float32(.02)*flow + np.float32(.003)*previous
        previous = flow.copy()
    assert skips == schedule["prediction_steps"]
    assert len(own_observations) == 18 and len(skips) == 22
    reject(lambda: history.predict(40, 0., z))
    history.select("high")
    assert history.anchor is None and history.native_count == 0
    assert history.predict(40, .1, z)[0] is None
    return own_observations, anchors


def verify_torch_device(device):
    """Actually executed by the GPU runner before loading the model."""
    import torch
    contract, schedule = settings()
    rng = np.random.default_rng(103)
    z = rng.normal(size=(5, 37)).astype(np.float32)
    v = rng.normal(size=(4, 37)).astype(np.float32)
    sigmas = np.asarray(contract["solver_sigmas_FP32"], dtype=np.float32)
    history = MHoldHistory(schedule["native_steps"])
    history.select("high")
    for step in range(4):
        history.observe(step, torch.tensor(sigmas[step], device=device),
                        torch.tensor(z[step], device=device), torch.tensor(v[step], device=device))
    prediction, info = history.predict(4, torch.tensor(sigmas[4], device=device), torch.tensor(z[4], device=device))
    expected = (z[4] - (z[3] - sigmas[3]*v[3])) / sigmas[4]
    actual = prediction.detach().cpu().numpy()
    np.testing.assert_allclose(actual, expected, rtol=3e-7, atol=3e-7)
    assert info["anchor_step"] == 3 and prediction.dtype == torch.float32
    return dict(device=str(device), eager_dtype="torch.float32", observations=4,
                max_abs_error_vs_numpy_FP32=float(np.max(np.abs(actual-expected))),
                tolerance=dict(rtol=3e-7, atol=3e-7), scope="formula and state only; no video-quality claim")


def main():
    baseline, anchors = synthetic_trajectory(False)
    changed, _ = synthetic_trajectory(True)
    assert not np.array_equal(baseline[9][0], changed[9][0])
    assert not np.array_equal(baseline[9][1], changed[9][1])
    assert "teacher" not in inspect.signature(MHoldHistory.predict).parameters
    report = dict(status="PASS_CPU_STATE_SEMANTICS", new_model_calls=0, new_videos=0,
                  backend="NumPy FP32 exercising the production history control flow",
                  native_observations=18, predicted_steps=22, native_CFG_branch_budget=36,
                  skipped_step_anchor_indices=anchors, own_state_changes_next_native_anchor=True,
                  scheduled_refresh_only=True, expert_reset_only=True, sigma_zero_rejected=True,
                  torch_or_GPU_executed=False,
                  limitation="Synthetic recurrence verifies cache semantics; it is not the model or UniPC, and provides no closed-loop video evidence")
    (HERE / "CPU_SEMANTICS.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
