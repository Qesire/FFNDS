"""Own-trajectory, same-expert hold of the pre-UniC m = z - sigma*v.

The default backend is eager Torch FP32. A small NumPy backend may be injected
by the CPU semantic verifier; no teacher input exists in the predictor API.
"""
from __future__ import annotations

import math


class TorchOps:
    def __init__(self):
        import torch
        self.torch = torch

    def float32(self, value):
        return value.detach().float()

    def copy(self, value):
        return value.detach().clone()

    def scalar(self, value, like):
        return self.torch.as_tensor(value, device=like.device, dtype=self.torch.float32)

    def cast(self, value, dtype):
        return value.to(dtype=dtype)

    def finite(self, value):
        return bool(self.torch.isfinite(value).all())


class MHoldHistory:
    """Store one converted native output; four observations retain S18 warmup.

    select() clears only predictor state. The caller owns UniPC and must never
    reset its history on an expert transition. observe() is legal only after
    a real guided native query, before scheduler.step_post/UniC correction.
    """
    def __init__(self, native_steps, *, ops=None):
        self.native_steps = frozenset(native_steps)
        self.ops = TorchOps() if ops is None else ops
        self.expert = None
        self.anchor = None
        self.anchor_step = self.anchor_sigma = self.flow_dtype = None
        self.native_count = 0

    def select(self, expert):
        if expert not in ("high", "low"):
            raise ValueError("Unknown expert")
        if expert != self.expert:
            self.expert = expert
            self.anchor = None
            self.anchor_step = self.anchor_sigma = self.flow_dtype = None
            self.native_count = 0

    def _sigma(self, sigma, like):
        value = float(sigma)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("A positive live solver sigma is required; terminal zero is not invertible")
        return self.ops.scalar(value, like)

    def observe(self, step, sigma, model_input, native_guided_flow):
        if self.expert is None or step not in self.native_steps:
            raise ValueError("Only an explicitly scheduled native observation may update m")
        if self.anchor_step is not None and step <= self.anchor_step:
            raise ValueError("Native observations must advance the scheduler")
        if model_input.shape != native_guided_flow.shape:
            raise ValueError("Input/flow shape mismatch")
        if self.flow_dtype is not None and native_guided_flow.dtype != self.flow_dtype:
            raise ValueError("Native guided dtype changed within the expert")
        z, v = self.ops.float32(model_input), self.ops.float32(native_guided_flow)
        sig = self._sigma(sigma, z)
        # Keep separate eager multiply/subtract, as in Wan.convert_model_output.
        converted = z - sig * v
        if not self.ops.finite(converted):
            raise ValueError("Nonfinite native converted output")
        self.anchor = self.ops.copy(converted)
        self.anchor_step, self.anchor_sigma = int(step), float(sig)
        self.flow_dtype = native_guided_flow.dtype
        self.native_count += 1

    def predict(self, step, sigma, model_input):
        if self.native_count < 4:
            return None, dict(fallback="COLD_START", native_observations=self.native_count)
        if self.anchor_step is None or step <= self.anchor_step:
            raise ValueError("Prediction must precede any observation at this step")
        z = self.ops.float32(model_input)
        if z.shape != self.anchor.shape:
            raise ValueError("Current input/anchor shape mismatch")
        sig = self._sigma(sigma, z)
        result = self.ops.cast((z - self.anchor) / sig, self.flow_dtype)
        if not self.ops.finite(result):
            raise ValueError("Nonfinite m-hold forecast")
        return result, dict(fallback=None, coordinate="native_pre_UniC_m", anchor_step=self.anchor_step,
                            anchor_sigma=self.anchor_sigma, current_sigma=float(sig),
                            native_observations=self.native_count)
