"""C-only storage adapter at the frozen low anchor/hit boundary."""
from dataclasses import dataclass
import hashlib

import torch


@dataclass
class EncodedHistory:
    code: torch.Tensor
    scales: torch.Tensor | None
    basis: torch.Tensor | None
    probe_history: torch.Tensor | None

    def decode(self, probes):
        if self.basis is None:
            result = torch.empty_like(self.code, dtype=torch.bfloat16)
            heads, rows, channels = result.shape
            groups = rows // 128
            for first in range(0, groups, 16):
                stop = min(first + 16, groups)
                part = self.code[:, 128 * first:128 * stop].reshape(heads, stop - first, 128, channels)
                decoded = part.float() * self.scales[:, first:stop, None, :]
                result[:, 128 * first:128 * stop].copy_(decoded.reshape(heads, -1, channels))
            if rows % 128:
                result[:, 128 * groups:].copy_(self.code[:, 128 * groups:].float() * self.scales[:, groups, None, :])
        else:
            assert not torch.backends.cuda.matmul.allow_tf32
            heads, rows, _ = self.code.shape
            result = torch.empty((heads, rows, self.basis.size(1)), dtype=torch.bfloat16, device=self.code.device)
            transposed = self.basis.float().transpose(1, 2).contiguous()
            for start in range(0, rows, 1024):
                result[:, start:start + 1024] = self.code[:, start:start + 1024].float() @ transposed
        if self.probe_history is not None:
            result.index_copy_(1, probes, self.probe_history)
        return result

    def fingerprint(self):
        h = hashlib.sha256()
        for tensor in (self.code, self.scales, self.basis):
            if tensor is not None:
                h.update(memoryview(tensor.contiguous().view(torch.uint8).cpu().numpy()))
        return h.hexdigest()

    def bytes(self):
        return {name: t.numel() * t.element_size() if t is not None else 0
                for name, t in vars(self).items()}


def encode(history, probes, *, basis=None, sidecar=False):
    assert history.ndim == 3 and history.dtype == torch.bfloat16
    heads, rows, channels = history.shape
    exact = history.index_select(1, probes) if sidecar else None
    if basis is not None:
        assert basis.shape == (heads, channels, 64) and basis.dtype == torch.bfloat16
        assert not torch.backends.cuda.matmul.allow_tf32
        code = torch.empty((heads, rows, 64), dtype=torch.bfloat16, device=history.device)
        basis_fp32 = basis.float()
        for start in range(0, rows, 1024):
            code[:, start:start + 1024] = history[:, start:start + 1024].float() @ basis_fp32
        return EncodedHistory(code, None, basis, exact)
    code = torch.empty_like(history, dtype=torch.int8)
    groups = rows // 128
    scales = torch.empty((heads, (rows + 127) // 128, channels), dtype=torch.float32, device=history.device)
    valid = torch.ones((), device=history.device, dtype=torch.bool)

    def quantize(part):
        x = part.float()
        maximum = x.abs().amax(dim=2)
        scale = torch.where(maximum == 0, 1.0, maximum / 127.0)
        valid.logical_and_(torch.isfinite(scale).all() & (scale > 0).all())
        return (x / scale.unsqueeze(2)).round().clamp(-127, 127).to(torch.int8), scale

    for first in range(0, groups, 16):
        stop = min(first + 16, groups)
        values, scale = quantize(history[:, first * 128:stop * 128].reshape(heads, stop - first, 128, channels))
        code[:, first * 128:stop * 128] = values.reshape(heads, -1, channels)
        scales[:, first:stop] = scale
    if rows % 128:
        values, scale = quantize(history[:, groups * 128:].unsqueeze(1))
        code[:, groups * 128:] = values[:, 0]
        scales[:, groups:] = scale
    assert valid.item(), "Nonfinite or nonpositive INT8 scale"
    return EncodedHistory(code, scales, None, exact)


def check_device(device):
    g = torch.Generator(device=device).manual_seed(7)
    x = torch.randn((3, 180, 128), generator=g, dtype=torch.float32, device=device).bfloat16()
    x[:, :128, 0] = 0
    probes = torch.tensor([3, 127, 128, 177], device=device)
    one = encode(x, probes, sidecar=True)
    two = encode(x, probes)
    assert one.fingerprint() == two.fingerprint()
    for i in range(2):
        block = x[:, i * 128:(i + 1) * 128].float()
        maximum = block.abs().amax(1)
        scale = torch.where(maximum == 0, 1.0, maximum / 127.0)
        exact_code = torch.round(block / scale[:, None]).clamp(-127, 127).to(torch.int8)
        assert torch.equal(two.scales[:, i], scale)
        assert torch.equal(two.code[:, i * 128:(i + 1) * 128], exact_code)
        assert torch.equal(two.decode(probes)[:, i * 128:(i + 1) * 128], (exact_code.float() * scale[:, None]).bfloat16())
    assert torch.equal(one.decode(probes).index_select(1, probes), x.index_select(1, probes))
    if device == "cuda":
        orth = torch.linalg.qr(torch.randn((3, 128, 64), generator=g, device=device)).Q.bfloat16()
        low = encode(x, probes, basis=orth)
        assert torch.equal(low.code, (x.float() @ orth.float()).bfloat16())
        assert torch.equal(low.decode(probes), (low.code.float() @ orth.float().transpose(1, 2)).bfloat16())
