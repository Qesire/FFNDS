"""Optional, source-pinned external packed-attention performance baseline.

The private author source stays in its separately supplied checkout.  This
adapter translates our immutable CSR plan into that kernel's padded lists
once, preserving the same rows, mask, Q/K/V and post-RoPE coordinates.  The
adapter contains no copied kernel code and never changes the author files.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
from pathlib import Path
import subprocess
import sys

import torch

AUTHOR_COMMIT = "9c96237b8070f809c386183d7ec287d59bf6c778"
AUTHOR_KERNEL_PATH = "kernels/omni_vsa/packed_attn.py"
AUTHOR_KERNEL_BLOB = "c4816135329651d8e66e2cb5169bb9701234d8a9"


def _git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def _checkout_commit(root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            stderr=subprocess.PIPE, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("author baseline requires a readable Git checkout") from exc


def _source_binding(upstream_dir, *, allow_unpinned):
    root = Path(upstream_dir).expanduser().resolve()
    path = root / AUTHOR_KERNEL_PATH
    data = path.read_bytes()
    commit = _checkout_commit(root)
    blob = _git_blob(data)
    pinned = commit == AUTHOR_COMMIT and blob == AUTHOR_KERNEL_BLOB
    if not pinned and not allow_unpinned:
        raise ValueError(
            "author kernel checkout/file differs from the pinned baseline; "
            "use the pinned kaiqin checkout or explicitly allow an unpinned comparison"
        )
    binding = {
        "repository": "Nhckdvrl/omni-sparse-attn", "commit": commit,
        "path": AUTHOR_KERNEL_PATH, "git_blob": blob,
        "sha256": hashlib.sha256(data).hexdigest(),
        "expected_commit": AUTHOR_COMMIT, "expected_git_blob": AUTHOR_KERNEL_BLOB,
        "source_pinned": pinned, "allow_unpinned": bool(allow_unpinned),
    }
    # This file has only stdlib/torch/Triton dependencies.  Keep its module name
    # separate from both projects' normal imports; the file stays external.
    name = "_ffnds_author_packed_" + binding["sha256"][:16]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load the supplied author packed kernel")
    module = importlib.util.module_from_spec(spec)
    old = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        if getattr(module, "BLOCK", None) != 64 or not callable(getattr(module, "forward", None)):
            raise ValueError("author packed kernel does not expose the expected 64-token forward API")
    except Exception:
        if old is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = old
        raise
    return module, binding


def _author_lists(plan):
    """Translate validated CSR to author's padded list without changing order.

    This construction deliberately runs once on CPU, then uploads indices.
    The author allocation is quadratic in tiles; include these bytes and this
    preparation time when comparing it with the compact CSR implementation.
    """
    if plan.tile_size != 64:
        raise ValueError("author baseline requires 64-token logical tiles")
    h, t, n = plan.n_heads, plan.n_blocks, plan.n_tokens
    if h < 1 or t < 1 or n < 1:
        raise ValueError("author baseline requires nonempty heads, blocks and tokens")
    rows = plan.row_indices.detach().to("cpu", dtype=torch.int64)
    counts = plan.counts.detach().to("cpu", dtype=torch.int32)
    ptr = plan.row_ptr.detach().to("cpu", dtype=torch.int64)
    columns = plan.col_indices.detach().to("cpu", dtype=torch.int64)
    if rows.shape != (t, 64) or counts.shape != (t,) or ptr.shape != (h*t + 1,):
        raise ValueError("malformed sparse plan shapes")
    if bool(((counts < 1) | (counts > 64)).any()):
        raise ValueError("every author logical block must have 1..64 tokens")
    valid = torch.arange(64)[None] < counts[:, None]
    original = rows[valid]
    if original.numel() != n or not torch.equal(original.sort().values, torch.arange(n)):
        raise ValueError("plan must cover each original token exactly once")
    if ptr[0] != 0 or ptr[-1] != columns.numel() or bool((ptr[1:] < ptr[:-1]).any()):
        raise ValueError("invalid CSR offsets")
    if columns.ndim != 1 or bool(((columns < 0) | (columns >= t)).any()):
        raise ValueError("invalid CSR columns")
    lengths = ptr[1:] - ptr[:-1]
    if bool((lengths > t).any()):
        raise ValueError("CSR row has more entries than key blocks")
    index = torch.zeros((h*t, t), dtype=torch.int32)
    for r in range(h*t):
        selected = columns[ptr[r]:ptr[r+1]]
        if selected.unique().numel() != selected.numel():
            raise ValueError("duplicate CSR key blocks change the softmax normalizer")
        index[r, :selected.numel()] = selected.to(torch.int32)
    # Padding values are masked by sizes in the upstream kernel.
    row_table = torch.where(valid, rows, 0).flatten().to(torch.int32)
    if n > torch.iinfo(torch.int32).max:
        raise ValueError("author row table requires int32 token indices")
    inverse = torch.empty(n, dtype=torch.int64)
    inverse[original] = torch.arange(t*64).reshape(t, 64)[valid]
    tensors = {
        "rows": row_table, "sizes": counts,
        "index": index.reshape(1, h, t, t).contiguous(),
        "num": lengths.to(torch.int32).reshape(1, h, t).contiguous(),
        "lse_slots": inverse,
    }
    return {key: value.to(plan.device) for key, value in tensors.items()}


class PreparedAuthorKernel:
    """One immutable author execution plan; prepare again after route changes."""

    def __init__(self, plan, module, binding, lists):
        self.plan, self.module, self.binding, self.lists = plan, module, binding, lists

    def metadata(self):
        return {
            "backend": "author_packed", **self.binding,
            "shape_contract": "BF16 [H,N,128], CUDA, post-norm/post-RoPE, inference",
            "mask_contract": "identical CSR selection, translated once to author padded lists",
            "index_bytes": sum(x.numel()*x.element_size() for x in self.lists.values()),
            "lse_units": "natural_log",
            "native_probability_rounding_equivalence": False,
            "cuda_available": torch.cuda.is_available(),
            "triton_imported": bool(getattr(self.module, "HAS_TRITON", False)),
        }

    def _restore_lse(self, lse):
        # Author forward stores log2(Z) in padded-slot order; our public
        # reference contract is ln(Z) in original-token order.
        return lse.reshape(self.plan.n_heads, -1)[:, self.lists["lse_slots"]] * math.log(2)

    def __call__(self, q, k, v, *, return_lse=False):
        if q.ndim != 3 or k.shape != q.shape or v.shape != q.shape:
            raise ValueError("author Q/K/V must have matching [heads,tokens,head_dim] shapes")
        if q.shape != (self.plan.n_heads, self.plan.n_tokens, 128):
            raise ValueError("author kernel baseline requires the plan's heads/tokens and head_dim=128")
        if any(x.device != self.plan.device for x in (q, k, v)):
            raise ValueError("author Q/K/V and plan must be on the same device")
        if any(x.dtype != torch.bfloat16 for x in (q, k, v)):
            raise ValueError("author packed kernel baseline requires BF16 Q/K/V")
        if any(x.requires_grad for x in (q, k, v)):
            raise ValueError("author performance baseline is inference-only")
        if q.device.type != "cuda":
            raise RuntimeError("author packed baseline requires CUDA; no CPU fallback is timed")
        if not getattr(self.module, "HAS_TRITON", False):
            raise RuntimeError("author packed baseline requires Triton")
        q4, k4, v4 = (x.transpose(0, 1).unsqueeze(0) for x in (q, k, v))
        table = self.lists
        output, lse = self.module.forward(
            q4, k4, v4, None, None, table["rows"], table["sizes"],
            table["sizes"], 0, table["index"], table["num"], sources=None,
        )
        result = output[0].transpose(0, 1)
        return (result, self._restore_lse(lse)) if return_lse else result


def prepare_author_kernel(upstream_dir, plan, *, allow_unpinned=False):
    """Bind a local author checkout to a fixed sparse plan, outside timing.

    Strict pinning checks both HEAD and actual working-file bytes before
    importing external code.  An explicitly unpinned experiment is labelled
    as such in every metadata receipt.  No private source is stored here.
    """
    lists = _author_lists(plan)
    module, binding = _source_binding(upstream_dir, allow_unpinned=allow_unpinned)
    return PreparedAuthorKernel(plan, module, binding, lists)
