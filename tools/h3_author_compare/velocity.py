"""Dense suffix replay at the recorded H3 timestep, on complete packed states.

Stream each remaining transformer block once across all cases. Do not apply
a suffix to a state in which just the protected readers have been updated.
"""

from math import prod

import torch

from . import cli
from .joint_replay import load_block


def output_heads(root, cfg):
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3AdaLayerNormOut
    from safetensors import safe_open

    d = cfg["hidden_size"]
    with torch.device("meta"):
        heads = torch.nn.ModuleDict(
            {
                "norm_out": MiniMaxH3AdaLayerNormOut(d, cfg["time_embed_dim"], cfg["final_norm_eps"]),
                "proj_out": torch.nn.Linear(d, cfg["in_channels"] * prod(cfg["patch_size"])),
                "audio_proj_out": torch.nn.Linear(d, cfg["audio_in_channels"]),
            }
        )
    index = cli.read_json(root / "diffusion_pytorch_model.safetensors.index.json")["weight_map"]
    state = {}
    for name in heads.state_dict():
        with safe_open(root / index[name], framework="pt", device="cpu") as f:
            dtype = torch.bfloat16 if name.startswith("norm_out.") else torch.float32
            state[name] = f.get_tensor(name).to(device="cuda", dtype=dtype)
    heads.load_state_dict(state, strict=True, assign=True)
    return heads.eval()


def time_rows(indices, modalities, count):
    if modalities < 1 or indices.ndim != 1 or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("invalid packed AdaLN table indices")
    ids = indices // modalities
    if not ((ids >= 0) & (ids < count)).all():
        raise ValueError("timestep out of bounds")
    return ids


def project_velocity(heads, hidden, ctx, targets, modalities):
    ids = time_rows(ctx.indices, modalities, ctx.temb.size(0))
    x = heads.norm_out(hidden, ctx.temb, ids).to(heads.proj_out.weight.dtype)
    return {
        "video": heads.proj_out(x)[0].index_select(0, targets["video"]),
        "audio": heads.audio_proj_out(x)[0].index_select(0, targets["audio"]),
    }


def relative_sse(candidate, reference):
    energy = reference.double().square().sum()
    if not energy.isfinite() or energy <= 0 or candidate.shape != reference.shape:
        raise ValueError("invalid velocity reference")
    return float((candidate.double() - reference.double()).square().sum() / energy)


def run_suffix(root, layer, ctx, targets, cases):
    """Consumes cases. Return only scalar errors against two reference paths."""
    from diffusers.models.transformers.transformer_minimax_h3 import MINIMAX_H3_MODALITY_NUM

    cfg = cli.read_json(root / "config.json")
    end = cfg["num_layers"]
    if not layer + 2 < end or not {"dense", "m5", "base"} <= cases.keys():
        raise ValueError("need a real suffix and paired references")
    if any(x.shape != ctx.hidden.shape or x.dtype != ctx.hidden.dtype for x in cases.values()):
        raise ValueError("each replay must retain the packed sequence and native dtype")
    for i in range(layer + 2, end):
        block = load_block(root, i)
        for key in cases:
            cases[key] = block(cases[key], ctx.temb, ctx.indices, ctx.rope)
        del block
        if i == layer + 2 or i == end - 1 or i % 5 == 0:
            print("dense suffix", i, "paths", len(cases), flush=True)
    heads = output_heads(root, cfg)
    velocities = {
        key: project_velocity(heads, x, ctx, targets, MINIMAX_H3_MODALITY_NUM)
        for key, x in cases.items()
    }
    result = {}
    for ref in ("dense", "m5", "base"):
        result[ref] = {
            key: {r: relative_sse(v[r], velocities[ref][r]) for r in targets}
            for key, v in velocities.items()
        }
    return dict(
        relative_sse=result,
        blocks=end - layer - 2,
        paths=len(cases),
        backend="default dense H3 blocks, native packed norm, FP32 output heads",
        dimensions={r: list(x.shape) for r, x in velocities["dense"].items()},
    )
