"""Bind the two T2V attention fits to their measured FFN background and deployed weights."""
import argparse
import json
import os
from pathlib import Path

import torch

from run_wan21_distill_pair import MODEL_SHA256, digest
from transfer_calibration import write_json


SOURCE_NAMES = {f"prompt_{i:04}" for i in (74,208,302)}
ROLES = ("high","low")
LAYERS = {0,13,26,39}


def load_json(path):
    return json.loads(path.read_bytes())


def seal(ffn, dense, wide, out):
    ffn_manifest = ffn / "FFN_PARAMS.json"
    params = load_json(ffn_manifest)
    capture = load_json(ffn / "ffn_capture.json")
    assert params["status"]=="PASS" and params["checkpoint_sha256"]==MODEL_SHA256
    assert params["capture_sha256"]==digest(ffn/"ffn_capture.json")
    assert len(capture["references"])==480 and set(capture["sources"])==SOURCE_NAMES
    assert set(params["sites"])=={f"{role}{i:02}" for role in ROLES for i in range(40)}
    for site in params["sites"].values():
        rel=Path("params") / site["expert"] / f"{site['layer']:02}.pt"
        assert Path(site["path"])==Path("calibration")/rel
        p=ffn/rel
        assert p.stat().st_size==site["bytes"] and digest(p)==site["sha256"]

    fit=load_json(out/"attention_fit.json")
    learned=torch.load(out/"attention.pt",weights_only=True,map_location="cpu")
    assert fit["status"]=="PASS" and fit["attention_sha256"]==digest(out/"attention.pt")
    records={background:load_json(root/"capture.json") for background,root in (("Dense",dense),("wide8192",wide))}
    site_keys={(s,role,layer) for s in SOURCE_NAMES for role in ROLES for layer in LAYERS}
    for bg,record in records.items():
        assert set(record["sources"])==SOURCE_NAMES
        assert record["status"]=="PASS" and len(record["sites"])==24
        assert {(i["source"],i["role"],i["layer"]) for i in record["sites"]}==site_keys
        root=dense if bg=="Dense" else wide
        assert fit["capture_sha256"][bg]==digest(root/"capture.json")
    assert records["wide8192"]["ffn_manifest_sha256"]==digest(ffn_manifest)
    assert records["Dense"]["panel_sha256"]==records["wide8192"]["panel_sha256"]
    for s in sorted(SOURCE_NAMES):
        dense_ref=records["Dense"]["sources"][s]
        wide_ref=records["wide8192"]["sources"][s]
        ffn_ref=capture["sources"][s]
        assert dense_ref["initial_sha256"]==wide_ref["initial_sha256"]==ffn_ref["initial_sha256"],s
        assert dense_ref["step_after_sha256"]==ffn_ref["step_after_sha256"],s
        assert dense_ref["step_after_sha256"][0]==wide_ref["step_after_sha256"][0],s

    assert learned["probes"].shape==(64,) and learned["P_v"].shape==(128,64)
    validation={}
    for role in ROLES:
        recipe,entry=fit["roles"][role],learned[role]
        assert recipe["site_count"]==24 and set(recipe["folds"])==SOURCE_NAMES
        assert entry["basis"].shape==(64,31) and torch.isfinite(entry["basis"]).all()
        assert entry["lambda_value"]==recipe["lambda_value"] and recipe["lambda_value"] in (0.001,0.01,0.1)
        assert entry["output_scale"]>0
        validation[role]=dict(site_count=24,feature_basis_shape=[64,31],lambda_value=entry["lambda_value"],
                              output_scale=entry["output_scale"],folds=sorted(recipe["folds"]))
    # The original runner resolves calibration/params/<role>/<layer> from this directory.
    link=out/"params"
    if link.exists() or link.is_symlink():
        assert link.resolve()==(ffn/"params").resolve()
    else:
        os.symlink((ffn/"params").resolve(),link,target_is_directory=True)
    write_json(out/"PARAMS.json",dict(params, attention_sha256=fit["attention_sha256"]))
    write_json(out/"RECALIBRATION.json",dict(
        status="PASS", checkpoint_sha256=MODEL_SHA256, ffn_sites=80, ffn_endpoints=480,
        sources=sorted(SOURCE_NAMES), ffn_distinct_positions=capture["distinct_panel_positions"],
        ffn_manifest_sha256=digest(ffn_manifest), attention_sha256=fit["attention_sha256"],
        attention_fit_sha256=digest(out/"attention_fit.json"), roles=validation,
        attention_backgrounds=["Dense","wide8192"], same_initial_per_background=True,
        ffn_dense_and_attention_dense_all_four_latents_exact=True, native_first_step_exact=True))
    print("FULL_J11_T2V_RECAL_SEALED",validation,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("ffn","out","wide","dense"):
        parser.add_argument("--"+name,type=Path,required=True)
    seal(**vars(parser.parse_args()))
