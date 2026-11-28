#!/usr/bin/env python3
"""CPU acceptance: an independent SVD oracle, BF16 rounding and input guards."""
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import tempfile

import numpy as np

from compile_c64 import (CAL_SOURCES, CHANNELS, HEADS, TOKENS, INPUT_SCHEMA,
    BINDING_KEYS, compile_bundle, digest, equal_source_moment,
    float32_to_bf16_bits, bf16_bits_to_float32, principal_basis,
    validate_manifest, write_deterministic_npz)


def rejected(call):
    try:
        call()
    except ValueError as error:
        return str(error)
    raise AssertionError("Invalid input was accepted")


def run():
    rng=np.random.default_rng(20261128)
    counts=[37,61,83]
    rows=[rng.normal(size=(n,CHANNELS))+np.linspace(-.7,.8,CHANNELS) for n in counts]
    grams=[x.T@x for x in rows]
    merged=equal_source_moment(grams,counts)
    weighted=np.concatenate([x/np.sqrt(3*n) for x,n in zip(rows,counts)],axis=0)
    _,singular,vh=np.linalg.svd(weighted,full_matrices=False)
    basis,eigen=principal_basis(merged)
    golden=vh[:64].T
    projector_error=float(np.max(np.abs(basis@basis.T-golden@golden.T)))
    direct_loss=float(np.square(weighted-(weighted@basis)@basis.T).sum())
    golden_loss=float(np.square(singular[64:]).sum())
    loss_error=abs(direct_loss-golden_loss)
    assert projector_error<1e-10 and loss_error<1e-10
    pivots=np.argmax(np.abs(basis),axis=0)
    assert np.all(basis[pivots,np.arange(64)]>=0)
    weighted_by_row_count=sum(grams)/sum(counts)
    unequal_weight_difference=float(np.linalg.norm(merged-weighted_by_row_count))
    assert unequal_weight_difference>1e-2
    # Positive/negative ties with even and odd BF16 least-significant bits.
    original_bits=np.array([0x3f808000,0x3f818000,0xbf808000,0xbf818000],dtype=np.uint32)
    expected=np.array([0x3f80,0x3f82,0xbf80,0xbf82],dtype=np.uint16)
    actual=float32_to_bf16_bits(original_bits.view(np.float32))
    assert np.array_equal(actual,expected)
    assert np.array_equal(float32_to_bf16_bits(bf16_bits_to_float32(expected)),expected)

    with tempfile.TemporaryDirectory(prefix="ffnds-c64-accept-") as temporary:
        root=Path(temporary)
        records=[]
        diagonal=np.arange(128,0,-1,dtype=np.float64)
        for i,source in enumerate(CAL_SOURCES):
            ctc=np.broadcast_to(np.diag(diagonal*(i+1)*TOKENS),(HEADS,CHANNELS,CHANNELS)).copy()
            file=source+".npz"
            write_deterministic_npz(root/file,{"ctc":ctc,"row_count":np.array(TOKENS,dtype=np.int64)})
            for layer in range(40):
                records.append({"source_id":source,"expert":"low","split":"CAL","layer":layer,
                                "row_count":TOKENS,"file":file,"sha256":digest(root/file)})
        data={"schema":INPUT_SCHEMA,"expert":"low","anchor_step":2,"split":"CAL",
              "row_scope":"all_anchor_tokens","statistic":"sum_outer_product_uncentered",
              "accumulation_dtype":"float64","evidence_kind":"SYNTHETIC_FIXTURE",
              "geometry":{"tokens":TOKENS,"heads":HEADS,"channels":CHANNELS,"layers":40},
              "source_ids":list(CAL_SOURCES),"binding":{key:"0"*64 for key in BINDING_KEYS},
              "producer_run_id":"synthetic_cpu_acceptance_only","records":records}
        manifest_path=root/"stats_manifest.json"
        manifest_path.write_text(json.dumps(data))
        fixture_guard=rejected(lambda:validate_manifest(data,root))
        leaked=copy.deepcopy(data)
        leaked["records"][0]["source_id"]="vbi_0632"
        dev_guard=rejected(lambda:validate_manifest(leaked,root,allow_synthetic_fixture=True))
        unknown=copy.deepcopy(data)
        unknown["source_ids"][0]="vbi_9999"
        unknown_guard=rejected(lambda:validate_manifest(unknown,root,allow_synthetic_fixture=True))
        incomplete=copy.deepcopy(data)
        incomplete["records"]=[x for x in incomplete["records"] if x["layer"]!=39]
        layer_guard=rejected(lambda:validate_manifest(incomplete,root,allow_synthetic_fixture=True))
        compiled=compile_bundle(manifest_path,root/"basis",allow_synthetic_fixture=True)
        assert len(compiled["files"])==40 and not compiled["eligible_for_model_runtime"]
        expected_basis=np.eye(128,64,dtype=np.float32)
        output_errors=[]
        for item in compiled["files"]:
            path=root/"basis"/item["file"]
            assert digest(path)==item["sha256"]
            with np.load(path,allow_pickle=False) as z:
                assert z["basis_bf16_bits"].dtype==np.uint16
                output_errors.append(float(np.max(np.abs(z["basis_fp32"]-expected_basis))))
                assert np.array_equal(z["basis_fp32"],bf16_bits_to_float32(z["basis_bf16_bits"]))
        assert max(output_errors)==0
        # Same array payload, different destination: NPZ bytes remain identical.
        with np.load(root/"basis"/"low00.npz",allow_pickle=False) as z:
            write_deterministic_npz(root/"repacked.npz",{name:z[name] for name in z.files})
        stable_npz=digest(root/"repacked.npz")==digest(root/"basis"/"low00.npz")
        assert stable_npz
    return {
        "status":"PASS_NUMPY_OFFLINE_PRODUCER_ACCEPTANCE",
        "evidence_kind":"SYNTHETIC_MATHEMATICAL_AND_FULL_SCHEMA_FIXTURE",
        "completed_at_utc":datetime.now(timezone.utc).isoformat(),
        "tested_artifacts":{
            "compile_c64.py_sha256":digest(Path(__file__).with_name("compile_c64.py")),
            "verify_compile_c64.py_sha256":digest(__file__)},
        "python":platform.python_version(),"numpy":np.__version__,
        "new_model_forwards":0,"new_GPU_jobs":0,"new_real_CAL_captures":0,
        "golden":{"oracle":"SVD of explicitly source-balanced stacked C rows",
                  "unequal_source_row_counts":counts,"projector_max_abs":projector_error,
                  "reconstruction_energy_abs_error":loss_error,
                  "equal_source_vs_equal_row_moment_difference":unequal_weight_difference},
        "bf16":{"rounding":"round-to-nearest-even; positive and negative ties","tie_vectors_pass":True},
        "input_rejections":{"DEV_record":dev_guard,"unknown_source":unknown_guard,
                            "missing_layer":layer_guard,"fixture_without_optin":fixture_guard},
        "full_shape_fixture":{"compiled_layers":40,"basis_shape":[40,128,64],
                              "golden_diagonal_basis_max_abs":max(output_errors),
                              "deterministic_npz_bytes":stable_npz,
                              "eligible_for_model_runtime":False},
        "scope":"Compiler is executable; actual full-row CAL moment collection and CUDA codec runtime remain external prerequisites."
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path(__file__).with_name("COMPILE_C64_ACCEPTANCE.json"))
    args=parser.parse_args()
    result=run()
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
