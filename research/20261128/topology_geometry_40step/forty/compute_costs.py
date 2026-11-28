"""Recompute conditional original40 FFNDS budgets using only Python's stdlib.

This executes no model and estimates no latency. FLOPs count multiply-add as 2.
The historical time grid is independently recomputed from the native scheduler;
it is not a receipt for running the current P64 method on original40 weights.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import struct


def f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def exact(value):
    value = Fraction(value)
    return {"numerator": value.numerator, "denominator": value.denominator,
            "float": float(value)}


def windows_for_expert(start, length, period):
    width = length if period is None else period
    return [{"anchor_step": start + offset,
             "steps": list(range(start + offset, start + min(offset + width, length))),
             "hits": min(width, length - offset) - 1}
            for offset in range(0, length, width)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("COSTS_RECOMPUTED.json"))
    args = parser.parse_args()
    N, d, m, k, heads, dh, layers, probes, modes = (
        31668, 5120, 13824, 2560, 40, 128, 40, 64, 16)
    steps, branches, text_keys = 40, 2, 512
    assert N == 21 * 29 * 52 and d == heads * dh
    sigma_max = f32(0.999)
    unshifted = [sigma_max * (1 - i / steps) for i in range(steps)]
    shifted_double = [5 * u / (1 + 4 * u) for u in unshifted]
    # Native scheduler forms integer timesteps before torch's float32 sigma cast.
    timesteps = [int(u * 1000) for u in shifted_double]
    historical = [999,994,989,983,978,972,965,959,952,944,937,929,920,911,902,
                  892,882,870,859,846,833,818,803,786,768,749,728,706,681,654,
                  624,591,555,514,468,416,356,288,208,113]
    assert timesteps == historical
    sigmas = [f32(u) for u in shifted_double] + [0.0]
    experts = ["high" if t >= 900 else "low" for t in timesteps]
    assert experts == ["high"] * 15 + ["low"] * 25
    terms = {"self_QK_AV": 4*N*N*d, "self_QKV_O": 8*N*d*d,
             "FFN_W1_W2": 4*N*d*m, "cross_Q_O": 4*N*d*d,
             "cross_K_V": 4*text_keys*d*d, "cross_QK_AV": 4*N*text_keys*d}
    attn_dense, ffn_dense = terms["self_QK_AV"], terms["FFN_W1_W2"]
    dense_major = sum(terms.values())
    unchanged = dense_major - attn_dense - ffn_dense
    ffn_A0 = 2*N*d*d
    ffn_selected = 4*N*d*k
    ffn_teacher = 4*probes*d*m
    ffn_hit_listed = ffn_A0 + ffn_selected + ffn_teacher
    probe_attention = 4*probes*N*d
    ffn_bytes = 2*layers*N*(2*d+k)
    attention_bytes = 2*layers*N*d + 2*layers*N*heads*31 + 4*layers*N*heads
    g = 2**30
    cases = []
    for period in (2, 4, 8, 10, 20, None):
        high = windows_for_expert(0, 15, period)
        low = windows_for_expert(15, 25, period)
        all_windows = high + low
        a_high, a_low = len(high), len(low)
        anchors = a_high + a_low
        hits = steps - anchors
        alive_high = sum(w["hits"] > 0 for w in high)
        alive_low = sum(w["hits"] > 0 for w in low)
        alive = alive_high + alive_low
        low_hits = 25 - a_low
        work = []
        for selected_keys in (3892, 3968):
            selected_attention = 4*N*selected_keys*d
            attn_literal = (anchors*attn_dense + (hits+a_low)*selected_attention
                            + hits*probe_attention)
            attn_live = (anchors*attn_dense + (hits+alive_low)*selected_attention
                         + hits*probe_attention)
            attn_shared_scan = anchors*attn_dense + hits*(selected_attention+probe_attention)
            ffn_work = anchors*ffn_dense + hits*ffn_hit_listed
            work.append({
                "selected_keys": selected_keys,
                "attention_core_literal_fraction": exact(Fraction(attn_literal,steps*attn_dense)),
                "attention_core_dead_cache_eliminated_fraction": exact(Fraction(attn_live,steps*attn_dense)),
                "attention_core_shared_anchor_scan_fraction": exact(Fraction(attn_shared_scan,steps*attn_dense)),
                "FFN_three_hit_GEMM_terms_fraction": exact(Fraction(ffn_work,steps*ffn_dense)),
                "whole_listed_GEMMs_literal_fraction": exact(Fraction(steps*unchanged+attn_literal+ffn_work,steps*dense_major)),
                "whole_listed_GEMMs_dead_cache_eliminated_fraction": exact(Fraction(steps*unchanged+attn_live+ffn_work,steps*dense_major)),
                "whole_listed_GEMMs_shared_anchor_scan_fraction": exact(Fraction(steps*unchanged+attn_shared_scan+ffn_work,steps*dense_major)),
                "attention_core_literal_all_branches_layers_FLOPs": branches*layers*attn_literal,
                "attention_core_live_all_branches_layers_FLOPs": branches*layers*attn_live,
                "FFN_three_terms_all_branches_layers_FLOPs": branches*layers*ffn_work,
                "omitted": ["route construction", "attention features, moments, fitting and readout",
                            "FFN modes, kernel features, fitting and readout",
                            "normalization, activations, cache memory traffic",
                            "embedding, VAE, text encoder, launch and offload costs"]})
        rank_literal = Fraction(hits*d-anchors*modes,anchors+2*hits)
        rank_live = Fraction(hits*d-alive*modes,alive+2*hits)
        logical = {
            "FFN_literal_write_GiB": branches*anchors*ffn_bytes/g,
            "FFN_live_write_GiB": branches*alive*ffn_bytes/g,
            "FFN_read_GiB": branches*hits*ffn_bytes/g,
            "low_attention_literal_write_GiB": branches*a_low*attention_bytes/g,
            "low_attention_live_write_GiB": branches*alive_low*attention_bytes/g,
            "low_attention_read_GiB": branches*low_hits*attention_bytes/g}
        logical["literal_total_GiB"] = (branches*(steps*ffn_bytes+25*attention_bytes))/g
        logical["dead_cache_eliminated_total_GiB"] = (branches*((alive+hits)*ffn_bytes+(alive_low+low_hits)*attention_bytes))/g
        cases.append({"period": period, "label": "one_per_expert" if period is None else f"W{period}",
                      "windows": all_windows,
                      "counts_scheduler_steps": {"native_anchors": anchors, "hits": hits,
                                                 "high_native_anchors": a_high,"low_native_anchors": a_low,
                                                 "live_cache_builds": alive,"high_live_cache_builds": alive_high,
                                                 "low_live_cache_builds": alive_low,"low_hits":low_hits},
                      "counts_module_calls_all_layers_branches": {
                          "native_anchors": branches*layers*anchors,
                          "hits":branches*layers*hits,
                          "live_FFN_cache_builds":branches*layers*alive,
                          "live_low_attention_cache_builds":branches*layers*alive_low,
                          "P64_teachers_per_module":branches*layers*hits},
                      "factor_rank_break_even_strict_literal":exact(rank_literal),
                      "factor_rank_break_even_strict_live":exact(rank_live),
                      "arithmetic":work,"principal_cache_logical_traffic":logical})
    factor_states=[]
    for rank in (512,1024,1536,2048):
        factor_ffn_bytes=2*layers*N*(d+k+rank)+4*layers*N*modes
        P_input_sidecar=2*layers*probes*d
        rows=[]
        for case in cases:
            count=case["counts_scheduler_steps"]
            a,h=count["live_cache_builds"],count["hits"]
            old=2*N*d*h*d
            new=2*N*d*((a+2*h)*rank+a*modes)
            rows.append({"window":case["label"],
                         "saved_all_branches_layers_TFLOPs":(old-new)*branches*layers/1e12,
                         "new_to_old_A0_path_fraction":exact(Fraction(new,old))})
        factor_states.append({"rank":rank,"FFN_one_branch_GiB":factor_ffn_bytes/g,
                              "FFN_two_branches_GiB":branches*factor_ffn_bytes/g,
                              "FFN_plus_low_attention_two_branches_GiB":branches*(factor_ffn_bytes+attention_bytes)/g,
                              "optional_P64_input_sidecar_two_branches_GiB":branches*P_input_sidecar/g,
                              "linear_path_full_schedule_cost":rows})
    single_window=[]
    for K in (1,3,7,9,14,24):
        single_window.append({"hits_K":K,"strict_rank_bound":exact(Fraction(K*d-modes,2*K+1))})
    result={
        "status":"CPU_EXACT_STATIC_BUDGET_AND_NATIVE_SCHEDULE_RECOMPUTATION",
        "no_model_execution":True,"new_GPU_jobs":0,"latency_measurements":0,
        "scope":"Conditional migration of current P64/selected mechanism to historical original40 geometry; quality and latency remain unmeasured in this binding.",
        "shape":{"N":N,"d":d,"m":m,"selected_FFN_k":k,"heads":heads,"head_dim":dh,
                 "layers":layers,"P":probes,"modes":modes,"text_keys_in_dense_ledger":text_keys,
                 "scheduler_steps":steps,"CFG_branches":branches,"denoiser_branch_calls":steps*branches,
                 "sites_per_module":steps*branches*layers,"frames":81,"spatial_pixels":[832,464],
                 "patch_grid":[21,52,29]},
        "native40_schedule":{"source_sigma_max_f32":sigma_max,"shift":5.0,"boundary":0.9,
                             "timesteps":timesteps,"sigmas_including_terminal":sigmas,"experts":experts,
                             "historical_anchor10_global_steps":[0,10,15,20,30],
                             "window_table_uses_expert_local_anchor_grid":True},
        "dense_listed_GEMMs_FLOPs_per_site":terms,
        "dense_listed_GEMMs_all_branches_layers_FLOPs":steps*branches*layers*dense_major,
        "FFN_hit_three_terms_FLOPs_per_site":{"A0":ffn_A0,"selected_W1_W2":ffn_selected,"native_P64":ffn_teacher},
        "FFN_hit_three_terms_fraction":exact(Fraction(ffn_hit_listed,ffn_dense)),
        "P64_attention_query_fraction":exact(Fraction(probes,N)),
        "window_cases":cases,"one_anchor_K_hit_rank_bounds":single_window,
        "capacity":{"FFN_one_branch_GiB":ffn_bytes/g,"FFN_two_branches_GiB":branches*ffn_bytes/g,
                    "low_attention_one_branch_GiB":attention_bytes/g,
                    "low_attention_two_branches_GiB":branches*attention_bytes/g,
                    "combined_low_stage_two_branches_GiB":branches*(ffn_bytes+attention_bytes)/g,
                    "historical_simple_FP32_C_two_branches_GiB":4*layers*N*d*branches/g,
                    "scope":"Persistent payload for one active expert, all 40 layers. Excludes weights, routes, workspaces, allocator padding and solver state. Branch states coexist; expert slots can be reused at the switch.",
                    "factor_candidates":factor_states},
        "CFG_at_same_latent":{"guidance":3.5,"conditional_error_coefficient":3.5,
                              "unconditional_error_coefficient":-2.5,
                              "mean_error_coefficient":1.0,"difference_error_coefficient":3.0,
                              "equal_branch_norm_worst_case_factor":6.0,
                              "scope":"Exact noise-combination algebra at a common latent; trajectory response additionally follows native UniPC history."},
        "formula_notes":{
            "attention_core":"A/40 + (H+A_low)/40 * selected_keys/N + H/40 * P/N; replace A_low by live A_low if zero-reader cache builds are omitted.",
            "FFN_main":"A/40 + H/40 * [d/(2m)+k/m+P/N]; modes/features/GLS GEMMs are excluded explicitly.",
            "factor":"old=2Nd*H*d; new=2Nd*((A_live+2H)*r + A_live*modes). Strict arithmetic gain iff r<(H*d-A_live*modes)/(A_live+2H).",
            "traffic":"Logical persistent-state writes/reads; not additional bus traffic, not PCIe measurements, not a memory-bandwidth latency model.",
            "liveness":"A native anchor with zero subsequent same-expert hits does not require the accelerated method's cache construction. This removes cache work only; the native model call remains."}}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"output":str(args.output),"schedule_matches_historical":timesteps==historical,
                      "combined_two_branch_cache_GiB":result["capacity"]["combined_low_stage_two_branches_GiB"],
                      "window_counts":[{"window":c["label"],**c["counts_scheduler_steps"],
                                        "factor_rank_bound_live":c["factor_rank_break_even_strict_live"]["float"]}
                                       for c in cases]},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
