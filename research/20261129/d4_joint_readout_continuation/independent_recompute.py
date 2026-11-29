"""Independent arithmetic from the three published D4 evidence JSON files."""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean


def recompute(source):
    quality = json.loads((source / "D4_VBENCH_VERIFIED.json").read_text())["scores"]
    diagnostics = json.loads((source / "D4_VIDEO_AND_LATENT.json").read_text())
    generation = json.loads((source / "D4_GENERATION_VERIFIED.json").read_text())
    reference = "d4_frozen_reference"
    arms = [reference, "d4_c64_sidecar", "d4_c64_decoded",
            "d4_c128i8_sidecar", "d4_c128i8_decoded"]
    sources = list(diagnostics[reference])
    pairs = {"P_C64": [(2, 1), (1, -1)], "P_INT8": [(4, 1), (3, -1)],
             "codec_sidecar": [(3, 1), (1, -1)], "codec_decoded": [(4, 1), (2, -1)],
             "norm_DID": [(4, 1), (3, -1), (2, -1), (1, 1)]}

    def contrasts(values, scale=1.):
        result = {}
        for name, terms in pairs.items():
            x = {s: scale * sum(sign * values[arms[i]][s] for i, sign in terms)
                 for s in sources}
            row = {"mean": fmean(x.values()), "by_source": x,
                   "positive": sum(v > 0 for v in x.values()),
                   "negative": sum(v < 0 for v in x.values())}
            if len(terms) == 2:
                baseline = values[arms[terms[1][0]]]
                row["relative_change_percent"] = 100 * fmean(x.values()) / scale / fmean(baseline.values())
            result[name] = row
        return result

    qout = {}
    for metric, table in quality.items():
        values = {a: table[a]["sources"] for a in arms}
        assert all(set(values[a]) == set(sources) for a in arms)
        qout[metric] = {
            "means": {a: fmean(values[a].values()) for a in arms},
            "max_published_aggregate_error": max(abs(fmean(values[a].values()) - table[a]["score"])
                                                for a in arms),
            "delta_reference_pp": {a: 100 * fmean(values[a][s] - values[reference][s] for s in sources)
                                   for a in arms[1:]},
            "contrasts_pp": contrasts(values, 100),
        }
    dout = {}
    for metric in diagnostics[reference][sources[0]]:
        values = {a: {s: diagnostics[a][s][metric] for s in sources} for a in arms}
        dout[metric] = {"means": {a: fmean(values[a].values()) for a in arms},
                        "contrasts": contrasts(values)}
    hashes = []
    for codec in ("c64", "c128i8"):
        for s in sources:
            first = generation[f"d4_{codec}_sidecar"]["clips"][s]["code_sha256"]
            second = generation[f"d4_{codec}_decoded"]["clips"][s]["code_sha256"]
            hashes.append({"codec": codec, "source": s, "equal": first == second, "layers": len(first)})
    n, h, d, layers, rank, a, p = 31668, 40, 128, 40, 64, 31, 64
    code = n * h * rank * 2 * layers
    scales = h * math.ceil(n / 128) * d * 4 * layers
    basis = h * d * rank * 2 * layers
    afield = n * h * a * 2 * layers
    rho = n * h * 4 * layers
    return {
        "scope": "Five reused dev sources, one seed; descriptive source-equal arithmetic",
        "source_count": len(sources), "sources": sources,
        "quality_cells": len(quality) * len(arms) * len(sources),
        "diagnostic_video_records": len(arms) * len(sources),
        "quality": qout, "diagnostics": dout, "code_pairs": hashes,
        "shape_derived_memory": {
            "C128_BF16_bytes": n * h * d * 2 * layers,
            "main_code_bytes": code, "INT8_scales_bytes": scales,
            "C64_basis_bytes": basis, "A31_bytes": afield, "rho_bytes": rho,
            "exact_P_sidecar_bytes": h * p * d * 2 * layers,
            "C64_decoded_GiB": (code + basis + afield + rho) / 2**30,
            "INT8_decoded_GiB": (code + scales + afield + rho) / 2**30,
            "INT8_minus_C64_GiB": (scales - basis) / 2**30,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(recompute(args.source), indent=2) + "\n")
