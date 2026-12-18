# Protected-query joint refinement on H3

This opt-in extension targets FFNDS 3a691068fc59edb4845d8901397cdff129241755.
Use the existing H3 environment and `configs/h3_author_compare/protected_joint_triton.json`.
Keep the old configuration and output root for the unchanged control. Each experiment
needs a fresh output root. The public CLI still enforces its same-contract Dense
prerequisite. The school adapter uses its existing private single-GPU placement
and a separately verified historical Dense reference. Its hook is installed after
the call to `joint_runtime.attach`. No input, upstream implementation, model,
receipt or media is part of this patch. See the [A100 results and limitations](../../evidence/H3_PROTECTED_JOINT.md).

## Experiment and estimand

1. Run the full Functional estimator, modal guards, native finalist and whole-block
   checks first. Retain the frozen sparse execution cache and adaptive refresh.
   The resulting mask is the zero action for the additional P1 experiment.
   Ordered coordinate descent over the small menu is a controlled comparison.
   It does not reproduce the much larger original Functional search.
2. Defer warmup refinement to the successor block's post-hook. The next frozen
   mask then exists. At refresh, refine before actual sparse execution. Never
   invoke the author's route tracker or the offload parent during shadow work.
   Use non-adjacent calibrated layers whose successors keep the recorded routes.
3. Try the previous actor blocks first, then other nonprotected conditioning blocks.
   Use four disjoint blocks with a common head when eligible. For each group,
   choose the first eligible configured head and three mass-boundary exchanges
   with unchanged valid-token counts, tile count, diagonal and protected support.
   Require both FP32 and native-logit modality guards. Head outputs of every
   other head remain at their full background values. If fewer groups qualify,
   record a skip and preserve the Functional decision.
4. Select separate target audio and target video positions at fixed intervals.
   Exclude the previous per-window Functional train and held-out IDs. The three
   interleaved splits contain 8 positions per role each. The teacher restores
   all keys for all heads in the four actor blocks, preserving the background
   and successor mask. Minimize the mean of the two role-relative squared
   errors after the successor FFN. The confirm panel accepts or rejects a
   package. Only the audit panel is held out from both decisions. Different
   rows in one video are correlated observations.
5. Compute scaled Z/U for the fixed background and the four states of each
   group with the actual per-reader and per-head next mask. Score the Cartesian
   product in batches of 16. Inspect mass and current-layer error rules, a
   single ordered sweep, descent to a one-group local minimum, best moves on
   up to two groups until convergence and the exhaustive optimum. Evaluation
   counts are unique table accesses in a replay of each search. Shared GPU
   evaluation time must not be multiplied by those counts.
6. Replay full-shape coordinate, pair and exhaustive winners with the deployment
   Triton kernel, deduplicating identical packages. Require identical protected
   queries and reader states entering the successor, strict train improvement,
   nonincreasing confirm error and exact integer cost before committing the
   exhaustive winner. Other winners remain diagnostics. The original probe
   schedule covers the original actor set. Check coverage when the menu uses
   additional conditioning blocks. All per-window tables expire after use.
7. P2 shares the modulation and changed-head projections across candidate
   groups. The cache is local to a single layer, context and window, keyed by
   actual AdaLN index and head. Score its parallel table for rank and decision
   diagnostics only. The native table supplies the proposed action.

## Independent replay

The online table uses native QK followed by FP32 Z/U. Its optimum is specific
to this arithmetic. A deployment-only reference is generated for stored windows
by loading just two blocks of the pinned checkpoint. Set `H3_CONFIG`,
`H3_MODEL_PATH` and `H3_UPSTREAM_DIR` in the same authorized environment.

```bash
python -m tools.h3_author_compare.joint_replay \
  --prefix "$RUN/$CASE/seed_000000/$PLACEMENT/joint/s5-l24" \
           "$RUN/$CASE/seed_000000/$PLACEMENT/joint/s5-l36" \
  --output "$RUN/replay"
```

Set RUN, CASE and PLACEMENT to the output root, case name and placement used
for generation. Give snapshot prefixes without the .pt or .json extension. Each needs both
files from the same completed window. Keep snapshots private. Each state
index is generated at full shape with all groups at that state. Row locality
allows the resulting group K/V to be assembled in 256 combinations. Replay
the original deployment kernel at all reader query blocks, skipping unused
query blocks, then execute the full sequence-shaped output projection and FFN.
Verify direct full two-block results on the unique finalists and compare
the saved online baseline and finalists. A second table uses FP32 QK.
The timing experiment rotates three methods over six measured repetitions,
including cold construction within each sweep after one warmup. It includes
fallback work and excludes next K/V, kernel and reader evaluation costs.

## Validation

```bash
python -m unittest discover -s tests -p 'test_h3*.py'
H3_TEST_TRITON=1 python -m unittest discover -s tests -p 'test_h3_triton_kernel.py'
```

Use `joint_analysis.summarize` on each joint window JSON for flat diagnostics.
Gains are baseline minus candidate error. Search gaps are excess loss over
the minimum of the same table. A witness relative to identity can coexist
with improvements from unrelated individual swaps. A strict local trap
requires every single neighbor to be worse, with a better combination
elsewhere. Neither implies an improvement in generated media.

This is an equal-pair, small-menu experiment. It does not perform net pruning,
M6 evaluation, a native suffix velocity audit, or a low-rank hybrid deployment.
