# H3 protected functional routing: complete runtime path

## Frozen research object

The control is the authorized author's M5, with original H3 geometry, modality
rows/columns, diagonal, source tags, positions and BF16 model. The public branch
stores only the new adapter and tests. The exact author-first and coverage
recipes are unchanged. All comparisons use a new output root.

## Executable mechanism

The full recipe enables the following path in the actual processor, not only in
standalone math tests:

1. Dense warmup records original M5. Each legal action exchanges equal-sized
   key tiles of a non-protected query block/head. Preserve original protected
   rows, columns and diagonal tiles; valid-token pair counts do not change.
2. Construct PSD key covariance factors and residual trace on original
   post-RoPE keys. Evaluate log-mass intervals using directional variance,
   radius and the common softmax denominator. Prune ineligible boundary atoms
   before pairing; refine using actual FP32 logits and fall back if the numeric
   interval guard fails. The full actor-row logits are still computed for
   candidate Z/U and modality constraints. No QK saving is claimed for this
   particular screening stage.
3. Separate source group competition from within-source content. Constrain
   dense-vs-candidate source-share KL relative to the current route and refuse
   newly lost groups by identity, not count (explicit floor 1e-12 for numerical
   diagnostic). Cache block/source masses so a swap changes only two source
   sums. Original
   protected edges remain hard constraints. Recheck the modal constraint using
   native logits on shortlisted finalists.
4. Build current-head candidate outputs from a fixed complement and finite
   original key-block Z/U atoms. Preserve direction and shared denominator.
   Construct the candidate residual family through the original WO slice and
   Ada gate. Use measured action rank and span error to decide whether the
   RMS/Ada/SwiGLU projection-basis reuse pays off. The original down projection
   remains. Native weight projections and FP32 coefficients limit memory; this
   stage is an estimator, not bitwise BF16 equivalence. If rank/cost gates fail,
   use the original row block for each candidate instead.
5. Keep protected next-layer query rows fixed. Compute their complement Z/U
   once per window as a positive partition table (fixed background plus
   disjoint actor blocks). Each actor complement merges cached contributions;
   accepted actions update only their actor term. For each actor candidate project its actual next K/V
   at the original position and combine its contribution with that complement.
   Feed the joint readout through the next original output projection, residual,
   norm and FFN. Score only training readers, with equal weighting by modality.
   Search coordinate by coordinate on the current joint background rather
   than sum separate scalar losses.
6. Recompute shortlisted finalists with the native author probability cast,
   actual full-key reading and original blocks. Include observed numerical
   replay margin. Before committing, recompute the entire selected layer and
   next reader objective; reject if the native objective worsens. Holdout
   readers never select actions. Candidate screening is approximate; it is not
   a proof of globally optimal support.
7. For later calls, sample fixed original query rows on the calibrated
   coordinates. Recompute logits at the configured cadence. Use the
   logit-span mass bound and measured exact sampled mass, and monitor modal
   competition. Failed coverage or modal drift triggers a new equal-budget
   functional calibration BEFORE that sparse read. Periodic rechecks cover
   functional drift that attention mass alone cannot detect. Limit refresh
   count. No full-layer certificate is inferred from sampled rows. Frozen
   M5 tile budgets remain identical throughout.

## Running

Use the existing external environment and cluster matrix workflow in
[EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md). Select a new output root and one
of these configs with H3_CONFIG:

| recipe | method and backend |
|---|---|
| `author_first.json` | original exact one-window mechanism reference |
| `coverage_compare.json` | original exact larger coverage reference |
| `full_functional_pilot.json` | integrated estimator/refresh, small scope, original masked backend |
| `full_functional.json` | integrated estimator/refresh, three windows, original masked backend |
| `full_functional_gather.json` | same full method, gather selected keys before native softmax/PV |
| `full_functional_flex.json` | same full method, CUDA FlexAttention tile skipping |
| `full_functional_triton.json` | same full method, dedicated original-row CSR Triton kernel and route cache |

The masked recipes isolate selection quality from kernel changes. Both sparse
arms share the chosen sparse backend in gather/flex/triton recipes; the dense arm
stays the original reference. Gather skips absent tiles but many small
launches can be slower. Flex uses original block membership, pads ragged tiles
to 64, excludes padding keys, then scatters real outputs back to original
positions. Its numerical contract differs from per-element BF16 probability
casting. Treat compile time, padding, packing and actual request time as part
of the measured cost. GPU kernel compatibility and acceleration require
CUDA testing, not extrapolation from logical density.

## Tests and evidence

`python -B -m unittest discover -s tests -v` covers existing checks and
new interval, finite-action Z/U, modality, rank reuse, gather, integrated
calibration and refresh fixtures. Set H3_TEST_FLEX=1 on CUDA to exercise the
optional fused kernel smoke test. Use the original pinned-H3 check and full
three-arm generation for model validation. The new CPU and FP16 Triton-interpreter checks and offline SM80 compilation are
recorded in [KERNEL_VALIDATION.json](../../research/h3_author_compare/KERNEL_VALIDATION.json).
Real GPU execution and full H3 weights were unavailable. See
[KERNEL_BASELINE.md](KERNEL_BASELINE.md) for the distinct numerical contracts,
operator timings, route-cache semantics and A100 launch commands.
The receipts separately report candidate estimates, native finalists, modal
rejections, partition builds, measured action rank/span/cost, refresh probes,
calibration time, token-pair invariants and sparse backend invocation count.
