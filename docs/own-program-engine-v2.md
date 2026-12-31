# Own NppAI program composition v2

This fixed continuation expands the own model beyond four scalar operations.
No external model, teacher checkpoint or runtime program renderer is used.
New-program scores are measured on **raw neural output**, without signature
normalization or identifier restoration. The existing v1 interface remains.

## Authored training data

`scripts/own_program_data.py` is TRAIN/evaluation tooling, never an inference
import. It authors 12 new two-integer algorithm families: minimum, absolute
difference, comparison, clamp, positive-part sum, integer average, inclusive
range sum, factorial, integer power, Euclidean gcd, decimal digit sum and even
range counting. Each has explicit integer preconditions and reviewed reference
programs in Python, JavaScript and C++.

The second bank composes two known primitive operations into three functions:
`first_step`, `second_step` and `process`. The public entry is
`process(a,b) = second_step(first_step(a,b),b)`. Twelve ordered operation pairs
are TRAIN; four pairs are withheld completely: add→multiply, subtract→maximum,
multiply→add, maximum→subtract. Tests verify graph disjointness and different
observed input/output semantics, not just renamed examples.

There are 216 single-program and 216 composition TRAIN views; whitespace and
English/Polish wording views are correlated. The old 768-row v1 TRAIN bank is
replayed. Do not equate view counts with independent programming problems.
The 72 single-program development views change wording. The 24 primary
composition views change the operation graph with familiar wording; another
24 also change wording. All development is declared/exposed, not an independent
benchmark. Generation receives no reference source or expected values.

The entry/helper names are fixed by the public task contract. This isolates
control-flow/composition learning; it does not demonstrate arbitrary identifier
copying. These are small function modules, not arbitrary multi-file applications.

## Frozen recipe and retention

Initialization is the own v1 checkpoint SHA-256
`a018c62a5555fa2826a2e7b41b8254efb054864ea9aa8f1f56f82029656c8439`.
The protocol in `evaluation/own-program-v2.json` fixes seed 211, 3072 AdamW
updates, batch 12 (four old, four single, four composition records), per-example
completion loss including EOS, norm clip one, 32-step warmup to .0003 and cosine
decay to .00003. The existing architecture is unchanged. No seed search,
early stopping or checkpoint selection from development results occurs.

Every source/data/schedule/trace/checkpoint identity is bound before readout.
The source file and in-memory model weights must remain unchanged during
measurement. Unavailable Docker means null functional results, not successes.
Controls use unique authored references and constant-zero negative programs.
Candidate source is executed only inside restricted local Docker containers.

Compare the unchanged v1 source and the candidate. Eligibility requires at least
54/72 new single-program functional passes, 12/24 in each composition development
group, strict improvement over the source, and retention of every successful
v1 canonical and assisted case. Additionally, `audit_program_structure.py`
requires actual declarations of all three functions and real helper calls, not
an inline one-function substitute or comments. The final gate is the conjunction
of functional/retention and three-function gates. **Promotion is always false**.
A passed development gate only permits a later separately authored fresh suite.

This continuation changes both data and training budget versus the unchanged
source; there is no matched replay-only optimizer control and no unique causal
or architecture-superiority claim. No percentage of “total AI potential” is defined.

## Reproduce

The prior checkpoint is retained in the user's v1 package. The workflow currently
recovers the exact pinned original Actions artifact; it expires on 31 March 2027.
If absent, restore the exact saved checkpoint rather than silently substituting
another model. Local CLI accepts that permanent personal copy as `--source`.

```bash
python scripts/train_own_program_engine.py --phase train \
  --source source.nppaicode --output measured
python scripts/train_own_program_engine.py --phase measure \
  --source source.nppaicode --output measured --image "$NPPAI_VALIDATION_IMAGE"
python scripts/train_own_program_engine.py --phase audit \
  --source source.nppaicode --output measured
python scripts/audit_program_structure.py --output measured
```

The trusted validator image is built from `docker/own-code-validator.Dockerfile`
and supplied as an immutable local image ID. Without Docker, only raw/exact
readout can be inspected. All failures and previous v1 results remain visible.
For raw multi-function generation, do not enable `--restore-identifiers`;
that v1 helper intentionally supports only single-return functions. The CLI
now allows the existing full 512-byte output budget by default.

The v1 source has not learned this new `process`/three-function interface; source
failures can reflect interface naming as well as logic. The structure checker
is syntactic, not an execution/data-flow proof. Actual finite-case execution is
reported separately. Neither comparison is a claim of universal correctness.
