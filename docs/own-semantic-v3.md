# Own semantic grounding v3

This research experiment continues NppAI's own v2 weights. There are no foreign
models or weights and no reference-code renderer in inference. The current
runtime remains unchanged until measured quality justifies a later integration.

The 64-channel, four-head model is widened to 96 channels and six heads with the
same 16-channel head dimension. Old paths are copied; inactive channels can learn.
RMS averaging compensation is approximate because epsilon stays unchanged. A
TRAIN-only logit guard rejects initial maximum differences above .001 or changed
first-completion choices. This guard is not a functional correctness result.

Two arms use identical initialization, positive-example schedule and 2048 updates.
Both learn from new English/Polish descriptions and prior replay examples. The
contrastive arm additionally penalizes preferring a program with one wrong
primitive operation. It processes four extra sequences per update, so this is
an equal-update comparison, **not an equal-compute comparison**.

The authored curriculum contains 576 single-function and 576 composition TRAIN
views. New readout contains 72 single-function and 24 composition wording views.
All four v2 held-out ordered graphs stay out of both positive and negative
training examples. These graphs have already been exposed in v2 evaluation;
this is development, not an independent arbitrary-program benchmark.

Before either readout, both checkpoints are frozen. Three arms (own v2 baseline,
control, contrastive) generate all 360 cases. Prior successful cases must all be
retained. Thresholds remain 54/72 prior single tasks, 12/24 in each prior
composition group, plus 54/72 new single tasks, 18/24 new composition tasks and
9/12 bidirectional composition pairs. Composition gates require working code
and three-function structure. The structural checker detects declarations/calls,
not full dataflow equivalence. Functional execution occurs only inside the
restricted Docker validator, with positive references and constant-zero negative
controls. No model-generated program is executed on the training host.

No checkpoint is automatically promoted, even after passing these gates. A fresh
independent evaluation would still be needed. Passing does not establish support
for arbitrary programs or all programming languages; the measured languages
remain Python, JavaScript and C++ with bounded integer-function tasks.

Run the `Own semantic grounding v3` workflow, or use:

```sh
python -m unittest discover -s tests -p test_own_semantics_v3.py -v
python scripts/train_own_semantics.py --phase train --source SOURCE.nppaicode --output measured/control --arm control
python scripts/train_own_semantics.py --phase train --source SOURCE.nppaicode --output measured/contrastive --arm contrastive
# IMAGE must be the immutable sha256 ID of docker/own-code-validator.Dockerfile.
python scripts/train_own_semantics.py --phase measure --source SOURCE.nppaicode --output measured --image "$IMAGE"
```

Source checkpoint SHA256:
`c396d638e7727db054240cd831ff31eeeaf4a27aa67633b5c309b09a42970b39`.
The workflow recovers it from run 52989410869, then verifies this hash. Artifacts
expire, so a missing baseline fails explicitly instead of substituting weights.
