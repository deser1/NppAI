# Argument binding diversity intervention

This follows the retained neutral-name experiment, not a production model fix.
No decoder, released model, plugin routing or release asset is changed.

## Historical failure audit

`scripts/audit_binding_failures.py` checks the retained archive/report/output hashes
and categorizes all 60 changed-argument views per arm without executing or
rewriting generated source. For the position-jitter arm, all 60 failed functional
validation: 33 return a builtin callable, 15 reference unbound names, seven lack
a value return, four have syntax errors and one has another output failure.
These are exclusive syntactic categories, not proof of a unique neural cause.
The report is in `docs/evidence/binding-diversity-v1/failure-audit.json`.

## Frozen intervention

`evaluation/binding-diversity-v1.json` fixes the seed, budget and TRAIN bank.
Both arms start independently from the permanent released factorial checkpoint
SHA-256 `f8ef88dccbbd3280c21e5acd51c41c6744e6ba597aa63686f3f43fd96beac229`.
Both use 1024 AdamW updates (lr .0003, betas .9/.999, eps 1e-8, weight decay .01),
batch eight, norm clip one and per-example completion loss including EOS.
Each draw contains two original records, two factorial records and four body
records, with matched family/name/wording draws and leading shifts 0/8/16.

- `jitter_control`: original neutral TRAIN argument names.
- `diverse_arguments`: 16 predeclared argument-name pairs, consistently renamed
  only in authored TRAIN prompts/targets. Comprehension/local variable capture
  is checked by AST round-trip tests. Historical development identifiers are
  excluded. Cases and operation bodies are otherwise unchanged.

This changes diversity and byte lengths together; it does not isolate a unique
mechanism. The historical 120-row development grid, earlier 24-row development
set and 40-task released evaluation never become optimizer targets. The original
96 and factorial 532 TRAIN records remain replay data. New aliases are generated
only from reviewed TRAIN programs, never from failed model outputs.

## Measurement and gate

Both candidates are exported and hashed before any readout. The unchanged
production profile (`prompt_bytes=256`, `python_functions=True`) reads source,
control and intervention. All 120 exposed development rows, 12 training probes,
96 original replies and 22 factorial probes are retained. The primary metric is
the existing 24 both-new identifier rows. No independent accuracy is claimed.

Eligibility requires >=12/24 functional passes, strict improvement over both
source and control, every source original exact hit retained, and every source
factorial functional hit retained. Passing only permits a later fresh evaluation;
**promotion is always false**. No production decoder rewrite or algorithm lookup.

Docker validates unique authored TRAIN/reference controls and negative controls
before actual candidate testing. Generated code is never executed on the host.
Without Docker, all functional statuses remain null and the decision is
`not_measured`, even if exact outputs look improved. The audit reconstructs
metrics and decisions from raw responses and checks source, code, schedule,
trace and candidate identities.

## Reproduce

Install Python 3.12, `torch==2.5.1+cpu`, `numpy==2.3.5` and Pydantic 2.
Download the permanent model-factorial-v1 checkpoint as `source.nppai`.
Use a new output directory; training refuses to overwrite frozen candidates.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/binding_diversity_training.py \
  --phase train --source source.nppai --output measured
python scripts/binding_diversity_training.py --phase measure \
  --source source.nppai --output measured --image "$NPPAI_VALIDATION_IMAGE"
python scripts/binding_diversity_training.py --phase audit \
  --source source.nppai --output measured
```

The image must be an immutable local trusted Python 3.12 Docker image ID.
The dedicated GitHub workflow performs real Docker checks and retains candidates
as expiring research artifacts. Model binaries are not committed to git.
