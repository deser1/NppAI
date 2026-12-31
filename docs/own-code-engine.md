# NppAI own multilingual code engine v1

This is an experimental **own model trained from random initialization**, not
Ollama, a hosted model, a foreign checkpoint, a distilled teacher, or a program
lookup table. PyTorch supplies tensor/autograd operations. No pretrained weights
or outside code dataset is used in this pilot.

## Architecture and runtime

`own_code_engine.py` implements 2 causal Transformer layers, dimension 64,
four attention heads, rotary Q/K position encoding, RMSNorm and SwiGLU (hidden
192). Context capacity is 1024 tokens. The tokenizer maps every UTF-8 byte and
three distinct PAD/BOS/EOS tokens: vocabulary 259. Unlike the older dense model,
no learned absolute-position table or fixed 256-byte prompt boundary is used.
UTF-8 can represent source text of any programming language; **that does not
establish learned competence in any language**.

Greedy generation uses model logits only, never authored answers, test results,
training data or a task-to-program fallback. Requests that exceed context fail
explicitly. An empty answer, invalid UTF-8, or exhaustion of the output budget
without EOS is an error, not a successful completed program. This does not make
EOS-terminated code semantically correct. Existing review/testing rules remain.

The `.nppaicode` ZIP contains architecture metadata, a SHA-256-bound state dict
and training provenance. It loads using `torch.load(weights_only=True)` and
strict state/finite-value checks. It is an own format distinct from `.nppai`;
the legacy native C++ loader cannot load it. The new engine runs in the own
Python service, locally on CPU. Existing `.nppai` loading remains available.

## Authored training pilot and limits

The initial bank has **768** authored TRAIN records: four integer operations
(sum, subtraction, multiplication, maximum), three languages (Python,
JavaScript, C++), four neutral function names, eight argument pairs and two
English/Polish descriptions. Formatting includes readable indentation/newlines.
The 48-row exposed development bank changes names/arguments. All views reuse
the four operations and are correlated, not an independent programming benchmark.

The fixed recipe is seed 131, 2048 updates, batch 16, AdamW, completion-only
per-example loss including EOS, gradient norm clip 1, 32-step warmup to .001
then cosine decay to .0001. No reference or task is silently truncated.
The model is frozen/exported before readout; no early stopping, checkpoint
selection or repair based on development answers. Old evaluation sets are not
optimizer targets. This experiment does not replace old released weights.

Functional measurement runs actual emitted programs inside a local Docker image
with Python, Node and g++. Host expected results are never sent to the candidate.
Reference/negative controls precede candidate execution. Containers have no
network, mounts, host credentials or root access; resources and time are bounded.
A container is a restricted execution boundary, not a formal escape proof.
The first validator supports only two bounded integer arguments and integer
returns. Other types, libraries, whole applications, Java/C#/Rust/etc. require
additional reviewed training and validator profiles. No universal-code claim.

## Train and inspect

```bash
python -m pip install -r requirements-code-engine.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/train_own_code_engine.py \
  --phase train --output models/own-code-v1
python scripts/train_own_code_engine.py --phase measure --output models/own-code-v1
```

Without `--image`, all functional statuses remain null. For functional readout:

```bash
docker build -t nppai-code-validator -f docker/own-code-validator.Dockerfile .
image_id=$(docker image inspect nppai-code-validator --format '{{.Id}}')
python scripts/train_own_code_engine.py --phase measure \
  --output models/own-code-v1 --image "$image_id"
```

## Generate directly in all three measured languages

Use the standalone CLI to receive source code without the Python-only editor
validation restriction. The command prints source only; it never executes it:

```powershell
py -3.12 scripts/generate_own_code.py --model candidate.nppaicode --language javascript --restore-identifiers --prompt "Implement sum_two(a, b). Return the sum of the two integers."
```

Choose `python`, `javascript` or `cpp`. The same pipeline supports the own
neural model and optional explicit identifier assistance. A passing integer
example is not evidence that an arbitrary application will be correct.

## Use the frozen own engine with the plugin

Install the inference service plus `requirements-code-engine.txt`, then use a
trained `.nppaicode` file. Do not pass the older factorial decoder flags.

```powershell
py -3.12 scripts/start_nppai.py --model "C:\Models\candidate.nppaicode" --notepad "C:\Program Files\Notepad++\notepad++.exe"
```

This selects the own local Python engine; the plugin's `online` routing label
means loopback HTTP, not an outside model. The launcher checks health and starts
a fresh editor process with a private session configuration. For Python, use an empty UTF-8 `.py` document. JS/C++ generation in the current plugin panel is blocked by its Python-only preflight; use the standalone CLI above for those languages. An engine-level example request:

```text
@language javascript
Implement fn_e(m, n). Return the sum of the two integers.
```

Use `python`, `javascript` or `cpp`; unknown explicit languages are rejected.
Omitting the marker defaults to Python. Existing plugin Apply/test integration
currently validates Python only. JS/C++ results require the experimental Docker
validator; they are not validated GUI Apply support. Windows GUI behavior of the
new checkpoint must be checked separately. Do not describe a training probe or
successful fixture test as independent real-model accuracy.

## Optional explicit signature assistance

The raw model learns the inspected TRAIN programs but returns familiar names
on the changed-identifier views. The default raw backend remains available.
With `--restore-identifiers`, the own application explicitly normalizes a unique
two-argument requested signature to `fn_a(a, b)` before inference, then restores
the caller's function and parameter names in the model-generated code.
It does not choose an operation, supply an algorithm, read reference answers or
execute a program. No new weights or third-party model is used.

This is **application/compiler assistance, not learned identifier copying**.
The normalized views map to familiar TRAIN prompts, so a successful readout is
not independent generalization or proof of arbitrary-program capability. Raw,
restoration-only and normalized readouts are retained separately in CI. The
first local normalized readout matches 16/16 references per language; functional
results require actual Docker execution, not a string comparison.

Unbound source names, capture, ambiguous signatures, unsupported/nested scopes,
nonempty context/prefill and ambiguous natural-language identifier references
are rejected rather than silently rewritten. The profile is intended for simple
empty-buffer two-argument functions. The health endpoint reports identifier
assistance explicitly. An earlier restoration-only readout reached 12/16 Python
and 16/16 JavaScript/C++; its four Python failures remain in the raw evidence.
