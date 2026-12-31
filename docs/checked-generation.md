# Own generation checked against your tests

`generate_checked_code.py` uses the own neural checkpoint and prints source only
after the generated program passes your supplied cases inside the existing local
Docker validator. A test failure returns exit code 3 with empty standard output.
A model, configuration or validation-infrastructure error returns code 2.
The ordinary generation command remains available.

This first profile accepts Python, JavaScript and C++, a named function with two
integer arguments (each between -10000 and 10000), and an integer return value.
Supply 1–100 cases in a UTF-8 JSON file, for example:

```json
{"function":"process","cases":[{"args":[2,3],"expected":5},{"args":[-4,7],"expected":3}]}
```

Install `requirements-code-engine.txt`, build the local image from
`docker/own-code-validator.Dockerfile`, and use its immutable image ID:

```sh
docker build -t nppai-code-validator -f docker/own-code-validator.Dockerfile .
IMAGE=$(docker image inspect nppai-code-validator --format '{{.Id}}')
python scripts/generate_checked_code.py --model path/to/own-checkpoint.nppaicode --language python --prompt 'Implement process(a, b). Add the two arguments.' --cases cases.json --image "$IMAGE"
```

There is no repair model, answer lookup or automatic reference substitution. If
the neural answer is wrong, this command rejects it. A pass establishes only the
supplied finite tests; untested inputs and requirements can still be wrong. The
Docker validator has no network or host mounts and applies the same bounded
resources used in the model evaluation. Windows requires a compatible local
Docker engine; this is a Python CLI, not a native Notepad++ GUI integration.
