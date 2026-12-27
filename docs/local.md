---
description: Install and run JevAlt GGUF models on a local CPU, configure memory use, call the Jev-compatible server and secure exposed endpoints.
lastmod: 2026-12-25
---

# Run it locally

The Q4_K_M builds run on a CPU and fit in 4 GB of RAM: each released model peaked at 3.03 to 3.04 GB with a 4k context in a fresh process. Nothing leaves your machine.

```bash
pip install "jevalt[serve,gguf] @ git+https://github.com/mertkayacs/jevalt"
```

```bash
jevalt serve --model eschatialabs/Deem-4B-GGUF --file Deem-4B-Q4_K_M.gguf --ctx 4096
```

`jevalt serve` downloads the file once, loads it with llama.cpp and listens on `http://127.0.0.1:8000`. The published memory figures were measured with `--ctx 4096`. Without the flag, the CLI keeps its default of 8192 tokens. Use `--model eschatialabs/Karar-4B-GGUF --file Karar-4B-Q4_K_M.gguf --ctx 4096` for Turkish or `--model eschatialabs/Wahler-4B-GGUF --file Wahler-4B-Q4_K_M.gguf --ctx 4096` for German.

Pass `--revision` with a branch, tag or commit to pin the model and its `calibration.json`:

```bash
jevalt serve --model eschatialabs/Deem-4B-GGUF --file Deem-4B-Q4_K_M.gguf --revision <commit>
```

`--file` also takes a path to a GGUF file you already have. A local file does not say which repo it came from, so pass the matching temperatures yourself with `--calibration`, or name the repo with `--model` to download its `calibration.json`:

```bash
jevalt serve --file ./Karar-4B-Q4_K_M.gguf --calibration ./calibration.json
jevalt serve --file ./Karar-4B-Q4_K_M.gguf --model eschatialabs/Karar-4B-GGUF
```

With neither option, the model runs uncalibrated and `jevalt` says so on stderr.

Responses report a model name taken from the file or repo name. Pass `--model-name` to report a name of your own:

```bash
jevalt serve --file ./Karar-4B-Q4_K_M.gguf --calibration ./calibration.json --model-name support-router
```

## Use it from your code

With TypeSafe's SDK, change the base URL:

```python
from typesafe_sdk import TypeSafeClient, Choice, Noul

client = TypeSafeClient(api_key="local", base_url="http://127.0.0.1:8000")
result = client.system_one(
    "I was charged twice. Please fix this today.",
    {"team": Choice(instructions="Which team?", criteria={"billing": "Payments", "technical": "Bugs"}),
     "urgent": Noul(instructions="Is it urgent?")},
)
```

With plain HTTP:

```bash
curl -s localhost:8000/v1/systemone -H 'Content-Type: application/json' -d @request.json
```

With no server at all:

```bash
jevalt ask request.json
```

For a shell pipeline, `--compact` writes the same response as one JSON line instead of indented output:

```bash
jevalt ask --compact request.json | jq -r '.answers'
```

Pass `--output PATH` to write a single response as UTF-8 to `PATH` instead of stdout. The parent folder and request are checked before the model loads, and the file is opened only after the model answers, so a failed run leaves an existing file untouched. `--output` cannot be combined with `--jsonl`.

The request can be a path, the JSON itself, or `-` to read it from stdin. It is read and checked before the model loads, so a mistyped path or invalid JSON stops with one line and exit code 2 instead of after the download.

## Memory and speed

The numbers on the GGUF cards come from the export job on an HF cpu-upgrade machine: peak resident memory of a fresh process serving each file with a 4k context on 4 threads, and seconds per request with 8 threads. Longer contexts cost memory for the eight attention layers only; the other 24 layers keep a fixed-size state.

Tips:

- `--ctx 4096` is enough for most decisions. Raise it for long documents.
- Fewer, focused fields in `state` make decisions faster and more accurate.
- On a GPU, `pip install "jevalt[serve,hf] @ git+https://github.com/mertkayacs/jevalt"` and `jevalt serve --backend hf --model eschatialabs/Deem-4B`.

You can omit `--model` in the GPU example. Both `serve --backend hf` and `ask --backend hf` use `eschatialabs/Deem-4B` for the model and its calibration by default.

## Memory tuning

For GGUF models, both `jevalt serve` and `jevalt ask` accept these options together or separately.

- `--batch-size 256` limits each batch to 256 tokens. Use a positive integer (default 512). Smaller batches can reduce memory use.
- `--gpu-layers 8` offloads eight model layers with a GPU-enabled llama.cpp build. Use a non-negative integer (default 0 for CPU only).

By default JevAlt loads weights into RAM (`load_mode=NONE`) instead of memory-mapping the file. llama.cpp repacks the Q4_K weights into its own CPU layout; with a memory-mapped file the mapped pages stay resident next to that copy. Loading without mmap keeps one copy, so the start checkpoint's Q4_K_M build peaked at 3.0 GB instead of 4.6 GB with identical answers and the same speed (HF cpu-upgrade, 4k context, 4 threads). Released model cards are re-measured with the same setting.

`--mmap` opts into memory-mapping (lower disk I/O, higher peak RAM on Q4_K_M). `--no-repack` disables weight repacking separately.

## Security

The server binds to `127.0.0.1` by default. If you expose it, set `JEVALT_API_KEY` and send it as a bearer token. Treat everything in `state` as data. JevAlt was trained on states with hidden instructions, but planted lines still flipped 14.0% of Deem-4B's answers, 19.0% of Karar-4B's and 17.5% of Wähler-4B's on the same probe where Kev-4B flipped 36.0%. Keep authorization decisions in your own code.
