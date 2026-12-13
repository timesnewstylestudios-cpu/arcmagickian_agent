# arcmagickian

Local specialist agents for a small CPU. They keep every file inside one workspace, validate every message with Pydantic, and are built to run on a machine that does not have AVX.

This repository is the agent suite. Release 0.1 is the core: configuration models, the workspace jail, the scrape and file tools, and the numeric backend switch. Reticulum messaging, the four specialists, training, and the optional Cython extensions land in the following changes. The hardware rules below already apply, so a Celeron N4020 can install this release without crashing on import.

## Hardware

The target PC is a Windows laptop with an Intel Celeron N4020:

- 2 cores, 1.1 GHz
- 4 GB RAM
- SSE4.2, and **no AVX or AVX2**

Official PyTorch wheels for Windows run AVX instructions while importing. On this CPU that is an illegal-instruction crash, and Python cannot catch it. arcmagickian does not depend on PyTorch. Do not `pip install torch` on this machine.

NumPy is the fast numeric path. At startup the default `auto` backend imports NumPy in a **child process** and runs a tiny dot product. If that child dies, the parent stays on a pure-Python backend and keeps running. Force a backend with an environment variable when you need a fixed choice:

```text
ARCMAGICKIAN_FORCE_BACKEND=auto     # default: probe, then NumPy or pure Python
ARCMAGICKIAN_FORCE_BACKEND=numpy    # use NumPy; only if you know the wheel is safe
ARCMAGICKIAN_FORCE_BACKEND=python   # never import NumPy
ARCMAGICKIAN_ASSUME_NO_AVX=1        # pretend AVX is missing
ARCMAGICKIAN_ALLOW_NATIVE_ML=1      # optional ONNX probe; still requires AVX, off by default
ARCMAGICKIAN_DISABLE_CYTHON=1       # ignore a compiled extension even if it is installed
```

`arcmagickian cpu` prints the flags and the backend that was selected. `native_ml` stays false unless you opt in and the ONNX Runtime probe survives. ONNX Runtime and PyTorch are not installed by this project.

Keep work small. Scrapes are capped (default 1 MB) so a page cannot fill the 4 GB machine.

## Architecture

```mermaid
flowchart TD
  user[CLI] --> tools[Scrape and file tools]
  user --> cpu[CPU probe]
  cpu --> numpy[NumPy backend]
  cpu --> pure[Pure Python backend]
  tools --> jail[Workspace jail]
  models[Pydantic models] --> tools
  models --> wire[Wire messages]
  wire --> mesh[Reticulum mesh]
  mesh --> coord[Coordinator]
  coord --> research[Research]
  coord --> review[Code review]
  coord --> sorter[Sorter]
  coord --> extract[Extractor]
```

Release 0.1 implements the CLI, the Pydantic models, the jail, the tools, and the backend switch. The mesh and the specialists are the next slices. They will use the models already in `arcmagickian.models`.

| Piece | Role |
| --- | --- |
| `Workspace` | Rejects absolute paths, `..`, and symlinks that leave the workspace |
| `web.scrape` | Fetches http(s) only, obeys `robots.txt`, rate-limits per host, caches, saves into the workspace |
| `file.read` / `file.save` | Text files inside the workspace. The code-review agent, when it arrives, will not use `file.save` on user code |
| `WireMessage` | Task, result, and announce payloads. Invalid JSON never becomes an object |
| Numeric backends | Dot product, softmax, argmax, cosine. Same results in Python and NumPy |

The `.arcmagickian` directory inside a workspace is reserved for caches and, later, checkpoints. User-facing tools cannot read or write it.

## Windows setup on the N4020

Install Python 3.11 or 3.12 from python.org. In the installer, enable **Add python.exe to PATH**. You do not need the Visual C++ build tools for the default install. Cython is optional and is not required to run.

Open **Command Prompt** in the repository directory:

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -U pip
python -m pip install -e .
arcmagickian cpu
```

You want `native_ml: false`. `backend` will be `numpy` when the NumPy wheel survives the probe, and `python` when it does not. Either one is a successful install. If `python -c "import torch"` is something you have run before, remove that environment and make a fresh venv. A torch import crash takes down the process before arcmagickian can protect it.

Check a config without starting anything:

```bat
arcmagickian config check --stdin
```

Paste this JSON and press Ctrl+Z then Enter:

```json
{"name":"research1","role":"research","workspace":"./ws"}
```

Scrape a page into `.\ws` (the first request waits one second after `robots.txt`, on purpose):

```bat
arcmagickian scrape --workspace .\ws --url https://example.com --interval 0 --json
```

The command prints `saved_text` and `saved_html`. Those paths are relative to the workspace. Pass one of them to `file read`:

```bat
arcmagickian file read --workspace .\ws --path scrapes\index-0123abcd.html
```

`index-0123abcd.html` stands in for the real name, which ends with a hash of the URL.

Save and read your own note:

```bat
arcmagickian file save --workspace .\ws --path notes\a.txt --text "hello"
arcmagickian file read --workspace .\ws --path notes\a.txt
```

Saving the same bytes again is a no-op. A different body needs `--overwrite`. `--dry-run` prints the relative path and does not write.

These are rejected, and the process exits 2:

```bat
arcmagickian file read --workspace .\ws --path ..\secret.txt
arcmagickian file read --workspace .\ws --path C:\Windows\win.ini
```

## Linux setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev]"
arcmagickian cpu
python -m pytest
```

## Commands

```text
arcmagickian cpu [--json]
arcmagickian config check --file agent.json
arcmagickian config check --stdin
arcmagickian scrape --workspace ./ws --url https://example.com [--refresh] [--interval 1] [--json]
arcmagickian file read --workspace ./ws --path notes/a.txt
arcmagickian file save --workspace ./ws --path notes/a.txt --text "hello" [--overwrite] [--dry-run]
arcmagickian file save --workspace ./ws --path notes/a.txt --stdin
```

Every command has `--help`, and every `--help` includes an example. Missing flags exit immediately with an example. There is no interactive prompt.

`scrape` only accepts `http` and `https`. It fetches `/robots.txt` first, refuses a disallowed URL, waits `--interval` seconds between requests to the same host, and writes the page under `scrapes/` or `downloads/`. A second scrape of the same URL is served from `.arcmagickian/cache` until you pass `--refresh`.

## Models

Agent config:

```json
{
  "name": "research1",
  "role": "research",
  "workspace": "./ws",
  "backend": "auto",
  "scrape_interval_seconds": 1.0
}
```

Roles: `coordinator`, `research`, `code_review`, `sorter`, `extractor`.

Task kinds: `research`, `code_review`, `sort`, `extract`. The coordinator map lives in `arcmagickian.models.ROLE_FOR_KIND`.

Wire messages are `WireMessage` JSON. `load_wire` rejects unknown fields, the wrong body for the message kind, and payloads over 256 KB.

## How to add a tool or a niche

A new tool is a Pydantic request model plus a function that receives a `Workspace` and never builds a path with string concatenation.

1. Add the request model in `src/arcmagickian/models/tools.py` with `extra="forbid"`.
2. Implement the tool so every path goes through `Workspace.resolve`, `read_text`, or `write_text`.
3. Register the name on `ToolName` and dispatch it from `arcmagickian.tools.execute_tool`.
4. Add a CLI subcommand with `--help` examples, and a test that a `../` path and an outside symlink fail.

A new specialist, once the agent runner is in place, adds a value to `AgentRole` and `TaskKind`, a branch in `ROLE_FOR_KIND`, and a function from `TaskSpec` to `TaskResult`. The code-review role must not call `file.save` on the user's source. Sorting that moves files must stay off unless the caller passes an explicit apply flag.

## Tests and CI

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

GitHub Actions runs three jobs: Linux, Linux with `ARCMAGICKIAN_FORCE_BACKEND=numpy` and Cython disabled, and Windows with the same pure-install flags. None of the jobs install PyTorch.

## Licence

This project is [CC0-1.0](LICENSE). Dependencies keep their own licences. Reticulum (`rns`), used by the mesh slice, is one of those dependencies.
