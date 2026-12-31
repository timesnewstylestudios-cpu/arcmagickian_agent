# arcmagickian

Local specialist agents for a small CPU. They keep every file inside one workspace, validate every message with Pydantic, and are built to run on a machine that does not have AVX.

This repository is the agent suite. It has a workspace jail, scrape and file tools, PDF and DOCX reading, a BM25 index, a numeric backend that does not need AVX, and a NumPy MiniLM encoder you can install and fine-tune. Agents find each other through a Reticulum hub that listens on `127.0.0.1` unless you opt into a LAN address. Four specialists answer tasks before any weights are installed. A Tkinter window can start them, chat, run a pipeline, and mark a reply. The hardware rules below already apply, so a Celeron N4020 can install this release without crashing on import.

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

The CLI, Pydantic models, jail, tools, backend switch, Reticulum hub, specialists, JSONL training, and a NumPy MiniLM encoder are in place. Specialists keep working when no neural weights are installed: they fall back to the count models and the rules below.

| Piece | Role |
| --- | --- |
| `Workspace` | Rejects absolute paths, `..`, and symlinks that leave the workspace |
| `web.scrape` | Fetches http(s) only, obeys `robots.txt`, rate-limits per host, caches, saves into the workspace |
| `HttpTransport` | GET used by the scraper. Tests inject a fake. A later Tor SOCKS transport can implement the same protocol |
| `crawl` | Follows links under a Sigil policy, honours Crawl-delay and sitemaps, and resumes from workspace state |
| `approve` | Records approve/deny decisions with a human-readable explanation and a Sigil trace |
| `file.read` / `file.save` | Text files inside the workspace. The code-review agent never uses `file.save` on user code |
| `WireMessage` | Task, result, and announce payloads. Invalid JSON never becomes an object |
| Numeric backends | Dot product, softmax, argmax, cosine. Same results in Python and NumPy |

The `.arcmagickian` directory inside a workspace is reserved for caches, checkpoints, and converted neural weights. User-facing tools cannot read or write it.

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

## Optional Cython

The pure-Python tokeniser, whitespace cleaner, and cosine are the default. A compiled extension is used only when it imports and `ARCMAGICKIAN_DISABLE_CYTHON` is unset. The build does not pass `-mavx` or `/arch:AVX`.

On Windows, install the **Desktop development with C++** workload from the Visual Studio Build Tools, then from the **x64 Native Tools** prompt:

```bat
.venv\Scripts\activate
python -m pip install "cython>=3"
set ARCMAGICKIAN_BUILD_CYTHON=1
python -m pip install -e ".[speed]" --no-build-isolation
```

Skip this if you do not have the compiler. `arcmagickian cpu` and the agents still run. On the N4020, leave the flag unset unless you are compiling on that PC: a wheel built on a newer CPU with "native" architecture can contain AVX and will crash here. This repository's build does not request that architecture.

Linux:

```bash
python -m pip install "cython>=3"
ARCMAGICKIAN_BUILD_CYTHON=1 python -m pip install -e ".[speed]" --no-build-isolation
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
arcmagickian crawl run --workspace ./ws --url https://example.com --approve-policy deny
arcmagickian crawl status --workspace ./ws
arcmagickian crawl search --workspace ./ws --query "cats hunt"
arcmagickian approve list --workspace ./ws
```

Every command has `--help`, and every `--help` includes an example. Missing flags exit immediately with an example. Most commands stay non-interactive. `crawl run` asks for approval when a crawl would exceed its configured limits or leave the starting domains, unless you pass `--approve-policy deny` or `--approve-policy approve`.

`scrape` only accepts `http` and `https`. It fetches `/robots.txt` first, refuses a disallowed URL, waits `--interval` seconds between requests to the same host, and writes the page under `scrapes/` or `downloads/`. A second scrape of the same URL is served from `.arcmagickian/cache` until you pass `--refresh`.

## Local Reticulum mesh

Agents do not need a radio, a router, or a shared Wi-Fi network. One process listens on loopback and routes. Every other process dials it. Addresses other than `127.0.0.1` and `localhost` are rejected unless you pass `--allow-remote`.

Open three terminals from the activated venv.

```bat
arcmagickian run node --workspace .\hub --listen 127.0.0.1:4242
```

```bat
arcmagickian run agent --workspace .\research --name research1 --role research --hub 127.0.0.1:4242
```

```bat
arcmagickian run send --workspace .\client --name client --hub 127.0.0.1:4242 --to research1 --ping
```

`run node` is the coordinator. It is the only process that opens the TCP port. `run send` addresses the specialist by name and keeps a Reticulum link to the hub, so the reply has a way back even before the hub has announced that sender. The hub forwards the task to the specialist. Messages are Pydantic `WireMessage` values, split into frames that fit inside a Reticulum packet.

A research agent summarises the text. A code-review agent returns suggestions and does not change the file. A sorter writes `sort_report.json` and moves files only when the task sets `apply`. An extractor returns emails, URLs, dates, amounts, and markdown headings.

```bat
arcmagickian run send --workspace .\client --name client --hub 127.0.0.1:4242 --to research1 --task-kind research --text "hello from the hub"
```

Each node stores its Reticulum identity under `.arcmagickian` inside its own workspace. Running the same command again reuses that identity. Config files are generated. Nothing is written to `%USERPROFILE%\.reticulum` or `~/.reticulum`.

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

Roles: `coordinator`, `research`, `code_review`, `sorter`, `extractor`, `explainer`.

Task kinds: `research`, `code_review`, `sort`, `extract`, `explain_model`. The coordinator map lives in `arcmagickian.models.ROLE_FOR_KIND`.

Wire messages are `WireMessage` JSON. `load_wire` rejects unknown fields, the wrong body for the message kind, and payloads over 256 KB.

## Specialists

| Role | Task kind | What it does before any training |
| --- | --- | --- |
| `research` | `research` | Extractive summary. With MiniLM weights installed, sentences are ranked by that encoder. Otherwise a four-weight ranker or term frequency is used. A URL is scraped first. The summary is saved under `notes/`. |
| `code_review` | `code_review` | Parses Python with `ast` and suggests changes: nested loops, `+=` in a loop, `range(len(...))`, bare `except`, swallowed exceptions, unused imports, functions of 40 lines or more. It does not write the file. |
| `sorter` | `sort` | Labels files `code`, `document`, `data`, `image`, `archive`, or `other` from the extension and a keyword sample. Writes `sort_report.json`. Moves files under `sorted/<category>/` only when the task has `apply` set. Eight or more files are classified on two processes. |
| `extractor` | `extract` | Pulls emails, URLs, dates, money amounts, and markdown headings with regular expressions. |
| `explainer` | `explain_model` | Reads `config.json` and a safetensors header, then returns a Sigil trace of architecture, memory, and hardware fit. Guesses stay marked as guesses. |

The coordinator (`run node`) forwards a task to a connected agent of the matching role. If none is connected, it runs the task itself.

```bat
arcmagickian run send --workspace .\client --name client --hub 127.0.0.1:4242 --to research1 --task-kind research --text "Cats sleep. Cats hunt at dusk. A short note."
arcmagickian run send --workspace .\client --name client --hub 127.0.0.1:4242 --to review1 --task-kind code_review --text "import sys\n\ndef f(xs):\n    for i in range(len(xs)):\n        s += xs[i]\n"
```

Start `review1` with `--role code_review`. The reply's `suggestions` list is the review. The source file is unchanged.

## Pipelines

A pipeline is a Pydantic spec: research, then extract, then sort, then a report saved in the workspace. Each step with no `text`, `path`, or `url` receives the previous step's summary. `apply` defaults to false, so a sort step does not move files unless the spec says so. Code review still only returns suggestions.

```bat
arcmagickian pipeline --workspace .\ws --spec pipeline.json
arcmagickian run send --workspace .\client --name client --hub 127.0.0.1:4242 --to hub --pipeline pipeline.json
```

```json
{"id":"brief","steps":[{"kind":"research","text":"Cats sleep. Cats hunt."},{"kind":"extract","fields":["heading"]}],"report_path":"reports/brief.json"}
```

The spec travels as a `pipeline` wire message. The receiver runs every step in its own workspace and replies with `pipeline_result`.

## LAN, RNode, and trust

Loopback stays the default. Two PCs on the same LAN opt in:

```bat
arcmagickian run node --workspace .\hub --listen 0.0.0.0:4242 --allow-remote
arcmagickian run agent --workspace .\research --name research1 --role research --hub 192.168.1.20:4242 --allow-remote
```

An RNode block is written only when you pass `--rnode`, and it stays `enabled = No` until `--enable-rnode`. That keeps a missing radio from being opened.

```bat
arcmagickian run node --workspace .\hub --listen 127.0.0.1:4242 --rnode COM3 --rnode-frequency 915000000
arcmagickian run node --workspace .\hub --listen 127.0.0.1:4242 --rnode COM3 --enable-rnode
```

The trust list is off by default, so every identity is accepted. When you enable it, announces and links whose destination hash is not listed are dropped, including peers whose identity is not known yet.

```bat
arcmagickian trust --workspace .\hub --add 00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff --enable
arcmagickian trust --workspace .\hub --show
arcmagickian trust --workspace .\hub --disable
```

Put the hub hash and each agent hash in the list on every machine that has the list enabled. `run node` prints `destination=` when it starts; that 32-byte hex value is the hash.

## Reading and search

PDF text uses `pypdf`, which is pure Python. DOCX text is read from `word/document.xml` with the standard-library XML parser. Scraped HTML also keeps an `article` field: menus, scripts, and footers are dropped and the densest remaining block is kept.

```bat
arcmagickian search --workspace .\ws --rebuild
arcmagickian search --workspace .\ws --query "cats hunt" --snippets
```

The index is BM25 and lives at `.arcmagickian/search/index.json`. When a MiniLM encoder is installed, search fuses BM25 with embedding rank by reciprocal rank fusion. Without an encoder the tool stays BM25. Each agent also keeps long-term notes in `.arcmagickian/memory/<agent>.jsonl`. Research reads the overlapping notes before it summarises and every successful task appends its summary. The file keeps the latest 200 notes. Tokenising and the BM25 term use the optional Cython extension when that extension is built; otherwise the same formula runs in Python. Agents call the `workspace.search` tool with `{"query": "cats", "limit": 5}`. The index does not leave the workspace, and a file outside it cannot be added.

## Window

Tkinter ships with the python.org Windows installer, so the window adds no dependency.

```bat
arcmagickian gui --workspace .\ws
```

Start hub and Start research launch the loopback `run node` and `run agent` commands. Send runs the task in the window's process and shows the reply. Good and Bad append a feedback mark and replay it. Run pipeline reads a spec path and writes the report in the workspace. Closing the window stops the processes it started. Code review from the window still does not edit your files.

## How to add a niche

1. Add a value to `AgentRole` and `TaskKind` in `src/arcmagickian/models/roles.py`, and map the kind in `ROLE_FOR_KIND`.
2. Write a function `(workspace, task, agent) -> TaskResult` that only touches paths through `Workspace`.
3. Call it from `run_task` in `src/arcmagickian/agents/tasks.py`.
4. Add a fallback that works with no checkpoint, then a JSONL trainer if the niche should learn.
5. Add a test that a `../` path fails, and that the agent does not write user source unless the task sets an explicit apply flag.

A new tool is a Pydantic request model with `extra="forbid"`, a `Workspace`-only implementation, a `ToolName`, and a branch in `execute_tool`. Give the CLI subcommand an example in `--help`.

## Training

Fine-tuning stays on this machine. Bundled seeds in `src/arcmagickian/data/seeds/` are the starting point for the count models and the four-weight sentence ranker. Your fine-tune is written to `.arcmagickian/checkpoints/` inside the workspace. Nothing is downloaded until you run `download-weights`.

### Neural encoder

When NumPy is the backend and a converted bundle sits at `.arcmagickian/weights/minilm/`, research ranks sentences with a MiniLM encoder instead of the four-weight ranker. The weights are `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`): 6 layers, hidden size 384, 12 heads, about 22.7 million parameters. The encoder we run drops the unused Bert pooler and is 22,565,376 parameters. There is no PyTorch import. A pure-Python safetensors reader and a pure-Python WordPiece tokenizer feed a NumPy forward pass.

Weights are stored per-tensor symmetric int8 (about 23 MB on disk and in RAM). Each matmul dequantizes one matrix, the largest of which is about 2.4 MB, then drops it. A 64-token forward uses well under 50 MB of working memory. That is the default sequence cap so a 4 GB machine stays comfortable.

A 64-token forward is about 0.7 billion floating-point operations. On the N4020 (1.1 GHz, two cores, no AVX) expect a few seconds per sentence, and on the order of a minute to rank a page of about 20 sentences. This is an operation-count estimate, not a stopwatch reading from that laptop. The pure-Python numeric backend skips the encoder and keeps the count ranker. A full T5-small abstractive model is about 60 million parameters and is not run; summaries stay extractive.

Installing the real weights is opt-in. Until that bundle exists, research behaves as before.

```bat
arcmagickian download-weights --workspace .\ws --model minilm-l6-v2 --dry-run
arcmagickian download-weights --workspace .\ws --model minilm-l6-v2
arcmagickian download-weights --workspace .\ws --model minilm-l6-v2 --from-file .\minilm
```

The first command prints the pinned Hugging Face revision and does not open a connection. The second downloads `config.json`, `vocab.txt`, and `model.safetensors` into `.arcmagickian/cache/hf/<revision>/`, checks each SHA-256 and byte size, and converts them to int8 under `.arcmagickian/weights/minilm/`. `--from-file` points at a directory with those three files and checks the same checksums. A mismatch deletes the partial download and does not install. Running the command again when the revision is already installed prints `status: present`. Conversion holds the 90 MB float file plus about 23 MB of int8 weights, which is a small fraction of 4 GB. The licence is Apache-2.0.

```bat
arcmagickian train --niche research --data sum.jsonl --workspace .\ws --epochs 2 --neural
arcmagickian train --niche research --data sum.jsonl --workspace .\ws --epochs 2 --neural --lora --resume
```

```bat
arcmagickian distill --workspace .\ws --epochs 1
set ARCMAGICKIAN_ENCODER=teacher
```

`distill` trains a 2-layer hidden-128 student on the teacher's embeddings, using workspace `.txt` files and the bundled research corpus. The report at `.arcmagickian/weights/minilm-student/report.json` records parameter counts, cosine to the teacher before and after training, and the measured speed-up on that PC. The student is the default encoder when that folder exists. `ARCMAGICKIAN_ENCODER=teacher` keeps the 6-layer model. The student does about 30 times fewer multiply-adds. On the N4020 expect several times faster per sentence; the exact ratio is in the report, and small matrices do not hit the full operation-count ratio. Cosine to the teacher is the quality number. It will not match the teacher.

Sentence embeddings are cached under `.arcmagickian/cache/embeddings/<model-id>/`, keyed by the SHA-256 of the text. A changed model id (width, depth, vocab, or the first embedding row) is a different directory, so a fine-tune does not reuse stale vectors. The cache keeps at most 256 files and 8 MB, dropping the least recently used files.

`--neural` freezes the encoder and trains a linear head on the mean-pooled vector. `--lora` also trains rank-4 adapters on the last layer's query and value. The head and adapters are saved to `.arcmagickian/checkpoints/minilm.json` with an atomic replace. `--resume` continues from the saved epoch and replays the JSONL, so an interrupted epoch is repeated rather than half-applied. The four-weight ranker is unchanged when you omit `--neural`. A page of sentences encodes once per sentence, so on the N4020 leave this for a small JSONL.

```bat
arcmagickian feedback --workspace .\ws --good --text "Cats sleep. Cats hunt." --reply "Cats hunt."
arcmagickian feedback --workspace .\ws --bad --text "Cats sleep. Cats hunt." --reply "A short note."
```

Each mark is appended to `.arcmagickian/feedback/feedback.jsonl` by writing a temporary file and replacing the old one. When there is an earlier mark, that mark is held out. If the summary score on it drops by more than 0.05, the previous research and MiniLM checkpoints are restored. Snapshots stay in `.arcmagickian/checkpoints/history/`.

```bat
arcmagickian rollback --workspace .\ws --list
arcmagickian rollback --workspace .\ws --previous
```

The window has a Rollback button for the same restore.

## Jobs

Jobs are saved in `.arcmagickian/jobs.json` and survive a restart. `jobs run` executes each enabled job once and exits, so a 2-core PC is not left with a polling thread. Point Task Scheduler at that command for a real interval. `watch_folder` sorts or extracts files it has not seen. `watch_url` and `rescrape` use the existing scraper, including `robots.txt` and the host interval. A URL job does nothing when the page hash is unchanged.

```bat
arcmagickian jobs add --workspace .\ws --id inbox --kind watch_folder --path notes
arcmagickian jobs run --workspace .\ws
```

The window's Run jobs button is the same tick.

## Tiny abstractive summary

`train-abstractive` fits a GRU with hidden size 16 on your summary JSONL, or on the bundled research corpus when you do not pass `--data`. It is trained from scratch in NumPy. A model this small, on a few dozen sentences, does not write reliable abstracts. Research uses a generated summary only when at least one of its words appears in the source. Otherwise it keeps the extractive summary (MiniLM student, teacher, linear ranker, or term frequency). Expect short, repetitive output and treat the extractive summary as the one to trust until you have a much larger corpus.

```bat
arcmagickian train-abstractive --workspace .\ws --epochs 1
```

## Windows executable

The `windows-exe` CI job builds `dist\arcmagickian\arcmagickian.exe` with PyInstaller and uploads it as the `arcmagickian-windows` artifact. The spec excludes torch, TensorFlow, JAX, and ONNX Runtime. Double-click the exe to open the Tkinter window on a `workspace` folder in the current directory. You can also pass the normal CLI arguments.

Build it locally from the **x64 Native Tools** prompt only if you want a local copy. PyInstaller does not need the C compiler for this spec. Do not install torch into that environment.

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -U pip
python -m pip install -e . pyinstaller
pyinstaller packaging\arcmagickian.spec --noconfirm --distpath dist --workpath build\pyinstaller
dist\arcmagickian\arcmagickian.exe
``` The ranker then replays every saved mark once. With MiniLM installed that updates the sentence head. Without it, the four-weight research ranker is updated. A bad mark pushes the reply's sentences down and the other sentences up.

JSONL fields:

```json
{"text": "def ready(): return 1", "label": "code"}
{"text": "Cats sleep. Cats hunt.", "summary": "Cats hunt."}
{"text": "Contact ada@example.com", "fields": {"email": ["ada@example.com"]}}
{"code": "for i in range(len(xs)):\n    pass\n", "labels": ["range_len"]}
```

Niches are `sorter`, `research`, `extractor`, and `code_review`. Samples live in `src/arcmagickian/data/corpus/`.

```bat
arcmagickian train --niche sorter --data train.jsonl --workspace .\ws --epochs 3
arcmagickian train --niche sorter --data train.jsonl --workspace .\ws --epochs 5 --resume
arcmagickian eval --niche sorter --data dev.jsonl --workspace .\ws
arcmagickian download-weights --workspace .\ws --niche sorter --from-file weights.json
```

`--resume` continues until `--epochs` and does nothing if that epoch was already saved. `--from-scratch` ignores the seed. `--dry-run` on `download-weights` validates the file and does not write it. Running `download-weights` again with the same checkpoint reports `status: present`.

The sorter and the sentence ranker use a saved checkpoint when one is installed. Image and archive extensions still win over the sorter model. Code review still runs the AST pass; a checkpoint can only add a suggestion.

## Sigil

Sigil is a plain-text language for symbols, correspondences, facts, rules, wills, rituals, modules, and agents. Files use S-expressions, `;` comments, `:keywords`, `?variables`, and `->` between ritual steps. A syntax error names the line and column. Existing documents keep working.

Approved knowledge lives in `.arcmagickian/sigil/core.sigil`. Each agent writes facts to `.arcmagickian/sigil/agents/<name>.sigil`. A new shared symbol, rule, correspondence, will, or ritual is stored as a `propose` form in `proposals.sigil` until you approve it. Agents do not rewrite Python, and they do not silently edit `core.sigil`.

```sigil
(sigil cat :is-a animal)
(correspond "gato" cat :lang es)
(fact (likes cat) :confidence 0.8 :source "notes" :agent research1)
(rule warm :when (likes ?x) :then (seeks-sun ?x))
(will nap :seek (rest cat) :done-when (file-exists "notes/nap.txt"))
(ritual mark-done (research :text "Cats sleep."))
```

```bat
arcmagickian sigil parse --text "(sigil cat :is-a animal)"
arcmagickian sigil show --workspace .\ws --layer core
arcmagickian sigil write --workspace .\ws --agent research1 --text "(fact (likes cat) :confidence 0.8 :source notes :agent research1)"
arcmagickian sigil proposals --workspace .\ws
arcmagickian sigil approve --workspace .\ws --id p1
arcmagickian sigil run-will --workspace .\ws --name nap --dry-run
arcmagickian sigil history --workspace .\ws
arcmagickian sigil rollback --workspace .\ws --to 20261224T120000Z
```

`run-will` and `run-ritual` print a step-by-step trace. `--dry-run` describes the specialist calls and does not run them. The window has a Sigil tab for editing a layer, checking syntax as you type, viewing history and diffs, rolling back, running a will or ritual, and approving or rejecting a proposal. The Explainer tab shows model conclusions and the reasoning chain. The Crawl tab runs a Sigil-policed crawl, shows status, searches crawled pages, and opens an approval dialog when a crawl would exceed its limits or leave the starting domains.

Research, code review, sorting, extraction, and model explanation each append facts after a successful task. Code review still leaves the Python file unchanged. A mesh message may carry a validated `sigil` field. Received facts go to the sender's agent layer. Received shared forms become proposals.

### OpenSCAD-style modules

Modules take positional arguments, keyword arguments, and defaults. `use` instantiates a module. `:as` prefixes local facts so two copies never collide. Rules may use numeric expressions and the built-ins `abs`, `floor`, `ceil`, `sqrt`, `min`, `max`, `gcd`, and `round`. `goal` asks the backward chainer for one conclusion. `agent` runs a sense-think-act loop.

```sigil
(fact (n 28) :confidence 1 :source seed :agent user)
(fact (m 9) :confidence 1 :source seed :agent user)
(module divisibility (x d) :defaults ((d 2))
  (rule divides :when (and (!= d 0) (= (% x d) 0)) :then (set yes true)))
(module number-profile (x partner)
  (use divisibility x :d 2 :as div2)
  (use divisibility x :d 7 :as div7)
  (rule summary-flag :when (and div2.yes div7.yes) :then (set even-multiples true)))
(use number-profile n m)
(goal even-multiples)
```

The packaged examples live in `src/arcmagickian/data/sigil/number_profile.sigil` and `reactive_balance.sigil`.

```bat
arcmagickian sigil check --file src\arcmagickian\data\sigil\number_profile.sigil
arcmagickian sigil format --file src\arcmagickian\data\sigil\number_profile.sigil
```

Copy the example into a workspace core layer, then:

```bat
arcmagickian sigil infer --workspace .\ws
arcmagickian sigil prove --workspace .\ws --goal special-even-triangular
arcmagickian sigil run-agent --workspace .\ws --name balancer
```

### Explain a model

The explainer does not run the model. It reads `config.json` and the safetensors header (8-byte length plus JSON of names, shapes, and dtypes). A remote Hugging Face repo is fetched with HTTP range requests, `robots.txt`, a host interval, a size cap, and a workspace cache. Sharded weights are followed through `model.safetensors.index.json`. `--deep` streams local tensors for norms, sparsity, outliers, and int8 risk tied to `nn/quantize.py`.

```bat
arcmagickian sigil explain-model --workspace .\ws --path models\tiny
arcmagickian sigil explain-model --workspace .\ws --repo sentence-transformers/all-MiniLM-L6-v2 --json
arcmagickian sigil explain-model --workspace .\ws --installed minilm-l6-v2 --deep
```

Worked local example, after a folder `models/tiny` holds `config.json` and `model.safetensors`:

```text
FACTS
  model-type: bert
  hidden-size: 32
  num-heads: 4
CONCLUSIONS
  family: encoder
  attention: mha
  param-count: ...
  fits-n4020: true
HYPOTHESES (guesses, not facts)
  none
useful: true
```

When a required field is missing, the hypothesis loop proposes candidates, scores them against tensor evidence and consistency rules, and keeps a guess only at confidence 0.45 or higher. A guess stays labelled `status: guess` with evidence for and against. The loop stops when family, parameter count, hidden size, and N4020 fit are each a fact or a guess of confidence at least 0.55, when no new candidate appears, or after 6 iterations.

Start an explainer on the mesh with `--role explainer`. A task whose text is a repo id, or whose path is a workspace folder, returns the same report.

```bat
arcmagickian run agent --workspace .\explain --name explain1 --role explainer --hub 127.0.0.1:4242
arcmagickian run send --workspace .\client --name client --hub 127.0.0.1:4242 --to explain1 --task-kind explain_model --text sentence-transformers/all-MiniLM-L6-v2
```


## Crawl

Crawl policy is a Sigil document. Modules set `follow`, `skip`, `stop`, `relevance`, and `need-approval` from facts the crawler injects: `url-host`, `url-path`, `start-host`, `depth`, `pages`, `bytes`, `query`, `title`, `anchor`, and `overlap`. Each queued URL keeps an explain trace of the rules that fired.

```sigil
(module crawl-budget (max-depth max-pages)
  :defaults ((max-depth 2) (max-pages 20))
  (rule depth-cap :when (> depth max-depth) :then (set skip true))
  (rule page-cap :when (>= pages max-pages) :then (set stop true)))

(module same-host ()
  (rule host-ok :when (= url-host start-host) :then (set in-scope true))
  (rule host-out :when (!= url-host start-host) :then (set skip true))
  (rule host-approve :when (!= url-host start-host) :then (set need-approval true)))

(module follow-in-scope ()
  (rule follow-ok
    :when (and (not skip) in-scope (not stop))
    :then (set follow true)))

(use crawl-budget 2 20)
(use same-host)
(use follow-in-scope)
```

Packaged examples live in `src/arcmagickian/data/sigil/crawl_default.sigil`, `crawl_same_site.sigil`, and `crawl_query.sigil`. String tests `contains`, `starts-with`, and `ends-with` are available in rules.

The crawler reuses `web.scrape`: `robots.txt` allow and deny, a per-host interval, the 1 MB page cap, the workspace jail, and the scrape cache. It also honours `Crawl-delay`, reads `Sitemap:` lines and `/sitemap.xml`, and writes resumable state under `.arcmagickian/crawl/<id>/`. Defaults stay small for 4 GB RAM: 20 pages, depth 2, 8 MB of extracted text. Hard caps are 80 pages, depth 4, and 16 MB.

```bat
arcmagickian crawl run --workspace .\ws --url https://example.com --approve-policy deny
arcmagickian crawl status --workspace .\ws
arcmagickian crawl search --workspace .\ws --query "example"
arcmagickian crawl run --workspace .\ws --url https://example.com --policy src\arcmagickian\data\sigil\crawl_query.sigil --query example --resume --approve-policy deny
```

`--approve-policy deny` is the non-interactive default. `--approve-policy prompt` prints the request and reads `y` or `n` on a terminal. A crawl that would pass `--max-pages` or `--max-bytes`, or fetch a host other than the start hosts, builds an approval request: what will happen, why, the Sigil trace, and risk notes. The decision is appended to `.arcmagickian/approve/audit.jsonl`.

```bat
arcmagickian approve list --workspace .\ws
```

Crawled pages are added to the existing BM25 index one file at a time. `crawl search` prints snippets. When MiniLM weights are installed, search still fuses BM25 with embedding rank. The pure-Python backend stays on BM25.

The fetcher talks through `HttpTransport`. PR 1 ships a direct httpx transport. A later change can add a Tor SOCKS transport, onion URL checks, and per-fetch approval without rewriting the crawl policy or the audit log. Mesh transmission approval will use the same request object.

## Tests and CI

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

GitHub Actions runs three jobs: Linux, Linux with `ARCMAGICKIAN_FORCE_BACKEND=numpy` and Cython disabled, and Windows with the same pure-install flags. None of the jobs install PyTorch.

## Licence

This project is [CC0-1.0](LICENSE). Dependencies keep their own licences. Reticulum (`rns`) is one of those dependencies. MiniLM weights, when you download them, are Apache-2.0.
