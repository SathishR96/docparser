# doc2md

Converts **PDF (native and scanned), DOCX and PPTX** to Markdown. Diagrams become Mermaid
code that keeps **the original shape of every box** (diamond, cylinder, document, parallelogram,
terminator, …), the arrows, their labels and the swimlanes. Tables stay tables, and tables that
are really flowcharts become a Mermaid flowchart as well.

Only **Hugging Face models** are used, on your own GPU through [vLLM](https://docs.vllm.ai):
**Gemma 4** or **Nemotron** to understand pictures, and as a page parser either the built-in
one, **Docling** or **Nemotron Parse**. `doc2md compare` runs every combination on your files and
scores them.

## How it works

The pipeline works the way a careful person converts a document by hand: **read the file's own
structure first, look at the page only where you have to, and check your work against the
original.**

```mermaid
flowchart TD
    A(["Input file"]) --> B{"Type?"}
    B -->|"PPTX / DOCX"| C["Native reader<br/>shape geometry, connectors,<br/>tables, SmartArt, charts"]
    B -->|"PDF"| D{"Text layer?"}
    D -->|"yes"| E["Native PDF reader<br/>text + fonts, ruled tables,<br/>pictures, vector-drawing clusters"]
    D -->|"no (scanned)"| F["Perceiver agent<br/>page layout regions"]
    C --> G[["Supervisor"]]
    E --> G
    F --> G
    G -->|"picture / region"| H["Classifier agent"]
    H --> I["Reader agent (OCR)"]
    H --> J["Diagram agent<br/>1. list boxes + shapes<br/>2. trace arrows"]
    H --> K["Table agent"]
    J --> L{"Critic agent<br/>+ lint tool<br/>passes?"}
    L -->|"no"| M["Refine with critic notes<br/>+ zoomed crops"]
    M --> L
    L -->|"yes / rounds used"| N[/"IR: blocks, graphs, tables"/]
    K --> O{"Flow table?"}
    O -->|"yes"| P["Rule-based table→graph<br/>(model fallback)"]
    O -->|"no"| N
    P --> N
    I --> N
    N --> Q["Markdown writer<br/>heading clean-up, page joins,<br/>Mermaid, review notes"]
    Q --> R@{ shape: doc, label: "file.md + assets + report.json + trace.jsonl" }
```

### Page parsers (`doc2md/parsers/`)

A page parser decides what is where on a PDF page. Pick one with `--parser`:

| Parser | Runs | Good at |
|---|---|---|
| `builtin` (default) | in the pipeline: PDF text layer and drawings; the Perceiver agent on scans | digital PDFs, vector diagrams; nothing extra to install |
| `docling` | in this process, CPU or GPU | page layout, table structure, OCR of scans without any LLM |
| `nemotron_parse` | 0.6B model on a vLLM server | scans, merged-cell tables, chart values |

A parser only proposes; nothing the built-in reader knows is lost (`parsers/merge.py`):

* text on digital pages is copied from the PDF's text layer, so a misread digit cannot get in;
* a parser table replaces the built-in one only if it has all its words and adds none;
* drawings and sentences the parser skipped are put back in their place;
* on scans the Perceiver still looks for diagrams, because parsers tend to read a flowchart as
  loose words (`check_figures: false` turns this off);
* if the parser fails on a page, the built-in reading is used and `report.json` says so.

Diagrams, tables, charts and pictures then go through the same agents whichever parser is used.
DOCX and PPTX always use the native readers, which already have the exact shapes.

### The agents (`doc2md/agents.py`)

| Agent | Human habit it copies |
|---|---|
| **Perceiver** | skim the page first, mark out title, paragraphs, tables, diagrams, headers/footers (footers are dropped) |
| **Classifier** | "what is this picture?": flowchart, block diagram, table, table-flowchart, chart, text, photo, or mixed (then the Perceiver splits it) |
| **Reader** | read one region at a time, exactly; the PDF's own text layer is shown as a spelling hint |
| **Diagram** | two passes: first list every box and decide its outline shape, then trace each arrow between the known boxes (fewer invented links) |
| **Critic** | compare the result with the original box by box, arrow by arrow; it sees our rendered Mermaid when `mmdc` is installed, and can ask to zoom |
| **Table** | transcribe cell by cell with merges; say whether the table is really a process |
| **Image** | alt text for photos/logos with nothing to transcribe |
| **Supervisor** | routes every block, runs draft → review → fix, **keeps the best-scoring version** (a fix that scores lower is reverted), flags leftovers for a human |

Every model answer must be valid JSON in the expected shape; if not, the model sees its own
answer and the problem and tries again. Edge lists that refer to unknown node ids are bounced the
same way.

### Tools (`doc2md/tools.py`)

`crop_region`, `zoom`, `lint_graph` (dangling edges, decisions with < 2 branches, orphan boxes,
duplicate ids), `render_graph` / `validate_mermaid` (mermaid-cli), `table_to_graph`,
`table_flow_score`, `native_text_in`. Every call is written to `trace.jsonl`, so you can follow
what each agent looked at and decided.

### No model needed for native Office drawings

For PPTX and DOCX the drawing XML already says exactly what each shape is, so `shapes.py` reads
it deterministically:

* preset geometry → exact shape (`flowChartDecision` → diamond, `can` → cylinder,
  `flowChartDocument` → document, …)
* glued connectors → edges; unglued connector ends snap to the nearest box
* block arrows (`rightArrow`, `downArrow`) between boxes → edges; chevron rows → a sequence
* borderless text next to a line → that edge's label (a "Yes" near a diamond goes to the branch
  pointing towards it)
* a box enclosing other boxes → subgraph / swimlane
* direction (TD / LR) from the main flow's edges
* SmartArt → graph from its data model (list layouts become nested bullets)
* charts → their data as a table

Pictures inside Office files go through the vision agents like PDF pictures.

### Tables that are flowcharts (`tables.py`)

Recognised without a model: **arrow grids** (cells holding →, ↓, ⇒ …, or "A → B" in one cell),
**swimlane grids** (first column names the lane) and **step tables** (`Step | Action | If yes | If
no` / `Next`). Anything flow-like that the rules cannot resolve goes to the model. Output is
controlled by `table_flow_output: both | flowchart | table`.

### Shape fidelity (`mermaid.py`)

`shape_mode: auto` (default) writes the classic syntax wherever it is exact (`{"x"}` diamond,
`[("x")]` cylinder, `[/"x"/]` parallelogram, `(["x"])` terminator, `[["x"]]` subroutine,
`{{"x"}}` hexagon, `[\"x"/]` manual operation, …) and Mermaid 11 shape syntax only for shapes the
classic syntax cannot draw (`n@{ shape: doc, label: "x" }` for document, delay, manual input,
multi-document, …). Use `classic` if your viewer runs Mermaid < 11.3 (nearest shape + a
`%% shape:` comment), or `v11` to use the new syntax everywhere.

## Hard inputs: what makes it robust

Each mechanism below copies something a careful person does with a difficult document, and
each one only runs when it is needed.

| Problem | What the pipeline does | Where |
|---|---|---|
| crooked, sideways or upside-down scans | measures text-line structure; straightens skew up to 12°, turns 90° pages; one small model call checks for 180° | `preprocess.py` |
| shadows, yellowed paper, faded or grainy copies | flattens the background, stretches contrast, removes speckle noise, but only when measured necessary | `preprocess.py` |
| low-resolution scans | enlarges them so small print can be read | `preprocess.py` |
| big, dense diagrams the model would see shrunk | reads the whole picture, then overlapping close-up tiles, and merges the boxes found (a complete view beats a cut-off one) | `DiagramAgent` |
| wrong shape names from the model | OpenCV measures every outline side by side (flat, slanted, pointed, curved, wavy) and overrules the model, but only for shapes where the benchmark shows it is ~100% precise | `cvision.detect_shapes`, `vote_shape` |
| boxes the model missed | outlines geometry found but the model did not are sent to the critic as "missed box?" questions | `DiagramAgent` |
| arrows traced to the wrong box | every box gets a coloured id tag drawn on the picture, so arrows are traced between visible, named boxes | `cvision.overlay_marks` |
| missed or invented arrows | arrows are read twice in two different ways (follow each line / go box by box); disagreements become specific questions for the critic | `DiagramAgent` |
| a page read piece by piece loses its meaning (tiles, grids, people cards, legends, split sentences) | a page-level agent looks at the whole page and every extracted piece, fixes the reading order and turns tiles, grids, cards and legends into tables; every word and number it writes is checked against the page text, and a plan that adds anything is sent back | `PageComposer` |
| charts turned into tables of axis ticks | charts are read as categories x series; numbers are pinned to their labels using the PDF's own text positions, unprinted values are never estimated, values not found in the document are flagged | `ChartAgent` |
| photos described out of context | the picture is described knowing the page title and nearby text; decoration is dropped | `ImageAgent` |
| a fix that makes things worse | the best-scoring version is kept; worse fixes are reverted | `Supervisor` |
| diagrams still doubtful after review | optional second opinion from another model (e.g. Nemotron checking Gemma); the better result wins | `escalation_model` |
| tables with wrong row/column counts | ruled grids are detected; the model's answer must match the grid (checked and retried); merged cells come from the ruling | `cvision.detect_grid`, `TableAgent` |
| very tall tables | read in bands with the header repeated on top of each band | `TableAgent._bands` |
| tables continued on the next page | joined, with the repeated header dropped | `markdown._stitch_tables` |
| logos and repeated pictures | understood once (perceptual hash) and reused | `Supervisor._dedup` |
| decoration (rules, bullets, icons, blank boxes) | skipped | `Supervisor` |
| rate limits, 5xx errors, cold endpoints | exponential backoff, then a fallback model | `models.py` |
| damaged or password-protected PDFs | clear error per file; the rest of the batch goes on | `loaders/pdf.py`, `cli.py` |
| one region failing | that region becomes an image with a REVIEW note; the page and document continue | `Supervisor` |

Model calls per diagram (default settings): 1 nodes pass (+1 per tile on big diagrams),
2 arrow passes, then 1–3 critic and 0–2 fix calls. Set `edge_votes: 1` and `max_review_rounds: 1`
for speed, or add `escalation_model` for the hardest material.

## Measured accuracy

`python -m doc2md.bench` draws random hard flowcharts with known answers (15–24 boxes of 14 kinds,
crossing and dashed arrows, Yes/No branches, swimlanes, 9 pt text). It renders them, degrades
them like a bad scan (blur, noise, JPEG, uneven light, 55% resolution), and scores the result.
Results from 12 hard slides:

| Track | Result |
|---|---|
| native PPTX reader | boxes 100%, shapes 100%, arrows 100%, branch labels 91% (the misses are labels placed where two lines cross) |
| geometric shape detector, clean render | finds 60% of boxes; names 75% of those correctly; for diamonds, circles, cylinders, parallelograms and trapezoids, 100% precise when confident |
| geometric shape detector, degraded scan | finds 27% of boxes; diamonds and trapezoids are still 100% precise when confident |

That is why geometry is only a voter. It overrules the model only for the shapes it gets
right, and the model plus the critic do the rest. Run the `full` track with your model to measure
the whole pipeline on scans:

```powershell
python -m doc2md.bench --n 10 --difficulty hard --tracks full --llm gemma --parser builtin -o bench
```

## Install

Runs on Windows, Linux (Ubuntu, Debian, Fedora, ...) and macOS (Intel and Apple silicon),
Python 3.11 or newer. Every dependency ships prebuilt wheels for all three.

```powershell
pip install -e .
```

To use Docling as a parser:

```powershell
pip install -e ".[docling]"
```

The models run in a separate vLLM server; see [Models](#models).

Optional helpers, found automatically wherever they are installed:

| | Windows | Ubuntu / Debian | macOS |
|---|---|---|---|
| **LibreOffice** (renders DOCX/PPTX pages for the agents) | installer from libreoffice.org | `sudo apt install libreoffice-impress libreoffice-writer` | `brew install --cask libreoffice` |
| **mermaid-cli** (critic sees the rendered diagram, syntax check) | `npm i -g @mermaid-js/mermaid-cli` | same | same |

LibreOffice is searched on `PATH`, in the standard install folders, snap and flatpak; set
`DOC2MD_SOFFICE` to point at another copy. Each conversion uses its own temporary LibreOffice
profile, so it works while LibreOffice is open and with several conversions in parallel.

**Docker** (identical Linux environment anywhere, LibreOffice included):

```powershell
docker build -t doc2md .
```

```powershell
docker run --rm -v "${PWD}:/work" doc2md input.pdf -o out --backend none
```

Output is byte-identical across systems: UTF-8, `\n` line endings, `/` in image links.
`.github/workflows/tests.yml` runs the test suite on Ubuntu, Windows and macOS with
Python 3.11 and 3.13.

## Use

```powershell
doc2md report.pdf slides.pptx manual.docx -o out
```

```powershell
doc2md scans -o out --llm nemotron --parser docling
```

Settings live in `config.example.yaml`; copy it, change it and pass it with `-c`.

From Python:

```python
from doc2md import convert, load_config
report = convert("in.pdf", "out", load_config("config.example.yaml"))
print(report["needs_review"])
```

Output per file: `out/<name>.md`, and `out/<name>_files/` with `assets/` (crops, embedded
images), `pages/` (renders), `report.json` (counts, model calls, items needing review) and
`trace.jsonl` (every agent step).

Where the agents stayed unsure after the review rounds, the Markdown carries
`<!-- REVIEW: ... -->` notes and `report.json` lists them, so a person can check those spots
instead of the whole document.

## Models

vLLM needs Linux and an NVIDIA GPU. Install it in **its own** environment, since it pins its own
torch:

```bash
python3.11 -m venv ~/vllm && ~/vllm/bin/pip install -U "vllm[audio]"
```

```bash
source ~/vllm/bin/activate
```

Then start what you need, each in its own terminal (or `tmux` window):

```bash
./serve_vllm.sh gemma
```

```bash
./serve_vllm.sh nemotron
```

```bash
./serve_vllm.sh nemotron_parse
```

| `SIZE=` | GPU memory | gemma (port 8001) | nemotron (port 8002) |
|---|---|---|---|
| `small` | 24 GB | `google/gemma-4-12B-it-qat-w4a16-ct` | `nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-NVFP4-QAD` |
| `medium` (default) | 32–48 GB | `google/gemma-4-31B-it-qat-w4a16-ct` | `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4` |
| `large` | 96 GB | `google/gemma-4-31B-it` | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` |

Nemotron Parse (port 8003) needs about 3 GB for its weights and fits next to a big model if you start
that one with `GPU_MEM=0.75`. Gemma 4 needs vLLM 0.19.1 or newer, Nemotron 3 Nano Omni 0.20 or newer.

The servers listen on this machine only. The Nemotron models come with their own Python code, which
vLLM runs (`--trust-remote-code`).

Good to know:

* **Boxes.** Gemma writes coordinates y-first, most others x-first. Once per file the pipeline
  shows the model a rectangle at a known place and uses the convention its answer fits, so a wrong
  assumption cannot scramble a page (`coord_mode`, `probe_coords`).
* **Wrong model running.** If the server serves something other than what the config asks for, the
  run stops and says so.
* **Thinking** is off by default; `--thinking` turns it on (no effect on the `small` Nemotron).
* On RTX Pro cards start Nemotron with `./serve_vllm.sh nemotron --moe-backend triton`.
* **Second opinion.** `escalation_model: nemotron` lets Nemotron retry diagrams Gemma stays unsure
  about; the better-scoring version is kept.
* Any other vision model on the Hub works: add an entry under `llms`, or use
  `--base-url ... --model ...`. Without vLLM, `--backend hf_inference` uses Hugging Face's hosted
  models (`HF_TOKEN`), `--backend transformers` loads one in this process (`pip install -e ".[local]"`).

## Which combination is best?

```bash
python -m doc2md compare my_files/ --diagrams 6 -o out_compare
```

This runs 2 models × 3 parsers and writes each result to `out_compare/<model>+<parser>/` and a
table to `out_compare/summary.md`. With one GPU, serve one model, compare, then serve the other and
run the same command again: finished combinations are kept, only the missing ones run.

| Scored | Against |
|---|---|
| text and numbers found, invented numbers | the PDF's own text layer (digital pages only) |
| boxes, shapes, arrows | `--diagrams N`: generated flowcharts with known answers, made to look scanned (needs LibreOffice) |
| match to reference | `--ref folder/` with your own checked `<file name>.md` |

On digital PDFs the text comes from the file, whichever model runs, so the first row compares
parsers, not models. Use `--diagrams` or `--ref` to compare models, and read a few results side by
side before deciding.

`--llm none` compares the parsers without any GPU.

## Without a model

`--backend none` converts with no model at all. The native text, headings, lists and tables of
PDF/DOCX/PPTX come out as usual. Pictures, charts and scanned pages are kept as images, with
any PDF text found inside them quoted under the image, and each one is flagged with a REVIEW
note. Use it to check the native layer quickly or when no model is available.

```powershell
python -m doc2md deck.pdf -o out --backend none
```

## Tests

```powershell
python tests/make_samples.py samples
```

```powershell
python tests/test_pipeline.py
```

```powershell
python tests/test_parsers.py
```

```powershell
python tests/test_robustness.py
```

`test_pipeline.py` runs every file type end to end with a scripted mock model (no network, no
GPU). `test_parsers.py` checks the vLLM client, both box conventions, table markup, the merge and the
comparison against a small local server that behaves like vLLM. `test_robustness.py` covers shape classification on outlined, filled and noisy shapes, grid
and merged-cell detection, deskew and quarter-turn recovery, low-resolution upscaling, table
stitching, tile merging, and retry/fallback.

## Limits

* Accuracy on scanned diagrams depends mostly on the model. Use the `full` benchmark track to
  or `doc2md compare --diagrams` to choose a model for your material. The checks and review loop catch many errors
  but not all, hence the REVIEW notes.
* The geometric detector finds fewer boxes on heavily degraded scans, and it tells plain,
  rounded and stadium boxes and subroutines apart less reliably. For those shapes the model decides.
* Branch labels placed exactly where two lines cross can go to the wrong line, even in native PPTX.
* DOCX shapes that are anchored one by one (not grouped, not on a canvas) are pooled between
  headings with approximate positions.
* Charts in DOCX and SmartArt layouts other than list/process/cycle/hierarchy are rendered
  approximately. Vector diagrams in native PDFs are read through the page image, with the PDF's
  own text used to check spelling.
