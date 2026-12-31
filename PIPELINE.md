# Data construction, training and evaluation

[Project overview](README.md) · [Public datasets](README.md#public-data)

For model-based runs, use a compatible GPU environment and
`python -m pip install -r requirements.txt`. The examples below describe
separate stages. Check the input paths, model identifiers and token budgets at
the start of each script before running it. Construction generally reads
`data/` and writes `results/` (overrides `DATA_ROOT` and `RESULTS_ROOT`).
Paths in YAML are explicit. Use separate output directories for each run.

## Model access

Model calls use OpenAI-compatible endpoints. Supply `OPENAI_BASE_URL` and
`OPENAI_API_KEY` in the environment, or override individual roles with
`<ROLE>_BASE_URL` and `<ROLE>_API_KEY`. Use the model identifiers served by
your provider. The quality and semantic judge names are placeholders.

| Role | Model setting | Purpose |
|---|---|---|
| CPT_FILTER | CPT_FILTER_MODEL | Qwen3.5-4B paper scoring |
| CPT_GENERATOR | CPT_GENERATOR_MODEL | Qwen3.5-4B, 9B or 27B unfolding |
| QUALITY | QUALITY_MODEL | SFT source scoring |
| SFT_GENERATOR | SFT_GENERATOR_MODEL | Qwen3.6-27B example construction |
| SFT_JUDGE | SFT_JUDGE_MODEL | Semantic acceptance checks |
| PAW | PAW_MODEL | SciPAW-Bench generation and checker compilation |
| JUDGE | EVAL_JUDGE_MODEL | Writing evaluation |

Use only trusted inputs for checklist compilation and evaluation.
These steps execute Python rules. Run them in an isolated environment
with restricted permissions.

Set `CPT_GENERATOR_TOKENIZER` and `SFT_GENERATOR_TOKENIZER` to the corresponding
tokenizer paths if they differ from the served names. Only submit material to
services authorized to process it. Model calls may incur charges.

## Preparing data

1. Supply `data/arxiv_source.jsonl` with one paper per line. Include `id`,
   `published`, `categories` and either a `source_files` mapping of TeX paths to
   text or recovered `title`, `abstract` and `content` fields. Use an empty
   abstract for CPT papers without one. Under `data/decontamination/`, supply
   `qasper_source_papers.jsonl` and `qasa_source_papers.jsonl` with paper IDs
   and titles, and `other_questions.jsonl` with a `question` field per row.
   Run `SOURCE_POLICY=cpt python preprocess.py`, repeating with `sft` or `paw`
   for the corresponding pools. For SciPAW, include the arXiv `version`
   and reference metadata (`references`, `references_chars` or
   `parse_metrics.num_bib_entries`). A recovered `latex_source` takes
   precedence over `content` for SciPAW. It retains citations, labels and
   tables used in the paper context. Training text is cleaned separately.
2. For CPT, run `python filter_cpt_source.py` to retain paper bodies scoring
   at least 4 out of 5. Then run `python synthesize_cpt.py` once per generator.
   The generator summarizes sections in parallel, then infers one writing
   request from the ordered summaries. It generates the plan, all section
   deliberations and the optional abstract review in one parallel batch.
   The target starts with the plan and the summaries under their original
   headings. Each deliberation precedes its cleaned section in source order.
   The review and abstract follow when available. Set `CPT_MAX_WORKERS`
   to cap concurrent calls per paper (default 8, use 1 for serial execution).
   Sampled outputs and resulting counts can vary.
3. For SFT, run `python score_and_balance.py` and `python synthesize_sft.py`.
   The first script checks the reported full-pool counts. The second samples
   three suitable tasks per paper from the 29 in `task_catalog.py` and applies
   programmatic and semantic checks. The accepted records go to
   `results/sft.accepted.jsonl`.

   Each batch uses a run fingerprint and a hash of the paper ID, title,
   abstract and cleaned body. The planner checks for supporting passages,
   shuffles eligible tasks in catalog order and samples without replacement.
   The default fingerprint describes a new run. For a historical batch set
   `SFT_RUN_FINGERPRINT` to its manifest fingerprint. For a continuation,
   set `SFT_PRIOR_ATTEMPTS` to a JSONL file with one `paper_id` and `task_type`
   per previous attempt, including rejected attempts. Use a fresh output
   directory for each batch. The released examples contain accepted tasks
   from multiple batches. To reuse the same examples, load the release below.

4. For the mixed writing recipe, run `python build_writing_mixture.py` with
   `data/deepwriting_20k.jsonl` and `data/openthoughts_official_15k.jsonl`.
   The mixture combines 10K accepted examples, 10K DeepWriting examples and
   the same 15K OpenThoughts examples used by the baseline. For that baseline
   set `PROJECT_COUNT=0`, `DEEPWRITING_COUNT=20000` and change `OUTPUT_JSONL`.
5. To construct SciPAW-Bench, run `python build_paw_bench.py` on the held-out
   pool with the balanced SFT pool available for exclusion checks. Then run
   `python compile_paw_checks.py`. Task assignment starts from the selected
   papers in source pool order, shuffles them with seed 20260630 and favors
   the least frequent eligible task types. In the study 736 papers received
   assignments. One was excluded during quality review, leaving 735 papers.
   The remaining papers kept their original assignments. A new generation
   run can produce different counts. For the released tasks, use
   `prepare_scipaw.py` instead.

## Using the released SFT examples

If you only need the public SFT examples, you can skip data generation.
The dataset already includes each request, material and assistant answer.
To export the training split to the JSONL format consumed by the packer,
run the following from the repository root with `datasets` installed.

```python
from datasets import load_dataset
from common import DATA_ROOT, write_jsonl

rows = load_dataset("xqkkk/Paper-Unfolding-SFT-60K", split="train", streaming=True)
write_jsonl(DATA_ROOT / "sft.public.jsonl", rows)
```

For training on this split, set the following in `prepare_training_data.py`.
Use a separate recipe for this public subset. The mixed recipe in the study
uses additional examples and two third-party datasets.

```python
DATA_KIND = "sft"
INPUT_SOURCES = (
    {"path": DATA_ROOT / "sft.public.jsonl", "content": "messages", "token_budget": None},
)
OUTPUT_DATASET = RESULTS_ROOT / "tokenized_sft_public"
```

## Packing and training

Set `DATA_KIND`, `INPUT_SOURCES` and `OUTPUT_DATASET` in
`prepare_training_data.py` to match the selected recipe, then run
`python prepare_training_data.py`. Each input specifies a path, content kind
and token budget. Use Python `None` as the budget to consume the whole file.

The packer randomly samples documents without replacement for each
budgeted source, including the 30B trajectory sample. It shuffles JSONL
byte offsets with a single Python random generator seeded with 42, visiting
sources in recipe order. Use seekable, uncompressed files. The index uses
about eight bytes per document for the current source. The packer counts
valid tokens after truncation and keeps the document that reaches or
crosses the budget. A separate shuffle mixes selected records for packing.
Reproducing a particular sample requires the same input rows and ordering.

* For CPT, the two `messages` fields store a request and target. The encoder
  tokenizes the request, blank line and target separately without chat
  markers, masking the request and separator. A `text` source receives loss
  on every token. This includes FineWeb-Edu in the trajectory mixture.
* For SFT, use `messages` and assistant-only chat supervision. The packer
  rejects overlength SFT examples and right-truncates CPT records at 65,536
  tokens. Packed rows carry segment and position IDs. The external engine
  must isolate attention between documents and respect the supplied labels.

| Recipe in `configs/` | Input |
|---|---|
| `cpt.yaml` | 30B trajectory tokens plus 20B FineWeb-Edu tokens |
| `cpt_context_only.yaml` | 30B synthesized context tokens from 9B plus 20B FineWeb-Edu tokens |
| `cpt_plain_paper.yaml` | 30B cleaned body tokens plus 20B FineWeb-Edu tokens |
| `cpt_fineweb_edu.yaml` | 50B FineWeb-Edu tokens |
| `deepwriting_sft.yaml`, `writing_sft.yaml` | Baseline and mixed writing sets |
| `reasoning_sft.yaml`, `paper_reading_sft.yaml` | OpenThoughts and SmolTalk2 no-think |

For the 9B context ablation, use the same 9B trajectory file and set
the first source's `content` to `context_only`. Each trajectory stores
`source_spans` as character offsets in its assistant text. The packer
removes verbatim sections and the abstract at those offsets before
tokenization. The plan, outlines, deliberations and abstract review stay in
place. The request stays masked. Set the output path to
`results/tokenized_cpt_context_only_64k` for this run.

Start CPT from Qwen2.5-7B. For SFT set `model_name_or_path` to the intended
base or CPT checkpoint. Set `TRAIN_CONFIG` to the YAML path and
`TRAIN_BACKEND_COMMAND` to your engine's launch command. Running
`python train.py` validates the recipe and dataset metadata, then passes the
absolute recipe path to that engine in `TRAIN_CONFIG_PATH`.

## Evaluation

`python prepare_eval_data.py` downloads external writing and paper QA data.
Review `configs/evaluation.yaml` before running `evaluate.py`. For example,
to evaluate one benchmark with a local checkpoint, run

```bash
MODEL_PATH=/path/to/checkpoint EVAL_BENCHMARKS=writingbench python evaluate.py
```

For a newly generated SciPAW pool, the default recipe samples 300 tasks
with seed 42 in generation order. The study's 500-task split adds 200 tasks
drawn from the remaining positions with seed 43. For the full original
2,940 tasks, add `task_index: /path/to/task_index.csv` to the SciPAW entry
in the evaluation YAML and set `sample_size` to 300 or 500. The loader
verifies both draws against the published index and selects by task ID,
so reordering the file does not change membership. This requires the
original tasks and their IDs. For the public subset, follow the
[split guide](README.md#scipaw-bench). It uses the same index and keeps
only tasks with redistributable source material.

The writing average weights WritingBench Full, the SciPAW-Bench rubric, the mean of the
two HelloBench subsets, and LongBench-Write quality equally. Checklist pass
rate is separate. GPT-5.5 with medium reasoning effort is the default judge.
To rescore the same outputs with Gemini 3.1 Pro or Seed 2.0 Pro, point
`EVAL_RESPONSES_FROM` at the previous run directory under
`results/evaluation/<model>/<run_id>/`. Set the judge endpoint, model and
supported `EVAL_JUDGE_REASONING_EFFORT` (use `none` to omit it).

Qasper uses token F1 and QASA uses ROUGE-L. LongBench v2 and the reasoning
benchmarks require `LM_EVAL_COMMAND="python lm_eval_adapter.py"`. Install the
[official LiveCodeBench runner](https://github.com/LiveCodeBench/LiveCodeBench)
separately and set `LIVECODEBENCH_DIR` to its checkout for the reasoning suite.
