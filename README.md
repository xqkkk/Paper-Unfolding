[![Unfolding Scientific Papers](docs/preview.png)](https://xqkkk.github.io/Paper-Unfolding/)

[Paper PDF](https://xqkkk.github.io/Paper-Unfolding/paper.pdf) · [arXiv](https://arxiv.org/abs/2608.25826) · [Project page](https://xqkkk.github.io/Paper-Unfolding/) · [SFT data](https://huggingface.co/datasets/xqkkk/Paper-Unfolding-SFT-60K) · [SciPAW-Bench](https://huggingface.co/datasets/xqkkk/SciPAW-Bench) · [Pipeline guide](PIPELINE.md)

# Unfolding Scientific Papers: Reconstructing the Writing Process of Whole Documents for Continued Pretraining

Qiankai Xu, Qiguang Chen, Zixin Su, Wenhao Huang, Yue Gao, Jiaheng Liu, Ge Zhang

How can a model learn the decisions behind a finished paper? We turn each
paper into a writing trajectory. A generator infers a request and a plan,
then explains what each section should convey just before the student reads
that section. The original prose stays intact.

## From LaTeX to training data

```bash
git clone https://github.com/xqkkk/Paper-Unfolding.git
cd Paper-Unfolding
python -m pip install -r requirements.txt
```

Start with one source record per paper. The [pipeline guide](PIPELINE.md#preparing-data)
describes the input schema, overlap checks and model endpoints. After setting
up the inputs and endpoints, run the following stages in order.

```bash
SOURCE_POLICY=cpt python preprocess.py
python filter_cpt_source.py
python synthesize_cpt.py
```

The generator summarizes the sections, infers a writing request and
constructs the plan, section deliberations and abstract review.
The training sequence alternates deliberations with the original prose.
[prepare_training_data.py](prepare_training_data.py) tokenizes and packs
the sequences, masking the initial request and separating documents.

## Public data

### SciPAW-Bench

The [Scientific Paper-Anchored Writing Benchmark](https://huggingface.co/datasets/xqkkk/SciPAW-Bench)
pairs academic writing tasks with source material when required, grading rubrics
and checklists. The public release covers all 15 task types.

| Public split | Tasks | Selection |
|---|---:|---|
| `paper_300` | 128 | Public tasks from the main 300-task evaluation |
| `paper_500` | 222 | Public tasks from the extended 500-task evaluation |
| `full` | 1,336 | All public tasks from the 2,940-task benchmark |

Prepare a split on CPU with Python 3.11 or later. This verifies task IDs,
source attribution, prompts, weights and checker syntax, then writes a
configuration that uses exactly those tasks in their original order.

```bash
python -m pip install 'huggingface_hub>=0.26,<2' 'PyYAML>=6,<7'
python prepare_scipaw.py --split paper_300
```

Pass `--local-dir /path/to/SciPAW-Bench` for offline use with an existing
dataset checkout. For a GPU evaluation, install the model dependencies and
configure the judge as described in [the pipeline guide](PIPELINE.md#model-access).

```bash
python -m pip install -r requirements.txt
MODEL_PATH=/path/to/checkpoint EVAL_CONFIG=data/scipaw/paper_300.yaml python evaluate.py
```

Report the split and task count alongside your scores. Evaluation runs Python
checklist rules, so use trusted files and an isolated environment. The
preparation command only parses the rules.

### Paper Unfolding SFT

The [training set](https://huggingface.co/datasets/xqkkk/Paper-Unfolding-SFT-60K)
contains 60,088 examples across 29 task types. The `our_mixed` split identifies
3,132 of those examples used in our mixed writing recipe. Each example pairs a
user request with a deliberation and an answer. Install `datasets` to stream examples or
[export them for packing](PIPELINE.md#using-the-released-sft-examples).

```python
from datasets import load_dataset

examples = load_dataset("xqkkk/Paper-Unfolding-SFT-60K", split="train", streaming=True)
row = next(iter(examples))
print(row["task_type"], row["context_mode"])
print(row["messages"][0]["content"][:300])
```

## Build and test

[The pipeline guide](PIPELINE.md) covers paper recovery, data generation,
tokenization, packed training and evaluation. The training launcher checks
the input format and passes a YAML recipe to a distributed engine you supply.

| Stage | Entry points |
|---|---|
| Recover and filter papers | [preprocess.py](preprocess.py), [filter_cpt_source.py](filter_cpt_source.py) |
| Reconstruct writing trajectories | [synthesize_cpt.py](synthesize_cpt.py), [prompts.py](prompts.py) |
| Build SFT data | [score_and_balance.py](score_and_balance.py), [synthesize_sft.py](synthesize_sft.py), [build_writing_mixture.py](build_writing_mixture.py) |
| Construct SciPAW-Bench | [build_paw_bench.py](build_paw_bench.py), [compile_paw_checks.py](compile_paw_checks.py) |
| Pack and train | [prepare_training_data.py](prepare_training_data.py), [configs](configs), [train.py](train.py) |
| Evaluate | [prepare_scipaw.py](prepare_scipaw.py), [prepare_eval_data.py](prepare_eval_data.py), [evaluate.py](evaluate.py) |

For offline tests, install the two test dependencies. The suite uses small
synthetic records and scripted model replies, with no API keys or GPU.

```bash
python -m pip install -r requirements-test.txt
python -m pytest -q
```

## Citation

```bibtex
@misc{xu2026unfolding,
  title={Unfolding Scientific Papers: Reconstructing the Writing Process of Whole Documents for Continued Pretraining},
  author={Qiankai Xu and Qiguang Chen and Zixin Su and Wenhao Huang and Yue Gao and Jiaheng Liu and Ge Zhang},
  year={2026},
  eprint={2608.25826},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2608.25826}
}
```

## License

Project code is available under [Apache 2.0](LICENSE). See [NOTICE](NOTICE)
for third-party prompts and licenses. The dataset cards document CC BY 4.0
terms and attribution for the released examples and tasks. Source papers,
models and external benchmarks retain their own licenses.
