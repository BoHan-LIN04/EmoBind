# EmoBind

**Same Emotions, Different Decisions: How Emotion Attribution Shapes Multi-Agent Reasoning**

[中文说明](docs/README.zh-CN.md) · [Reproduction guide](docs/reproducibility.md) · [Numerical archive](https://github.com/BoHan-LIN04/EmoBind/releases/tag/v1.0.0) · [Citation](CITATION.cff)

A team gets one more chance to check its work. If one agent sounds disappointed, which answer should the team revisit? Exchanging the same reactions between agents changes the answer. This repository contains the controlled experiments, an implementation of joint attribution, and an offline replay of the resulting verification decisions.

![EmoBind example. Changing Riley's statement moves the most likely source of confusion from Casey to Morgan.](docs/method.png)

*Only Riley's statement changes. Morgan and Casey keep their original local scores for confusion. Once the other statements enter the calculation, the leading source of confusion changes.*

## Quick start

Python 3.9+ with NumPy and SciPy is enough to run the example, reproduce the main table and run the tests. No GPU, model download or API key is required.

```bash
git clone https://github.com/BoHan-LIN04/EmoBind.git
cd EmoBind
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m emobind
python reproduce.py
python -m unittest discover -s tests -v
```

The first example uses a recorded OpenBookQA triple. The disappointed agent's topic heading is missing. The two remaining headings help identify Riley. The probability of checking Riley's question rises from **39.46% to 90.95%** in this example. These numbers describe a decision on one triple.

## Main experiment

Three agents each send one unsigned reaction. We remove one topic heading at a time. Every attribution rule receives the same link scores. The reader can request a new solution for one question.

| Dataset | Reader | ID · independent | ID · EmoBind | Net · independent | Net · EmoBind | Δ Net [paired interval] |
|---|---|---:|---:|---:|---:|---:|
| OpenBookQA | Qwen2.5 | 74.84 | 95.18 | 21.94 | 26.63 | +4.69 [3.08, 6.34] |
| OpenBookQA | Qwen3 | 72.13 | 94.35 | 14.92 | 17.39 | +2.47 [1.20, 3.75] |
| ARC-Easy | Qwen2.5 | 71.56 | 92.09 | 10.82 | 12.92 | +2.10 [1.40, 2.87] |
| ARC-Easy | Qwen3 | 72.42 | 94.29 | 10.80 | 13.02 | +2.22 [1.49, 3.00] |

**ID** is the percentage of correct dissenter identifications among triples with mixed reactions. **Net** is corrections minus new errors per 100 requests across all triples. Intervals adjust for six OpenBookQA contrasts and four ARC-Easy contrasts. The unweighted mean improvement over independent attribution is **21.24 percentage points in ID** and **2.87 net corrections per 100 requests**.

`python reproduce.py` computes all five rows of Table 4, including elimination, row normalization and maximum weight matching. Maximum weight matching and EmoBind give the same dissenter votes on these panels. The [analysis](docs/reproducibility.md) explains the distinction between a leading author and a full attribution forecast.

## Use EmoBind on your own scores

Rows denote sources and columns denote unsigned messages. Each source contributes exactly one message. A missing heading makes the corresponding column uninformative.

```python
import numpy as np
from emobind import attribute

scores = np.diag([12.0, 11.0, 10.0])  # illustrative source-by-message scores
fit = attribute(scores, blank=2)      # omit the third heading
print(fit.local_votes[:, 2])         # equal votes for all sources
print(fit.joint_votes[:, 2])         # [0. 0. 1.]
print(fit.route([0., 0., 1.]))       # follow the third message
```

Use `mean_log_odds` for paired Yes/No logits with the option order reversed. `attribute` balances scores across both sources and messages. `fit.joint` contains the weights and `fit.joint_votes` splits a unit vote among the leaders of each column. `fit.gain` measures the worst-case improvement in mean log score over independent attribution under a one-to-one assignment. It does not guarantee a correct decision on every example.

The [local Qwen adapter](examples/local_reader.py) shows how to run a new panel. The [API](emobind/science.py) also accepts any callback that supplies next-token letter logits.

## Full numerical replay

Use a fresh Python 3.9–3.12 environment for the pinned dependencies. Run from the repository root.

```bash
python -m pip install -r requirements.txt
python reproduce.py --download --full --jobs 2
```

The [v1.0.0 archive](https://github.com/BoHan-LIN04/EmoBind/releases/download/v1.0.0/replication.zip) contains the recorded logits, states, experiment protocols, outcomes and reference logs. The installer verifies the pinned SHA-256 digest and the file manifest, then adds ten data files under `reproduction/`. Subsequent checks run offline.

```bash
# Use an existing archive instead of downloading it
python reproduce.py --archive /path/to/replication.zip --hash-only
# Recompute selected results
python reproduce.py --only findings readout reports
# Compare all 16 compact arrays with the original score archive
python -m examples.export_table4
```

The replay recomputes analyses from saved model outputs. Running the language models again requires separate checkpoints and, for some prompt checks, upstream datasets. See [reproduction instructions](docs/reproducibility.md) and the [archived experiment notes](reproduction/README.md).

## Repository guide

| Path | Contents |
|---|---|
| [emobind/](emobind/) | Attribution, verification choices, and bounds on competing authors |
| [examples/](examples/) | Main table, compact data export, and a local model example |
| [data/table4.npz](data/table4.npz) | Score and outcome arrays for the main comparison, under 1 MiB |
| [reproduction/](reproduction/) | Frozen analysis code, 13 reference logs and a manifest |
| [tests/](tests/) | Numerical, prompt, integrity and table regression tests |

## Citation and use

Please cite the paper by its title above and identify the software version using [CITATION.cff](CITATION.cff). The [MIT license](LICENSE) covers the software in this repository. Upstream corpora and model weights remain subject to their original terms. We distribute neither weights nor the source corpus files.
