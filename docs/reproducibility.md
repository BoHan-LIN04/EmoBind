# Reproducing the experiments

Run commands from the checkout root. The small Python package implements the method. The frozen scripts in [reproduction](../reproduction/) preserve the numerical analysis associated with this version of the manuscript.

## Choose a level of verification

| Goal | Command | Input |
|---|---|---|
| Inspect one recorded decision | `python -m emobind` | Three source scores per message |
| Recompute the main comparison | `python reproduce.py` | Bundled `data/table4.npz` |
| Export unrounded results | `python -m examples.main_table --json` | Same compact file |
| Install and authenticate the archive | `python reproduce.py --download --hash-only` | [v1.0.0 release](https://github.com/BoHan-LIN04/EmoBind/releases/tag/v1.0.0) |
| Use an offline copy | `python reproduce.py --archive /path/to/replication.zip --hash-only` | Original ZIP |
| Replay all modules after installation | `python reproduce.py --full --jobs 2` | Installed numerical records |
| Compare the full and compact inputs | `python -m examples.export_table4` | Installed `scores.npz` |
| Compare 1,152 fixed-priority requests against the reference API | `python -m examples.verify_api` | Installed archive |
| Require exact reference text | `python reproduce.py --full --exact-logs` | Reference software stack |

The reference run used Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1 and scikit-learn 1.6.1. Install the numerical packages with `python -m pip install -r requirements.txt` in a fresh environment. The portable replay checks assertions and reports differences in printed logs. The strict option also treats a text difference as a failure. Different BLAS libraries can change the last digits.

`replication.zip` has 134,019,079 bytes. Its SHA-256 digest is

```text
8a790a090e18e103d2d4a06549d707297338a9db3a348efd5913fd025fe87ad0
```

The [installer](../reproduce.py) checks the archive, compares the embedded manifest with the checkout and stages only ten named data files. It refuses to replace differing local files. The scripts and reference logs are already in the checkout. Keep the frozen files unchanged and make experimental modifications in a separate copy. The manifest also records the corresponding PDF and TeX archive digests. Neither manuscript file is needed to run the code.

## From the paper to the code

Use `python reproduce.py --only NAME` with any of the module names below. Multiple names can follow `--only`.

| Analysis | Modules | What to inspect |
|---|---|---|
| Exchange geometry, check selection, team outcomes | [findings](../reproduction/findings.py), [readout](../reproduction/readout.py) | Composition error over 3,584 coordinates, responsibility swap, answer-code controls |
| Three-person records | [generate](../reproduction/generate.py), [reports](../reproduction/reports.py), [contrasts](../reproduction/contrasts.py) | Record construction, raw response parsing, alternative checks |
| Joint attribution | [emobind](../reproduction/emobind.py), [replay](../reproduction/replay.py) | Source weights, priority, potential outcomes and paired comparisons |
| Science questions | [quiz](../reproduction/quiz.py), [openbook](../reproduction/openbook.py) | Drafts, topic omissions, independent replacements and decisions |
| Additional checks | [attribution](../reproduction/attribution.py), [routing_soft](../reproduction/routing_soft.py), [corpora](../reproduction/corpora.py) | Alternative attribution rules, priority sensitivity and corpus groups |
| Printed results | [tables](../reproduction/tables.py) | Rendered numerical rows and prose macros against their hashes |

The representation analysis uses the archived hidden states. The deployable attribution API only needs link scores. The intervention and code-order controls have separate outputs. Check both when interpreting a change in a letter probability. The table verifier checks the generated rows and numerical macros. It does not check literal numbers in free text.

For a concrete report or the retention plot, install the archive first. The second command also needs Matplotlib.

```bash
python reproduction/reports.py --tag 25 --scene 0
python reproduction/retention_plot.py reproduction retention.pdf
```

## How Table 4 is computed

[export_table4.py](../examples/export_table4.py) reads the pinned score archive, computes replacement outcomes and extracts exactly 16 arrays. They contain only numerical values. The main calculation uses four arrays per dataset and reader.

| Array suffix | Shape | Meaning |
|---|---|---|
| `links` | `N × 3 × 3 × 2 × 2` | Source, message, Yes/No order and answer letter |
| `reactions` | `N × 3 × 2 × 2` | Other model's affect judgments under the two orders |
| `choices` | `N × 8 × 3 × 3` | All binary reaction patterns, cyclic orders and A/B/C logits |
| `outcome` | `N × 3` | Correctness after replacing each answer minus draft correctness |

1. Align the two letter orders and average the Yes-minus-No logit differences. Mask one heading by setting its column to zero. Repeat for each possible omission.
2. Compute independent, elimination, row-normalized, maximum weight and balanced attributions on the same inputs. The balanced rule scales a nonnegative matrix to unit row and column sums. Selecting leaders in separate columns can still give the same leader twice.
3. In a mixed triple, the identity of the dissenter determines the entire binary reaction pattern. Marginalize over tied candidates. Undo the three answer rotations and average their choice probabilities. For unanimous triples every method uses the same reaction pattern.
4. Compute the expected change in correctness for the chosen replacement. Multiply by 100 for Net. The outcome vector is used only to evaluate a request. ID uses the original source index to score the dissenter vote only after attribution.
5. Average the three masks before resampling. OpenBookQA has 332 triples and uses 10,000 paired draws of triples with seed `27122903`. ARC-Easy has 784 triples in 98 blocks of 24 questions. Resample whole blocks with seed `27123160`. The intervals have coverage 99.17% and 98.75% after the respective six- and four-contrast adjustments.

A mean log-score guarantee is a property of the complete probability forecast under the one-message-per-source assumption. Top-author accuracy and corrections per request are measured separately. Several rules can agree on a top author while assigning different weights. If a source can issue multiple messages or a candidate is absent, a square balanced matrix can impose an incorrect constraint.

## Running a new request

The [illustrative panel](../examples/panel.json) contains three question stems in Morgan, Riley, Taylor order and three unsigned threads in arbitrary order. Each thread is a heading and a reaction bit. A missing heading is `null`. Disappointment is `1` and pleasure is `0`. This hand-written panel demonstrates the interface and does not enter any reported result.

```bash
python -m pip install "torch==2.6.0" "transformers==4.51.3"
python -m examples.local_reader --checkpoint /path/to/local/Qwen3-8B --device cuda:0
```

Use a separate environment with a compatible PyTorch build for your device. The adapter accepts a local Qwen2.5-Instruct or Qwen3 text checkpoint, uses BF16 and disables thinking for Qwen3. It reads logits from the final prompt position. No model is fetched. With one omission a request requires twelve binary prompts and three rotated choice prompts. Set `--rule local` to change only the assignment rule. A live run uses one tie draw, configurable by `--tie-draw`. The table analytically averages ties.

For another model, provide a function `reader(messages, letters)` returning one finite logit per requested letter in the given order, then call `select_question(stems, threads, reader)`. The reader receives no gold field, replacement outcomes or source labels for the unsigned messages.

## Numerical conventions

Science decisions compare log weights. The older three-field protocol uses an absolute probability tie tolerance of `1e-10`. `request(scores, margins, mode="paper")` preserves this behavior. Near saturation, comparing probabilities can yield ties among different logits. Use `mode="log"` for a sensitivity check on the log odds of the mean probability. Keep that check separate from the paper results.

To compare all 3,984 OpenBookQA request traces as well, run `python -m examples.verify_api --upstream /path/to/parquet` with PyArrow installed. Put `openbook-test.parquet`, `openbook-validation.parquet` and ARC-Challenge’s `train.parquet`, `validation.parquet` and `test.parquet` in that directory. The verifier checks the original file hashes and reconstructed prompt sequence. Each trace looks up previously logged logits. Repeated uses of the same questions and scores are included.

The optional raw-corpus checks require upstream data obtained under the original licenses. File names, revisions, SHA-256 digests and individual prompt checks are described in the [frozen guide](../reproduction/README.md). Human conversations are represented by hashes and identifiers in the numerical archive. No checkpoint, authentication material or source benchmark distribution is required for the numerical replay.
