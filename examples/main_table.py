"""Rebuild Table 4 from logits, without a model or external data."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from emobind import attribute, leaders, mean_log_odds, rotated_probabilities

INPUT = Path(__file__).resolve().parents[1] / "data/table4.npz"
CHECKSUM = "9cb1a65c203ebdd318c57f6950dced346ecb9efedf56dd192696b6c8d0eabe8e"
RULES = ("Independent", "Elimination", "Row", "Hard", "EmoBind")
# Row i in a permutation matrix identifies the verifier of the message in column j.
PERMS = np.eye(3)[np.array(list(itertools.permutations(range(3))))]
DATASETS = {
    "openbook": ("OpenBookQA", 332, 27122903, 1, 6),
    "arc": ("ARC-Easy", 784, 27123160, 8, 4),
}
READERS = {"25": "Qwen2.5", "3": "Qwen3"}


def elimination(local, blank):
    """Average elimination over independent choices, including exact ties."""
    a, b = [j for j in range(3) if j != blank]
    p = np.zeros(3)
    for i in np.flatnonzero(local[:, a]):
        for k in np.flatnonzero(local[:, b]):
            free = np.ones(3)
            free[[i, k]] = 0
            p += local[i, a] * local[k, b] * free / free.sum()
    return p


def author_votes(scores, blank, j):
    """Return five distributions over the author of the minority reaction."""
    s = scores.copy()
    s[:, blank] = 0.0
    fit = attribute(s)
    local = fit.local_votes
    fill = elimination(local, blank) if j == blank else local[:, j]
    row = leaders(s[:, j] - logsumexp(s, axis=1))
    assignment = leaders(np.sum(PERMS * s, axis=(1, 2)))
    hard = assignment @ PERMS[:, :, j]
    return np.stack([local[:, j], fill, row, hard, fit.joint_votes[:, j]])


def paired_interval(delta, seed, block_size, tests):
    """Average masks before resampling. Keep every 24-question ARC block intact."""
    means = delta.reshape(-1, block_size).mean(axis=1)
    ids = np.random.default_rng(seed).integers(
        len(means), size=(10000, len(means)), dtype=np.int32
    )
    alpha = 0.025 / tests
    return np.quantile(means[ids].mean(axis=1), [alpha, 1 - alpha]).tolist()


def evaluate(inputs, dataset, tag):
    name, n, seed, block, tests = DATASETS[dataset]
    prefix = f"{dataset}_{tag}_"
    scores = mean_log_odds(inputs[prefix + "links"])
    adverse = mean_log_odds(inputs[prefix + "reactions"]) > 0
    choices = rotated_probabilities(inputs[prefix + "choices"])
    outcomes = inputs[prefix + "outcome"]
    if (
        scores.shape != (n, 3, 3)
        or choices.shape != (n, 8, 3)
        or adverse.shape != (n, 3)
        or outcomes.shape != (n, 3)
    ):
        raise ValueError("unexpected panel dimensions")
    net = np.zeros((n, len(RULES)))
    correct = np.zeros(len(RULES))
    mixed = 0
    hard_disagreements = 0
    for idx, (s, b, q, y) in enumerate(zip(scores, adverse, choices, outcomes)):
        m = int(b.sum())
        # The eight signed reader prompts are indexed by a three-bit number.
        if m == 0 or m == 3:
            net[idx, :] = q[0 if m == 0 else 7] @ y
            continue
        mixed += 1
        minority = int(np.flatnonzero(b == (m == 1))[0])
        # The source index is used for evaluation only. A message carries the
        # minority reaction. Its heading, if present, is all that scoring sees.
        alternatives = [4, 2, 1] if m == 1 else [3, 5, 6]
        value = q[alternatives] @ y
        for blank in range(3):
            votes = author_votes(s, blank, minority)
            correct += votes[:, minority]
            net[idx] += votes @ value / 3
            hard_disagreements += int(np.max(np.abs(votes[-1] - votes[-2])) > 1e-9)
    if mixed == 0:
        raise ValueError("no mixed triples for ID")
    points = net.mean(axis=0) * 100
    identity = correct * (100 / (3 * mixed))
    diff = 100 * (net[:, -1] - net[:, 0])
    return {
        "benchmark": name,
        "reader": READERS[tag],
        "triples": n,
        "mixed": mixed,
        "rules": {
            rule: {"id": float(identity[k]), "net": float(points[k])}
            for k, rule in enumerate(RULES)
        },
        "delta_id": float(identity[-1] - identity[0]),
        "delta_net": float(diff.mean()),
        "ci": paired_interval(diff, seed, block, tests),
        "coverage": 1 - 0.05 / tests,
        "hard_disagreements": hard_disagreements,
    }


def run():
    if hashlib.sha256(INPUT.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("Table 4 input digest differs from the release")
    with np.load(INPUT, allow_pickle=False) as a:
        rows = [evaluate(a, d, t) for d in DATASETS for t in READERS]
    return {
        "panels": rows,
        "mean_delta_id": float(np.mean([r["delta_id"] for r in rows])),
        "mean_delta_net": float(np.mean([r["delta_net"] for r in rows])),
    }


def main(as_json=False):
    result = run()
    if as_json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    print("Table 4 | ID (%) on mixed triples, net corrections per 100 requests on all triples")
    for r in result["panels"]:
        print(
            f"\n{r['benchmark']} · {r['reader']}  ({r['mixed']} mixed / {r['triples']} triples)"
        )
        for name, stats in r["rules"].items():
            print(f"{name:14} {stats['id']:6.2f} {stats['net']:6.2f}")
        lo, hi = r["ci"]
        print(
            f"Δ Net {r['delta_net']:+.2f}  [{lo:.2f}, {hi:.2f}]  {r['coverage']:.2%} paired interval"
        )
    print(
        f"\nUnweighted mean improvements: ID {result['mean_delta_id']:+.2f} pp, Net {result['mean_delta_net']:+.2f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    main(parser.parse_args().json)
