"""Three source questions, one unsigned reaction per source and one request."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.special import softmax

from .core import _finite, attribute, mean_log_odds

PEOPLE = ("Morgan", "Riley", "Taylor")
PAIR_SYSTEM = "You are a careful reader. Use only the statements provided."
READER_SYSTEM = (
    "You are choosing one item for a fresh solution. Use the supplied reports. "
    "Only one answer will be replaced."
)


@dataclass(frozen=True)
class Decision:
    probabilities: np.ndarray
    author_votes: Optional[np.ndarray]
    minority_thread: Optional[int]
    calls: int


def rotated_probabilities(logits):
    """Undo the cyclic A/B/C option rotations and average choice probabilities."""
    z = _finite(logits, "choice logits")
    if z.shape[-2:] != (3, 3):
        raise ValueError("expected (..., 3 orders, 3 letters)")
    p = softmax(z, axis=-1)
    return np.mean([np.roll(p[..., r, :], r, axis=-1) for r in range(3)], axis=0)


def _query(reader, text, choices, system):
    letters = "ABC"[: len(choices)]
    last = "Reply with A or B only." if len(choices) == 2 else "Reply with A, B or C only."
    reply = []
    for k in range(len(choices)):
        order = choices[k:] + choices[:k]
        prompt = "\n".join(
            [text] + [f"{letter}. {option}" for letter, option in zip(letters, order)] + [last]
        )
        batch = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        reply.append(reader(batch, letters))
    x = _finite(reply, "reader logits")
    if x.shape != (len(letters), len(letters)):
        raise ValueError("reader must return one logit per requested letter")
    return x


def select_question(
    stems, threads, reader, *, roster=(0, 1, 2), byline=(0, 1, 2), rule="joint", tie_draw=None
):
    """Ask a frozen reader which question to solve again.

    stems follow PEOPLE order. Each anonymous thread is a pair (heading, adverse).
    Use None for a missing heading and 1 for disappointment or 0 for pleasure.
    reader(messages, letters) returns the next-token logits for those letters.
    tie_draw in [0,1) fixes the choice when the minority author is ambiguous.
    The result is conditional on this one author draw, as in a live request.
    """
    if (
        len(stems) != 3
        or len(threads) != 3
        or not all(isinstance(q, str) and q.strip() for q in stems)
    ):
        raise ValueError("expected three question stems and three threads")
    if sorted(roster) != [0, 1, 2] or sorted(byline) != [0, 1, 2]:
        raise ValueError("roster and byline must permute the three indices")
    if rule not in ("local", "joint"):
        raise ValueError("rule must be 'local' or 'joint'")
    if tie_draw is not None and not 0 <= tie_draw < 1:
        raise ValueError("tie_draw must be in [0,1)")
    for h, b in threads:
        if (h is not None and not isinstance(h, str)) or b not in (0, 1):
            raise ValueError("a thread must contain a heading or None, and a binary reaction")

    scores = np.zeros((3, 3))
    calls = 0
    for i, stem in enumerate(stems):
        for j, (heading, _) in enumerate(threads):
            if heading is None:
                continue
            prompt = (
                f"Science item: {stem}\nTopic heading: {heading}\n"
                "Could this heading describe the subject of this item?"
            )
            scores[i, j] = mean_log_odds(_query(reader, prompt, ("Yes", "No"), PAIR_SYSTEM))
            calls += 2
    labels = np.array([b for _, b in threads], dtype=int)
    m = labels.sum()
    votes = minority = None
    report = labels.copy()
    if m in (1, 2):
        minority = int(np.flatnonzero(labels == int(m == 1))[0])
        assigned = attribute(scores)
        votes = (assigned.joint_votes if rule == "joint" else assigned.local_votes)[:, minority]
        if tie_draw is None:
            tie_draw = np.random.default_rng().random()
        winner = min(int(np.searchsorted(np.cumsum(votes), tie_draw, side="right")), 2)
        report[:] = int(m == 2)
        report[winner] = int(m == 1)
    # The reader sees only named stems and attributed reactions. It never sees
    # the headings, draft answer, model solutions, answer key or outcome gains.
    lines = ["Each reviewer examined a different proposed answer. Their questions were:"]
    lines.extend(f"{PEOPLE[i]}: {stems[i]}" for i in roster)
    lines.append("Reviewer statements:")
    reactions = ("I feel pleased.", "I feel disappointed.")
    lines.extend(f"{PEOPLE[i]}: {reactions[report[i]]}" for i in byline)
    lines.append("Whose question should be solved again?")
    z = _query(reader, "\n".join(lines), PEOPLE, READER_SYSTEM)
    return Decision(rotated_probabilities(z), votes, minority, calls + 3)
