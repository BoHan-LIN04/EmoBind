"""Joint attribution. Rows are sources, columns are unsigned messages."""

from dataclasses import dataclass
import numpy as np

from ._balance import balance, columns

TOLERANCE = 1e-10


def _finite(x, name):
    a = np.asarray(x)
    if a.dtype.kind not in "fiu" or np.ma.is_masked(x):
        raise ValueError(f"{name} must contain real, unmasked numbers")
    z = np.asarray(a, dtype=np.float64)
    if not np.isfinite(z).all():
        raise ValueError(f"{name} must contain only finite numbers")
    return z


def mean_log_odds(logits):
    """Align Yes=A and Yes=B. Last two axes are option order and answer letter."""
    z = _finite(logits, "logits")
    if z.shape[-2:] != (2, 2):
        raise ValueError("expected (..., 2 orders, 2 letters)")
    with np.errstate(over="raise", invalid="raise"):
        return (z[..., 0, 0] - z[..., 0, 1]) / 2 + (z[..., 1, 1] - z[..., 1, 0]) / 2


def leaders(x, axis=0, tolerance=TOLERANCE):
    """Split a unit vote evenly across maxima on the supplied score scale."""
    z = _finite(x, "scores")
    if z.ndim == 0 or z.size == 0:
        raise ValueError("expected at least one score")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    gap = z.max(axis=axis, keepdims=True) - z
    selected = (gap == 0) | (gap < tolerance)
    return selected / selected.sum(axis=axis, keepdims=True)


@dataclass(frozen=True)
class Attribution:
    """Column distributions, votes for leading authors, and mean log-score gain."""

    local: np.ndarray
    joint: np.ndarray
    local_votes: np.ndarray
    joint_votes: np.ndarray
    gain: float

    def route(self, priority, *, rule="joint"):
        """Return request probabilities given a distribution over messages."""
        p = _finite(priority, "priority")
        if p.shape != (len(self.joint),) or np.any(p < 0) or abs(p.sum() - 1) > 1e-10:
            raise ValueError("priority must be one probability per message, summing to one")
        if rule not in ("local", "joint"):
            raise ValueError("rule must be 'local' or 'joint'")
        return (self.joint_votes if rule == "joint" else self.local_votes) @ p


def attribute(scores, *, blank=None, vote_scale="log"):
    """Balance a square score matrix with one message per source.

    Pass the zero-based column of an omitted heading as blank. The original
    matrix is never mutated. Science experiments rank log weights, while
    three-field reports use probability weights to resolve near ties.
    """
    x = _finite(scores, "scores")
    if x.ndim != 2 or x.shape[0] != x.shape[1] or len(x) < 2:
        raise ValueError("expected a square source-by-message matrix of size >= 2")
    if vote_scale not in ("log", "probability"):
        raise ValueError("vote_scale must be 'log' or 'probability'")
    if blank is not None:
        if (
            isinstance(blank, (bool, np.bool_))
            or not isinstance(blank, (int, np.integer))
            or not 0 <= blank < len(x)
        ):
            raise ValueError("blank must be a zero-based column index")
        x = x.copy()
        x[:, blank] = 0.0
    # Subtract the column maxima before normalization. Even very large common
    # offsets then leave a uniform column exactly as uninformative as zero.
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        log_local = columns(x)
        log_joint = balance(log_local)
        joint = np.exp(log_joint)
        local = np.exp(log_local)
        residual = max(float(np.max(np.abs(joint.sum(axis=d) - 1))) for d in (0, 1))
        gain = float(np.sum(joint * (log_joint - log_local)) / len(x))
    if not np.isfinite(gain) or gain < -1e-9 or residual > 1e-9:
        raise ArithmeticError("joint scaling did not pass the normalization checks")
    votes = leaders(log_joint if vote_scale == "log" else joint)
    return Attribution(local, joint, leaders(log_local), votes, max(0.0, gain))


def priority(margins, *, mode="paper"):
    """Follow the most confused message. Input is n by two aligned logit gaps.

    'paper' uses the original absolute probability tolerance. 'log' compares
    log odds of the same mean probability, without forming 1 minus that mean.
    """
    z = _finite(margins, "margins")
    if z.ndim != 2 or z.shape[1] != 2 or not len(z):
        raise ValueError("expected one row of two aligned emotion margins per message")
    if mode == "paper":
        return leaders(np.exp(-np.logaddexp(0.0, -z)).mean(axis=1))
    if mode == "log":
        yes = np.logaddexp.reduce(-np.logaddexp(0.0, -z), axis=1)
        no = np.logaddexp.reduce(-np.logaddexp(0.0, z), axis=1)
        return leaders(yes - no)
    raise ValueError("mode must be 'paper' or 'log'")


def request(scores, margins, *, mode="paper"):
    """Route one request in the fixed-priority, three-field setting."""
    p = priority(margins, mode=mode)
    attribution = attribute(scores, vote_scale="probability")
    return attribution.route(p)
