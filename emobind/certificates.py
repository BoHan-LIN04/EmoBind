"""Agreement certificates for square, one-message-per-source panels."""


def _panel_local(S, blank):
    """Validate, mask a copy of the raw scores and return log L."""
    import numpy as np
    from scipy.special import logsumexp

    if np.ma.is_masked(S):
        raise ValueError("Use explicit finite scores and specify blank separately.")
    x = np.asarray(S)
    if (
        x.ndim != 2
        or x.shape[0] != x.shape[1]
        or len(x) < 2
        or x.dtype.kind not in "fiu"
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected a finite real n by n log-odds matrix, n >= 2.")
    if (
        isinstance(blank, (bool, np.bool_))
        or not isinstance(blank, (int, np.integer))
        or not 0 <= blank < len(x)
    ):
        raise ValueError("blank must be a zero-based column index.")
    if x.dtype.kind in "iu" and max(abs(int(x.min())), abs(int(x.max()))) > 2**53:
        raise ValueError("Integer log odds exceed exact float64 precision.")
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        z = x.astype(np.float64, copy=True)
        z[:, blank] = 0.0
        # Center first so a large common column offset cannot swallow log Z.
        z -= z.max(axis=0, keepdims=True)
        if not np.isfinite(z).all() or np.spacing(max(1.0, -z.min())) > 1.0e-9:
            raise ArithmeticError("Score range too large for the certificate tolerance.")
        return z - logsumexp(z, axis=0, keepdims=True)


def _panel_result(
    log_local, q, blank, gain, upper, other, candidate, completion=None, skip=None
):
    """Apply the same guarded comparisons to both types of upper bound."""
    import numpy as np
    from scipy.special import logsumexp

    tie, slack, rho = 1.0e-10, 1.0e-7, 0.9
    with np.errstate(under="ignore"):
        # Test the additive offsets that make gain common to all permutations.
        delta = q - log_local
        err = delta - delta[:, :1] - delta[:1, :] + delta[0, 0]
        if (
            not np.isfinite(q).all()
            or not np.isfinite([gain, upper]).all()
            or np.max(np.abs(logsumexp(q, axis=0))) > 1.0e-9
            or np.max(np.abs(err)) > 1.0e-8
            or abs(delta.mean() - gain) > 1.0e-8
            or upper + 1.0e-8 < max(0.0, gain)
            or (other is not None and not (-1.0e-8 <= other <= upper + 1.0e-8))
        ):
            raise ArithmeticError("Unreliable forecast or score bounds.")
    lower = max(0.0, float(gain))  # Local is also feasible.
    upper = max(lower, float(upper))
    other = None if other is None else max(0.0, float(other))
    top = q.argmax(axis=0)
    unique = ((q.max(axis=0) - q) < tie).sum(axis=0) == 1
    prediction = int(top[blank]) if unique[blank] else None
    agrees = candidate is not None and prediction == candidate
    if completion is not None:
        agrees = agrees and unique.all() and np.array_equal(top, completion)
    same = bool(agrees and gain > other + slack)
    forced = bool(same and rho * gain > other + slack)
    retained = bool(skip is None and gain >= rho * upper + slack)
    return dict(
        status=skip or ("certified" if same else "unresolved"),
        scope="all" if skip or completion is not None else "blank",
        prediction=prediction,
        candidate=candidate,
        completion=completion,
        label=candidate if same else None,
        labels=completion if same else None,
        same=same,
        forced=forced,
        retained=retained,
        log_q=q,
        gain=float(gain),
        lower=lower,
        upper=upper,
        other=other,
    )


def one_row_check(S, blank):
    """Try to certify every column by changing one source's weight.

    S[i,j] is a finite raw log odds for source i and message j, averaged
    over answer orders. Both indices start at zero. We zero column blank
    before normalizing. Assume exactly one message from each source.

    The returned prediction is the proposed forecast's unique blank leader,
    or None on a tie. candidate is the source left by the visible winners
    and completion lists their proposed source indices in column order.
    Only label and labels require certification. They are None on failure.
    If visible winners tie or collide, we return Local with a loose upper
    bound from uniform permutation weights. No full solve is run here.

    same proves agreement with the unique leaders of the balanced solution.
    forced proves agreement for every forecast with gain >= 0.90 C, ruling
    out even tied alternatives. Both cover the entire panel in this check.
    retained separately proves the current forecast earns >= 0.90 C.
    False means unresolved. None of these flags proves correct authorship.

    log_q contains the proposed log probabilities. Keep logs for scoring,
    since exponentiating very small entries may round them to zero.
    gain is their worst mean log score gain over Local in nats per message.
    lower and upper bracket its optimal value C. other caps the gain of
    forecasts allowing a competing leader in any column of completion.
    Tests use a 1e-7 numerical guard, without directed interval arithmetic.
    """
    import numpy as np
    from scipy.special import logsumexp

    log_local = _panel_local(S, blank)
    n = len(log_local)
    vis = np.arange(n) != blank
    best, winners = log_local.max(axis=0), log_local.argmax(axis=0)
    used = np.bincount(winners[vis], minlength=n)
    tied = np.any(((best[vis] - log_local[:, vis]) < 1.0e-10).sum(axis=0) > 1)
    if tied or used.max() > 1:
        return _panel_result(
            log_local,
            log_local,
            blank,
            0.0,
            -np.log(n) - log_local.mean(),
            None,
            None,
            skip="visible_tie" if tied else "collision",
        )
    left = int(used.argmin())
    winners[blank] = left
    with np.errstate(under="ignore", invalid="raise", over="raise"):
        # log t stays finite even when the unclaimed row has tiny leakage.
        shift = 0.5 * (np.log(n - 1.0) - logsumexp(log_local[left, vis]))
        z = log_local.copy()
        z[left] += shift
        normal = logsumexp(z, axis=0)
        q = z - normal
        # Evaluate the blank term directly to avoid subtracting large shifts.
        B = np.log(n) - np.logaddexp(0.0, np.log(n - 1.0) - shift) - normal[vis].sum()
        U = np.log(n) - best[vis].sum()
    return _panel_result(
        log_local, q, blank, B / n, U / n, (U - np.log(2.0)) / n, left, tuple(winners.tolist())
    )


def iterate_check(S, blank, cycles=5):
    """Check the blank after exactly cycles row/column normalization pairs.

    Inputs and outputs follow one_row_check. Here same and forced certify
    only the blank, so labels and completion are always None. prediction
    comes from the current iterate Q. candidate is the unique blank leader
    of the doubly stochastic bound D. other caps the gain if a different
    source can lead the blank, including a tie. A tie in D leaves candidate
    and other unset. retained still concerns the whole mean score of Q.

    Inspect label for a certified source and prediction for an unverified
    choice. These flags describe this cycle only. An unresolved check can
    be followed by more cycles or full balancing. Probability underflow
    while forming D raises ArithmeticError.
    """
    import numpy as np
    from scipy.special import logsumexp, xlogy

    if (
        isinstance(cycles, (bool, np.bool_))
        or not isinstance(cycles, (int, np.integer))
        or cycles < 1
    ):
        raise ValueError("cycles must be a positive integer.")
    log_local = _panel_local(S, blank)
    q, n = log_local, len(log_local)
    with np.errstate(under="ignore", invalid="raise", over="raise", divide="raise"):
        for _ in range(cycles):
            q = q - logsumexp(q, axis=1, keepdims=True)
            q -= logsumexp(q, axis=0, keepdims=True)
        p = np.exp(q)
        if np.any(p == 0.0):
            raise ArithmeticError("Underflow while constructing the dual bound.")
        s = p.sum(axis=1, keepdims=True)
        h = s.max()
        D = (p + (h - s) / n) / h
        if (
            np.any(D <= 0.0)
            or np.max(np.abs(D.sum(axis=0) - 1.0)) > 1.0e-12
            or np.max(np.abs(D.sum(axis=1) - 1.0)) > 1.0e-12
        ):
            raise ArithmeticError("Unreliable doubly stochastic bound.")
        u = (xlogy(D, D) - D * log_local).sum() / n
        b, a = np.sort(D[:, blank])[-2:]
        candidate = other = None
        if a - b >= 1.0e-10:
            candidate = int(D[:, blank].argmax())
            m = (a + b) / 2.0
            d = max(0.0, xlogy(a, a / m) + xlogy(b, b / m))
            other = u - d / n
    return _panel_result(log_local, q, blank, (q - log_local).mean(), u, other, candidate)


def selfcheck():
    """Demonstrate that predicting a source can precede certifying it."""
    import numpy as np

    S = np.diag([12.0, 11.0, 10.0])
    fast = one_row_check(S, 2)
    early = iterate_check(S, 2)
    later = iterate_check(S, 2, cycles=10)
    if fast["labels"] != (0, 1, 2) or not fast["forced"] or not fast["retained"]:
        raise AssertionError("Expected a certified completion.")
    if early["prediction"] != 2 or early["label"] is not None:
        raise AssertionError("Expected a prediction without a certificate.")
    if later["label"] != 2 or later["labels"] is not None or later["retained"]:
        raise AssertionError("Expected only a blank certificate, no score proof.")
    tied = np.zeros((3, 3))
    collision = tied.copy()
    collision[0, :2] = 8.0
    for scores, reason in ((tied, "visible_tie"), (collision, "collision")):
        if one_row_check(scores, 2)["status"] != reason:
            raise AssertionError("Expected the one-row test to abstain.")
        if iterate_check(scores, 2)["label"] is not None:
            raise AssertionError("Symmetric blank leaders cannot be certified.")
    return {"one_row": fast, "cycle_5": early, "cycle_10": later}
