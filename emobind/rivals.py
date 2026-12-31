"""Bounds for the second-best attainable leading author."""


def rival_solver(S, j):
    """Compute one challenger problem per display for a common column j.

    S is an array of finite unnormalized author-by-message scores (B,n,n),
    n >= 3. Every output has shape (B,). C and C_upper bracket the optimum.
    gamma2 and upper2 bracket the second-largest forced-winner value for j.
    All four are in nats per message. This is floating-point verification
    with a rounding allowance, not directed interval arithmetic. Inspect
    gap and C_gap before comparing values at a close threshold.

    leader is the nominal balanced maximizer, chosen_challenger is a
    different original row attaining a feasible lower bound. Ties count.
    residual measures scaling and adversary marginal errors, not score
    error. All imports and numerical helpers are local for portable replay.
    """
    import numpy as np
    from scipy.special import logsumexp, xlogy

    x = np.asarray(S, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] != x.shape[2] or x.shape[1] < 3 or not np.isfinite(x).all():
        raise ValueError("Expected finite (batch,n,n) scores with n >= 3.")
    x = x - x.max(axis=1, keepdims=True)
    batch, n, _ = x.shape
    if (
        isinstance(j, (bool, np.bool_))
        or not isinstance(j, (int, np.integer))
        or not 0 <= j < n
    ):
        raise ValueError("j must be a zero-based target column.")
    cols = [int(j)] + [k for k in range(n) if k != j]
    orders = np.array(
        [
            [[s, i] + [k for k in range(n) if k != s and k != i] for i in range(n) if i != s]
            for s in range(n)
        ]
    )
    eps = np.finfo(float).eps

    def scale(z, joined=False):
        """Solve log-row offsets with unit column masses. Row zero may weigh two."""
        b, m, width = z.shape
        mass = np.ones(m)
        if joined:
            mass[0] = 2.0
        assert width == int(mass.sum())
        k = np.arange(m)
        active = np.arange(b)
        u = np.zeros((b, m))
        # Short alternating initialization, then damped Newton on the
        # row dual. Build the Laplacian diagonal from positive off-diagonal
        # terms to avoid subtracting two near-unit values.
        for it in range(112):
            w = z[active] + u[active, :, None]
            w -= w.max(1, keepdims=True)
            p = np.exp(w)
            col = p.sum(1, keepdims=True)
            p /= col
            total = p.sum(2)
            r = total - mass
            keep = np.abs(r).max(1) > 4.0e-14
            if not keep.any():
                break
            active = active[keep]
            if it < 4:
                if (total <= 0.0).any():
                    row = logsumexp(w - np.log(col), axis=2)
                else:
                    row = np.log(total)
                v = np.log(mass) - row[keep]
            else:
                p = p[keep]
                h = -(p @ p.swapaxes(1, 2))
                h[:, k, k] = 0.0
                h[:, k, k] = 1.0e-14 - h.sum(2)
                v = np.linalg.solve(h, -r[keep, :, None])[..., 0]
                v /= np.maximum(1.0, np.ptp(v, axis=1, keepdims=True) / 1.7)
            u[active] += v - v.mean(1, keepdims=True)
        y = z + u[:, :, None]
        den = logsumexp(y, axis=1)
        logp = y - den[:, None, :]
        err = np.abs(np.exp(logp).sum(2) - mass).max(1)
        return u, logp, den, err

    def divergence(B, L):
        return (xlogy(B, B) - B * L).sum((1, 2))

    def error(B):
        return np.maximum(np.abs(B.sum(1) - 1.0).max(1), np.abs(B.sum(2) - 1.0).max(1))

    def candidate(L, u):
        # Any two tied leaders yield a lower bound independent of which
        # row leads at the unconstrained solution. Raise the second entry
        # to the first, leaving a tight assignment bound on every other
        # edge. There exists a permutation avoiding the raised entry.
        w = L + u[:, :, None]
        t = w[:, :, 0]
        r = np.arange(len(t))
        first = t.argmax(1)
        t[r, first] = -np.inf
        second = t.argmax(1)
        t[r, first] = L[r, first, 0] + u[r, first]
        t[r, second] = t[r, first]
        witness = np.where(first != 0, first, second)
        den = logsumexp(w, axis=1)
        lower = (u.sum(1) - den.sum(1)) / n

        # B is independent of the raised entries. Mix the other columns
        # towards uniform only enough to leave a nonnegative residual
        # for every row, then complete the target column from row deficits.
        other = np.exp(w[:, :, 1:] - den[:, None, 1:])
        excess = np.maximum(0.0, other.sum(2).max(1) - 1.0)
        mix = (excess / (1.0 / n + excess))[:, None, None]
        other = (1.0 - mix) * other + mix / n
        rem = np.maximum(0.0, 1.0 - other.sum(2))
        rem /= rem.sum(1, keepdims=True)
        B = np.concatenate((rem[:, :, None], other), axis=2)
        # Pair constraint P[1,j] >= P[0,j]. Its KL projection pools
        # these two entries when the inequality would be violated.
        s, a = rem[:, 0], rem[:, 1]
        d = xlogy(s, s) + xlogy(a, a) - xlogy(s + a, 0.5 * (s + a))
        upper = (divergence(B, L) - np.where(s > a, d, 0.0)) / n
        return lower, upper, witness, error(B)

    def block(raw):
        b = len(raw)
        rows = np.arange(b)
        # Subtract the column maximum first so irrelevant common offsets
        # do not reduce the precision of normalized scores.
        L = raw - raw.max(1, keepdims=True)
        L -= logsumexp(L, axis=1, keepdims=True)
        base, A, den, residual = scale(L)
        P = np.exp(A)
        rr = P.sum(2)
        h = np.maximum(1.0, rr.max(1, keepdims=True))
        B = (P + (h - rr)[:, :, None] / n) / h[:, :, None]
        residual = np.maximum(residual, error(B))
        guard = 32.0 * n * eps * (1.0 + np.abs(L).max((1, 2)))
        C = np.maximum(0.0, (base.sum(1) - den.sum(1)) / n - guard)
        Cup = divergence(B, L) / n + guard
        lead = A[:, :, 0].argmax(1)
        tied = ((A[:, :, 0].max(1, keepdims=True) - A[:, :, 0]) < 1.0e-10).sum(1) > 1

        # For each challenger move the nominal leader to row 0 and its
        # challenger to row 1. Warm-start from the unconstrained offsets.
        order = orders[lead].reshape(-1, n)
        groups = np.repeat(rows, n - 1)
        lx = L[groups[:, None], order]
        start = base[groups[:, None], order]
        z = A[groups[:, None], order]
        smooth = z.copy()
        smooth[:, 0, 0] += np.log(2.0)
        smooth[:, 1, 0] = -np.inf
        step, _, _, err = scale(smooth)
        low, high, win, err1 = candidate(lx, start + step)

        # On the tie face, bind the two log offsets and turn the first
        # two rows into one log-sum row of prescribed mass two.
        diff = 0.5 * (z[:, 0, 0] - z[:, 1, 0])
        merged = z[:, 1:].copy()
        merged[:, 0] = np.logaddexp(z[:, 0] - diff[:, None], z[:, 1] + diff[:, None])
        shift, _, _, err2 = scale(merged, True)
        v = np.column_stack((shift[:, 0] - diff, shift[:, 0] + diff, shift[:, 1:]))
        low2, high2, win2, err3 = candidate(lx, start + v)
        residual = np.maximum(
            residual, np.maximum.reduce([err, err1, err2, err3]).reshape(b, n - 1).max(1)
        )
        witness = np.where(low2 > low, win2, win)
        lower = np.maximum(low, low2).reshape(b, n - 1)
        upper = np.minimum(high, high2).reshape(b, n - 1)
        index = rows * (n - 1) + lower.argmax(1)
        chosen = order[index, witness[index]]
        lo = lower.max(1) - guard
        hi = np.minimum(upper.max(1) + guard, Cup)
        if (
            not np.isfinite([C, Cup, lo, hi, residual]).all()
            or np.any(Cup < C)
            or np.any(hi < lo)
            or np.any(lead == chosen)
        ):
            raise ArithmeticError("Invalid numerical challenger bounds.")
        return dict(
            C=C,
            C_upper=Cup,
            C_gap=Cup - C,
            gamma2=lo,
            upper2=hi,
            gap=hi - lo,
            leader=lead,
            chosen_challenger=chosen,
            tied=tied,
            residual=residual,
        )

    result = {
        k: np.empty(batch, dtype=dtype)
        for dtype, keys in (
            (float, ("C", "C_upper", "C_gap", "gamma2", "upper2", "gap", "residual")),
            (np.int64, ("leader", "chosen_challenger")),
            (bool, ("tied",)),
        )
        for k in keys
    }
    width = max(1, 4096 // (n - 1))
    for start in range(0, batch, width):
        sl = slice(start, start + width)
        for key, value in block(x[sl][:, :, cols]).items():
            result[key][sl] = value
    return result
