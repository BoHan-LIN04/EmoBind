"""Log-domain scaling with the Newton refinement used in the paper."""

import numpy as np
from scipy.special import logsumexp


def columns(scores):
    """Normalize independently, removing common offsets before logsumexp."""
    shifted = scores - np.max(scores, axis=0, keepdims=True)
    return shifted - logsumexp(np.sort(shifted, axis=0), axis=0, keepdims=True)


def cut_balance(z, W=None):
    """Refine a near-doubly-stochastic assignment without subtracting from 1.

    Use indicators of the subtrees of a maximum spanning tree to parameterize
    the dual Newton step, up to a shared additive constant. Each cut compares
    two *positive* flows. The Hessian is computed as an edge sum, never as the
    difference of two nearly equal entries. A rare edge may have a tiny mass
    yet make a finite contribution to the requested log score.
    """
    z = np.array(z, dtype=float, copy=True)
    B, n, _ = z.shape
    if n < 2:
        return z
    if W is None:
        W = np.ones((B, 1, n))
    e1, e2 = np.triu_indices(n, k=1)
    remain = np.arange(B)
    for iteration in range(48):
        # Prim's algorithm in parallel on the current weighted graphs.
        u = z[remain]
        p = np.exp(u)
        w = W[remain]
        A = (p / w) @ p.swapaxes(1, 2)
        r = np.arange(len(p))
        visited = np.zeros((len(p), n), bool)
        visited[:, 0] = True
        paths = np.zeros_like(p)
        for k in range(1, n):
            basis = np.where(visited[:, :, None] & ~visited[:, None, :], A, -1.0).reshape(
                len(p), -1
            )
            a, b = np.divmod(np.argmax(basis, 1), n)
            visited[r, b] = True
            paths[r, b] = paths[r, a]
            paths[r, b, k] = 1.0
        # A row of T is the indicator of one side of a tree edge.
        T = paths[:, :, 1:].swapaxes(1, 2)
        positive = T @ p
        negative = (1.0 - T) @ p
        inquiry = np.argsort(np.argsort(-positive, axis=-1), axis=-1) < T.sum(-1, keepdims=True)
        outgoing = (positive * ~inquiry).sum(-1)
        incoming = (negative * inquiry).sum(-1)
        res = outgoing - incoming
        ok = (abs(res) / (outgoing + incoming)).max(1) < 3.0e-12
        remain = remain[~ok]
        if not len(remain):
            return z
        T = T[~ok]
        res = res[~ok]
        w = w[~ok]
        edges = A[~ok][:, e1, e2]
        C = T[:, :, e1] - T[:, :, e2]
        hess = (C * edges[:, None, :]) @ C.swapaxes(1, 2)
        scale = np.sqrt(np.diagonal(hess, axis1=1, axis2=2))
        H = hess / scale[:, None, :] / scale[:, :, None]
        step = np.linalg.solve(H, (-res / scale)[..., None])[:, :, 0] / scale
        y = (step[:, None, :] @ T).swapaxes(1, 2)
        y -= y.mean(1, keepdims=True)
        y /= np.maximum(1.0, np.max(abs(y), axis=(1, 2), keepdims=True))
        updated = u[~ok] + y / w
        z[remain] = updated - logsumexp(updated, axis=1, keepdims=True)
    raise ArithmeticError(("relative mass residual", remain[:5]))


def balance(L):
    """Full assignment. Column normalization is implicit in each row correction.
    Start with alternating scaling and use damped Newton steps near the solution.
    """
    n = len(L)
    shift = np.zeros(n)
    for j in range(1000):
        Q = columns(L + shift[:, None])
        p = np.exp(Q)
        gradient = p.sum(1) - 1.0
        if n == 3:
            # A row total close to one can hide large *relative* errors on
            # very small off-diagonal probabilities. Express the residual
            # as outflow minus inflow at the row's largest entry instead.
            main = p.argmax(1)
            f = (1.0 - np.eye(3)[main]) * p
            a = f.sum(1)
            b = ((1.0 - np.eye(3)) @ p)[np.arange(3), main]
            if np.any(a + b == 0.0):
                raise ArithmeticError("Underflow in source weights.")
            gradient = a - b
            if np.max(abs(gradient) / (a + b)) < 3.0e-12:
                return Q
        elif np.max(abs(gradient)) < 3.0e-12:
            return cut_balance(Q[None])[0]
        if j < 14:
            step = -np.log(p.sum(1))
        elif n == 3:
            # The Hessian is a Laplacian. Pin the vertex of highest degree.
            flow = (p @ p.T) * (1.0 - np.eye(3))
            degree = flow.sum(1)
            root = int(degree.argmax())
            h = np.eye(3) - flow / degree[:, None]
            h[root] = np.eye(3)[root]
            g = -gradient / degree
            g[root] = 0.0
            step = np.linalg.solve(h, g)
            step /= max(1.0, np.abs(step).max() / 0.65)
        else:
            jac = np.diag(p.sum(1) + 1.0e-12) - p @ p.T
            step = np.linalg.solve(jac + 1.0 / n, -gradient)
            step /= max(1.0, np.abs(step).max() / 0.65)
        shift += step - step.mean()
    raise ArithmeticError("Projection has not converged. Check the numerical scale.")
