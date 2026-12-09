"""Direct OSQP backend for the hard QP of the evaluation rollout (opt-in: compare_rollout_policies --qp-backend).

    min 0.5 ||u - u_nom||^2   s.t.   A_full u >= b_full          (fixed shape, padded rows 0 >= 0 as built)

posed to OSQP exactly as cvxpy poses it (cvxpy 1.7 OSQP interface), in the lifted variable x = [t, u], t = u - u_nom:

    P = diag(I, 0), q = 0,
    rows [-I  I] x = u_nom           (7 equality rows, l = u = u_nom)
    rows [ 0 -A_full] x <= -b_full   (l = -inf)

The solver is set up once with a dense sparsity pattern for the A_full block (every entry stored, zeros included), so
each call only updates values and solves. Not bitwise equal to the cvxpy path (compare_rollout_policies.
solve_hard_qp_osqp), which drops the zero entries of A_full and so factorises in a different order: the two agree
to round-off (|du| <= 4e-12 on 824 recorded QPs, 77 % of them bit-identical).

The plain 7-variable form (P = I, q = -u_nom, A = A_full) is not used: OSQP reached max_iter on 47 QPs of the hard
env set A that cvxpy's lifted form solves, which doubled the QP fails (docs/direct_osqp_findings.md).

warm_start=False (default): every solve behaves like a freshly set-up OSQP solver, as in the cvxpy path: cold start
(x = y = 0) and rho back at its initial value (OSQP adapts rho during a solve and would otherwise carry it over).
warm_start=True: start from the previous solution and keep the adapted rho; reset() clears both.
"""
from __future__ import annotations

import contextlib
import time

import numpy as np
import osqp
import scipy.sparse as sp

# osqp >= 1.0 status_val -> the status string cvxpy reports (cvxpy OSQP interface, STATUS_MAP). Any other value is a
# solver error, on which cvxpy raises SolverError.
_STATUS = {
    1: "optimal",
    2: "optimal_inaccurate",
    3: "infeasible",
    4: "infeasible_inaccurate",
    5: "unbounded",
    6: "unbounded_inaccurate",
    7: "user_limit",  # max_iter reached
    8: "user_limit",  # time limit reached
}
OK_STATUSES = ("optimal", "optimal_inaccurate")


class _Discard:
    """stdout sink for solve(): osqp prints some notes (e.g. "Polishing not needed") through Python's stdout even
    with verbose=False."""

    def write(self, text: str) -> int:
        return len(text)

    def flush(self) -> None:
        pass


_DISCARD = _Discard()


def lifted_osqp_data(num_rows: int, num_vars: int):
    """OSQP matrices of the lifted form with a dense A_full block: (P, A0, a_idx), where A0.data[a_idx] holds
    -A_full in column-major order."""
    m, n = int(num_rows), int(num_vars)
    eye = sp.identity(n, format="csc")
    P = sp.block_diag([eye, sp.csc_matrix((n, n))], format="csc")
    A0 = sp.bmat([[-eye, eye], [sp.csc_matrix((m, n)), sp.csc_matrix(np.ones((m, n)))]], format="csc")
    A0.sort_indices()
    # column n + j holds the +1 of equality row j first, then the m entries of A_full[:, j]
    a_idx = np.concatenate([A0.indptr[n + j] + 1 + np.arange(m) for j in range(n)])
    assert np.array_equal(A0.indices[a_idx], np.tile(np.arange(n, n + m), n))
    return P, A0, a_idx


class DirectHardQP:
    """Persistent OSQP solver for the hard QP; solve() returns (u, ok, status, solve_time_s) like the cvxpy path."""

    def __init__(self, num_rows: int, num_vars: int, eps_abs: float = 1e-5, eps_rel: float = 1e-5,
                 max_iter: int = 25000, warm_start: bool = False):
        self.m = int(num_rows)
        self.n = int(num_vars)
        self.warm_start = bool(warm_start)
        P, A0, self._a_idx = lifted_osqp_data(self.m, self.n)
        self._Px = P.data.copy()
        self._Ax = A0.data.copy()
        self._l = np.concatenate([np.zeros(self.n), np.full(self.m, -np.inf)])
        self._u = np.zeros(self.n + self.m)
        self._x0 = np.zeros(2 * self.n)
        self._y0 = np.zeros(self.n + self.m)
        self._solver = osqp.OSQP()
        self._solver.setup(
            P=P,
            q=np.zeros(2 * self.n),  # q = 0 always (u_nom enters through the equality rows), never updated
            A=A0,
            l=self._l,
            u=self._u,
            verbose=False,
            eps_abs=eps_abs,
            eps_rel=eps_rel,
            max_iter=max_iter,
            polishing=True,  # cvxpy's default for OSQP
            warm_starting=self.warm_start,
        )
        self._rho0 = float(self._solver.settings.rho)
        self._rho_adapted = False  # rho may differ from rho0 (adapted in the last solve, or state unknown)

    def reset(self) -> None:
        """Forget the previous solution and the adapted rho (warm_start=True; with False every solve starts cold)."""
        if not self.warm_start:
            return  # osqp's warm_start() would also switch warm starting on (not visible in .settings)
        self._solver.warm_start(x=self._x0, y=self._y0)
        self._solver.update_settings(rho=self._rho0)
        self._rho_adapted = False

    def solve(self, u_nom: np.ndarray, A_full: np.ndarray, b_full: np.ndarray) -> tuple[np.ndarray, bool, str, float]:
        u_nom = np.asarray(u_nom, dtype=float).reshape(self.n)
        A_full = np.asarray(A_full, dtype=float).reshape(self.m, self.n)
        b_full = np.asarray(b_full, dtype=float).reshape(self.m)

        t0 = time.time()
        u_star = np.full(self.n, np.nan, dtype=float)
        solved = False
        try:
            # A matrix update re-computes the scaling (Ruiz from P and A, cost scale from P and q = 0) and round-trips
            # the stored P, l, u through the old scaling: so P is rewritten with it (no round-off build-up) and
            # l, u are set afterwards (scaled once). The result depends on this QP only.
            self._Ax[self._a_idx] = -A_full.ravel(order="F")
            self._solver.update(Px=self._Px, Ax=self._Ax)
            self._l[: self.n] = u_nom
            self._u[: self.n] = u_nom
            self._u[self.n:] = -b_full
            self._solver.update(l=self._l, u=self._u)
            if not self.warm_start and self._rho_adapted:
                self._solver.update_settings(rho=self._rho0)  # a refactorisation, so only when rho has moved
            self._rho_adapted = True
            with contextlib.redirect_stdout(_DISCARD):
                res = self._solver.solve(raise_error=False)
            self._rho_adapted = self.warm_start or int(res.info.rho_updates) > 0
            status = _STATUS.get(int(res.info.status_val), "osqp_solver_error")
            if status in OK_STATUSES:
                u_star = np.array(res.x[self.n:], dtype=float)  # copy: the solver reuses its buffer
                solved = True
        except Exception:
            status = "osqp_solver_error"

        if status == "osqp_solver_error":
            # Same fallback as the cvxpy path on SolverError: cvxpy's default solver on the same problem.
            import cvxpy as cp

            u = cp.Variable(self.n)
            problem = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(u - u_nom)), [A_full @ u >= b_full])
            try:
                problem.solve(verbose=False)
                status = str(problem.status)
            except Exception as exc:
                status = f"fallback_solver_error:{repr(exc)}"
            if problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and u.value is not None:
                u_star = np.asarray(u.value, dtype=float).reshape(self.n)
                solved = True

        return u_star, solved, status, time.time() - t0
