"""The excitable FM circuit: parameters, deterministic flow, and reaction propensities.

    dx/dt = beta_x * P_x(x, u) - gamma_x * x - kappa * x * y
    dy/dt = beta_y * P_y(x)    - gamma_y * y

    P_x(x, u) = ((x/K_x)^n_x + (u/K_u)^n_u) / (1 + (x/K_x)^n_x + (u/K_u)^n_u)
    P_y(x) = (x/K_y)^n_y / (1 + (x/K_y)^n_y)

States x, y are concentrations; the input u is a parameter, not a species.
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq

def classify(J, tolerance=1e-12):
    """Type of a fixed point from its 2x2 Jacobian."""
    lambdas = np.linalg.eigvals(J)
    if np.all(lambdas.real < -tolerance) and np.all(np.abs(lambdas.imag) < tolerance):
        return "stable node"
    elif np.all(lambdas.real > tolerance) and np.all(np.abs(lambdas.imag) < tolerance):
        return "unstable node"
    elif np.all(lambdas.real < -tolerance) and np.any(np.abs(lambdas.imag) > tolerance):
        return "stable spiral"
    elif np.all(lambdas.real > tolerance) and np.any(np.abs(lambdas.imag) > tolerance):
        return "unstable spiral"
    else:
        return "saddle"

def first(mask):
    """Index of the first True, or None."""
    i = np.flatnonzero(mask)
    return i[0] if len(i) else None

class System:
    species = ("X", "Y")
    reactions = {"X synthesis": "(nothing) -> X", "X decay": "X -> (nothing)", "Y-tagged X decay": "X + Y -> Y", "Y synthesis": "(nothing) -> Y", "Y decay": "Y -> (nothing)"}
    stoichiometry = [(+1, 0), (-1, 0), (-1, 0), (0, +1), (0, -1)]

    def __init__(self, beta_x:float, beta_y:float, gamma_x:float, gamma_y:float, K_x:float, K_y:float, K_u:float, n_x:float, n_y:float, n_u:float, kappa:float, omega:float):
        self.beta_x = beta_x
        self.beta_y = beta_y
        self.gamma_x = gamma_x
        self.gamma_y = gamma_y
        self.K_x = K_x
        self.K_y = K_y
        self.K_u = K_u
        self.n_x = n_x
        self.n_y = n_y
        self.n_u = n_u
        self.kappa = kappa
        self.omega = omega

    def promoters(self, x, u):
        px = (x / self.K_x)**self.n_x + (u / self.K_u)**self.n_u
        py = (x / self.K_y)**self.n_y
        return px, py

    # --- deterministic flow --------------------------------------------------
    def velocity(self, x, y, u):
        px, py = self.promoters(x, u)
        dx = self.beta_x * px / (1 + px) - self.gamma_x * x - self.kappa * x * y
        dy = self.beta_y * py / (1 + py) - self.gamma_y * y
        return (dx, dy)

    def jacobian(self, x, y, u):
        px, py = self.promoters(x, u)
        return np.array([
            [(self.beta_x / (1 + px)**2) * (self.n_x / self.K_x) * (x / self.K_x)**(self.n_x - 1) - self.gamma_x - self.kappa * y, -self.kappa * x],
            [(self.beta_y / (1 + py)**2) * (self.n_y / self.K_y) * (x / self.K_y)**(self.n_y - 1), -self.gamma_y],
        ])

    # --- stochastic reactions ------------------------------------------------
    def propensities(self, x, y, u):
        """Reaction rates in events per unit time, given concentrations x, y."""
        px, py = self.promoters(x, u)
        return (
            self.omega * self.beta_x * px / (1 + px),
            self.omega * self.gamma_x * x,
            self.omega * self.kappa * x * y,
            self.omega * self.beta_y * py / (1 + py),
            self.omega * self.gamma_y * y,
        )

    def react(self, x, y, reaction):
        """Concentrations after one firing of `reaction`.

        The result is rounded to the lattice of whole molecules (multiples of
        1/omega), so float rounding cannot accumulate over millions of steps.
        """
        dnx, dny = self.stoichiometry[reaction]
        return self.snap(x + dnx / self.omega, y + dny / self.omega)

    def snap(self, x, y):
        """Round concentrations to the nearest whole number of molecules (multiples of 1/omega)."""
        return (round(x * self.omega) / self.omega, round(y * self.omega) / self.omega)

    # --- phase-plane geometry ------------------------------------------------
    def nullclines(self, x, u):
        """y on the curve dx/dt = 0 and dy/dt = 0, as a function of x > 0 and u."""
        px, py = self.promoters(x, u)
        nx = (self.beta_x * px / (1 + px) - self.gamma_x * x) / (self.kappa * x)
        ny = (self.beta_y * py / (1 + py)) / self.gamma_y
        return (nx, ny)

    def fixed_points(self, u, xmin=1e-6, grid=4096):
        """All fixed points as (points, types), sorted by x.

        Brackets sign changes of (x-nullcline - y-nullcline) on a grid, then
        refines each with brentq. The grid starts just above 0, where the
        x-nullcline diverges.
        """
        def f(x):
            nx, ny = self.nullclines(x, u)
            return nx - ny

        xs = np.geomspace(xmin, self.beta_x / self.gamma_x, grid)
        gs = f(xs)
        points = list()
        annotations = list()
        for i in np.flatnonzero(np.sign(gs[:-1]) != np.sign(gs[1:])):
            x = brentq(f, xs[i], xs[i + 1])
            y = self.nullclines(x, u)[1]
            points.append((x, y))
            annotations.append(classify(self.jacobian(x, y, u)))
        return points, annotations

    def rest_state(self, u):
        """The lowest-x stable fixed point: the rest state of the excitable circuit."""
        points, types = self.fixed_points(u)
        stable = [point for point, kind in zip(points, types) if kind.startswith("stable")]
        if not stable:
            raise ValueError(f"no stable fixed point at u = {u:g}: the circuit oscillates")
        return stable[0]

    def pulse_thresholds(self, y, u, on_fraction, xmin=1e-6, grid=4096):
        """Thresholds (x_on, x_off) for pulse detection at input u, from the phase plane.

        Pass the rest level y = y_rest (from rest_state). There, the x-nullcline
        has three branches: rest, the middle (unstable) branch, which is the
        excitation threshold, and the upper (active) branch a pulse jumps to.
        A pulse starts when x has climbed on_fraction of the way from the
        threshold to the active branch, so it is committed; it is re-armed when
        x falls back below the threshold. Both follow the rest state as it
        drifts with u.
        """
        xs = np.geomspace(xmin, 2 * self.beta_x / self.gamma_x, grid)
        dx = self.velocity(xs, y, u)[0]
        branches = list()
        for i in np.flatnonzero(np.sign(dx[:-1]) != np.sign(dx[1:])):
            branch = brentq(lambda x: self.velocity(x, y, u)[0], xs[i], xs[i + 1])
            branches.append(branch)
        if len(branches) < 3:
            raise ValueError(f"no excitation threshold at u = {u:g}: x-nullcline has {len(branches)} branch(es)")
        x_threshold, x_active = branches[1], branches[-1]
        return x_threshold + on_fraction * (x_active - x_threshold), x_threshold


class Trajectory:
    """Event-level trajectory: the state (x, y) holds from t[i] until t[i+1].

    Arrays are numpy for analysis; simulators collect one chunk in lists and
    add it with `extend`, so arrays are reallocated once per chunk, not per step.
    """

    def __init__(self, t, x, y, u):
        self.t = np.atleast_1d(np.asarray(t, dtype=float))
        self.x = np.atleast_1d(np.asarray(x, dtype=float))
        self.y = np.atleast_1d(np.asarray(y, dtype=float))
        self.u = float(u)                      # constant input

    def state(self):
        """Current (t, x, y, u), in the same order as the method arguments."""
        return (self.t[-1], self.x[-1], self.y[-1], self.u)

    def extend(self, t, x, y):
        """Append one chunk of samples."""
        self.t = np.concatenate([self.t, t])
        self.x = np.concatenate([self.x, x])
        self.y = np.concatenate([self.y, y])

    def window(self, t0, t1):
        keep = (self.t >= t0) & (self.t <= t1)
        return Trajectory(self.t[keep], self.x[keep], self.y[keep], self.u)

    def rasterize(self, dt):
        """Sample on a regular grid of spacing dt (sample-and-hold, exact for jump processes)."""
        grid = np.arange(self.t[0], self.t[-1], dt)
        i = np.searchsorted(self.t, grid, side="right") - 1
        return Trajectory(grid, self.x[i], self.y[i], self.u)

    # --- pulse parsing ----------------------------------------------------------
    def onsets(self, x_on, x_off):
        """Indices where x rises through x_on, re-armed only after x falls below x_off."""
        up = np.flatnonzero((self.x[:-1] < x_on) & (self.x[1:] >= x_on)) + 1
        down = np.flatnonzero((self.x[:-1] >= x_off) & (self.x[1:] < x_off)) + 1
        onsets, armed_after = [], -1
        for i in up:
            if i > armed_after:
                onsets.append(i)
                j = np.searchsorted(down, i)
                armed_after = down[j] if j < len(down) else len(self.x)
        return np.array(onsets, dtype=int)

    def parse(self, x_on, x_off, recovery_fraction, y_rest):
        """Table of pulses: one row per pulse, with timing and shape features.

        A pulse starts when x rises through x_on; its high phase ends when x
        falls through x_off. The excursion ends (recovery) when y decays back to
        y_rest + recovery_fraction * (y_peak - y_rest). The threshold is relative
        because the rest level y_rest rises with u.

        Each period splits as T = t_e + t_w: t_e from onset to recovery, t_w from
        recovery to the next onset. If the next pulse fires before recovery, t_e
        and t_w are NaN (an "early" pulse). The last pulse has no T.

        Works on event-level or rasterized trajectories: in both, the state holds
        from t[i] until t[i+1], so time integrals are sums of x[i] * dt[i].
        """
        t, x, y = self.t, self.x, self.y
        dt = np.diff(t)
        onsets = self.onsets(x_on, x_off)
        rows = []
        for k, i_on in enumerate(onsets):
            i_next = onsets[k + 1] if k + 1 < len(onsets) else len(t)
            i_fall = first(x[i_on:i_next] < x_off)
            if i_fall is None:                           # trajectory ended mid-pulse
                break
            i_down = i_on + i_fall
            y_peak = y[i_on:i_next].max()
            y_rec = y_rest + recovery_fraction * (y_peak - y_rest)
            i_rec = first(y[i_down:i_next] < y_rec)
            t_rec = t[i_down + i_rec] if i_rec is not None else np.nan
            t_next = t[i_next] if i_next < len(t) else np.nan
            rows.append({
                "u": self.u,
                "onset": t[i_on],
                "peak_x": x[i_on:i_down].max(),
                "width": t[i_down] - t[i_on],                         # high-phase duration
                "area": np.sum(x[i_on:i_down] * dt[i_on:i_down]),     # X dose of the pulse
                "peak_y": y_peak,
                "t_e": t_rec - t[i_on],
                "t_w": t_next - t_rec,
                "T": t_next - t[i_on],
            })
        return pd.DataFrame(rows)

    # --- storage -------------------------------------------------------------------
    def save(self, path):
        np.savez_compressed(path, t=self.t, x=self.x, y=self.y, u=self.u)

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            return cls(f["t"], f["x"], f["y"], f["u"])
