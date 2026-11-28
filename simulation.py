"""Time evolution of a System: exact stochastic (Gillespie) and deterministic (ODE).

Both extend a Trajectory in place by `duration`, so a run can be continued in
chunks.

Run as a script to simulate the input sweep in configs.json:

    python simulation.py [configs.json]

Every input u gets one Gillespie run from the rest state, extended in chunks
until it has target_pulses pulses. Each run is saved by its own worker as
<paths.trajectories>/u=<u>.npz; Trajectory.load(path) reads it back.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from circuit import System, Trajectory


def gillespie(system, trajectory, duration):
    """Extend `trajectory` by `duration` with Gillespie's direct method.

    Every reaction event is recorded at its exact time. A final sample at the
    end time closes the chunk, so trajectory.t[-1] is always the time simulated
    up to. Restarting from there is exact because waiting times are memoryless.
    """
    t, x, y, u = trajectory.state()
    t_end = t + duration
    ts, xs, ys = [], [], []

    def next_event(t, x, y):
        """Return the time of the next reaction and the current propensities."""
        rates = np.asarray(system.propensities(x, y, u), dtype=float)
        total = rates.sum()
        t_next = t + np.random.exponential(1 / total) if total > 0 else np.inf
        return t_next, rates

    t, rates = next_event(t, x, y)
    while t <= t_end:
        # Pick reaction j with probability rates[j] / total, then apply it.
        j = np.random.choice(len(rates), p=rates / rates.sum())
        x, y = system.snap(*system.react(x, y, j))
        ts.append(t)
        xs.append(x)
        ys.append(y)
        t, rates = next_event(t, x, y)

    ts.append(t_end)
    xs.append(x)
    ys.append(y)
    trajectory.extend(ts, xs, ys)
    return trajectory


def integrate(system, trajectory, duration, record_dt):
    """Extend `trajectory` with the deterministic rate equations, sampled every record_dt."""
    t0, x0, y0, u = trajectory.state()
    grid = t0 + record_dt * np.arange(1, int(duration / record_dt) + 1)
    sol = solve_ivp(lambda t, z: system.velocity(z[0], z[1], u), (t0, grid[-1]), [x0, y0], t_eval=grid, method="LSODA", rtol=1e-8, atol=1e-10)
    trajectory.extend(sol.t, sol.y[0], sol.y[1])
    return trajectory


def worker(args):
    """One Gillespie run at input u, from the rest state, saved to its own file."""
    configs, u = args
    np.random.seed()                     # fresh seed per process, so runs are independent
    system = System(**configs["circuit"])
    sim, det = configs["simulation"], configs["pulse_detection"]

    # Start at the rest state, rounded to whole molecules.
    x_rest, y_rest = system.rest_state(u)
    x0, y0 = system.snap(x_rest, y_rest)
    trajectory = Trajectory(0.0, x0, y0, u)
    x_on, x_off = system.pulse_thresholds(y_rest, u, det["on_fraction"])

    # Extend in chunks until there are enough pulses.
    while len(trajectory.onsets(x_on, x_off)) < sim["target_pulses"]:
        gillespie(system, trajectory, sim["chunk_time"])

    trajectory.save(Path(configs["paths"]["trajectories"]) / f"{u:g}.npz")
    return u, len(trajectory.onsets(x_on, x_off)), trajectory.t[-1], len(trajectory.t)


if __name__ == "__main__":
    configs = json.loads(Path(sys.argv[1]).read_text())
    Path(configs["paths"]["trajectories"]).mkdir(parents=True, exist_ok=True)

    jobs = [(configs, u) for u in configs["inputs"]]
    with Pool(configs["simulation"]["workers"]) as pool:
        for u, n_pulses, t_end, n_events in pool.imap_unordered(worker, jobs):
            print(f"u = {u:g}: {n_pulses} pulses, t = {t_end:.3g}, {n_events} events")
