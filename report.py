"""Panels for the report's main figure (4 rows x 3 columns), one PDF per panel.

Run as a script after simulation.py and analysis.py:

    python report.py configs.json

Panels are saved in paths.report, numbered in reading order. Row 1 is the
system; rows 2-4 are the results and the checks of the model's assumptions:

    01 phase_portrait          02 pulse_train              03 wait_vs_input
    04 frequency               05 CV_T                     06 gain
    07 information_density     08 excursion_distribution   09 wait_survival
    10 pulse_shape             11 excursion_vs_wait        12 fano_vs_cv
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter

from circuit import System, Trajectory
from simulation import integrate

# Each 4 x 4 in panel shrinks to about 2.3 in when 3 fit across a page, so the fonts
# are set larger than the default to end up at about 8 pt in print.
SIZE = (4, 4)
DPI = 300
plt.rcParams.update({"font.size": 14, "legend.fontsize": 11})


# --- row 1: system ----------------------------------------------------------------------

def phase_portrait(system, u, on_fraction, path):
    """Nullclines and flow field at input u, a deterministic pulse, and the rest state."""
    fig, ax = plt.subplots(figsize=SIZE)

    # Deterministic pulse, started just above the excitation threshold at rest.
    x_rest, y_rest = system.rest_state(u)
    x_on, x_off = system.pulse_thresholds(y_rest, u, on_fraction)
    pulse = integrate(system, Trajectory(0.0, 1.05 * x_off, y_rest, u), 200, 0.05)
    x_max, y_max = 1.1 * pulse.x.max(), 1.2 * pulse.y.max()

    # Flow field, nullclines, pulse and fixed point.
    X, Y = np.meshgrid(np.linspace(0.05 * x_max, x_max, 20), np.linspace(0, y_max, 20))
    dX, dY = system.velocity(X, Y, u)
    ax.quiver(X, Y, dX, dY, color="grey")
    xs = np.linspace(1e-3, x_max, 1000)
    nx, ny = system.nullclines(xs, u)
    ax.plot(xs, nx, label=r"$\dot x = 0$")
    ax.plot(xs, ny, label=r"$\dot y = 0$")
    ax.plot(pulse.x, pulse.y, color="black", label="pulse")
    for (x, y), kind in zip(*system.fixed_points(u)):
        ax.scatter(x, y, color="black" if kind.startswith("stable") else "none",
                   edgecolors="black", zorder=3, label="fixed point")

    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)             # needed: the x-nullcline diverges as x -> 0
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Phase portrait (u = {u:.2g})")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def pulse_train(trajectory, path):
    """x(t) and y(t) of a stretch of one run."""
    fig, ax = plt.subplots(figsize=SIZE)
    ax.step(trajectory.t, trajectory.x, where="post", label="x")
    ax.step(trajectory.t, trajectory.y, where="post", label="y")
    ax.set_xlabel("time")
    ax.set_ylabel("concentration")
    ax.set_title(f"Pulse train (u = {trajectory.u:.2g})")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def wait_vs_input(summary, path):
    """Mean wait against input; u spans only a few-fold, so its axis is linear."""
    fig, ax = plt.subplots(figsize=SIZE)
    ax.errorbar(summary["u"], summary["inv_lambda"], yerr=summary["inv_lambda_err"],
                fmt="o-", markersize=3, capsize=2)
    ax.set_yscale("log")
    ticks = [t for t in (10, 20, 50, 100, 200, 500, 1000)
             if summary["inv_lambda"].min() / 1.2 <= t <= 1.2 * summary["inv_lambda"].max()]
    ax.set_yticks(ticks, labels=[str(t) for t in ticks])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("input u")
    ax.set_ylabel(r"mean wait $\lambda^{-1}$")
    ax.set_title("Mean wait vs input")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# --- rows 2-3: predictions, measurements and corrections -------------------------------------

def quantity_panel(summary, parameters, quantity, path):
    """Measured, predicted and corrected `quantity` against inv_lambda, with the theory.

    quantity is one of frequency, CV_T, gain, information_density. Frequency has no
    correction. The theory uses the pooled excursion statistics; the optima are
    marked for CV_T and information density.
    """
    fig, ax = plt.subplots(figsize=SIZE)
    w = summary["inv_lambda"]
    kinds = ("measured", "predicted") if quantity == "frequency" else ("measured", "predicted", "corrected")
    for kind in kinds:
        ax.errorbar(w, summary[f"{kind}_{quantity}"], yerr=summary[f"{kind}_{quantity}_err"],
                    fmt="o-", markersize=3, capsize=2, label=kind)

    # Theory with the pooled excursion statistics, over a range that includes both optima.
    mu_e, sigma_e = parameters["mu_e"], parameters["sigma_e"]
    grid = np.geomspace(0.5 * min(w.min(), parameters["inv_lambda_min_CV"]), 2 * w.max(), 400)
    mu_T, var_T = mu_e + grid, sigma_e**2 + grid**2
    theory = {
        "frequency": 1 / mu_T,
        "CV_T": np.sqrt(var_T) / mu_T,
        "gain": grid / mu_T,
        "information_density": grid**2 / (mu_T * var_T),
    }[quantity]
    ax.plot(grid, theory, color="black", label="theory")
    if quantity == "CV_T":
        ax.axvline(parameters["inv_lambda_min_CV"], color="grey", linestyle="--", label="optimum")
    if quantity == "information_density":
        ax.axvline(parameters["inv_lambda_max_info"], color="grey", linestyle="--", label="optimum")
        ax.set_yscale("log")          # measured D spans an order of magnitude

    ax.set_xscale("log")
    ax.set_xlabel(r"mean wait $\lambda^{-1}$")
    ax.set_ylabel({"frequency": "frequency $f$", "CV_T": "coefficient of variation $CV_T$",
                   "gain": "gain $G$", "information_density": "information density $D$"}[quantity])
    ax.set_title({"frequency": "Frequency response", "CV_T": "Timing noise", "gain": "Gain",
                  "information_density": "Information density"}[quantity])
    ax.legend(loc={"frequency": "lower left", "CV_T": "upper left", "gain": "lower right",
                   "information_density": "lower left"}[quantity])
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# --- rows 3-4: model assumptions ----------------------------------------------------------

def excursion_distribution(pulses, inputs, path):
    """Histograms of the excursion duration at several inputs."""
    fig, ax = plt.subplots(figsize=SIZE)
    for u in inputs:
        t_e = pulses.loc[np.isclose(pulses["u"], u), "t_e"].dropna()
        ax.hist(t_e, bins=50, density=True, histtype="step", label=f"u = {u:.2g}")
    ax.set_xlabel(r"excursion $t_e$")
    ax.set_ylabel("density")
    ax.set_title("Excursion distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def wait_survival(pulses, inputs, path):
    """Survival function of the normalized wait; a straight line on log scale if exponential."""
    fig, ax = plt.subplots(figsize=SIZE)
    for u in inputs:
        t_w = pulses.loc[np.isclose(pulses["u"], u), "t_w"].dropna().to_numpy()
        s = np.sort(t_w / t_w.mean())
        ax.step(s, 1 - np.arange(len(s)) / len(s), where="post", label=f"u = {u:.2g}")
    s = np.linspace(0, ax.get_xlim()[1], 100)
    ax.plot(s, np.exp(-s), color="black", linestyle="--", label="exponential")
    ax.set_yscale("log")
    ax.set_xlabel("s")
    ax.set_ylabel(r"$P(\lambda t_w > s)$")
    ax.set_title("Wait survival")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def pulse_shape(trajectory_paths, pulses, before, after, dt, path):
    """Mean x (+- 1 sd) over pulses aligned at onset, one color per input.

    Trajectories are loaded one at a time; each holds millions of events.
    """
    fig, ax = plt.subplots(figsize=SIZE)
    lag = np.arange(-before, after, dt)
    for i, trajectory_path in enumerate(trajectory_paths):
        trajectory = Trajectory.load(trajectory_path)
        onsets = pulses.loc[np.isclose(pulses["u"], trajectory.u), "onset"].to_numpy()
        onsets = onsets[(onsets - before > trajectory.t[0]) & (onsets + after < trajectory.t[-1])]

        # x at onset + lag, read off the piecewise-constant trajectory.
        idx = np.searchsorted(trajectory.t, onsets[:, None] + lag[None, :], side="right") - 1
        values = trajectory.x[idx]
        mean, sd = values.mean(axis=0), values.std(axis=0)
        ax.plot(lag, mean, color=f"C{i}", label=f"u = {trajectory.u:.2g}")
        ax.fill_between(lag, mean - sd, mean + sd, color=f"C{i}", alpha=0.2)
        del trajectory
    ax.set_xlabel("time from onset")
    ax.set_ylabel("x")
    ax.set_title("Pulse shape")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def excursion_vs_wait(pulses, inputs, n, path):
    """t_e against t_w for n randomly chosen periods per input; no trend if independent."""
    fig, ax = plt.subplots(figsize=SIZE)
    for u in inputs:
        split = pulses.loc[np.isclose(pulses["u"], u)].dropna(subset=["t_e", "t_w"])
        sample = split.sample(n, random_state=0)
        ax.scatter(sample["t_w"], sample["t_e"], s=10, label=f"u = {u:.2g}")
    ax.set_xscale("log")
    ax.set_xlabel(r"wait $t_w$")
    ax.set_ylabel(r"excursion $t_e$")
    ax.set_title("Excursion vs wait")
    ax.legend(loc="upper right", markerscale=1.5)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def fano_vs_cv(summary, path):
    """Fano factor against CV_T^2; equal for a renewal process."""
    fig, ax = plt.subplots(figsize=SIZE)
    cv2 = summary["measured_CV_T"] ** 2
    points = ax.scatter(cv2, summary["fano"], c=summary["u"], cmap="viridis")

    # Color bar inside the lower-right corner, so the panel stays 4 x 4 in.
    cax = ax.inset_axes([0.55, 0.15, 0.33, 0.04])
    bar = fig.colorbar(points, cax=cax, orientation="horizontal")
    lo, hi = points.get_clim()
    bar.set_ticks([lo, hi], labels=[f"{lo:.2g}", f"{hi:.2g}"])
    cax.set_title("input u", fontsize=plt.rcParams["legend.fontsize"])

    line = [min(cv2.min(), summary["fano"].min()), max(cv2.max(), summary["fano"].max())]
    ax.plot(line, line, color="black", linestyle="--", label=r"Fano $= CV_T^2$")
    ax.set_xlabel(r"$CV_T^2$")
    ax.set_ylabel("Fano")
    ax.set_title("Renewal check")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    configs = json.loads(Path(sys.argv[1]).read_text())
    paths, fig_cfg = configs["paths"], configs["figures"]
    system = System(**configs["circuit"])
    summary = pd.read_csv(paths["summary"])
    pulses = pd.read_csv(paths["pulses"])
    parameters = json.loads(Path(paths["parameters"]).read_text())
    out = Path(paths["report"])
    out.mkdir(parents=True, exist_ok=True)

    def trajectory_path(u):
        return Path(paths["trajectories"]) / f"{u:g}.npz"

    # Representative inputs, evenly spread over the sweep, shared by all per-run panels.
    inputs = np.sort(summary["u"].to_numpy())
    representative = inputs[np.linspace(0, len(inputs) - 1, fig_cfg["n_representative"]).round().astype(int)]

    # Row 1: system.
    u = fig_cfg["example_u"]
    phase_portrait(system, u, configs["pulse_detection"]["on_fraction"], out / "01_phase_portrait.pdf")
    example = Trajectory.load(trajectory_path(u))
    onsets = pulses.loc[np.isclose(pulses["u"], u), "onset"].to_numpy()
    start, end = onsets[10] - 20, onsets[10 + fig_cfg["n_train_pulses"]] - 20
    pulse_train(example.window(start, end), out / "02_pulse_train.pdf")
    del example
    wait_vs_input(summary, out / "03_wait_vs_input.pdf")

    # Rows 2-3: predictions, measurements and corrections.
    for i, quantity in enumerate(("frequency", "CV_T", "gain", "information_density"), start=4):
        quantity_panel(summary, parameters, quantity, out / f"{i:02d}_{quantity}.pdf")

    # Rows 3-4: model assumptions.
    excursion_distribution(pulses, representative, out / "08_excursion_distribution.pdf")
    wait_survival(pulses, representative, out / "09_wait_survival.pdf")
    pulse_shape([trajectory_path(v) for v in representative], pulses, 20, 120, 0.5, out / "10_pulse_shape.pdf")
    excursion_vs_wait(pulses, representative, fig_cfg["n_scatter"], out / "11_excursion_vs_wait.pdf")
    fano_vs_cv(summary, out / "12_fano_vs_cv.pdf")
