"""Figures for the report and slides. Each function makes and saves one figure.

Run as a script after simulation.py and analysis.py:

    python figures.py [configs.json]

Figures are saved as PDFs (the animation as an MP4, which needs ffmpeg) in
paths.figures.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.collections import LineCollection

from circuit import System, Trajectory
from simulation import integrate

# Figure sizes: the plot area stays about 4 x 4 inches; figures with a color bar
# or an outside legend are wider to make room for it.
SIZE = (4, 4)
SIZE_LEGEND = (4.5, 4)
SIZE_PORTRAIT = (4, 4.5)
DPI = 300
OUTSIDE = {"loc": "center left", "bbox_to_anchor": (1, 0.5)}


# --- system ---------------------------------------------------------------------------

def phase_portrait(system, u, inputs, on_fraction, path):
    """Nullclines and flow field at input u; deterministic pulse; fixed points at all inputs."""
    fig, ax = plt.subplots(figsize=SIZE_LEGEND)

    # Deterministic pulse, started just above the excitation threshold at rest.
    x_rest, y_rest = system.rest_state(u)
    x_on, x_off = system.pulse_thresholds(y_rest, u, on_fraction)
    pulse = integrate(system, Trajectory(0.0, 1.05 * x_off, y_rest, u), 200, 0.05)
    x_max, y_max = 1.1 * pulse.x.max(), 1.2 * pulse.y.max()

    # Flow field.
    X, Y = np.meshgrid(np.linspace(0.05 * x_max, x_max, 20), np.linspace(0, y_max, 20))
    dX, dY = system.velocity(X, Y, u)
    ax.quiver(X, Y, dX, dY, color="grey")

    # Nullclines and the deterministic pulse.
    xs = np.linspace(1e-3, x_max, 1000)
    nx, ny = system.nullclines(xs, u)
    ax.plot(xs, nx, label=rf"$\dot x = 0$")
    ax.plot(xs, ny, label=r"$\dot y = 0$")
    ax.plot(pulse.x, pulse.y, color="black", label="pulse")

    # # Fixed points at every input: color by u, solid if stable, hollow if not.
    # norm = plt.Normalize(min(inputs), max(inputs))
    # for v in inputs:
    #     points, types = system.fixed_points(v)
    #     for (x, y), kind in zip(points, types):
    #         color = plt.cm.viridis(norm(v))
    #         ax.scatter(x, y, color=color if kind.startswith("stable") else "none",
    #                    edgecolors=color, zorder=3, s=16)
    # ax.scatter([], [], color="grey", label="stable")
    # ax.scatter([], [], color="none", edgecolors="grey", label="unstable")
    # fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=ax, label="u", shrink=0.5, anchor=(0.0, 0.0))
    for (x, y), kind in zip(*system.fixed_points(u)):
        ax.scatter(x, y, color="black" if kind.startswith("stable") else "none", edgecolors="black", zorder=3, label="fixed")
        
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)             # needed: the x-nullcline diverges as x -> 0
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Phase portrait")
    ax.legend(**OUTSIDE)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def pulse_train(trajectory, path):
    """x(t) and y(t) of a stretch of one run."""
    fig, ax = plt.subplots(figsize=SIZE)
    ax.step(trajectory.t, trajectory.x, where="post", label="x")
    ax.step(trajectory.t, trajectory.y, where="post", label="y")
    ax.set_xlabel("t")
    ax.set_ylabel("concentration")
    ax.set_title(f"Pulse train (u = {trajectory.u:.2g})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def phase_animation(system, trajectory, trail, dt, frames, path):
    """The state moving through the phase plane, trailed by its last `trail` time units.

    The trail darkens toward the current state.
    """
    fig, ax = plt.subplots(figsize=SIZE_LEGEND)
    u = trajectory.u
    states = trajectory.rasterize(dt)
    x_max, y_max = 1.1 * states.x.max(), 1.2 * states.y.max()

    # Background: flow field, nullclines and the fixed point at this input.
    X, Y = np.meshgrid(np.linspace(0.05 * x_max, x_max, 20), np.linspace(0, y_max, 20))
    dX, dY = system.velocity(X, Y, u)
    ax.quiver(X, Y, dX, dY, color="grey")
    xs = np.linspace(1e-3, x_max, 1000)
    nx, ny = system.nullclines(xs, u)
    ax.plot(xs, nx, label=r"$\dot x = 0$")
    ax.plot(xs, ny, label=r"$\dot y = 0$")
    for (x, y), kind in zip(*system.fixed_points(u)):
        ax.scatter(x, y, color="black" if kind.startswith("stable") else "none",
                   edgecolors="black", zorder=3, label="fixed")

    # The moving state: trail colored by age (darker = more recent), and the head.
    n_trail = int(trail / dt)
    trail_line = LineCollection([], cmap="Greys", norm=plt.Normalize(-0.3, 1), linewidth=1.5)
    ax.add_collection(trail_line)
    head, = ax.plot([], [], "o", color="black", label="state")

    def update(i):
        start = max(0, i - n_trail)
        points = np.column_stack([states.x[start:i + 1], states.y[start:i + 1]])
        trail_line.set_segments(np.stack([points[:-1], points[1:]], axis=1))
        trail_line.set_array(1 - (i - np.arange(start + 1, i + 1)) / n_trail)
        head.set_data([states.x[i]], [states.y[i]])
        return trail_line, head

    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Stochastic trajectory (u = {u:.2g})")
    ax.legend(**OUTSIDE)
    fig.tight_layout()
    animation = FuncAnimation(fig, update, frames=min(frames, len(states.t)), blit=True)
    animation.save(path, writer=FFMpegWriter(fps=30), dpi=300)
    plt.close(fig)


# --- predictions and measurements ---------------------------------------------------------

def prediction(summary, parameters, quantity, path):
    """Measured and predicted `quantity` against inv_lambda, with the theory from global parameters.

    quantity is one of frequency, CV_T, gain, information_density.
    """
    fig, ax = plt.subplots(figsize=SIZE)
    w = summary["inv_lambda"]
    for kind in ("measured", "predicted"):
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
    ax.plot(grid, theory, label="theory")

    # Reference lines: the optima, and the bound G <= CV_T.
    if quantity == "CV_T":
        ax.axvline(parameters["inv_lambda_min_CV"], color="grey", linestyle="--", label="optimum")
    if quantity == "information_density":
        ax.axvline(parameters["inv_lambda_max_info"], color="grey", linestyle="--",
                   label="optimum")
        ax.set_yscale("log")          # measured D spans an order of magnitude
    if quantity == "gain":
        ax.plot(w, summary["measured_CV_T"], color="black", linestyle="--",
                label=r"measured $CV_T$")

    ax.set_xscale("log")
    ax.set_xlabel(r"mean wait $\lambda^{-1}$")
    ax.set_ylabel({"frequency": "frequency", "CV_T": "period CV", "gain": "gain",
                   "information_density": "information density"}[quantity])
    ax.set_title({"frequency": "Frequency response", "CV_T": "Timing noise", "gain": "Gain",
                  "information_density": "Information density"}[quantity])
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def correction(summary, quantity, path):
    """Measured, predicted and post-hoc corrected `quantity` against inv_lambda.

    quantity is one of CV_T, gain, information_density (frequency has no correction).
    """
    fig, ax = plt.subplots(figsize=SIZE)
    for kind in ("measured", "predicted", "corrected"):
        ax.errorbar(summary["inv_lambda"], summary[f"{kind}_{quantity}"],
                    yerr=summary[f"{kind}_{quantity}_err"], fmt="o-", markersize=3, capsize=2,
                    label=kind)
    if quantity == "information_density":
        ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xlabel(r"mean wait $\lambda^{-1}$")
    ax.set_ylabel({"CV_T": "period CV", "gain": "gain",
                   "information_density": "information density"}[quantity])
    ax.set_title({"CV_T": "Timing noise, corrected", "gain": "Gain, corrected",
                  "information_density": "Information density, corrected"}[quantity])
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def wait_vs_input(summary, path):
    """Mean wait against input."""
    fig, ax = plt.subplots(figsize=SIZE)
    ax.errorbar(summary["u"], summary["inv_lambda"], yerr=summary["inv_lambda_err"],
                fmt="o-", markersize=3, capsize=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("u")
    ax.set_ylabel(r"mean wait $\lambda^{-1}$")
    ax.set_title("Mean wait vs input")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# --- model assumptions --------------------------------------------------------------------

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
    ax.set_xlabel(r"$t_w / \lambda^{-1}$")
    ax.set_ylabel(r"$P(t_w / \lambda^{-1} > s)$")
    ax.set_title("Wait survival")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def excursion_distribution(pulses, inputs, path):
    """Histograms of the excursion duration at several inputs."""
    fig, ax = plt.subplots(figsize=SIZE)
    for u in inputs:
        t_e = pulses.loc[np.isclose(pulses["u"], u), "t_e"].dropna()
        ax.hist(t_e, bins=50, density=True, histtype="step", label=f"u = {u:.2g}")
    ax.set_xlabel(r"$t_e$")
    ax.set_ylabel("density")
    ax.set_title("Excursion distribution")
    ax.legend()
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
    ax.set_xlabel(r"$t_w$")
    ax.set_ylabel(r"$t_e$")
    ax.set_title("Excursion vs wait")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def pulse_shape(trajectory_paths, pulses, species, before, after, dt, path):
    """Mean (+- 1 sd) of one species over pulses aligned at onset, one color per input.

    species is "x" or "y". Trajectories are loaded one at a time; each holds
    millions of events.
    """
    fig, ax = plt.subplots(figsize=SIZE)
    lag = np.arange(-before, after, dt)
    for i, trajectory_path in enumerate(trajectory_paths):
        trajectory = Trajectory.load(trajectory_path)
        onsets = pulses.loc[np.isclose(pulses["u"], trajectory.u), "onset"].to_numpy()
        onsets = onsets[(onsets - before > trajectory.t[0]) & (onsets + after < trajectory.t[-1])]

        # The state at onset + lag, read off the piecewise-constant trajectory.
        idx = np.searchsorted(trajectory.t, onsets[:, None] + lag[None, :], side="right") - 1
        values = getattr(trajectory, species)[idx]
        mean, sd = values.mean(axis=0), values.std(axis=0)
        ax.plot(lag, mean, color=f"C{i}", label=f"u = {trajectory.u:.2g}")
        ax.fill_between(lag, mean - sd, mean + sd, color=f"C{i}", alpha=0.2)
        del trajectory
    ax.set_xlabel("time from onset")
    ax.set_ylabel(species)
    ax.set_title(f"Pulse shape ({species})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def excursion_drift(summary, path):
    """sigma_e against mu_e, colored by input."""
    fig, ax = plt.subplots(figsize=SIZE_LEGEND)
    points = ax.scatter(summary["mu_e"], summary["sigma_e"], c=summary["u"], cmap="viridis")
    fig.colorbar(points, ax=ax, label="u", shrink=0.5)
    ax.set_xlabel(r"$\mu_e$")
    ax.set_ylabel(r"$\sigma_e$")
    ax.set_title("Excursion drift")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def fano_vs_cv(summary, path):
    """Fano factor against CV_T^2; equal for a renewal process."""
    fig, ax = plt.subplots(figsize=SIZE_LEGEND)
    cv2 = summary["measured_CV_T"] ** 2
    points = ax.scatter(cv2, summary["fano"], c=summary["u"], cmap="viridis")
    fig.colorbar(points, ax=ax, label="u", shrink=0.5)
    line = [min(cv2.min(), summary["fano"].min()), max(cv2.max(), summary["fano"].max())]
    ax.plot(line, line, color="black", linestyle="--", label=r"Fano $= CV_T^2$")
    ax.set_xlabel(r"$CV_T^2$")
    ax.set_ylabel("Fano factor")
    ax.set_title("Fano factor vs period CV")
    ax.legend()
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
    out = Path(paths["figures"])
    out.mkdir(parents=True, exist_ok=True)

    def trajectory_path(u):
        return Path(paths["trajectories"]) / f"{u:g}.npz"

    # Representative inputs, evenly spread over the sweep, shared by all per-run figures.
    inputs = np.sort(summary["u"].to_numpy())
    representative = inputs[np.linspace(0, len(inputs) - 1, fig_cfg["n_representative"]).round().astype(int)]

    # System. The phase portrait shows fixed points up to twice the largest input,
    # past the onset of oscillation, where the fixed point is unstable.
    u = fig_cfg["example_u"]
    portrait_inputs = np.geomspace(inputs.min(), 2 * inputs.max(), 24)
    phase_portrait(system, u, portrait_inputs, configs["pulse_detection"]["on_fraction"],
                   out / "phase_portrait.pdf")
    example = Trajectory.load(trajectory_path(u))
    onsets = pulses.loc[np.isclose(pulses["u"], u), "onset"].to_numpy()
    start, end = onsets[10] - 20, onsets[10 + fig_cfg["n_train_pulses"]] - 20
    pulse_train(example.window(start, end), out / "pulse_train.pdf")
    duration = fig_cfg["animation_dt"] * fig_cfg["animation_frames"]
    phase_animation(system, example.window(start, start + duration), fig_cfg["trail"],
                    fig_cfg["animation_dt"], fig_cfg["animation_frames"], out / "phase_animation.mp4")
    del example

    # Predictions and measurements.
    for quantity in ("frequency", "CV_T", "gain", "information_density"):
        prediction(summary, parameters, quantity, out / f"prediction_{quantity}.pdf")
    for quantity in ("CV_T", "gain", "information_density"):
        correction(summary, quantity, out / f"correction_{quantity}.pdf")
    wait_vs_input(summary, out / "wait_vs_input.pdf")

    # Model assumptions.
    wait_survival(pulses, representative, out / "wait_survival.pdf")
    excursion_distribution(pulses, representative, out / "excursion_distribution.pdf")
    excursion_vs_wait(pulses, representative, fig_cfg["n_scatter"], out / "excursion_vs_wait.pdf")
    for species in ("x", "y"):
        pulse_shape([trajectory_path(v) for v in representative], pulses, species, 20, 120, 0.5,
                    out / f"pulse_shape_{species}.pdf")
    excursion_drift(summary, out / "excursion_drift.pdf")
    fano_vs_cv(summary, out / "fano_vs_cv.pdf")
