"""Renewal-model predictions and their comparison with simulation.

Works on pulse tables from Trajectory.parse (one row per pulse, column "u" naming
the run), never on raw trajectories. Model: T = t_e + t_w, with t_e of mean mu_e
and sd sigma_e, t_w ~ Exp(lambda) independent of t_e; inv_lambda = 1/lambda is
the mean wait.

    basic_stats(pulses)       statistics of one run's pulse table
    summarize(pulses)         one row per run: basic stats, measured, predicted and
                              corrected f, CV_T, G, D, and bootstrap error bars
    global_parameters(pulses) mu_e, sigma_e pooled over all runs, and the optima

Run as a script to analyze the trajectories written by simulation.py:

    python analysis.py [configs.json]

It writes paths.pulses (all pulses, one CSV), paths.summary (one row per run)
and paths.parameters (global parameters, JSON).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

QUANTITIES = ("frequency", "CV_T", "gain", "information_density")
CORRECTED = ("CV_T", "gain", "information_density")


def basic_stats(pulses, fano_window_periods=10):
    """Statistics of one run's pulse table, as a dict."""
    # Periods: all complete ones, and those that split into t_e + t_w.
    full = pulses.dropna(subset=["T"])
    split = full.dropna(subset=["t_e", "t_w"])
    T, t_e, t_w = full["T"], split["t_e"], split["t_w"]
    mean_T = T.mean()

    # Fano factor: Var/mean of pulse counts in windows of fano_window_periods mean
    # periods, between the first and last onset.
    onsets = pulses["onset"].to_numpy()
    edges = np.arange(onsets[0], onsets[-1], fano_window_periods * mean_T)
    if len(edges) >= 3:
        counts, _ = np.histogram(onsets, bins=edges)
        fano = counts.var(ddof=1) / counts.mean()
    else:
        fano = np.nan

    return {
        "u": pulses["u"].iloc[0],
        "n_pulses": len(full),
        "frac_early": 1 - len(split) / len(full),
        "mean_T": mean_T,
        "sd_T": T.std(),
        "mu_e": t_e.mean(),
        "sigma_e": t_e.std(),
        "inv_lambda": t_w.mean(),
        "CV_w": t_w.std() / t_w.mean(),                         # 1 if the wait is exponential
        "corr_e_w": np.corrcoef(t_e, t_w)[0, 1],                 # 0 if t_e, t_w independent
        "serial_corr_T": np.corrcoef(T[:-1], T[1:])[0, 1],       # 0 for a renewal process
        "fano": fano,
        **{f"mean_{c}": full[c].mean() for c in ("peak_x", "width", "area")},
        **{f"CV_{c}": full[c].std() / full[c].mean() for c in ("peak_x", "width", "area")},
    }


def summarize(pulses, fano_window_periods=10, n_boot=200):
    """One row per run, sorted by u.

    Columns: basic stats; measured_<q> and predicted_<q> for each q in QUANTITIES;
    corrected_<q> for CV_T, gain and information density; <col>_err, the bootstrap
    standard error, for inv_lambda and every measured, predicted and corrected
    column. Gain, information density and the corrections use slopes across runs,
    so they need several inputs.
    """
    point = _point_estimates(pulses, fano_window_periods)

    # Bootstrap: recompute everything on resampled pulse tables.
    err_cols = (["inv_lambda"] + [f"{k}_{q}" for k in ("measured", "predicted") for q in QUANTITIES]
                + [f"corrected_{q}" for q in CORRECTED])
    replicates = [_point_estimates(_bootstrap_sample(pulses), fano_window_periods)[err_cols].to_numpy() for _ in range(n_boot)]
    errors = pd.DataFrame(np.nanstd(replicates, axis=0, ddof=1), columns=[f"{c}_err" for c in err_cols])
    return pd.concat([point, errors], axis=1)


def _point_estimates(pulses, fano_window_periods):
    """Summary table without error bars."""
    summary = pd.DataFrame([basic_stats(run, fano_window_periods) for _, run in pulses.groupby("u")])

    # Measured f and CV_T, per run.
    summary["measured_frequency"] = 1 / summary["mean_T"]
    summary["measured_CV_T"] = summary["sd_T"] / summary["mean_T"]

    # Measured G = d ln f / d ln lambda and D = f G^2 / Fano, slopes across runs.
    order = np.argsort(summary["inv_lambda"].to_numpy())
    ln_lambda = -np.log(summary["inv_lambda"].to_numpy()[order])
    ln_f = np.log(summary["measured_frequency"].to_numpy()[order])
    gain = np.full(len(summary), np.nan)
    if len(summary) >= 2:
        gain[order] = np.gradient(ln_f, ln_lambda)
    summary["measured_gain"] = gain
    summary["measured_information_density"] = summary["measured_frequency"] * gain**2 / summary["fano"]

    # Predictions from each run's own mu_e, sigma_e and inv_lambda.
    mu_T = summary["mu_e"] + summary["inv_lambda"]
    var_T = summary["sigma_e"]**2 + summary["inv_lambda"]**2
    summary["predicted_frequency"] = 1 / mu_T
    summary["predicted_CV_T"] = np.sqrt(var_T) / mu_T
    summary["predicted_gain"] = summary["inv_lambda"] / mu_T
    summary["predicted_information_density"] = summary["inv_lambda"]**2 / (mu_T * var_T)

    # Post-hoc corrections, each replacing one assumption with its measured value
    # (diagnostics, not predictions): the wait variance from the measured CV_w instead
    # of an exponential wait, and the drift slope s = d mu_e / d ln inv_lambda instead
    # of an input-independent excursion. Frequency has no correction.
    w = summary["inv_lambda"].to_numpy()
    slope = np.full(len(summary), np.nan)
    if len(summary) >= 2:
        slope[order] = np.gradient(summary["mu_e"].to_numpy()[order], np.log(w[order]))
    var_T_corrected = summary["sigma_e"]**2 + (summary["CV_w"] * w)**2
    summary["slope_mu_e"] = slope
    summary["corrected_CV_T"] = np.sqrt(var_T_corrected) / mu_T
    summary["corrected_gain"] = (w + slope) / mu_T
    summary["corrected_information_density"] = (w + slope)**2 / (mu_T * var_T_corrected)
    return summary


def _bootstrap_sample(pulses):
    """Resample complete periods within each run, with replacement.

    Onsets are rebuilt from the resampled periods so the Fano factor is
    recomputed consistently. This treats periods as independent, which the
    renewal check (serial_corr_T near 0) supports.
    """
    samples = []
    for _, run in pulses.groupby("u"):
        full = run.dropna(subset=["T"])
        sample = full.sample(len(full), replace=True).reset_index(drop=True)
        sample["onset"] = np.concatenate([[0.0], sample["T"].cumsum().to_numpy()[:-1]])
        samples.append(sample)
    return pd.concat(samples, ignore_index=True)


def global_parameters(pulses):
    """Excursion statistics pooled over all runs, and the optima they imply.

    Pooling also absorbs any drift of mu_e between inputs into sigma_e.
    """
    # Pooled excursion statistics.
    t_e = pulses["t_e"].dropna()
    mu_e, sigma_e = t_e.mean(), t_e.std()

    # CV_T is minimal at inv_lambda = sigma_e^2 / mu_e.
    w_cv = sigma_e**2 / mu_e
    cv_min = sigma_e / np.sqrt(mu_e**2 + sigma_e**2)

    # D is maximal at the positive root of w^3 - sigma_e^2 w - 2 mu_e sigma_e^2 = 0,
    # where D = w^3 / (2 sigma_e^2 (mu_e + w)^2).
    roots = np.roots([1.0, 0.0, -sigma_e**2, -2 * mu_e * sigma_e**2])
    w_info = max(r.real for r in roots if abs(r.imag) < 1e-9 and r.real > 0)
    d_max = w_info**3 / (2 * sigma_e**2 * (mu_e + w_info)**2)

    return {
        "mu_e": float(mu_e),
        "sigma_e": float(sigma_e),
        "CV_e": float(sigma_e / mu_e),
        "inv_lambda_min_CV": float(w_cv),
        "CV_T_min": float(cv_min),
        "inv_lambda_max_info": float(w_info),
        "information_density_max": float(d_max),
    }


if __name__ == "__main__":
    from circuit import System, Trajectory

    configs = json.loads(Path(sys.argv[1]).read_text())
    paths, det, ana = configs["paths"], configs["pulse_detection"], configs["analysis"]
    system = System(**configs["circuit"])

    # Parse every saved run into one table of pulses.
    tables = []
    for path in sorted(Path(paths["trajectories"]).glob("*.npz")):
        trajectory = Trajectory.load(path)
        y_rest = system.rest_state(trajectory.u)[1]
        x_on, x_off = system.pulse_thresholds(y_rest, trajectory.u, det["on_fraction"])
        tables.append(trajectory.parse(x_on, x_off, det["recovery_fraction"], y_rest))
    pulses = pd.concat(tables, ignore_index=True).sort_values(["u", "onset"], ignore_index=True)
    Path(paths["pulses"]).parent.mkdir(parents=True, exist_ok=True)
    pulses.to_csv(paths["pulses"], index=False)

    # Per-run summary and global parameters.
    summary = summarize(pulses, ana["fano_window_periods"], ana["n_bootstrap"])
    summary.to_csv(paths["summary"], index=False)
    parameters = global_parameters(pulses)
    Path(paths["parameters"]).write_text(json.dumps(parameters, indent=2))

    cols = ["u", "inv_lambda"] + [f"{k}_{q}" for q in QUANTITIES for k in ("measured", "predicted")]
    print(summary[cols].round(3).to_string(index=False))
    print(json.dumps(parameters, indent=2))
