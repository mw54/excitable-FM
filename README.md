# Frequency modulation by a noisy excitable circuit

SB200 final project. An input $u$ sets how often a stochastic excitable circuit fires stereotyped pulses. We test a simple **renewal model** of the pulse train against exact stochastic (Gillespie) simulations.

## Circuit

$X$ activates itself and is induced by the input; $X$ induces $Y$; $Y$ tags $X$ for degradation. Fast positive feedback with slow negative feedback makes the circuit excitable: at rest it sits at a stable fixed point, noise occasionally kicks $X$ over threshold, and a pulse follows. $Y$ then decays slowly, which sets the refractory period.

$$\dot x = \beta_x \frac{p_x}{1+p_x} - \gamma_x x - \kappa x y, \qquad
\dot y = \beta_y \frac{p_y}{1+p_y} - \gamma_y y,$$
$$p_x = (x/K_x)^{n_x} + (u/K_u)^{n_u}, \qquad p_y = (x/K_y)^{n_y}.$$

| Reaction | Mechanism | Propensity |
|---|---|---|
| $\varnothing \to X$ | X promoter, activated by X or the input | $\Omega\beta_x p_x/(1+p_x)$ |
| $X \to \varnothing$ | degradation and dilution | $\Omega\gamma_x x$ |
| $X + Y \to Y$ | Y tags X for proteolysis | $\Omega\kappa x y$ |
| $\varnothing \to Y$ | Y promoter, activated by X | $\Omega\beta_y p_y/(1+p_y)$ |
| $Y \to \varnothing$ | slow degradation | $\Omega\gamma_y y$ |

$x, y$ are concentrations (molecules $/ \Omega$).

## Renewal model

Each period is $T = t_e + t_w$: a fixed-shape excursion $t_e$ (mean $\mu_e$, sd $\sigma_e$) followed by an exponential wait $t_w$ with rate $\lambda$, independent of each other and of other periods. The input acts only through $\lambda$. This predicts, as functions of the mean wait $\lambda^{-1}$:

| Quantity | Prediction |
|---|---|
| frequency | $f = 1/(\mu_e + \lambda^{-1})$ |
| timing noise | $CV_T = \sqrt{\sigma_e^2 + \lambda^{-2}} / (\mu_e + \lambda^{-1})$ |
| gain $d\ln f/d\ln\lambda$ | $G = \lambda^{-1}/(\mu_e + \lambda^{-1}) \le CV_T$ |
| Fisher information density about $\ln\lambda$ | $D = f G^2/CV_T^2$ |

$CV_T$ is minimal at $\lambda^{-1} = \sigma_e^2/\mu_e$; $D$ is maximal at the root of $\lambda^{-3} - \sigma_e^2\lambda^{-1} - 2\mu_e\sigma_e^2 = 0$.

Post-hoc **corrections** replace one assumption at a time with its measured value: the wait's measured CV instead of an exponential wait, and the measured drift $d\mu_e/d\ln\lambda^{-1}$ instead of an input-independent excursion. They are diagnostics of why predictions fail, not predictions.

## Pipeline

```
python simulation.py configs.json   # Gillespie run per input    -> trajectories/<u>.npz
python analysis.py configs.json     # pulses, stats, predictions -> results/
python figures.py configs.json      # figures and animation      -> figures/
python report.py configs.json       # report figure panels       -> report/
```

All parameters, inputs and settings are in `configs.json`.

| File | Contents |
|---|---|
| `circuit.py` | `System` (rates, flow field, propensities, nullclines, fixed points, pulse thresholds) and `Trajectory` (one run; pulse parsing; save/load) |
| `simulation.py` | Gillespie and ODE integrators; simulates the input sweep |
| `analysis.py` | per-run statistics; measured, predicted and corrected quantities with bootstrap errors; pooled parameters and optima |
| `figures.py` | one function per figure (slides and backup) |
| `report.py` | the 12 panels of the report's main figure, numbered in reading order of a 4 x 3 grid |

**Pulse detection.** A pulse starts when $x$ climbs `on_fraction` of the way from the excitation threshold (middle branch of the $\dot x = 0$ nullcline at rest) to the active branch, and is re-armed when $x$ falls back below the threshold. The excursion ends when $y$ decays back to within `recovery_fraction` of its rest level; a pulse that fires before then is "early" and its period is not split into $t_e + t_w$.

**Outputs.** `results/pulses.csv` (one row per pulse), `results/summary.csv` (one row per input, with `_err` bootstrap errors), `results/parameters.json` (pooled $\mu_e$, $\sigma_e$ and optima).

Requires numpy, scipy, pandas, matplotlib; ffmpeg for the animation.
