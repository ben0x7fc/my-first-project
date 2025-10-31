#!/usr/bin/env python3
"""Fit the Fermi-only model to `data/data-2.xlsx` and plot the results."""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit

from fermi import E_fe as FE_GUESS
from fermi import E_fh as FH_GUESS
from fermi import E_g as EG_GUESS
from fermi import fermi_func
from fermi import scale as SCALE_GUESS


def load_data(path: str = "data/data-2.xlsx") -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_excel(path)
    if df.shape[1] < 2:
        raise ValueError("Expected at least two columns [energy, intensity].")

    x = df.iloc[:, 0].astype(float).to_numpy()
    y = df.iloc[:, 1].astype(float).to_numpy()

    mask = np.isfinite(x) & np.isfinite(y)
    if not np.any(mask):
        raise ValueError("No finite data points in the selected columns.")

    x = x[mask]
    y = y[mask] / np.max(y[mask])

    order = np.argsort(x)
    return x[order], y[order]


def fit_fermi_only(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    initial = np.array([FE_GUESS, FH_GUESS, SCALE_GUESS, EG_GUESS], dtype=float)

    popt, pcov = curve_fit(
        lambda energy, E_fe, E_fh, scale, E_g: fermi_func(energy, E_fe, E_fh, scale, E_g),
        x,
        y,
        p0=initial,
        maxfev=20000,
    )

    fitted = fermi_func(x, *popt)
    residuals = y - fitted
    residual_norm = float(np.linalg.norm(residuals))
    return popt, pcov, residual_norm


def plot_results(x: np.ndarray, y: np.ndarray, fit: np.ndarray, residuals: np.ndarray) -> None:
    fig, (ax_main, ax_res) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(6, 6),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
    )

    ax_main.plot(x, y, "o", ms=3, label="data")
    ax_main.plot(x, fit, "-", label="fermi fit")
    ax_main.set_ylabel("Intensity")
    ax_main.legend()

    ax_res.plot(x, residuals, "o", ms=3, color="tab:red")
    ax_res.axhline(0, color="black", linestyle="--", linewidth=1)
    ax_res.set_xlabel("Energy")
    ax_res.set_ylabel("Residual")

    fig.tight_layout()
    plt.show()


def main() -> None:
    x, y = load_data()
    popt, pcov, residual_norm = fit_fermi_only(x, y)
    fit = fermi_func(x, *popt)
    residuals = y - fit

    print("Fermi-only fit parameters:")
    for name, value in zip(["E_fe", "E_fh", "scale", "E_g"], popt):
        print(f"  {name:>8s}: {value:.6g}")
    print(f"Residual L2 norm: {residual_norm:.6g}")

    if pcov.size:
        uncertainties = np.sqrt(np.clip(np.diag(pcov), 0, np.inf))
        print("1-sigma uncertainties:")
        for name, value in zip(["E_fe", "E_fh", "scale", "E_g"], uncertainties):
            print(f"  {name:>8s}: {value:.6g}")

    plot_results(x, y, fit, residuals)


if __name__ == "__main__":
    main()

