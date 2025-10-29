#!/usr/bin/env python3

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit
from scipy.special import voigt_profile

from fit_fermi import (
    E_fe as FE_GUESS,
    E_fh as FH_GUESS,
    E_g as EG_GUESS,
    scale as SCALE_GUESS,
    fermi_func,
)


def model(x, E_fe, E_fh, scale, E_g, amplitude, center, sigma, gamma):
    return (
        fermi_func(x, E_fe=E_fe, E_fh=E_fh, scale=scale, E_g=E_g)
        + amplitude * voigt_profile(x - center, sigma, gamma)
    )


def main() -> None:
    df = pd.read_excel("data/data.xlsx")
    if df.shape[1] < 2:
        raise ValueError("Need at least two columns in the spreadsheet.")

    x = df.iloc[:, 0].astype(float).to_numpy()
    y = df.iloc[:, 1].astype(float).to_numpy()
    mask = np.isfinite(x) & np.isfinite(y)
    if not np.any(mask):
        raise ValueError("No finite data points in first two columns.")

    x = x[mask]
    y = y[mask] / np.max(y[mask])

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    if x.size < 2:
        raise ValueError("Not enough points after striding; check stride value or input data.")

    amplitude_guess = 1.0
    center_guess = 2.0
    span = 1.0
    sigma_guess = max(span / 20.0, 1e-3)

    initial = [
        FE_GUESS,
        FH_GUESS,
        SCALE_GUESS,
        EG_GUESS,
        amplitude_guess,
        center_guess,
        sigma_guess,
        sigma_guess,
    ]

    popt, _ = curve_fit(
        model,
        x,
        y,
        p0=initial,
        # bounds=(lower_bounds, upper_bounds),
        maxfev=20000
    )

    y_fit = model(x, *popt)
    y_fermi = fermi_func(x, E_fe=popt[0], E_fh=popt[1], scale=popt[2], E_g=popt[3])
    y_voigt = popt[4] * voigt_profile(x - popt[5], popt[6], popt[7])
    residuals = y - y_fit

    for name, value in zip(
        ["E_fe", "E_fh", "scale", "E_g", "voigt_amp", "voigt_center", "voigt_sigma", "voigt_gamma"],
        popt,
    ):
        print(f"{name:>12s}: {value:.6g}")

    fig, (ax_main, ax_res) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(6, 6),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
    )

    ax_main.plot(x, y, "o", ms=3, label="data")
    ax_main.plot(x, y_fit, "-", label="fit")
    ax_main.plot(x, y_fermi, "--", label="fermi")
    ax_main.plot(x, y_voigt, ":", label="voigt")
    ax_main.set_ylabel("Intensity")
    ax_main.legend()

    ax_res.plot(x, residuals, "o", ms=3, color="tab:red")
    ax_res.axhline(0, color="black", linestyle="--", linewidth=1)
    ax_res.set_xlabel("Energy")
    ax_res.set_ylabel("Residual")

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
 