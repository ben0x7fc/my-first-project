#!/usr/bin/env python3

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit
from scipy.special import wofz

from fermi import (
    E_fe as FE_GUESS,
    E_fh as FH_GUESS,
    E_g as EG_GUESS,
    scale as SCALE_GUESS,
    fermi_func,
)

def gaussian(x: np.ndarray, amplitude: float, center: float, sigma: float) -> np.ndarray:
    return amplitude * np.exp(-((x - center) ** 2) / (2.0 * sigma**2))


def voigt_profile(
    x: np.ndarray,
    amplitude: float,
    center: float,
    sigma: float,
    gamma: float,
) -> np.ndarray:
    z = ((x - center) + 1j * gamma) / (sigma * np.sqrt(2.0))
    return amplitude * np.real(wofz(z)) / (sigma * np.sqrt(2.0 * np.pi))


def model(
    x,
    E_fe,
    E_fh,
    scale,
    E_g,
    amp_voigt,
    center_voigt,
    sigma_voigt,
    gamma_voigt,
    amp_gauss,
    center_gauss,
    sigma_gauss,
):
    return (
        fermi_func(x, E_fe=E_fe, E_fh=E_fh, scale=scale, E_g=E_g)
        + voigt_profile(
            x,
            amplitude=amp_voigt,
            center=center_voigt,
            sigma=sigma_voigt,
            gamma=gamma_voigt,
        )
        + gaussian(x, amplitude=amp_gauss, center=center_gauss, sigma=sigma_gauss)
    )


def main() -> None:
    df = pd.read_excel("data/data.xlsx")
    if df.shape[1] < 2:
        raise ValueError("Need at least two columns in the spreadsheet.")

    x = df.iloc[:, 0].astype(float).to_numpy()
    y = df.iloc[:, 4].astype(float).to_numpy()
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

    amp_voigt_guess = 0.5
    center_voigt_guess = 2.0
    sigma_voigt_guess = 0.1
    gamma_voigt_guess = 0.1
    amp_gauss_guess = 0.5
    center_gauss_guess = 2.0
    sigma_gauss_guess = 0.1

    initial = [
        FE_GUESS,
        FH_GUESS,
        SCALE_GUESS,
        EG_GUESS,
        amp_voigt_guess,
        center_voigt_guess,
        sigma_voigt_guess,
        gamma_voigt_guess,
        amp_gauss_guess,
        center_gauss_guess,
        sigma_gauss_guess,
    ]

    lower_bounds = [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1e-6,
        1e-6,
        1e-6,
        0.0,
        1e-6,
        1e-6,
    ]

    upper_bounds = [
        np.inf,
        np.inf,
        np.inf,
        np.inf,
        np.inf,
        np.inf,
        np.inf,
        np.inf,
        np.inf,
        np.inf,
        np.inf,
    ]

    popt, _ = curve_fit(
        model,
        x,
        y,
        p0=initial,
        bounds=(lower_bounds, upper_bounds),
        maxfev=20000,
    )

    y_fit = model(x, *popt)
    y_fermi = fermi_func(x, E_fe=popt[0], E_fh=popt[1], scale=popt[2], E_g=popt[3])
    y_voigt = voigt_profile(
        x,
        amplitude=popt[4],
        center=popt[5],
        sigma=popt[6],
        gamma=popt[7],
    )
    y_gauss = gaussian(x, amplitude=popt[8], center=popt[9], sigma=popt[10])
    residuals = y - y_fit

    for name, value in zip(
        [
            "E_fe",
            "E_fh",
            "scale",
            "E_g",
            "voigt_amp",
            "voigt_center",
            "voigt_sigma",
            "voigt_gamma",
            "gauss_amp",
            "gauss_center",
            "gauss_sigma",
        ],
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
    ax_main.plot(x, y_gauss, "-.", label="gauss")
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
 