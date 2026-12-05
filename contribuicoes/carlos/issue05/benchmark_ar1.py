"""Gaussian AR(1) benchmark for daily electricity load."""

from dataclasses import replace

import numpy as np
from scipy.stats import norm
from gas_interface import GASFit


class AR1Gaussian:

    def fit(self, y):
        values = y.to_numpy(dtype=float)

        X = np.column_stack([
            np.ones(len(values) - 1),
            values[:-1]
        ])

        target = values[1:]

        c, phi = np.linalg.lstsq(
            X, target, rcond=None
        )[0]

        mu = c + phi * values[:-1]
        residuals = target - mu
        sigma = float(np.sqrt(np.mean(residuals**2)))

        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("Invalid innovation scale")

        return GASFit(
            y.iloc[1:],
            mu,
            np.full(len(mu), sigma**2),
            norm.cdf(residuals / sigma),
            {
                "c": float(c),
                "phi": float(phi),
                "sigma": sigma
            },
            float(norm.logpdf(
                residuals, scale=sigma
            ).sum()),
            np.array([values[-1]]),
            "AR1_GAUSSIAN"
        ).validate()

    def simulate(self, fit, future_dates, n_paths, rng):
        p = fit.parameters

        state = np.full(
            n_paths,
            np.asarray(fit.final_state).ravel()[-1]
        )

        paths = np.empty((n_paths, len(future_dates)))

        for h in range(len(future_dates)):
            state = (
                p["c"]
                + p["phi"] * state
                + rng.normal(0, p["sigma"], n_paths)
            )

            paths[:, h] = state

        return paths

    def advance(self, fit, date, observed):
        return replace(
            fit,
            final_state=np.array([observed], dtype=float)
        )
