"""Gaussian ARX(1) with deterministic calendar effects."""

from dataclasses import replace
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
from scipy.stats import norm

from gas_interface import GASFit


class ARX1Gaussian:

    def __init__(self):
        source = (
            Path(__file__).resolve().parent.parent
            / "dados_integrados/auditoria_gabriel.py"
        )

        audit = runpy.run_path(str(source))
        self.holidays = audit["feriados"](
            range(2016, 2031)
        )

    def calendar(self, dates):

        dates = pd.DatetimeIndex(dates)

        dow = dates.dayofweek.to_numpy()

        weekly = [
            (dow == k).astype(float)
            for k in range(1, 7)
        ]

        holiday = np.array([
            float(d in self.holidays)
            for d in dates
        ])

        t = (
            dates - pd.Timestamp("2016-01-01")
        ).days.to_numpy()

        annual = []

        for k in (1, 2):
            angle = 2 * np.pi * k * t / 365.2425

            annual.extend([
                np.sin(angle),
                np.cos(angle)
            ])

        return np.column_stack([
            *weekly,
            holiday,
            *annual
        ])

    def fit(self, y):

        values = y.to_numpy(dtype=float)

        calendar = self.calendar(y.index[1:])

        X = np.column_stack([
            np.ones(len(values) - 1),
            values[:-1],
            calendar
        ])

        target = values[1:]

        coef = np.linalg.lstsq(
            X, target, rcond=None
        )[0]

        mu = X @ coef
        residuals = target - mu

        sigma = float(
            np.sqrt(np.mean(residuals**2))
        )

        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("Invalid innovation scale")

        return GASFit(
            y.iloc[1:],
            mu,
            np.full(len(mu), sigma**2),
            norm.cdf(residuals / sigma),
            {
                "c": float(coef[0]),
                "phi": float(coef[1]),
                "beta": coef[2:].tolist(),
                "sigma": sigma
            },
            float(
                norm.logpdf(
                    residuals, scale=sigma
                ).sum()
            ),
            np.array([values[-1]]),
            "ARX1_CALENDAR_GAUSSIAN"
        ).validate()

    def simulate(
        self, fit, future_dates, n_paths, rng
    ):

        p = fit.parameters

        effects = (
            self.calendar(future_dates)
            @ np.asarray(p["beta"])
        )

        state = np.full(
            n_paths,
            np.asarray(fit.final_state).ravel()[-1]
        )

        paths = np.empty(
            (n_paths, len(future_dates))
        )

        for h in range(len(future_dates)):

            state = (
                p["c"]
                + p["phi"] * state
                + effects[h]
                + rng.normal(0, p["sigma"], n_paths)
            )

            paths[:, h] = state

        return paths

    def advance(self, fit, date, observed):

        return replace(
            fit,
            final_state=np.array(
                [observed], dtype=float
            )
        )
