# Benchmark baseline

## Dataset

- Source: ONS.
- Series: SIN daily electricity load.
- Observations: 3961.
- Period: 2016-01-01 to 2026-11-04.
- Dataset: dados/ONS_CARGA_ENERGIA_2016_2026.xlsx.
- SHA256: 9aa88ab1c6c1f93c4097ffa84e2bb5be873782f7551fdf51e51226386f258a10

The spreadsheet available in Gabriel's branch is
identical to the main repository spreadsheet.
The audit report documents one additional day.

## Experimental protocol

- Test 1: 2023-2024.
- Test 2: 2025-2026.
- Forecast horizons: 1, 7 and 14 days.
- Monte Carlo sample size: 1000.
- Random seed: 2026.
- Prediction interval: 90%.
- Parameters estimated once per test period.
- Daily state updates.

## Completed benchmarks

- Gaussian AR(1).
- Gaussian ARX(1) with calendar effects.
- Weekly seasonal random walk.
- Log-SARIMA(1,1,1)x(1,1,1,7).

## Probabilistic diagnostics

- Analytical PIT.
- Quantile residuals.
- Kolmogorov-Smirnov.
- Anderson-Darling.
- Jarque-Bera.
- Ljung-Box.
- Retrospective MAD and holiday analysis.

Synthetic validation completed for Normal,
Student-t and Gamma distributions.

## Main findings

SARIMA achieved the lowest CRPS in five of six
test-horizon combinations.

The seasonal random walk achieved the lowest
CRPS in Test 1 at horizon 14.

None of the benchmarks demonstrated complete
conditional calibration.

Conventional PIT uniformity p-values must be
interpreted cautiously under serial dependence.

## Pending integration

- Gabriel's GAS models.
- GAS probabilistic diagnostics.
- GAS out-of-sample forecasting.
- Final comparative analysis.
- Final paper and Beamer presentation.
