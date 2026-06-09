# Monte Carlo Stock Price Simulator

An interactive Monte Carlo simulator for equity price paths, built around Geometric Brownian Motion (GBM) with an optional regime-switching extension that conditions returns on the business cycle.

[Demo](https://montecarl0sim.streamlit.app)

## Overview

The app simulates thousands of possible future price paths for a given stock ticker and summarizes the resulting distribution of outcomes. It offers two models:

- **Basic GBM** — the standard model, with a single drift and volatility estimated from the equity's price history.
- **Regime-Switching GBM** — an extension in which a two-state Markov chain (expansion / recession) switches the drift and volatility between regimes, so recessions are modeled as distinct high-volatility, negative-drift states.

Both estimate their parameters from roughly 20 years of daily price data.

## The models

**Geometric Brownian Motion.** Each path evolves according to the closed-form GBM solution, applied stepwise:

$$S_{t+\Delta t} = S_t \exp\left[\left(\mu - \tfrac{\sigma^2}{2}\right)\Delta t + \sigma\sqrt{\Delta t}\,Z\right], \quad Z \sim \mathcal{N}(0,1)$$

where $\mu$ is the annualized drift and $\sigma$ the annualized volatility, both estimated from historical log returns. Because GBM has a closed-form solution, this stepwise scheme is exact at each grid point rather than an Euler approximation.

**Regime switching.** A two-state Markov chain on {expansion, recession} advances monthly, selecting regime-specific drift and volatility at each step. Transition probabilities are estimated from FRED's USREC recession indicator:

| From \ To      | Expansion | Recession |
|----------------|-----------|-----------|
| **Expansion**  | 98.6%     | 1.4%      |
| **Recession**  | 9.8%      | 90.2%     |

This produces an expansion regime with positive drift and moderate volatility and a recession regime with negative drift and substantially higher volatility, so the regime model's effect is concentrated in the lower tail of the outcome distribution.

## Data

- **Prices:** ~20 years of daily closing prices via yfinance
- **Recession dates:** monthly NBER-based recession indicator (USREC) from 1950 onward via the FRED API

## Findings

A short analysis (see `main.ipynb`) accompanies the simulator:

- **Variance scaling.** The variance of simulated log returns grows linearly with the simulation horizon, consistent with the property that $\mathrm{Var}(\ln S_t) = \sigma^2 t$ under Brownian motion.
- **Coverage.** Backtesting the predicted 90% band against realized SPY movement gives roughly 94–98% coverage, increasing with horizon. The bands are therefore conservative, and increasingly so over longer periods — a direct consequence of GBM assuming dispersion grows without bound in proportion to time, whereas realized equity dispersion grows more slowly.

## Limitations

This is an educational project, not a forecasting or trading tool. Its assumptions are deliberately simple and break down in important ways:

- **GBM is not how markets actually behave.** It assumes constant drift and volatility and lognormal returns, ignoring fat tails, volatility clustering, and jumps.
- **The Markov chain is memoryless.** The monthly probability of leaving a regime is constant regardless of how long that regime has lasted, so it cannot capture the duration dependence real business cycles exhibit.
- **Recession parameters are thin.** They are estimated from the limited recession data in a 20-year window and are heavily influenced by the 2008 financial crisis, so the high recession volatility reflects that episode more than a general recession state.
- **Transition probabilities are uncertain.** They are estimated from only a handful of historical recessions and carry wide standard errors.
- **The current regime can be stale.** NBER recession dating is published with a lag, so the starting regime may not reflect real-time conditions.
- **Drift is hard to estimate.** Historical mean returns are a notoriously noisy estimate of expected future return.
