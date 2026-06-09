import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import streamlit as st
from scipy.stats import norm
from fredapi import Fred
from dotenv import load_dotenv
import os

st.set_page_config(page_title="Monte Carlo Simulator", layout="wide")
st.title("Monte Carlo Stock Price Simulator")

# Sidebar
with st.sidebar:
    st.header("Inputs")

    ticker = st.text_input("Stock Ticker", value="SPY").upper().strip()

    st.subheader("Simulation Settings")
    T_years = st.slider("Years to Simulate", min_value=1, max_value=5, value=1)
    n_sims = st.slider("Number of Simulations", min_value=100, max_value=10000,
                       value=1000, step=100)
    try:
        secret_key = st.secrets["FRED_KEY"]
    except Exception:
        secret_key = ""

    st.subheader("FRED API Key")
    fred_key_input = st.text_input(
        "Optional — leave blank to use the configured key",
        value="",
        type="password",
        help="Free key at fred.stlouisfed.org",
    )

    run = st.button("Run Simulation", type="primary", use_container_width=True)

band_lo, band_hi = 5, 95

# Functions


@st.cache_data(show_spinner=False)
def pull_prices(user_ticker):
    df = yf.Ticker(user_ticker).history(period="20y")
    return None if df.empty else df.Close


@st.cache_data(show_spinner=False)
def fetch_recession(prices_index_vals, fred_key):
    fred = Fred(api_key=fred_key)
    usrec = fred.get_series("USREC", observation_start="1950-01-01")
    idx = pd.to_datetime(prices_index_vals, utc=True)
    recession_daily = usrec.reindex(idx.tz_convert(None), method="ffill")
    recession_daily.index = idx
    usrec_monthly_full = usrec.resample("ME").last()
    return recession_daily, usrec_monthly_full


def estimate_params(prices):
    log_ret = np.log(prices / prices.shift(1)).dropna()
    sigma = log_ret.std(ddof=1) * np.sqrt(252)
    mu = log_ret.mean() * 252 + sigma**2 / 2
    return prices.iloc[-1], mu, sigma


def estimate_params_wregime(prices, recession_daily):
    df = pd.DataFrame({"price": prices, "recession": recession_daily}).dropna()
    log_ret = np.log(df["price"] / df["price"].shift(1)).dropna()
    df = df.loc[log_ret.index].copy()
    df["log_ret"] = log_ret

    rec = df[df["recession"] == 1]
    exp = df[df["recession"] == 0]

    sigma_r = rec["log_ret"].std(ddof=1) * np.sqrt(252)
    mu_r = rec["log_ret"].mean() * 252 + sigma_r**2 / 2
    sigma_e = exp["log_ret"].std(ddof=1) * np.sqrt(252)
    mu_e = exp["log_ret"].mean() * 252 + sigma_e**2 / 2

    return prices.iloc[-1], mu_r, sigma_r, mu_e, sigma_e


def transition_probs(usrec_monthly):
    s = usrec_monthly.values.astype(int)
    p_er = (s[1:][s[:-1] == 0] == 1).mean()
    p_re = (s[1:][s[:-1] == 1] == 0).mean()
    return p_er, p_re


def simulate_gbm(S0, mu, sigma, T_years, n_steps, n_sims):
    dt = T_years / n_steps
    shocks = np.random.normal(0, np.sqrt(dt), size=(n_sims, n_steps)).T
    St = np.exp((mu - sigma**2 / 2) * dt + sigma * shocks)
    St = np.vstack([np.ones(n_sims), St])
    return S0 * St.cumprod(axis=0)


def simulate_gbm_regime(S0, mu_r, sigma_r, mu_e, sigma_e,
                        p_er, p_re, current_regime, T_years, n_steps, n_sims):
    dt = T_years / n_steps
    steps_per_month = max(1, round(n_steps / (T_years * 12)))

    St = np.zeros((n_steps + 1, n_sims))
    St[0] = S0
    cur = np.full(n_sims, current_regime, dtype=int)

    for step in range(1, n_steps + 1):
        if step % steps_per_month == 0:
            r = np.random.uniform(size=n_sims)
            new = cur.copy()
            new[cur == 0] = np.where(r[cur == 0] < p_er, 1, 0)
            new[cur == 1] = np.where(r[cur == 1] < p_re, 0, 1)
            cur = new

        mu = np.where(cur == 1, mu_r, mu_e)
        sigma = np.where(cur == 1, sigma_r, sigma_e)
        z = np.random.normal(size=n_sims)
        St[step] = St[step - 1] * \
            np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)

    return St


# Plot Helpers
def plot_paths(tt, sol, title, lo_pct, hi_pct, S0):
    months = tt[:, 0]
    med = np.median(sol, axis=1)

    total_months = int(months[-1])
    tick_step = max(1, total_months // 12)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(tt, sol, alpha=0.5, linewidth=1.0)
    ax.plot(months, med, color="black", linewidth=2.0, label="Median")
    ax.set_xlim(0, total_months)
    ax.set_xticks(range(0, total_months + 1, tick_step))
    ax.set_xlabel("Months $(t)$")
    ax.set_ylabel("Stock Price $(S_t)$")
    ax.set_title(title)
    ax.legend(loc="upper left")
    return fig


def plot_histogram(final_prices, S0, lo_pct, hi_pct):
    lo = np.percentile(final_prices, lo_pct)
    hi = np.percentile(final_prices, hi_pct)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(final_prices, bins=100, edgecolor="none")
    ax.axvline(S0, color="red",    linestyle="--",
               linewidth=1.2, label=f"Current ${S0:.2f}")
    ax.axvline(lo, color="orange", linestyle="--", linewidth=1.2,
               label=f"{lo_pct}th Percentile ${lo:.2f}")
    ax.axvline(hi, color="green",  linestyle="--", linewidth=1.2,
               label=f"{hi_pct}th Percentile ${hi:.2f}")
    ax.set_xlabel("Final Price ($)")
    ax.set_ylabel("Frequency")
    ax.legend()
    return fig


def stat_row(final_prices, S0, lo_pct, hi_pct):
    row1 = st.columns(3)
    row1[0].metric("Mean",                   f"${np.mean(final_prices):,.2f}")
    row1[1].metric("Median",
                   f"${np.median(final_prices):,.2f}")
    row1[2].metric("Average Profit Per Share",
                   f"${np.mean(final_prices - S0):,.2f}")

    row2 = st.columns(3)
    row2[0].metric(f"{lo_pct}th Percentile",
                   f"${np.percentile(final_prices, lo_pct):,.2f}")
    row2[1].metric(f"{hi_pct}th Percentile",
                   f"${np.percentile(final_prices, hi_pct):,.2f}")
    row2[2].metric("Probability of Making a Profit",
                   f"{(final_prices > S0).mean():.1%}")


# Main
if not run:
    st.info("Set your parameters in the sidebar and click **Run Simulation**.")
    st.stop()

with st.spinner(f"Fetching price data for {ticker}…"):
    prices = pull_prices(ticker)

if prices is None:
    st.error(f"No data returned for '{ticker}'. Please check the ticker.")
    st.stop()

S0, mu, sigma = estimate_params(prices)
n_steps = T_years * 252
time = np.linspace(0, T_years * 12, n_steps + 1)

st.subheader(f"Estimated Parameters — {ticker}")
c1, c2, c3 = st.columns(3)
c1.metric("Current Price (S₀)", f"${S0:,.2f}")
c2.metric("Annual Drift (μ)",   f"{mu:.3f}")
c3.metric("Annual Volatility (σ)", f"{sigma:.3f}")

st.divider()

tab1, tab2 = st.tabs(["Basic GBM", "Regime-Switching GBM"])

# Basic GMB
with tab1:
    with st.spinner("Running simulation…"):
        sol = simulate_gbm(S0, mu, sigma, T_years, n_steps, n_sims)

    tt = np.full((n_sims, n_steps + 1), time).T

    fig = plot_paths(
        tt, sol,
        title=f"{ticker} — GBM ({n_sims:,} paths, {T_years}y)  |  μ={mu:.3f}  σ={sigma:.3f}",
        lo_pct=band_lo, hi_pct=band_hi, S0=S0,
    )
    st.pyplot(fig)
    plt.close()

    st.subheader("Final Price Statistics")
    stat_row(sol[-1], S0, band_lo, band_hi)

    fig2 = plot_histogram(sol[-1], S0, band_lo, band_hi)
    st.pyplot(fig2)
    plt.close()

# Regime Switching GBM
with tab2:
    fred_key = fred_key_input or secret_key
    if not fred_key:
        st.warning(
            "Enter your FRED API key in the sidebar to enable the regime model.")
        st.stop()

    with st.spinner("Fetching recession data…"):
        try:
            recession_daily, usrec_monthly_full = fetch_recession(
                prices.index.astype(str).tolist(), fred_key)
        except Exception as e:
            st.error(f"FRED error: {e}")
            st.stop()

    S0_r, mu_r, sigma_r, mu_e, sigma_e = estimate_params_wregime(
        prices, recession_daily)
    p_er, p_re = transition_probs(usrec_monthly_full)
    current_regime = int(usrec_monthly_full.iloc[-1])

    st.subheader("Regime Parameters")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("μ — Recession",  f"{mu_r:.3f}")
    c2.metric("σ — Recession",  f"{sigma_r:.3f}")
    c3.metric("μ — Expansion",  f"{mu_e:.3f}")
    c4.metric("σ — Expansion",  f"{sigma_e:.3f}")

    c1, c2, c3 = st.columns(3)
    c1.metric("P(Exp → Rec) / month", f"{p_er * 100:.2f}%")
    c2.metric("P(Rec → Exp) / month", f"{p_re * 100:.2f}%")

    with st.spinner("Running regime-switching simulation…"):
        sol_r = simulate_gbm_regime(
            S0_r, mu_r, sigma_r, mu_e, sigma_e,
            p_er, p_re, current_regime,
            T_years, n_steps, n_sims,
        )

    tt_r = np.full((n_sims, n_steps + 1), time).T

    fig3 = plot_paths(
        tt_r, sol_r,
        title=f"{ticker} — Regime-Switching GBM ({n_sims:,} paths, {T_years}y)  |  Start: {'Recession' if current_regime else 'Expansion'}",
        lo_pct=band_lo, hi_pct=band_hi, S0=S0_r,
    )
    st.pyplot(fig3)
    plt.close()

    st.subheader("Final Price Statistics")
    stat_row(sol_r[-1], S0_r, band_lo, band_hi)

    fig4 = plot_histogram(sol_r[-1], S0_r, band_lo, band_hi)
    st.pyplot(fig4)
    plt.close()
