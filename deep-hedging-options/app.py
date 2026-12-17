"""Local Streamlit dashboard for the Deep Hedging for Options project."""
from pathlib import Path
import math

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import torch

from src.hedging import load_model, simulate_paths, evaluate

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "deep_hedger.pt"
RESULTS = ROOT / "results"

st.set_page_config(page_title="Deep Hedging Lab", page_icon="📈", layout="wide")
torch.set_num_threads(2)

st.title("Deep Hedging Lab")
st.caption("Research simulator | European call | Five hedging strategies | No live trading")


@st.cache_resource
def get_model(path, modified_ns):
    return load_model(path)


@st.cache_data
def read_report(path, modified_ns):
    return pd.read_csv(path)


def report(filename):
    path = RESULTS / filename
    if not path.is_file():
        st.warning(f"Missing report: results/{filename}. Run the corresponding notebook first.")
        return None
    try:
        return read_report(str(path), path.stat().st_mtime_ns)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.error(f"Could not read {filename}: {exc}")
        return None


def display_table(frame, filename, key):
    st.dataframe(frame.round(4), hide_index=True)
    st.download_button("Download CSV", frame.to_csv(index=False), filename,
                       mime="text/csv", key=key)


def compare_chart(frame, metric):
    st.bar_chart(frame.set_index("Strategy")[[metric]])
    st.caption("Lower is better for risk and cost metrics; higher is better for mean P&L.")


page = st.sidebar.radio("Analysis", ["Market Simulator", "Stress Testing", "Historical Backtesting"])

if page == "Market Simulator":
    if not MODEL_PATH.is_file():
        st.error("Missing models/deep_hedger.pt. Run the last cell of Phase 5 to save your model.")
        st.stop()
    try:
        model, config = get_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        st.error(f"Could not restore the Phase 5 checkpoint: {exc}")
        st.stop()

    st.sidebar.subheader("Fixed option contract")
    st.sidebar.write(f"Initial price: ${config.initial_price:.2f}")
    st.sidebar.write(f"Strike: ${config.strike:.2f}")
    st.sidebar.write(f"Maturity: {config.maturity * 365:.0f} calendar days")
    st.sidebar.write(f"Premium received: ${config.premium:.4f}")
    st.sidebar.write(f"Risk aversion: {config.risk_aversion:g}")

    st.sidebar.subheader("Scenario controls")
    volatility = st.sidebar.slider("Annual volatility (%)", 0.0, 80.0,
                                   float(config.volatility * 100), 1.0) / 100
    cost = st.sidebar.slider("Transaction cost (%)", 0.0, 1.0,
                             float(config.cost_rate * 100), 0.01) / 100
    jump = st.sidebar.slider("One price jump per path (%)", -30, 30, 0, 1) / 100
    n_paths = st.sidebar.selectbox("Market paths", [1000, 5000, 10000], index=1)
    seed = int(st.sidebar.number_input("Random seed", min_value=0, max_value=1000000, value=700, step=1))
    threshold = st.sidebar.slider("Threshold strategy (shares)", 0.0, 0.30, 0.10, 0.01)

    st.header("Interactive market simulation")
    if (not math.isclose(volatility, config.volatility, abs_tol=1e-9)
            or not math.isclose(cost, config.cost_rate, abs_tol=1e-9) or jump != 0):
        st.warning("Stress configuration: market conditions differ from training. "
                   "The model and delta baselines retain the original volatility assumption. "
                   "The premium remains fixed; no policy is retrained.")
    else:
        st.caption("Scenario matches the original volatility and cost assumptions.")
    st.caption("All amounts are per underlying unit, in normalized USD. "
               "Paths are simulated, not stock forecasts.")

    with st.spinner("Evaluating hedge strategies..."):
        paths = simulate_paths(config, n_paths, volatility, jump, seed)
        summary, outcomes = evaluate(paths, model, config, cost, threshold)

    deep = summary.set_index("Strategy").loc["Deep Hedging"]
    daily = summary.set_index("Strategy").loc["Daily Delta"]
    cols = st.columns(4)
    cols[0].metric("Deep hedge entropic risk", f"{deep['Entropic Risk']:.4f}")
    cols[1].metric("Deep hedge ES 95", f"${deep['ES 95']:.4f}")
    cols[2].metric("Average deep hedge cost", f"${deep['Average Cost']:.4f}")
    cols[3].metric("Risk improvement vs delta", f"{daily['Entropic Risk'] - deep['Entropic Risk']:+.4f}")
    st.caption("Positive risk improvement means deep hedging has lower entropic risk in this experiment.")

    st.subheader("Strategy comparison")
    display_table(summary, "simulation_report.csv", "simulation_download")
    metric = st.selectbox("Comparison metric", ["Entropic Risk", "ES 95", "VaR 95", "Average Cost", "Std Dev", "Mean P&L", "Loss Probability (%)", "Maximum Loss"])
    compare_chart(summary, metric)

    st.subheader("Simulated stock prices")
    path_frame = pd.DataFrame(paths[:15].T.numpy(), columns=[f"Path {i+1}" for i in range(min(15, n_paths))])
    path_frame.index.name = "Calendar day"
    st.line_chart(path_frame)

    st.subheader("Hedge decisions on one market path")
    chosen = int(st.number_input("Path number", min_value=1, max_value=n_paths, value=1, step=1)) - 1
    selected = ["Daily Delta", "Threshold Delta", "Deep Hedging"]
    fig, ax = plt.subplots(figsize=(10, 4))
    for name in selected:
        ax.step(range(config.n_steps), outcomes[name]["positions"][chosen].numpy(), where="post", label=name)
    ax.set(xlabel="Calendar day", ylabel="Shares held", ylim=(-0.02, 1.02))
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Portfolio P&L distribution")
    fig, ax = plt.subplots(figsize=(10, 4))
    for name in selected:
        ax.hist(outcomes[name]["pnl"].numpy(), bins=70, density=True, alpha=0.4, label=name)
    ax.axvline(0, color="black", linestyle="--")
    ax.set(xlabel="Final P&L (USD)", ylabel="Probability density")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

elif page == "Stress Testing":
    st.header("Stress testing")
    st.caption("Read-only report from Phase 6. These are synthetic scenarios with a frozen hedge policy.")
    frame = report("stress_test_report.csv")
    if frame is not None:
        scenario = st.selectbox("Market scenario", frame["Scenario"].unique())
        metric = st.selectbox("Risk metric", ["Entropic Risk", "ES 95", "VaR 95", "Average Cost", "Std Dev", "Mean P&L"])
        selected = frame[frame["Scenario"] == scenario]
        compare_chart(selected, metric)
        st.subheader("All scenarios")
        st.dataframe(frame.pivot(index="Scenario", columns="Strategy", values=metric).round(4))
        display_table(frame, "stress_test_report.csv", "stress_download")

else:
    st.header("Historical backtesting")
    st.caption("Phase 7: actual adjusted underlying returns, hypothetical options and model-based premiums. "
               "Not historical option executions or a live trading record.")
    frame = report("historical_backtest_report.csv")
    if frame is not None:
        ticker = st.selectbox("Underlying ticker", frame["Ticker"].unique())
        ticker_frame = frame[frame["Ticker"] == ticker]
        sample = st.selectbox("Window sample", ticker_frame["Sample"].unique())
        selected = ticker_frame[ticker_frame["Sample"] == sample]
        metric = st.selectbox("Comparison metric", ["Entropic Risk", "ES 95", "VaR 95", "Average Cost", "Std Dev", "Mean P&L"])
        st.write(f"Historical windows in this sample: {int(selected['Windows'].iloc[0])}")
        if sample == "All Windows":
            st.info("Overlapping windows are statistically dependent. Compare with the non-overlapping sample.")
        compare_chart(selected, metric)
        display_table(selected, "historical_summary.csv", "historical_download")
        details = report("historical_backtest_details.csv")
        if details is not None:
            details = details[details["Ticker"] == ticker].copy()
            if sample == "Non-overlapping":
                details = details[details["Non-overlapping"].astype(str).str.lower() == "true"]
            details["Start Date"] = pd.to_datetime(details["Start Date"])
            names = st.multiselect("Strategies to display", details["Strategy"].unique(),
                                   default=[name for name in ["Daily Delta", "Threshold Delta", "Deep Hedging"] if name in details["Strategy"].unique()])
            if names:
                st.subheader("P&L by option start date")
                chart = details[details["Strategy"].isin(names)].pivot(index="Start Date", columns="Strategy", values="P&L").sort_index()
                st.line_chart(chart)
                st.caption("Each point is one option-window P&L. This is not cumulative portfolio performance.")
            st.download_button("Download historical window details", details.to_csv(index=False),
                               "historical_backtest_details.csv", mime="text/csv")

st.divider()
st.caption("Educational research only. Constant-model inputs, fractional shares, zero interest, no dividends in simulated paths, and simplified trading costs.")
