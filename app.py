"""
Streamlit dashboard for the NSE stock fundamentals + earnings call analyzer.

Run with:
    streamlit run app.py
"""

import os

import matplotlib.pyplot as plt
import streamlit as st

from config import TICKERS, TRANSCRIPT_DIR
from fundamentals import get_financial_data
from main import ticker_to_filename
from transcript_summarizer import generate_earnings_summary

st.set_page_config(page_title="AI-Powered Stock Research Assistant", layout="wide")
st.title("AI-Powered Stock Research Assistant")


@st.cache_data(ttl=3600)
def load_financial_data(tickers: tuple[str, ...]):
    return get_financial_data(list(tickers))


@st.cache_data(ttl=3600)
def load_summary(pdf_path: str):
    return generate_earnings_summary(pdf_path)


financial_df = load_financial_data(tuple(TICKERS))
ranked_df = financial_df.sort_values(by="Weighted Score", ascending=False).reset_index(drop=True)

st.subheader("Financial Metrics")
st.dataframe(ranked_df)

metrics = [
    "PE Ratio",
    "ROE (%)",
    "Net Profit Margin (%)",
    "Debt-to-Equity",
    "EPS",
    "Revenue Growth (%)",
    "Weighted Score",
]

st.subheader("Financial Metric Comparisons")

# Drop rows with missing data per-metric rather than crashing on None
for metric in metrics:
    plot_df = ranked_df.dropna(subset=[metric])
    if plot_df.empty:
        st.info(f"No data available for {metric}")
        continue

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(plot_df["Ticker"], plot_df[metric])
    ax.set_title(f"{metric} Comparison")
    ax.set_xlabel("Companies")
    ax.set_ylabel(metric)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    plt.xticks(rotation=15)
    st.pyplot(fig)
    plt.close(fig)  # avoid memory buildup across reruns

st.subheader("AI Investment Insights")

for _, row in ranked_df.iterrows():
    bullish_points = []
    bearish_points = []

    roe, growth, margin, dte, pe = (
        row["ROE (%)"],
        row["Revenue Growth (%)"],
        row["Net Profit Margin (%)"],
        row["Debt-to-Equity"],
        row["PE Ratio"],
    )

    if roe is not None and roe > 20:
        bullish_points.append("Strong return on equity")
    if growth is not None and growth > 15:
        bullish_points.append("High revenue growth")
    if margin is not None and margin > 15:
        bullish_points.append("Healthy profit margins")
    if dte is not None and dte < 0.5:
        bullish_points.append("Low debt levels")

    if pe is not None and pe > 25:
        bearish_points.append("Stock may be overvalued")
    if growth is not None and growth < 5:
        bearish_points.append("Weak revenue growth")
    if dte is not None and dte > 1:
        bearish_points.append("High debt burden")

    st.markdown(f"## {row['Ticker']}")

    st.write("### Bullish Signals")
    if bullish_points:
        for point in bullish_points:
            st.success(point)
    else:
        st.write("No major bullish indicators")

    st.write("### Bearish Signals")
    if bearish_points:
        for point in bearish_points:
            st.error(point)
    else:
        st.write("No major bearish indicators")

st.subheader("AI Earnings Call Summaries")

show_summaries = st.checkbox(
    "Generate earnings call summaries (downloads a summarization model on first run, may take a minute)"
)

if show_summaries:
    for ticker in TICKERS:
        pdf_path = os.path.join(TRANSCRIPT_DIR, ticker_to_filename(ticker))
        st.markdown(f"### {ticker}")

        if not os.path.exists(pdf_path):
            st.warning(f"No transcript found at `{pdf_path}`")
            continue

        with st.spinner(f"Summarizing {ticker}..."):
            try:
                summary = load_summary(pdf_path)
                st.write(summary)
            except Exception as e:
                st.error(f"Summarization failed: {e}")
