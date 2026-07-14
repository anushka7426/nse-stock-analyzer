"""
Fundamental analysis of NSE stocks using yfinance.

Pulls PE ratio, ROE, net profit margin, debt-to-equity, EPS, and revenue
growth for a list of tickers, then produces a weighted score and a
Buy / Hold / Avoid recommendation for each.
"""

import logging

import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _safe_get(series_or_df, key, index=0):
    """Return series_or_df.loc[key].iloc[index], or None if unavailable."""
    try:
        return series_or_df.loc[key].iloc[index]
    except (KeyError, IndexError):
        return None


def fetch_ticker_metrics(ticker: str) -> dict:
    """Fetch raw fundamental metrics for a single ticker."""
    stock = yf.Ticker(ticker)
    balance_sheet = stock.balance_sheet
    financials = stock.financials
    info = stock.info

    pe_ratio = info.get("forwardPE")

    net_income = _safe_get(financials, "Net Income")
    equity = _safe_get(balance_sheet, "Stockholders Equity")
    roe = (net_income / equity) * 100 if net_income is not None and equity else None

    profit_margin = info.get("profitMargins")
    if profit_margin is not None:
        profit_margin *= 100

    total_debt = _safe_get(balance_sheet, "Total Debt")
    debt_to_equity = total_debt / equity if total_debt is not None and equity else None

    num_shares = _safe_get(balance_sheet, "Ordinary Shares Number")
    eps = net_income / num_shares if net_income is not None and num_shares else None

    revenue_growth = None
    try:
        revenue_series = financials.loc["Total Revenue"]
        latest, previous = revenue_series.iloc[0], revenue_series.iloc[1]
        revenue_growth = ((latest - previous) / previous) * 100
    except (KeyError, IndexError):
        pass

    return {
        "Ticker": ticker,
        "PE Ratio": pe_ratio,
        "ROE (%)": roe,
        "Net Profit Margin (%)": profit_margin,
        "Debt-to-Equity": debt_to_equity,
        "EPS": eps,
        "Revenue Growth (%)": revenue_growth,
    }


def score_row(row: pd.Series) -> int:
    """Weighted fundamental score. Higher is better. Max possible: 15."""
    score = 0

    roe = row["ROE (%)"]
    if roe is not None:
        if roe > 25:
            score += 3
        elif roe > 15:
            score += 2
        elif roe > 10:
            score += 1

    margin = row["Net Profit Margin (%)"]
    if margin is not None:
        if margin > 20:
            score += 2
        elif margin > 10:
            score += 1

    dte = row["Debt-to-Equity"]
    if dte is not None:
        if dte < 0.5:
            score += 3
        elif dte < 1:
            score += 2
        elif dte < 2:
            score += 1

    growth = row["Revenue Growth (%)"]
    if growth is not None:
        if growth > 20:
            score += 3
        elif growth > 10:
            score += 2
        elif growth > 5:
            score += 1

    pe = row["PE Ratio"]
    if pe is not None:
        if pe < 15:
            score += 2
        elif pe < 25:
            score += 1

    eps = row["EPS"]
    if eps is not None:
        if eps > 200:
            score += 2
        elif eps > 100:
            score += 1

    return score


def rate(score: int) -> str:
    if score >= 12:
        return "Strong Buy"
    if score >= 8:
        return "Buy"
    if score >= 5:
        return "Hold"
    return "Avoid"


def get_financial_data(tickers: list[str]) -> pd.DataFrame:
    """Build a scored fundamentals table for the given tickers."""
    rows = []
    for ticker in tickers:
        try:
            rows.append(fetch_ticker_metrics(ticker))
        except Exception:
            logger.exception("Failed to fetch data for %s", ticker)

    df = pd.DataFrame(rows)
    df["Weighted Score"] = df.apply(score_row, axis=1)
    df["Recommendation"] = df["Weighted Score"].apply(rate)
    return df
