# NSE Stock Fundamentals + Earnings Call Analyzer

Combines quantitative fundamental analysis with NLP summarization of earnings
call transcripts to screen stocks in the NSE personal vehicle sector.

## Screenshots

![Fundamentals table](screenshots/fundamentals_table.png)
![Metric comparison](screenshots/metric_comparison.png)
![Bullish/bearish signals](screenshots/bullish_bearish_signals.png)
![Earnings call summary](screenshots/earnings_summary.png)

## What it does

1. **Fundamental scoring** — pulls live data via `yfinance` for each ticker:
   - PE Ratio, ROE, Net Profit Margin, Debt-to-Equity, EPS, Revenue Growth
   - Computes a weighted score (0-15) across these metrics
   - Maps the score to a recommendation: `Strong Buy` / `Buy` / `Hold` / `Avoid`

2. **Earnings call summarization** — for each ticker, if a transcript PDF is
   available:
   - Extracts and cleans text from the PDF (`PyMuPDF`)
   - Chunks long transcripts and summarizes each chunk (`transformers`
     summarization pipeline, `distilbart-cnn-12-6` by default)
   - Produces one final combined summary highlighting revenue trends,
     margins, management commentary, and outlook

## Project structure

```
stock-analyzer/
├── config.py                  # tickers, model, chunk size settings
├── fundamentals.py             # yfinance data fetch + scoring logic
├── transcript_summarizer.py    # PDF extraction + summarization
├── main.py                     # CLI entry point
└── requirements.txt
```

## Setup

```bash
# CPU-only torch (recommended — avoids large CUDA download)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Remaining dependencies
pip install -r requirements.txt
```

## Usage

**Command line:**
```bash
# Full run: fundamentals + earnings call summaries
python main.py

# Fundamentals only (no transcripts needed)
python main.py --skip-summaries

# Point to a custom transcripts folder
python main.py --transcripts-dir path/to/transcripts
```

**Interactive dashboard:**
```bash
streamlit run app.py
```
Shows a ranked metrics table, per-metric comparison charts, rule-based
bullish/bearish signal flags per stock, and (optionally) earnings call
summaries on demand.

Transcripts should be named `<ticker_prefix>.pdf` in lowercase, e.g.
`maruti.pdf` for `MARUTI.NS`, placed in the `transcripts/` folder (or the
folder passed via `--transcripts-dir`).

## Example output

```
=== Fundamental Analysis ===
   Ticker  PE Ratio  ROE (%)  Net Profit Margin (%)  Debt-to-Equity   EPS  Revenue Growth (%)  Weighted Score Recommendation
  MARUTI.NS     24.1     14.2                    8.9             0.3  92.5                 6.1               6           Hold
  ...
```

## Notes / future improvements

- Swap `distilbart-cnn-12-6` for a larger model if more nuanced summaries
  are needed (tradeoff: slower, more memory).
- Add caching for `yfinance` calls to avoid re-fetching on repeated runs.
- Extend scoring with sector-relative percentiles instead of fixed thresholds.
