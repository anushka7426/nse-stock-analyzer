"""
Run fundamental scoring + earnings call summarization for a set of NSE tickers.

Usage:
    python main.py
    python main.py --transcripts-dir path/to/transcripts --skip-summaries
"""

import argparse
import logging
import os

from config import TICKERS, TRANSCRIPT_DIR
from fundamentals import get_financial_data
from transcript_summarizer import generate_earnings_summary

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def ticker_to_filename(ticker: str) -> str:
    """TMPV.NS -> tmpv.pdf"""
    return ticker.split(".")[0].lower() + ".pdf"


def run(transcripts_dir: str, skip_summaries: bool):
    print("\n=== Fundamental Analysis ===")
    df = get_financial_data(TICKERS)
    print(df.to_string(index=False))

    if skip_summaries:
        return df, {}

    print("\n=== Earnings Call Summaries ===")
    summaries = {}
    for ticker in TICKERS:
        pdf_path = os.path.join(transcripts_dir, ticker_to_filename(ticker))
        if not os.path.exists(pdf_path):
            logger.warning("No transcript found for %s at %s, skipping", ticker, pdf_path)
            summaries[ticker] = None
            continue

        logger.info("Summarizing transcript for %s...", ticker)
        try:
            summaries[ticker] = generate_earnings_summary(pdf_path)
            print(f"\n--- {ticker} ---\n{summaries[ticker]}")
        except Exception:
            logger.exception("Failed to summarize %s", ticker)
            summaries[ticker] = None

    return df, summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transcripts-dir",
        default=TRANSCRIPT_DIR,
        help="Folder containing earnings call PDFs (default: transcripts/)",
    )
    parser.add_argument(
        "--skip-summaries",
        action="store_true",
        help="Only run fundamental scoring, skip PDF summarization",
    )
    args = parser.parse_args()

    run(args.transcripts_dir, args.skip_summaries)
