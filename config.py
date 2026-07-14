"""
Configuration for the stock fundamentals + earnings call analyzer.
Edit TICKERS and TRANSCRIPT_DIR to match your own setup.
"""

# NSE tickers to analyze (personal vehicle / auto sector)
TICKERS = ["TMPV.NS", "MARUTI.NS", "M&M.NS", "HYUNDAI.NS", "EICHERMOT.NS"]

# Folder where earnings call transcript PDFs live.
# Expected filenames: <ticker_without_suffix>.pdf, e.g. "maruti.pdf"
# Override at runtime with: python main.py --transcripts-dir path/to/folder
TRANSCRIPT_DIR = "transcripts"

# Hugging Face summarization model (swap for a smaller/larger one as needed)
SUMMARIZATION_MODEL = "sshleifer/distilbart-cnn-12-6"

# Chunk size (characters) for splitting long transcripts before summarization
CHUNK_SIZE = 3000
