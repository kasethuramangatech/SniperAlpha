import os
import yfinance as yf
import config as Config

def ingest_data():
    # Setup
    if not os.path.exists(Config.RAW_DIR):
        os.makedirs(Config.RAW_DIR)

    # 1. Define Universe
    macros = list(set(Config.MACRO_TICKERS + list(Config.ETF_MAP.values())))
    stocks = Config.TICKERS
    all_tickers = list(set(macros + stocks))

    print(f"Downloading {len(all_tickers)} tickers ({Config.START_DATE} to {Config.END_DATE})...")

    # 2. Download Everything
    data = yf.download(all_tickers, start=Config.START_DATE, end=Config.END_DATE,
                       group_by='ticker', auto_adjust=True, threads=True, progress=True)
    # 3. Split & Save
    # Grab available tickers
    available_tickers = set(data.columns.levels[0])

    # Save Macros/ETFs
    valid_macros = [t for t in macros if t in available_tickers]
    data[valid_macros].to_pickle(os.path.join(Config.RAW_DIR, "macro_etf_data.pkl"))
    print(f"Saved Macro Data ({len(valid_macros)} symbols)")

    # Save Stocks
    valid_stocks = [t for t in stocks if t in available_tickers]
    data[valid_stocks].to_pickle(os.path.join(Config.RAW_DIR, "tickers_data.pkl"))
    print(f"Saved Stock Data ({len(valid_stocks)} symbols)")

if __name__ == "__main__":
    ingest_data()