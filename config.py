# --- TICKERS, ETFS, SECTORS ---
MACRO_TICKERS = ["^TNX", "^VIX", "DX-Y.NYB", "CL=F", "SPY"]
_SECTOR_DEFS = {

    # SECTOR 0: Tech, Semiconductors & Growth
    (0, "XLK"): ["AAPL", "MSFT", "GOOGL", "NVDA", "META", "CRM", "ADBE", "AMD", "INTC", "CSCO",
                 "QCOM", "TXN", "AVGO", "ORCL", "IBM", "NOW", "MU", "ADI", "LRCX", "PANW", "SNPS",
                 "CDNS", "KLAC", "ROP", "NXPI"],
    (0, "XLY"): ["AMZN", "TSLA", "NFLX", "UBER", "ABNB"],

    # SECTOR 1: Financials & Payments
    (1, "XLF"): ["JPM", "BAC", "WFC", "C", "GS", "MS", "BLK", "AXP", "V", "MA", "PYPL", "SCHW", "CB",
                 "MMC", "PGR", "AIG", "MET", "COF", "USB", "TFC"],

    # SECTOR 2: Healthcare
    (2, "XLV"): ["JNJ", "UNH", "LLY", "PFE", "ABBV", "MRK", "TMO", "DHR", "BMY", "AMGN", "CVS", "ELV",
                 "CI", "GILD", "ISRG", "VRTX", "REGN", "ZTS", "BSX", "BDX"],

    # SECTOR 3: Consumer Staples & Discretionary Retail
    (3, "XLP"): ["WMT", "PG", "KO", "PEP", "COST", "EL", "CL", "KMB", "GIS", "SYY", "KR"],
    (3, "XLY"): ["HD", "MCD", "NKE", "SBUX", "LOW", "TGT", "TJX", "DG", "DLTR"],

    # SECTOR 4: Industrials, Energy & Materials
    (4, "XLI"): ["CAT", "DE", "HON", "UNP", "UPS", "GE", "LMT", "RTX", "BA", "MMM"],
    (4, "XLE"): ["XOM", "CVX", "COP", "SLB", "EOG", "MPC", "PSX", "VLO"],
    (4, "XLB"): ["LIN", "SHW"]
}

# --- GENERATE GLOBAL MAPS ---
_SECTOR_MAP_GEN = {}
_ETF_MAP_GEN = {}

for (sec_id, etf_sym), tickers in _SECTOR_DEFS.items():
    for t in tickers:
        _SECTOR_MAP_GEN[t] = sec_id
        _ETF_MAP_GEN[t] = etf_sym

# --- PATHS ---
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data_cache/")
RAW_DIR = os.path.join(DATA_DIR, "raw/")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed/")
MODEL_PATH = os.path.join(PROJECT_DIR,"models/")
REPORTS_DIR = os.path.join(PROJECT_DIR, "reports/")

# --- DATA CONFIGURATION ---
START_DATE = "2005-01-01"
TEST_START_DATE = "2025-01-01"
END_DATE = "2025-12-30"

# --- HYPERPARAMETERS ---
LOOKBACK_WINDOW = 120
VOLATILTY_PERIOD = 20
PREDICTION_HORIZON = 5
MIN_PROFIT = 0.02
BARRIER_WIDTH = 2
STOP_LOSS_WIDTH = 1
TRANSACTION_COST = 0.001

# --- EVENT CODES ---
EVENT_TP = 1
EVENT_SL = -1
EVENT_DRIFT = 0
EVENT_HOLD = 9

# --- MODEL ARCHITECTURE---
INPUT_CHANNELS = 14
D_MODEL = 64
DROPOUT = 0.5
TCN_LEVELS = 5
TCN_KERNEL = 3

TRANSFORMER_LAYERS = 1
N_HEADS = 4
NUM_CLASSES = 3
NUM_SECTORS = 5

# --- TRAINING ---
BATCH_SIZE = 512
LEARNING_RATE = 1e-4
EPOCHS = 30
WEIGHT_DECAY = .05
LABEL_SMOOTHING = .1
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

# --- ENSEMBLE CONFIG ---
ENSEMBLE_SEEDS = [42,100,200]

# --- REPORT AND BACKTEST CONFIG ---
SPLIT_TO_USE = 'test'  # or 'val'
THRESHOLDS = [0.50, 0.60, 0.70, 0.80]
INITIAL_CAPITAL = 100_000
MAX_SLOTS = 10
POS_SIZE_PCT = 0.10  # 10% per trade
HOLD_PERIOD = 5  # Days to hold

# --- EXPORTED MAPPINGS ---
SECTOR_MAP = _SECTOR_MAP_GEN
ETF_MAP = _ETF_MAP_GEN
TICKERS = list(SECTOR_MAP.keys())
SECTOR_GROUPS = {i: [k for k, v in SECTOR_MAP.items() if v == i] for i in range(5)}