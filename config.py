
from pathlib import Path


# ==================================================
# 1. PROJECT DIRECTORIES
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
INPUT_DIR = DATA_DIR / "input"
RESULTS_DIR = PROJECT_ROOT / "results"

MODEL_DATA_PATH = INPUT_DIR / "model_prices.csv"
BACKTEST_DATA_PATH = INPUT_DIR / "backtest_prices.csv"


# ==================================================
# 2. ASSET CONFIGURATION
# ==================================================

STOCKS = [
    "CIPLA.NS",
    "HCLTECH.NS",
    "HDFCBANK.NS",
    "HINDUNILVR.NS",
    "ICICIBANK.NS",
    "INFY.NS",
    "ITC.NS",
    "KOTAKBANK.NS",
    "SUNPHARMA.NS",
    "TCS.NS"
]


# ==================================================
# 3. BLACK-LITTERMAN PARAMETERS
# ==================================================

# Annual effective risk-free rate
RF_ANNUAL = 0.0685

# Market risk-aversion parameter
DELTA = 4.16

# If None, black_litterman.py calculates tau = 1/T
TAU = None


# Annual effective total-return views.
# Order must match STOCKS.

ANNUAL_VIEW_RETURNS = [
    0.1378,   # CIPLA.NS
    0.1667,   # HCLTECH.NS
    0.2093,   # HDFCBANK.NS
    0.1246,   # HINDUNILVR.NS
    0.1932,   # ICICIBANK.NS
    0.0061,   # INFY.NS
    0.1847,   # ITC.NS
    0.1465,   # KOTAKBANK.NS
    0.2021,   # SUNPHARMA.NS
    0.2081    # TCS.NS
]


# Enter the verified market-cap weights here.
# They must follow the STOCKS order and sum to 1.

MARKET_WEIGHTS = [
    0.19407833,
    0.08640554,
    0.08806218,
    0.23686383,
    0.09544789,
    0.04342940,
    0.09144162,
    0.12312889,
    0.02976471,
    0.01137759
]

# ==================================================
# 4. OPTIMIZATION PARAMETERS
# ==================================================

TARGET_ANNUAL_RETURN = 0.18

LONG_ONLY = False


# ==================================================
# 5. BACKTESTING PARAMETERS
# ==================================================

INITIAL_WEALTH = 100

# Transaction cost rates
C_BUY = 0.001187406
C_SELL = 0.001037406

# Rebalancing frequency in monthly observations
REBALANCING_FREQUENCIES = {
    "Monthly": 1,
    "Quarterly": 3,
    "Buy & Hold": None
}


# ==================================================
# 6. PERFORMANCE PARAMETERS
# ==================================================

ROLLING_WINDOW = 12

# Expected wealth benchmark
PERFORMANCE_TARGET_RETURN = 0.18


# ==================================================
# 7. OUTPUT CONFIGURATION
# ==================================================

SAVE_RESULTS = True

