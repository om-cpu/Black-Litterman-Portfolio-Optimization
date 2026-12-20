
from pathlib import Path
import pandas as pd


def load_price_data(file_path, date_column="Date", assets=None):

    # Check whether file exists
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    # Load CSV file
    prices = pd.read_csv(file_path)

    # Validate date column
    if date_column not in prices.columns:
        raise ValueError(f"'{date_column}' column not found.")

    # Convert dates
    prices[date_column] = pd.to_datetime(
        prices[date_column], errors="coerce"
    )

    if prices[date_column].isna().any():
        raise ValueError("Invalid dates found.")

    # Set date as index
    prices = prices.set_index(date_column).sort_index()

    # Check duplicate dates
    if prices.index.has_duplicates:
        raise ValueError("Duplicate dates found.")

    # Select required assets in specified order
    if assets is not None:

        missing_assets = [
            asset for asset in assets
            if asset not in prices.columns
        ]

        if missing_assets:
            raise ValueError(f"Missing assets: {missing_assets}")

        prices = prices[assets]

    # Convert values to numeric
    prices = prices.apply(pd.to_numeric, errors="coerce")

    # Validate price data
    if prices.empty:
        raise ValueError("Price dataset is empty.")

    if prices.isna().any().any():
        raise ValueError("Missing or invalid price values found.")

    if (prices <= 0).any().any():
        raise ValueError("Prices must be positive.")

    return prices


def calculate_returns(prices):

    if not isinstance(prices, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if prices.empty:
        raise ValueError("Price dataset is empty.")

    if prices.isna().any().any():
        raise ValueError("Missing values found in prices.")

    if (prices <= 0).any().any():
        raise ValueError("Prices must be positive.")

    returns = prices.pct_change(fill_method=None).dropna()

    return returns

