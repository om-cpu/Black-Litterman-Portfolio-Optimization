
import numpy as np
import pandas as pd


def backtest_portfolio(
    prices,
    weights,
    initial_wealth=100,
    rebalance_every=3,
    c_buy=0.001187406,
    c_sell=0.001037406
):
    """
    Backtest a portfolio using monthly asset prices,
    periodic rebalancing, and transaction costs.

    Parameters
    ----------
    prices : pandas.DataFrame
        Asset prices. Dates can be in a DatetimeIndex
        or in a column named Date, Datetime, or Timestamp.

    weights : array-like or pandas.Series
        Target portfolio weights. If a Series is supplied,
        its index must match the asset columns.

    initial_wealth : float
        Initial portfolio capital.

    rebalance_every : int or None
        Rebalance after this many return observations.
        Use 1 for monthly rebalancing.
        Use 3 for quarterly rebalancing with monthly data.
        Use None for Buy & Hold.

    c_buy : float
        Transaction cost rate on purchases.

    c_sell : float
        Transaction cost rate on sales.

    Returns
    -------
    dict
        Contains portfolio results, weight history,
        asset returns, and transaction-cost information.
    """

    # --------------------------------------------------
    # 1. Validate and prepare prices
    # --------------------------------------------------

    if not isinstance(prices, pd.DataFrame):
        raise TypeError("prices must be a pandas DataFrame.")

    if prices.empty:
        raise ValueError("Prices DataFrame cannot be empty.")

    prices = prices.copy()

    if prices.columns.has_duplicates:
        raise ValueError("Duplicate asset columns found.")

    # Detect a date column, if present
    date_names = ["date", "datetime", "timestamp"]

    date_columns = [
        col for col in prices.columns
        if str(col).strip().lower() in date_names
    ]

    if len(date_columns) > 1:
        raise ValueError("Multiple date columns found.")

    if date_columns:
        date_col = date_columns[0]

        prices[date_col] = pd.to_datetime(
            prices[date_col],
            errors="raise"
        )

        prices = prices.set_index(date_col)

    else:
        # Do not interpret a numeric RangeIndex as dates
        if isinstance(prices.index, pd.RangeIndex):
            raise ValueError(
                "Prices must have a date column or a date index."
            )

        prices.index = pd.to_datetime(
            prices.index,
            errors="raise"
        )

    # Validate date index
    if prices.index.has_duplicates:
        raise ValueError("Duplicate dates found in prices.")

    prices = prices.sort_index()

    if len(prices) < 2:
        raise ValueError(
            "At least two price observations are required."
        )

    # Convert asset prices to numeric values
    try:
        prices = prices.apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "All asset price columns must contain numeric values."
        ) from exc

    if prices.isnull().values.any():
        raise ValueError("Prices contain missing values.")

    price_values = prices.to_numpy(dtype=float)

    if not np.isfinite(price_values).all():
        raise ValueError("Prices contain non-finite values.")

    if (price_values <= 0).any():
        raise ValueError("All asset prices must be positive.")

    if prices.shape[1] == 0:
        raise ValueError("No asset price columns found.")

    # --------------------------------------------------
    # 2. Validate portfolio weights
    # --------------------------------------------------

    if isinstance(weights, pd.Series):

        if weights.index.has_duplicates:
            raise ValueError("Duplicate asset names in weights.")

        if set(weights.index) != set(prices.columns):
            raise ValueError(
                "Weight assets must exactly match price columns."
            )

        weights = weights.reindex(prices.columns).to_numpy(
            dtype=float
        )

    else:
        weights = np.asarray(weights, dtype=float).reshape(-1)

    if len(weights) != prices.shape[1]:
        raise ValueError(
            "Number of weights must equal number of assets."
        )

    if not np.isfinite(weights).all():
        raise ValueError("Weights contain non-finite values.")

    if not np.isclose(weights.sum(), 1.0, atol=1e-6):
        raise ValueError("Portfolio weights must sum to 1.")

    # --------------------------------------------------
    # 3. Validate backtesting parameters
    # --------------------------------------------------

    if (
        not np.isfinite(initial_wealth)
        or initial_wealth <= 0
    ):
        raise ValueError("initial_wealth must be positive.")

    # None is allowed for Buy & Hold
    if rebalance_every is not None:
        if (
            not isinstance(rebalance_every, (int, np.integer))
            or isinstance(rebalance_every, (bool, np.bool_))
            or rebalance_every <= 0
        ):
            raise ValueError(
                "rebalance_every must be a positive integer or None."
            )

    if (
        not np.isfinite(c_buy)
        or not np.isfinite(c_sell)
        or c_buy < 0
        or c_sell < 0
    ):
        raise ValueError(
            "Transaction cost rates must be finite and non-negative."
        )

    # --------------------------------------------------
    # 4. Calculate monthly asset returns
    # --------------------------------------------------

    returns = prices.pct_change().dropna()

    if returns.empty:
        raise ValueError("Unable to calculate asset returns.")

    return_values = returns.to_numpy(dtype=float)

    if not np.isfinite(return_values).all():
        raise ValueError("Calculated returns contain non-finite values.")

    if (return_values < -1).any():
        raise ValueError(
            "An asset return below -100% was encountered."
        )

    # --------------------------------------------------
    # 5. Initial portfolio construction
    # --------------------------------------------------

    initial_buy_exposure = np.maximum(weights, 0).sum()
    initial_sell_exposure = np.maximum(-weights, 0).sum()

    invested_wealth = initial_wealth / (
        1
        + c_buy * initial_buy_exposure
        + c_sell * initial_sell_exposure
    )

    initial_transaction_cost = initial_wealth - invested_wealth

    stocks_value = invested_wealth * weights

    # --------------------------------------------------
    # 6. Initialize storage
    # --------------------------------------------------

    wealth_list = [invested_wealth]
    portfolio_returns = [np.nan]
    weights_history = [weights.copy()]
    transaction_costs = [initial_transaction_cost]

    previous_wealth = invested_wealth

    # --------------------------------------------------
    # 7. Periodic rebalancing / Buy & Hold backtest
    # --------------------------------------------------

    for i in range(len(returns)):

        # Monthly asset returns
        r = return_values[i]

        # Update individual stock values
        stocks_value = stocks_value * (1 + r)

        # Wealth before rebalancing
        wealth_pre = stocks_value.sum()

        if not np.isfinite(wealth_pre) or wealth_pre <= 0:
            raise ValueError(
                f"Portfolio wealth became non-positive at "
                f"{returns.index[i]}."
            )

        transaction_cost = 0.0

        # Rebalance periodically; None means Buy & Hold
        if (
            rebalance_every is not None
            and (i + 1) % rebalance_every == 0
        ):

            # Target values before transaction costs
            target_values = wealth_pre * weights

            # Required trades
            trade_values = target_values - stocks_value

            # Separate buying and selling values
            buy_value = np.maximum(trade_values, 0).sum()
            sell_value = np.maximum(-trade_values, 0).sum()

            # Transaction costs
            buying_cost = buy_value * c_buy
            selling_cost = sell_value * c_sell

            transaction_cost = buying_cost + selling_cost

            # Wealth after transaction costs
            wealth_post = wealth_pre - transaction_cost

            if not np.isfinite(wealth_post) or wealth_post <= 0:
                raise ValueError(
                    f"Portfolio wealth became non-positive after "
                    f"transaction costs at {returns.index[i]}."
                )

            # Reallocate remaining wealth to target weights
            stocks_value = wealth_post * weights

        else:
            wealth_post = wealth_pre

        # Portfolio return after transaction costs
        portfolio_return = (
            wealth_post - previous_wealth
        ) / previous_wealth

        # Actual portfolio weights after rebalancing
        current_weights = stocks_value / wealth_post

        # Store results
        portfolio_returns.append(portfolio_return)
        wealth_list.append(wealth_post)
        weights_history.append(current_weights.copy())
        transaction_costs.append(transaction_cost)

        previous_wealth = wealth_post

    # --------------------------------------------------
    # 8. Portfolio results
    # --------------------------------------------------

    portfolio_results = pd.DataFrame(
        {
            "Portfolio_Return": portfolio_returns,
            "Wealth": wealth_list,
            "Transaction_Cost": transaction_costs
        },
        index=prices.index
    )

    # --------------------------------------------------
    # 9. Portfolio weight history
    # --------------------------------------------------

    weights_history_df = pd.DataFrame(
        weights_history,
        index=prices.index,
        columns=prices.columns
    )

    # --------------------------------------------------
    # 10. Return all results
    # --------------------------------------------------

    return {
        "portfolio_results": portfolio_results,
        "weights_history": weights_history_df,
        "asset_returns": returns,
        "initial_transaction_cost": initial_transaction_cost,
        "total_transaction_cost": sum(transaction_costs),
        "rebalancing_frequency": rebalance_every
    }

