
import numpy as np
import pandas as pd


def calculate_performance(
    backtest_results,
    initial_wealth=100,
    rf_monthly=0.00554,
    mar_monthly=None,
    rolling_window=12,
    target_annual_return=0.18
):
    """
    Calculate portfolio performance and risk metrics
    using the output of backtest_portfolio().
    """

    # 1. Extract portfolio results
    if not isinstance(backtest_results, dict):
        raise TypeError("backtest_results must be a dictionary.")

    if "portfolio_results" not in backtest_results:
        raise KeyError("Missing 'portfolio_results' in backtest results.")

    portfolio = backtest_results["portfolio_results"]

    if not isinstance(portfolio, pd.DataFrame):
        raise TypeError("'portfolio_results' must be a pandas DataFrame.")

    required_columns = ["Portfolio_Return", "Wealth"]

    if not all(col in portfolio.columns for col in required_columns):
        raise ValueError(
            "Portfolio results must contain Portfolio_Return and Wealth."
        )

    if not isinstance(portfolio.index, pd.DatetimeIndex):
        raise TypeError("Portfolio results must have a DatetimeIndex.")

    if portfolio.empty:
        raise ValueError("Portfolio results cannot be empty.")

    if portfolio.index.has_duplicates:
        raise ValueError("Duplicate dates found.")

    portfolio = portfolio.sort_index().copy()

    portfolio["Portfolio_Return"] = pd.to_numeric(
        portfolio["Portfolio_Return"], errors="raise"
    )

    portfolio["Wealth"] = pd.to_numeric(
        portfolio["Wealth"], errors="raise"
    )

    returns = portfolio["Portfolio_Return"]
    wealth = portfolio["Wealth"]

    # First observation represents initial investment.
    # Its return is expected to be NaN.
    if pd.isna(returns.iloc[0]):
        returns = returns.iloc[1:]

    # Missing values after the initial observation are not allowed.
    if returns.isna().any():
        raise ValueError(
            "Portfolio returns contain missing values after the initial observation."
        )

    if len(returns) < 2:
        raise ValueError("At least two monthly returns are required.")

    if not np.isfinite(returns).all():
        raise ValueError("Portfolio returns contain non-finite values.")

    if not np.isfinite(wealth).all() or (wealth <= 0).any():
        raise ValueError("Wealth must contain finite positive values.")

    # 2. Validate input parameters
    if not np.isfinite(initial_wealth) or initial_wealth <= 0:
        raise ValueError("Initial wealth must be finite and positive.")

    if not np.isfinite(rf_monthly) or rf_monthly <= -1:
        raise ValueError(
            "Risk-free rate must be finite and greater than -1."
        )

    if mar_monthly is None:
        mar_monthly = rf_monthly

    if not np.isfinite(mar_monthly) or mar_monthly <= -1:
        raise ValueError("MAR must be finite and greater than -1.")

    if (
        not isinstance(rolling_window, (int, np.integer))
        or isinstance(rolling_window, (bool, np.bool_))
        or rolling_window < 2
    ):
        raise ValueError("Rolling window must be an integer of at least 2.")

    if (
        not np.isfinite(target_annual_return)
        or target_annual_return <= -1
    ):
        raise ValueError(
            "Target annual return must be finite and greater than -1."
        )

    # 3. Calculate actual backtest duration
    start_date = portfolio.index[0]
    end_date = portfolio.index[-1]

    years = (end_date - start_date).days / 365.25

    if years <= 0:
        raise ValueError("Invalid backtesting duration.")

    # 4. Full-period return and risk metrics
    final_wealth = wealth.iloc[-1]

    cagr = (final_wealth / initial_wealth) ** (1 / years) - 1

    average_monthly_return = returns.mean()

    monthly_volatility = returns.std()

    annualized_volatility = monthly_volatility * np.sqrt(12)

    annualized_excess_return = (
        average_monthly_return - rf_monthly
    ) * 12

    if monthly_volatility > 0:
        sharpe_ratio = (
            (average_monthly_return - rf_monthly)
            / monthly_volatility
        ) * np.sqrt(12)
    else:
        sharpe_ratio = np.nan

    # 5. Downside deviation
    downside_returns = np.minimum(
        returns - mar_monthly,
        0
    )

    monthly_downside_deviation = np.sqrt(
        np.mean(downside_returns ** 2)
    )

    annualized_downside_deviation = (
        monthly_downside_deviation * np.sqrt(12)
    )

    # 6. Sortino Ratio
    if annualized_downside_deviation > 0:
        sortino_ratio = (
            (average_monthly_return - mar_monthly) * 12
        ) / annualized_downside_deviation
    else:
        sortino_ratio = np.nan

    # 7. Rolling performance metrics
    rolling_return = returns.rolling(
        window=rolling_window
    ).mean()

    rolling_std = returns.rolling(
        window=rolling_window
    ).std()

    rolling_sharpe = (
        (rolling_return - rf_monthly)
        / rolling_std.where(rolling_std > 0)
    ) * np.sqrt(12)

    rolling_results = pd.DataFrame({
        "Rolling_Return": rolling_return,
        "Rolling_Std": rolling_std,
        "Rolling_Sharpe": rolling_sharpe
    })

    # 8. Drawdown analysis
    running_peak = wealth.cummax().clip(lower=initial_wealth)

    drawdown = (wealth / running_peak) - 1

    maximum_drawdown = drawdown.min()

    # 9. Calmar Ratio
    if abs(maximum_drawdown) > 0:
        calmar_ratio = cagr / abs(maximum_drawdown)
    else:
        calmar_ratio = np.nan

    # 10. Expected wealth at configurable target return
    elapsed_years = (
        (wealth.index - start_date).days / 365.25
    )

    expected_wealth = (
        initial_wealth
        * ((1 + target_annual_return) ** elapsed_years)
    )

    # 11. Store performance metrics
    metrics = {
        "Initial Wealth": initial_wealth,
        "Final Wealth": final_wealth,
        "Backtest Duration (Years)": years,
        "CAGR": cagr,
        "Average Monthly Return": average_monthly_return,
        "Monthly Volatility": monthly_volatility,
        "Annualized Volatility": annualized_volatility,
        "Annualized Excess Return": annualized_excess_return,
        "Sharpe Ratio": sharpe_ratio,
        "Monthly Downside Deviation": monthly_downside_deviation,
        "Annualized Downside Deviation": annualized_downside_deviation,
        "Sortino Ratio": sortino_ratio,
        "Maximum Drawdown": maximum_drawdown,
        "Calmar Ratio": calmar_ratio
    }

    # 12. Store time-series results
    time_series = pd.DataFrame({
        "Wealth": wealth,
        "Expected_Wealth_Target": expected_wealth,
        "Drawdown": drawdown
    })

    return {
        "metrics": metrics,
        "rolling_metrics": rolling_results,
        "time_series": time_series
    }

