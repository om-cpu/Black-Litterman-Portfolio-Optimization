
# ==================================================
# BLACK-LITTERMAN PORTFOLIO OPTIMIZATION
# MAIN EXECUTION PIPELINE
# ==================================================

import numpy as np
import pandas as pd

import config

from src.data_loader import (
    load_price_data,
    calculate_returns
)

from src.black_litterman import (
    black_litterman_model
)

from src.optimization import (
    optimize_target_return,
    optimize_max_return_with_bounds
)

from src.backtesting import (
    backtest_portfolio
)

from src.performance import (
    calculate_performance
)

from src.visualization import (
    plot_rolling_sharpe,
    plot_wealth_curve,
    plot_drawdown,
    plot_rolling_volatility,
    plot_monthly_returns,
    plot_strategy_comparison
)


def main():

    # ==============================================
    # INITIALIZATION
    # ==============================================

    print("=" * 60)
    print("BLACK-LITTERMAN PORTFOLIO OPTIMIZATION")
    print("=" * 60)

    print("\nProject root:", config.PROJECT_ROOT)
    print("Number of assets:", len(config.STOCKS))

    print("\nMain pipeline initialized successfully.")

    # ==============================================
    # 1. LOAD MODELING DATA
    # ==============================================

    print("\n" + "=" * 60)
    print("1. LOADING MODELING DATA")
    print("=" * 60)

    model_prices = load_price_data(
        config.MODEL_DATA_PATH,
        assets=config.STOCKS
    )

    model_returns = calculate_returns(model_prices)

    print("\nModeling data loaded successfully.")
    print("Price data shape:", model_prices.shape)
    print("Returns data shape:", model_returns.shape)

    print("\nFirst 5 rows of returns:")
    print(model_returns.head())

    # ==============================================
    # 2. LOAD BACKTESTING DATA
    # ==============================================

    print("\n" + "=" * 60)
    print("2. LOADING BACKTESTING DATA")
    print("=" * 60)

    backtest_prices = load_price_data(
        config.BACKTEST_DATA_PATH,
        assets=config.STOCKS
    )

    backtest_returns = calculate_returns(backtest_prices)

    print("\nBacktesting data loaded successfully.")
    print("Backtesting price data shape:", backtest_prices.shape)
    print("Backtesting returns shape:", backtest_returns.shape)

    print("\nFirst 5 rows of backtesting returns:")
    print(backtest_returns.head())

    # Verify modeling and backtesting asset alignment
    if not model_prices.columns.equals(backtest_prices.columns):
        raise ValueError(
            "Modeling and backtesting assets do not match."
        )

    print("\nAsset columns match: True")

    # ==============================================
    # 3. BLACK-LITTERMAN MODEL
    # ==============================================

    print("\n" + "=" * 60)
    print("3. BLACK-LITTERMAN MODEL")
    print("=" * 60)

    bl_results = black_litterman_model(
        returns=model_returns,
        market_weights=config.MARKET_WEIGHTS,
        annual_view_returns=config.ANNUAL_VIEW_RETURNS,
        rf_annual=config.RF_ANNUAL,
        delta=config.DELTA,
        tau=config.TAU
    )

    print("\nBlack-Litterman model executed successfully.")

    print("\nEquilibrium Returns (Pi):")
    print(bl_results["Pi"])

    print("\nPosterior Expected Returns (Pi_BL_total):")
    print(bl_results["Pi_BL_total"])

    print("\nPosterior Covariance Matrix Shape:")
    print(bl_results["Sigma_BL"].shape)

    # ==============================================
    # 4. LONG-SHORT TARGET RETURN PORTFOLIO OPTIMIZATION
    # ==============================================

    print("\n" + "=" * 60)
    print("4. LONG-SHORT TARGET RETURN PORTFOLIO OPTIMIZATION")
    print("=" * 60)

    target_portfolio = optimize_target_return(
        bl_results=bl_results,
        target_annual_return=config.TARGET_ANNUAL_RETURN,
        long_only=False
    )

    print("\nTarget Return Optimization Status:")
    print(target_portfolio["status"])

    if target_portfolio["weights"] is not None:

        print("\nOptimal Portfolio Weights:")
        print(target_portfolio["weights"])

        print("\nSum of Portfolio Weights:")
        print(target_portfolio["weights"].sum())

        print("\nExpected Annual Return:")
        print(
            f'{target_portfolio["expected_annual_return"]:.4%}'
        )

        print("\nExpected Annualized Risk:")
        print(
            f'{target_portfolio["annualized_risk"]:.4%}'
        )

        print("\nPortfolio Variance:")
        print(target_portfolio["portfolio_variance"])

    else:
        print("\nOptimization could not find a feasible solution.")

   
    # ==============================================
    # 5. LONG-ONLY TARGET RETURN PORTFOLIO OPTIMIZATION
    # ==============================================

    print("\n" + "=" * 60)
    print("5. LONG-ONLY TARGET RETURN PORTFOLIO OPTIMIZATION")
    print("=" * 60)

    long_only_portfolio = optimize_target_return(
        bl_results=bl_results,
        target_annual_return=config.TARGET_ANNUAL_RETURN,
        long_only=True
    )

    print("\nLong-Only Target Return Optimization Status:")
    print(long_only_portfolio["status"])

    if long_only_portfolio["weights"] is not None:

        print("\nOptimal Portfolio Weights:")
        print(long_only_portfolio["weights"])

        print("\nSum of Portfolio Weights:")
        print(long_only_portfolio["weights"].sum())

        print("\nExpected Annual Return:")
        print(
            f'{long_only_portfolio["expected_annual_return"]:.4%}'
        )

        print("\nExpected Annualized Risk:")
        print(
            f'{long_only_portfolio["annualized_risk"]:.4%}'
        )

        print("\nPortfolio Variance:")
        print(long_only_portfolio["portfolio_variance"])

    else:
        print("\nLong-only target return optimization failed.")

    # ==============================================
    # 6. MAXIMUM RETURN PORTFOLIO WITH BOUNDS
    # ==============================================

    print("\n" + "=" * 60)
    print("6. MAXIMUM RETURN PORTFOLIO WITH BOUNDS")
    print("=" * 60)

    max_return_portfolio = optimize_max_return_with_bounds(
        bl_results=bl_results,
        lower_bound=0.05,
        upper_bound=0.20
    )

    print("\nMaximum Return Optimization Status:")
    print(max_return_portfolio["status"])

    if max_return_portfolio["weights"] is not None:

        print("\nOptimal Portfolio Weights:")
        print(max_return_portfolio["weights"])

        print("\nSum of Portfolio Weights:")
        print(max_return_portfolio["weights"].sum())

        print("\nExpected Annual Return:")
        print(
            f'{max_return_portfolio["expected_annual_return"]:.4%}'
        )

        print("\nExpected Annualized Risk:")
        print(
            f'{max_return_portfolio["annualized_risk"]:.4%}'
        )

        print("\nPortfolio Variance:")
        print(max_return_portfolio["portfolio_variance"])

    else:
        print("\nMaximum return optimization failed.")

    # ==============================================
    # 7. TARGET RETURN PORTFOLIO BACKTESTING
    # ==============================================

    print("\n" + "=" * 60)
    print("7. TARGET RETURN PORTFOLIO BACKTESTING")
    print("=" * 60)

    if target_portfolio["weights"] is None:
        raise ValueError(
            "Target Return Portfolio is unavailable for backtesting."
        )

    target_backtest = backtest_portfolio(
        prices=backtest_prices,
        weights=target_portfolio["weights"],
        initial_wealth=config.INITIAL_WEALTH,
        rebalance_every=config.REBALANCING_FREQUENCIES["Quarterly"],
        c_buy=config.C_BUY,
        c_sell=config.C_SELL
    )

    print("\nTarget Return Backtesting completed successfully.")

    print("\nRebalancing Frequency: Quarterly")

    print("\nFirst 5 Portfolio Results:")
    print(target_backtest["portfolio_results"].head())

    print("\nLast 5 Portfolio Results:")
    print(target_backtest["portfolio_results"].tail())

    print("\nInitial Transaction Cost:")
    print(target_backtest["initial_transaction_cost"])

    print("\nTotal Transaction Cost:")
    print(target_backtest["total_transaction_cost"])

    print("\nPortfolio Weight History Shape:")
    print(target_backtest["weights_history"].shape)
    
    
    # ==============================================
    # 8. PERFORMANCE EVALUATION
    # ==============================================

    print("\n" + "=" * 60)
    print("8. PERFORMANCE EVALUATION")
    print("=" * 60)
    rf_monthly = (1 + config.RF_ANNUAL)**(1/12) - 1

    performance_results = calculate_performance(
        backtest_results=target_backtest,
        initial_wealth=config.INITIAL_WEALTH,
        rf_monthly=rf_monthly,
        rolling_window=config.ROLLING_WINDOW,
        target_annual_return=config.TARGET_ANNUAL_RETURN
    )

    print("\nPerformance Metrics:")
    print(pd.Series(performance_results["metrics"]))
    
    # ==============================================
    # 9. PERFORMANCE VISUALIZATION
    # ==============================================

    print("\n" + "=" * 60)
    print("9. PERFORMANCE VISUALIZATION")
    print("=" * 60)

    # 1. Actual Wealth vs Target Wealth
    plot_wealth_curve(
        performance_results,
        save_path="results/wealth_curve.png"
    )

    print("\nWealth curve generated.")

    # 2. Portfolio Drawdown
    plot_drawdown(
        performance_results,
        save_path="results/drawdown.png"
    )

    print("Drawdown curve generated.")

    # 3. Rolling Sharpe Ratio
    plot_rolling_sharpe(
        performance_results,
        save_path="results/rolling_sharpe.png"
    )

    print("Rolling Sharpe ratio generated.")

    # 4. Rolling Annualized Volatility
    plot_rolling_volatility(
        performance_results,
        save_path="results/rolling_volatility.png"
    )

    print("Rolling volatility generated.")

    # 5. Monthly Portfolio Returns
    plot_monthly_returns(
        performance_results,
        save_path="results/monthly_returns.png"
    )

    print("Monthly returns generated.")

    print("\nAll performance visualizations saved successfully.")



if __name__ == "__main__":
    main()

