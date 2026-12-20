
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# 1. HELPER FUNCTION
# ============================================================

def _validate_performance_results(performance_results):

    if not isinstance(performance_results, dict):
        raise TypeError("performance_results must be a dictionary.")

    required_keys = ["metrics", "rolling_metrics", "time_series"]

    for key in required_keys:
        if key not in performance_results:
            raise KeyError(f"Missing key in performance_results: {key}")

    if not isinstance(performance_results["metrics"], dict):
        raise TypeError("'metrics' must be a dictionary.")

    if not isinstance(performance_results["rolling_metrics"], pd.DataFrame):
        raise TypeError("'rolling_metrics' must be a DataFrame.")

    if not isinstance(performance_results["time_series"], pd.DataFrame):
        raise TypeError("'time_series' must be a DataFrame.")


def _save_figure(fig, save_path):

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )


# ============================================================
# 2. ROLLING SHARPE RATIO
# ============================================================

def plot_rolling_sharpe(performance_results, save_path=None):

    _validate_performance_results(performance_results)

    rolling_metrics = performance_results["rolling_metrics"]

    if "Rolling_Sharpe" not in rolling_metrics.columns:
        raise KeyError("Rolling_Sharpe column not found.")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        rolling_metrics.index,
        rolling_metrics["Rolling_Sharpe"],
        label="Rolling Sharpe Ratio",
        linewidth=1.8
    )

    ax.axhline(
        y=0,
        linestyle="--",
        linewidth=1,
        alpha=0.7
    )

    ax.set_title("Rolling Sharpe Ratio")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sharpe Ratio")

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.autofmt_xdate()
    fig.tight_layout()

    _save_figure(fig, save_path)

    return fig, ax


# ============================================================
# 3. ACTUAL WEALTH VS EXPECTED WEALTH
# ============================================================

def plot_wealth_curve(performance_results, save_path=None):

    _validate_performance_results(performance_results)

    time_series = performance_results["time_series"]

    required_columns = ["Wealth", "Expected_Wealth_Target"]

    for column in required_columns:
        if column not in time_series.columns:
            raise KeyError(f"{column} column not found.")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        time_series.index,
        time_series["Wealth"],
        label="Actual Wealth",
        linewidth=2
    )

    ax.plot(
        time_series.index,
        time_series["Expected_Wealth_Target"],
        label="Expected Wealth Target",
        linestyle="--",
        linewidth=1.8
    )

    ax.set_title("Actual Wealth vs Expected Wealth")
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Wealth")

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.autofmt_xdate()
    fig.tight_layout()

    _save_figure(fig, save_path)

    return fig, ax


# ============================================================
# 4. DRAWDOWN CURVE
# ============================================================

def plot_drawdown(performance_results, save_path=None):

    _validate_performance_results(performance_results)

    time_series = performance_results["time_series"]

    if "Drawdown" not in time_series.columns:
        raise KeyError("Drawdown column not found.")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.fill_between(
        time_series.index,
        time_series["Drawdown"] * 100,
        0,
        alpha=0.3
    )

    ax.plot(
        time_series.index,
        time_series["Drawdown"] * 100,
        linewidth=1.5,
        label="Drawdown"
    )

    ax.set_title("Portfolio Drawdown")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown (%)")

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.autofmt_xdate()
    fig.tight_layout()

    _save_figure(fig, save_path)

    return fig, ax


# ============================================================
# 5. ROLLING VOLATILITY
# ============================================================

def plot_rolling_volatility(performance_results, save_path=None):

    _validate_performance_results(performance_results)

    rolling_metrics = performance_results["rolling_metrics"]

    if "Rolling_Std" not in rolling_metrics.columns:
        raise KeyError("Rolling_Std column not found.")

    # Monthly volatility ko annualize karna
    annualized_volatility = rolling_metrics["Rolling_Std"] * np.sqrt(12)

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        annualized_volatility.index,
        annualized_volatility * 100,
        label="Annualized Rolling Volatility",
        linewidth=1.8
    )

    ax.set_title("Rolling Annualized Volatility")
    ax.set_xlabel("Date")
    ax.set_ylabel("Volatility (%)")

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.autofmt_xdate()
    fig.tight_layout()

    _save_figure(fig, save_path)

    return fig, ax


# ============================================================
# 6. MONTHLY PORTFOLIO RETURNS
# ============================================================

def plot_monthly_returns(performance_results, save_path=None):

    _validate_performance_results(performance_results)

    time_series = performance_results["time_series"]

    if "Wealth" not in time_series.columns:
        raise KeyError("Wealth column not found.")

    # Wealth se monthly returns derive karna
    monthly_returns = time_series["Wealth"].pct_change().dropna()

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.bar(
        monthly_returns.index,
        monthly_returns * 100,
        width=20,
        label="Monthly Return"
    )

    ax.axhline(
        y=0,
        linestyle="--",
        linewidth=1
    )

    ax.set_title("Monthly Portfolio Returns")
    ax.set_xlabel("Date")
    ax.set_ylabel("Return (%)")

    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()

    fig.autofmt_xdate()
    fig.tight_layout()

    _save_figure(fig, save_path)

    return fig, ax


# ============================================================
# 7. STRATEGY COMPARISON
# ============================================================

def plot_strategy_comparison(
    strategies,
    save_path=None
):

    if not isinstance(strategies, dict) or len(strategies) == 0:
        raise ValueError("strategies must be a non-empty dictionary.")

    for name, results in strategies.items():
        _validate_performance_results(results)

    metrics_to_compare = {
        "CAGR": "CAGR",
        "Sharpe Ratio": "Sharpe Ratio",
        "Maximum Drawdown": "Maximum Drawdown",
        "Annualized Volatility": "Annualized Volatility",
        "Final Wealth": "Final Wealth"
    }

    strategy_names = list(strategies.keys())

    fig, axes = plt.subplots(
        nrows=2,
        ncols=3,
        figsize=(16, 9)
    )

    axes = axes.flatten()

    for i, (title, metric_key) in enumerate(metrics_to_compare.items()):

        values = []

        for strategy in strategy_names:

            metrics = strategies[strategy]["metrics"]

            if metric_key not in metrics:
                raise KeyError(
                    f"{metric_key} not found in metrics for {strategy}."
                )

            values.append(metrics[metric_key])

        ax = axes[i]

        # Percentage metrics ko percentage scale par dikhana
        if metric_key in [
            "CAGR",
            "Maximum Drawdown",
            "Annualized Volatility"
        ]:
            values = [value * 100 for value in values]

        ax.bar(strategy_names, values)

        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)

        if metric_key in [
            "CAGR",
            "Maximum Drawdown",
            "Annualized Volatility"
        ]:
            ax.set_ylabel("Percentage (%)")

        elif metric_key == "Final Wealth":
            ax.set_ylabel("Portfolio Wealth")

        else:
            ax.set_ylabel("Ratio")

        ax.tick_params(axis="x", rotation=15)

    # Sixth subplot unused hai
    axes[-1].set_visible(False)

    fig.suptitle(
        "Portfolio Strategy Comparison",
        fontsize=16
    )

    fig.tight_layout()

    _save_figure(fig, save_path)

    return fig, axes

