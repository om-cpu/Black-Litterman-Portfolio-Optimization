# Black-Litterman Portfolio Optimization

A Python-based modular framework for portfolio construction, optimization, historical backtesting, and performance evaluation using the Black-Litterman model.

## 1. Project Overview

Portfolio optimization is an important component of quantitative finance. Traditional portfolio optimization approaches often rely heavily on expected return estimates, which can be difficult to estimate accurately.

The Black-Litterman model addresses this challenge by combining market equilibrium returns with investor views to generate posterior expected returns.

This project implements a modular portfolio optimization framework that integrates:

- Market data loading and return calculation.
- Black-Litterman model implementation.
- Multiple portfolio optimization strategies.
- Historical portfolio backtesting.
- Transaction cost modelling and periodic rebalancing.
- Portfolio performance evaluation and visualization.

The objective is to develop a reusable framework for constructing and evaluating portfolios using quantitative methods.

## 2. Methodology

The project follows a sequential workflow:

1. Load historical price data.
2. Calculate asset returns.
3. Estimate expected returns and covariance using the Black-Litterman model.
4. Construct portfolios using different optimization strategies.
5. Backtest portfolio weights using historical price data.
6. Evaluate portfolio performance.
7. Visualize the results.

## 3. Portfolio Optimization Strategies

The framework currently implements three portfolio construction approaches:

### 3.1 Long-Short Portfolio with Target Return

Constructs a portfolio targeting a specified expected annual return while allowing both long and short positions.

### 3.2 Long-Only Portfolio with Target Return

Constructs a portfolio targeting a specified expected annual return while restricting portfolio weights to non-negative values.

### 3.3 Maximum Return Portfolio with Diversification Bounds

Constructs a portfolio by maximizing expected return subject to portfolio weight constraints.

The current implementation uses a lower and upper weight bound to maintain diversification.

## 4. Project Structure

```text
Black-Litterman-Portfolio-Optimization/
│
├── data/
│   └── input/
│       ├── model_prices.csv
│       └── backtest_prices.csv
│
├── notebooks/
│   └── test.ipynb
│
├── results/
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── black_litterman.py
│   ├── optimization.py
│   ├── backtesting.py
│   ├── performance.py
│   └── visualization.py
│
├── config.py
├── main.py
├── README.md
├── requirements.txt
└── .gitignore
```

### Module Description

| File | Responsibility |
|---|---|
| `data_loader.py` | Loads price data and calculates returns. |
| `black_litterman.py` | Implements the Black-Litterman model. |
| `optimization.py` | Implements portfolio optimization strategies. |
| `backtesting.py` | Backtests portfolio weights with transaction costs and rebalancing. |
| `performance.py` | Calculates portfolio performance metrics. |
| `visualization.py` | Generates performance charts. |
| `config.py` | Stores configurable model and backtesting parameters. |
| `main.py` | Coordinates and executes the complete workflow. |

## 5. Installation and Requirements

### Prerequisites

- Python
- pip
- Git

### Clone the Repository

```bash
git clone <REPOSITORY_URL>
cd Black-Litterman-Portfolio-Optimization
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## 6. Input Data

The project uses two input price datasets:

- `model_prices.csv`: Historical prices used for estimating model parameters and constructing portfolios.
- `backtest_prices.csv`: Historical prices used for evaluating portfolio performance through backtesting.

Place both files inside:

```text
data/input/
```

The CSV files should contain:

- A date column or date index.
- Individual asset price columns.
- Consistent asset identifiers across both datasets.

The asset columns in the two datasets must be aligned for the workflow to execute correctly.

## 7. Running the Project

After setting up the environment and placing the input datasets in the required directory, execute:

```bash
python main.py
```

The main script coordinates the different modules and executes the portfolio optimization and evaluation workflow.

Model parameters, optimization constraints, and backtesting settings can be configured through `config.py`.

## 8. Backtesting Framework

The backtesting module provides a reusable function that accepts:

- Historical price data.
- Portfolio weights.
- Initial portfolio wealth.
- Rebalancing frequency.
- Buy and sell transaction costs.

The same backtesting function can be used to evaluate different portfolios by supplying their respective optimized weights.

The framework supports periodic rebalancing as well as a Buy-and-Hold approach.

## 9. Performance Evaluation

Portfolio performance is evaluated using multiple financial metrics, including:

- Compound Annual Growth Rate (CAGR)
- Average Monthly Return
- Monthly and Annualized Volatility
- Sharpe Ratio
- Sortino Ratio
- Maximum Drawdown
- Calmar Ratio
- Final Portfolio Wealth

The visualization module generates:

- Portfolio wealth curve.
- Drawdown chart.
- Rolling Sharpe ratio.
- Rolling volatility.
- Monthly returns.

Generated charts are saved in the `results/` directory.

## 10. Results and Strategy Comparison

*To be updated after completing the backtests of all three portfolio optimization strategies.*

The comparison will include realized performance metrics such as CAGR, Sharpe Ratio, Sortino Ratio, Maximum Drawdown, annualized volatility, and final portfolio wealth.

## 11. Limitations and Future Scope

Potential extensions to the current framework include:

- Automated comparison of all portfolio optimization strategies.
- Benchmark-based performance evaluation.
- Robustness testing across different rebalancing frequencies.
- Sensitivity analysis of Black-Litterman model parameters.
- Evaluation across different market conditions and asset universes.

## 12. Disclaimer

This project is intended for educational, research, and quantitative finance experimentation purposes. Historical backtesting results do not guarantee future investment performance.
