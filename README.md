**Black-Litterman Portfolio Optimization**  
A Python-based modular framework for portfolio construction, optimization, historical backtesting, and performance evaluation using the Black-Litterman model.  
**1. Project Overview**  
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
**2. Methodology**  
The project follows a sequential workflow:  
1. Load historical price data.  
2. Calculate asset returns.  
3. Estimate expected returns and covariance using the Black-Litterman model.  
4. Construct portfolios using different optimization strategies.  
5. Backtest portfolio weights using historical price data.  
6. Evaluate portfolio performance.  
7. Visualize the results.  
## **3. Portfolio Optimization Strategies**  
The project implements three portfolio construction strategies using the Black-Litterman posterior expected returns and covariance matrix.  
### **3.1 Unconstrained Long-Short Portfolio**  
Constructs a minimum-variance portfolio targeting an expected annual return of 18%.  
- Short selling is permitted.  
- Portfolio weights can be positive or negative.  
- No individual asset weight restrictions are imposed.  
- The portfolio is fully invested, with the sum of weights equal to 1.  
### **3.2 Concentrated Long-Only Portfolio**  
Constructs a minimum-variance portfolio targeting an expected annual return of 18%, while restricting investments to long positions.  
- Short selling is not permitted.  
- All portfolio weights must be non-negative.  
- No individual upper-weight limits are imposed.  
- The absence of upper-weight constraints allows the optimizer to allocate a substantial proportion of capital to a small number of assets, potentially resulting in a concentrated portfolio.  
### **3.3 Sufficiently Diversified Portfolio**  
Constructs a diversified portfolio by maximizing Black-Litterman expected portfolio return subject to individual asset allocation constraints.  
- Short selling is not permitted.  
- Portfolio weights must sum to 1.  
- Each asset must have a minimum allocation of 5%.  
- Each asset is restricted to a maximum allocation of 20%.  
These allocation constraints prevent excessive concentration and maintain exposure across all selected assets.  
**4. Project Structure**  
```  
Black-Litterman-Portfolio-Optimization/  
 │  
 ├── data/  
 │   └── input/  
 │       ├── model_prices.csv  
 │       └── backtest_prices.csv  
 │  
 ├── notebooks/  
 │   └── test.ipynb  
 │  
 ├── results/  
 │  
 ├── src/  
 │   ├── __init__.py  
 │   ├── data_loader.py  
 │   ├── black_litterman.py  
 │   ├── optimization.py  
 │   ├── backtesting.py  
 │   ├── performance.py  
 │   └── visualization.py  
 │  
 ├── config.py  
 ├── main.py  
 ├── README.md  
 ├── requirements.txt  
 └── .gitignore  
   
```  
**Module Description**  
  
|  |  |  
| - | - |  
| **File** |  **Responsibility** |  
| `data_loader.py` |  Loads price data and calculates returns. |  
| `black_litterman.py` |  Implements the Black-Litterman model. |  
| `optimization.py` |  Implements portfolio optimization strategies. |  
| `backtesting.py` |  Backtests portfolio weights with transaction costs and rebalancing. |  
| `performance.py` |  Calculates portfolio performance metrics. |  
| `visualization.py` |  Generates performance charts. |  
| `config.py` |  Stores configurable model and backtesting parameters. |  
| `main.py` |  Coordinates and executes the complete workflow. |  
  
   
**5. Installation and Requirements**  
**Prerequisites**  
- Python  
- pip  
- Git  
**Clone the Repository**  
```  
git clone <REPOSITORY_URL>  
 cd Black-Litterman-Portfolio-Optimization  
   
```  
**Create a Virtual Environment**  
```  
python -m venv .venv  
   
```  
Activate the environment:  
**Windows:**  
```  
.venv\Scripts\activate  
   
```  
**Linux / macOS:**  
```  
source .venv/bin/activate  
   
```  
**Install Dependencies**  
```  
pip install -r requirements.txt  
   
```  
**6. Input Data**  
The project uses two input price datasets:  
- `model_prices.csv`: Historical prices used for estimating model parameters and constructing portfolios.  
- `backtest_prices.csv`: Historical prices used for evaluating portfolio performance through backtesting.  
Place both files inside:  
```  
data/input/  
   
```  
The CSV files should contain:  
- A date column or date index.  
- Individual asset price columns.  
- Consistent asset identifiers across both datasets.  
The asset columns in the two datasets must be aligned for the workflow to execute correctly.  
**7. Running the Project**  
After setting up the environment and placing the input datasets in the required directory, execute:  
```  
python main.py  
   
```  
The main script coordinates the different modules and executes the portfolio optimization and evaluation workflow.  
Model parameters, optimization constraints, and backtesting settings can be configured through `config.py`.  
**8. Backtesting Framework**  
The backtesting module provides a reusable function that accepts:  
- Historical price data.  
- Portfolio weights.  
- Initial portfolio wealth.  
- Rebalancing frequency.  
- Buy and sell transaction costs.  
The same backtesting function can be used to evaluate different portfolios by supplying their respective optimized weights.  
The framework supports periodic rebalancing as well as a Buy-and-Hold approach.  
**9. Performance Evaluation**  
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
**10. Results and Strategy Comparison**  
## **10. Results and Strategy Comparison**  
The three portfolio construction strategies were evaluated using an out-of-sample backtesting framework over the period January 2020 to December 2025.  
All portfolios were evaluated with quarterly rebalancing and transaction costs.  
### **10.1 Comparative Performance Analysis**  
  
|  |  |  |  |  
| - | - | - | - |  
| **Performance Metric** |  **Long-Short** |  **Long-Only** |  **Sufficient Diversification** |  
| Average Monthly Return |  1.515% |  1.606% |  1.444% |  
| Annualized Excess Return |  11.535% |  12.630% |  10.681% |  
| Annualized Volatility |  21.820% |  25.727% |  16.847% |  
| Sharpe Ratio |  0.529 |  0.491 |  0.634 |  
| Annualized Downside Deviation |  13.462% |  17.459% |  10.104% |  
| Final Portfolio Wealth |  ₹256.60 |  ₹256.80 |  ₹258.31 |  
  
*Initial portfolio wealth: ₹100.*  
### **10.2 Key Observations**  
**1. Unconstrained Long-Short Portfolio**  
The long-short strategy achieved a Sharpe ratio of 0.529, with annualized volatility of 21.82%. Allowing short positions provided greater flexibility in portfolio allocation.  
**2. Concentrated Long-Only Portfolio**  
The long-only strategy achieved the highest average monthly return of 1.606% and annualized excess return of 12.63%. However, it also exhibited the highest annualized volatility of 25.727% and downside deviation of 17.459%, reflecting the risk associated with concentrated allocations.  
**3. Sufficiently Diversified Portfolio**  
The diversification-constrained strategy achieved the lowest annualized volatility of 16.847% and the highest Sharpe ratio of 0.634. It also produced the highest final portfolio wealth of ₹258.31 among the three strategies.  
### **10.3 Overall Conclusion**  
The results demonstrate the importance of portfolio constraints in managing the risk-return trade-off.  
While the concentrated long-only portfolio generated higher average returns, it also exposed the portfolio to greater volatility and downside risk. The sufficiently diversified portfolio delivered comparatively better risk-adjusted performance, highlighting the role of allocation constraints in controlling portfolio concentration and improving diversification.  
**11. Limitations and Future Scope**  
Potential extensions to the current framework include:  
- Automated comparison of all portfolio optimization strategies.  
- Benchmark-based performance evaluation.  
- Robustness testing across different rebalancing frequencies.  
- Sensitivity analysis of Black-Litterman model parameters.  
- Evaluation across different market conditions and asset universes.  
**12. Disclaimer**  
This project is intended for educational, research, and quantitative finance experimentation purposes. Historical backtesting results do not guarantee future investment performance.  
