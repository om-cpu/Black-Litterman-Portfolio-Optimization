
import numpy as np
import pandas as pd


def black_litterman_model(
    returns,
    market_weights,
    annual_view_returns,
    rf_annual=0.0685,
    delta=4.16,
    tau=None
):
    """
    Calculate Black-Litterman posterior expected returns
    and posterior covariance matrix.

    Parameters
    ----------
    returns : pandas.DataFrame
        Historical periodic asset returns.
        Rows = dates, Columns = stock tickers.

    market_weights : pandas.Series or array-like
        Market capitalization weights of assets.
        Must follow the same order as returns columns.

    annual_view_returns : pandas.Series or array-like
        Annual effective total-return views for each asset.
        Must follow the same order as returns columns.

    rf_annual : float
        Annual effective risk-free rate.
        Default = 0.0685 (6.85%).

    delta : float
        Market risk-aversion parameter.
        Default = 4.16.

    tau : float or None
        Scaling factor for prior uncertainty.
        If None, tau = 1 / number of observations.

    Returns
    -------
    dict
        Dictionary containing:
        - Sigma
        - delta
        - tau
        - rf_monthly
        - Pi
        - P
        - Q_total
        - Q_excess
        - Omega
        - M
        - Pi_BL_excess
        - Pi_BL_total
        - Sigma_BL
    """

    # --------------------------------------------------
    # 1. Input validation
    # --------------------------------------------------

    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a pandas DataFrame.")

    if returns.empty:
        raise ValueError("returns DataFrame cannot be empty.")

    if returns.isnull().values.any():
        raise ValueError("returns contains missing values.")

    if not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("returns contains non-finite values.")

    stocks = returns.columns.tolist()
    n = len(stocks)
    T = len(returns)

    market_weights = np.asarray(
        market_weights, dtype=float
    ).reshape(-1)

    annual_view_returns = np.asarray(
        annual_view_returns, dtype=float
    ).reshape(-1)

    if len(market_weights) != n:
        raise ValueError(
            "Number of market weights must equal number of assets."
        )

    if len(annual_view_returns) != n:
        raise ValueError(
            "Number of annual views must equal number of assets."
        )

    if not np.isfinite(market_weights).all():
        raise ValueError("Market weights must be finite.")

    if not np.isfinite(annual_view_returns).all():
        raise ValueError("Annual views must be finite.")

    if not np.isclose(market_weights.sum(), 1.0, atol=1e-5):
        raise ValueError("Market weights must sum to 1.")

    if not np.isfinite(rf_annual) or rf_annual <= -1:
        raise ValueError("Invalid annual risk-free rate.")

    if not np.isfinite(delta) or delta <= 0:
        raise ValueError("Delta must be positive and finite.")

    # --------------------------------------------------
    # 2. Calculate covariance matrix (Sigma)
    # --------------------------------------------------

    Sigma = returns.cov().to_numpy(dtype=float)

    # --------------------------------------------------
    # 3. Calculate tau
    # --------------------------------------------------

    if tau is None:
        tau = 1 / T

    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("Tau must be positive and finite.")

    # --------------------------------------------------
    # 4. Calculate equilibrium excess returns (Pi)
    # --------------------------------------------------

    Pi = delta * (Sigma @ market_weights)

    # --------------------------------------------------
    # 5. Convert annual total-return views to monthly
    #    total-return views
    # --------------------------------------------------

    Q_total = (
        (1 + annual_view_returns) ** (1 / 12) - 1
    ).reshape(-1, 1)

    # --------------------------------------------------
    # 6. Convert annual risk-free rate to monthly
    # --------------------------------------------------

    rf_monthly = (1 + rf_annual) ** (1 / 12) - 1

    # --------------------------------------------------
    # 7. Convert total-return views into excess views
    # --------------------------------------------------

    Q_excess = Q_total - rf_monthly

    # --------------------------------------------------
    # 8. Construct P matrix
    # --------------------------------------------------

    # Identity matrix: 10 absolute views
    P = np.eye(n)

    # --------------------------------------------------
    # 9. Construct Omega matrix
    # --------------------------------------------------

    omega_full = P @ (tau * Sigma) @ P.T

    Omega = np.diag(np.diag(omega_full))

    # --------------------------------------------------
    # 10. Calculate M (posterior uncertainty)
    # --------------------------------------------------

    prior_precision = np.linalg.solve(
        tau * Sigma,
        np.eye(n)
    )

    view_precision = np.linalg.solve(
        Omega,
        np.eye(n)
    )

    posterior_precision = (
        prior_precision
        + P.T @ view_precision @ P
    )

    M = np.linalg.solve(
        posterior_precision,
        np.eye(n)
    )

    # --------------------------------------------------
    # 11. Calculate posterior expected excess returns
    # --------------------------------------------------

    posterior_rhs = (
        prior_precision @ Pi.reshape(-1, 1)
        + P.T @ view_precision @ Q_excess
    )

    Pi_BL_excess = M @ posterior_rhs

    # --------------------------------------------------
    # 12. Convert posterior excess returns to total returns
    # --------------------------------------------------

    Pi_BL_total = Pi_BL_excess + rf_monthly

    # --------------------------------------------------
    # 13. Calculate posterior covariance matrix
    # --------------------------------------------------

    Sigma_BL = Sigma + M

    # --------------------------------------------------
    # 14. Convert results into labelled structures
    # --------------------------------------------------

    Sigma_df = pd.DataFrame(
        Sigma, index=stocks, columns=stocks
    )

    Pi_series = pd.Series(
        Pi, index=stocks, name="Equilibrium Excess Returns"
    )

    Q_total_series = pd.Series(
        Q_total.flatten(),
        index=stocks,
        name="Monthly Total Return Views"
    )

    Q_excess_series = pd.Series(
        Q_excess.flatten(),
        index=stocks,
        name="Monthly Excess Return Views"
    )

    Pi_BL_excess_series = pd.Series(
        Pi_BL_excess.flatten(),
        index=stocks,
        name="Posterior Expected Excess Returns"
    )

    Pi_BL_total_series = pd.Series(
        Pi_BL_total.flatten(),
        index=stocks,
        name="Posterior Expected Total Returns"
    )

    Omega_df = pd.DataFrame(
        Omega, index=stocks, columns=stocks
    )

    M_df = pd.DataFrame(
        M, index=stocks, columns=stocks
    )

    Sigma_BL_df = pd.DataFrame(
        Sigma_BL, index=stocks, columns=stocks
    )

    # --------------------------------------------------
    # 15. Return all model outputs
    # --------------------------------------------------

    return {
        "Sigma": Sigma_df,
        "delta": delta,
        "tau": tau,
        "rf_monthly": rf_monthly,
        "Pi": Pi_series,
        "P": P,
        "Q_total": Q_total_series,
        "Q_excess": Q_excess_series,
        "Omega": Omega_df,
        "M": M_df,
        "Pi_BL_excess": Pi_BL_excess_series,
        "Pi_BL_total": Pi_BL_total_series,
        "Sigma_BL": Sigma_BL_df
    }

