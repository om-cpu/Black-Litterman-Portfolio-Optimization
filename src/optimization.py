
import numpy as np
import pandas as pd
import cvxpy as cp


def _prepare_inputs(bl_results):
    """
    Extract and validate Black-Litterman posterior inputs.
    """

    required_keys = ["Pi_BL_total", "Sigma_BL"]

    for key in required_keys:
        if key not in bl_results:
            raise KeyError(f"Missing '{key}' in Black-Litterman results.")

    mu = bl_results["Pi_BL_total"]
    sigma = bl_results["Sigma_BL"]

    # Preserve asset labels
    if isinstance(mu, pd.Series):
        stocks = mu.index.tolist()
        mu = mu.to_numpy(dtype=float)
    else:
        mu = np.asarray(mu, dtype=float).reshape(-1)
        stocks = [f"Asset_{i}" for i in range(len(mu))]

    if isinstance(sigma, pd.DataFrame):
        sigma = sigma.to_numpy(dtype=float)
    else:
        sigma = np.asarray(sigma, dtype=float)

    n = len(mu)

    if sigma.shape != (n, n):
        raise ValueError("Covariance matrix dimensions do not match returns.")

    if not np.isfinite(mu).all() or not np.isfinite(sigma).all():
        raise ValueError("Inputs contain non-finite values.")

    if not np.allclose(sigma, sigma.T, atol=1e-8):
        raise ValueError("Covariance matrix must be symmetric.")

    if np.linalg.eigvalsh(sigma).min() < -1e-10:
        raise ValueError("Covariance matrix must be positive semidefinite.")

    return mu, sigma, stocks


def _portfolio_results(weights, mu, sigma, stocks, status):
    """
    Calculate portfolio-level expected return and risk.
    """

    portfolio_return = float(mu @ weights)

    portfolio_variance = float(
        weights.T @ sigma @ weights
    )

    # Protect against tiny negative floating-point values
    portfolio_variance = max(portfolio_variance, 0.0)

    portfolio_risk = np.sqrt(portfolio_variance)

    annual_return = (1 + portfolio_return) ** 12 - 1
    annual_risk = portfolio_risk * np.sqrt(12)

    weights_series = pd.Series(
        weights,
        index=stocks,
        name="Portfolio Weight"
    )

    return {
        "status": status,
        "weights": weights_series,
        "expected_monthly_return": portfolio_return,
        "expected_annual_return": annual_return,
        "monthly_risk": portfolio_risk,
        "annualized_risk": annual_risk,
        "portfolio_variance": portfolio_variance
    }


def optimize_target_return(
    bl_results,
    target_annual_return=0.18,
    long_only=False,
    lower_bound=None,
    upper_bound=None
):
    """
    Minimize portfolio variance for a specified annual
    total-return target.

    Parameters
    ----------
    bl_results : dict
        Output dictionary from black_litterman_model().

    target_annual_return : float
        Annual effective total-return target.
        Default = 18%.

    long_only : bool
        If True, short selling is prohibited.

    lower_bound : float or None
        Optional minimum weight per asset.

    upper_bound : float or None
        Optional maximum weight per asset.

    Returns
    -------
    dict
        Optimized portfolio weights and performance metrics.
    """

    mu, sigma, stocks = _prepare_inputs(bl_results)
    n = len(mu)

    if not np.isfinite(target_annual_return) or target_annual_return <= -1:
        raise ValueError("Invalid annual target return.")

    if lower_bound is not None and not np.isfinite(lower_bound):
        raise ValueError("Lower bound must be finite.")

    if upper_bound is not None and not np.isfinite(upper_bound):
        raise ValueError("Upper bound must be finite.")

    if lower_bound is not None and upper_bound is not None:
        if lower_bound > upper_bound:
            raise ValueError("Lower bound cannot exceed upper bound.")

    if long_only and lower_bound is not None and lower_bound < 0:
        raise ValueError("Long-only lower bound cannot be negative.")

    if lower_bound is not None and n * lower_bound > 1 + 1e-10:
        raise ValueError("Lower bound constraints are infeasible.")

    if upper_bound is not None and n * upper_bound < 1 - 1e-10:
        raise ValueError("Upper bound constraints are infeasible.")

    # Convert annual effective target to monthly effective target
    target_monthly_return = (
        (1 + target_annual_return) ** (1 / 12) - 1
    )

    # Decision variable
    w = cp.Variable(n)

    # Objective: Minimize portfolio variance
    objective = cp.Minimize(
        cp.quad_form(w, sigma)
    )

    # Fully invested portfolio and target return
    constraints = [
        cp.sum(w) == 1,
        mu @ w == target_monthly_return
    ]

    if long_only:
        constraints.append(w >= 0)

    if lower_bound is not None:
        constraints.append(w >= lower_bound)

    if upper_bound is not None:
        constraints.append(w <= upper_bound)

    problem = cp.Problem(objective, constraints)
    problem.solve()

    if problem.status not in ["optimal", "optimal_inaccurate"]:
        return {
            "status": problem.status,
            "weights": None,
            "expected_monthly_return": None,
            "expected_annual_return": None,
            "monthly_risk": None,
            "annualized_risk": None,
            "portfolio_variance": None
        }

    return _portfolio_results(
        w.value,
        mu,
        sigma,
        stocks,
        problem.status
    )


def optimize_minimum_variance(bl_results, long_only=False):
    """
    Find the global minimum variance portfolio.

    No target-return constraint is imposed.
    """

    mu, sigma, stocks = _prepare_inputs(bl_results)
    n = len(mu)

    w = cp.Variable(n)

    objective = cp.Minimize(
        cp.quad_form(w, sigma)
    )

    constraints = [
        cp.sum(w) == 1
    ]

    if long_only:
        constraints.append(w >= 0)

    problem = cp.Problem(objective, constraints)
    problem.solve()

    if problem.status not in ["optimal", "optimal_inaccurate"]:
        return {
            "status": problem.status,
            "weights": None,
            "expected_monthly_return": None,
            "expected_annual_return": None,
            "monthly_risk": None,
            "annualized_risk": None,
            "portfolio_variance": None
        }

    return _portfolio_results(
        w.value,
        mu,
        sigma,
        stocks,
        problem.status
    )


def optimize_max_return_with_bounds(
    bl_results,
    lower_bound=0.05,
    upper_bound=0.20
):
    """
    Maximize expected portfolio return subject to
    minimum and maximum asset-weight constraints.

    Example:
        Every asset must have a weight between 5% and 20%.
    """

    mu, sigma, stocks = _prepare_inputs(bl_results)
    n = len(mu)

    if not np.isfinite(lower_bound) or not np.isfinite(upper_bound):
        raise ValueError("Weight bounds must be finite.")

    if lower_bound < 0 or lower_bound > upper_bound:
        raise ValueError("Invalid weight bounds.")

    if n * lower_bound > 1 + 1e-10:
        raise ValueError("Lower bound constraints are infeasible.")

    if n * upper_bound < 1 - 1e-10:
        raise ValueError("Upper bound constraints are infeasible.")

    w = cp.Variable(n)

    # Objective: Maximize expected portfolio return
    objective = cp.Maximize(
        mu @ w
    )

    constraints = [
        cp.sum(w) == 1,
        w >= lower_bound,
        w <= upper_bound
    ]

    problem = cp.Problem(objective, constraints)
    problem.solve()

    if problem.status not in ["optimal", "optimal_inaccurate"]:
        return {
            "status": problem.status,
            "weights": None,
            "expected_monthly_return": None,
            "expected_annual_return": None,
            "monthly_risk": None,
            "annualized_risk": None,
            "portfolio_variance": None
        }

    return _portfolio_results(
        w.value,
        mu,
        sigma,
        stocks,
        problem.status
    )

