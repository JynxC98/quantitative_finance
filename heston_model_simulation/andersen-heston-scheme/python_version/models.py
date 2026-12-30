"""
This script stores the parent class for all the simulation models.

Author: Harsh Parikh
"""

from dataclasses import dataclass


@dataclass
class Model:
    """
    The class represents the overall structure of the individual simulation models.
    The parameter description is as follows:

    spot    : The current spot price of the asset
    strike  : The pre-determined strike price of the asset
    sigma   : The volatility of the underlying
    r       : The risk-free rate
    T       : The time to maturity
    M       : The number of monte-carlo paths
    N       : The number of time steps
    eta     : Volatility of volatility
    kappa   : The mean-reversion rate
    theta   : The long term mean
    rho     : The correlation between the asset and volatility
    """

    spot: float
    strike: float
    sigma: float  # The value must be squared for the initial variance process.
    r: float
    T: float
    M: int
    N: int
    eta: float
    kappa: float
    theta: float
    rho: float
