"""
This script stores the analytical solution for the Heston model.

Author: Harsh Parikh
"""

from dataclasses import dataclass
import numpy as np
from numba import njit
from scipy.integrate import quad_vec

from models import Model


@njit
def heston_char_func(
    x: float,
    spot: float,
    v0: float,
    kappa: float,
    theta: float,
    eta: float,
    rho: float,
    lambda_: float,
    r: float,
    T: float,
) -> complex:
    """
    Characteristic function of log(S_T) under the Heston model.

    Args:
        x (float): Frequency at which to evaluate the characteristic function.
        spot (float): Current spot price of the asset.
        v0 (float): Initial variance.
        kappa (float): Mean-reversion rate.
        theta (float): Long-term mean of variance.
        eta (float): Volatility of volatility.
        rho (float): Correlation between the asset and volatility.
        lambda_ (float): Market price of volatility risk.
        r (float): Risk-free rate.
        T (float): Time to maturity.

    Returns:
        complex: Value of the characteristic function.
    """
    a = kappa * theta
    b = kappa + lambda_
    d = np.sqrt((eta * rho * x * 1j - b) ** 2 + (eta**2) * (1j * x + x**2))
    g = (b - rho * 1j * x * eta - d) / (b - rho * 1j * x * eta + d)

    part_1 = (
        np.exp(r * x * 1j * T)
        * (spot ** (1j * x))
        * (((1 - g * np.exp(-d * T)) / (1 - g)) ** (-2 * a / (eta**2)))
    )

    part_2 = np.exp(
        (a * T / (eta**2)) * (b - rho * eta * 1j * x - d)
        + (v0 / (eta**2))
        * (b - rho * eta * 1j * x - d)
        * ((1 - np.exp(-d * T)) / (1 - g * np.exp(-d * T)))
    )

    return part_1 * part_2


@njit
def heston_integrand(
    x: float,
    spot: float,
    strike: float,
    v0: float,
    kappa: float,
    theta: float,
    eta: float,
    rho: float,
    lambda_: float,
    r: float,
    T: float,
) -> float:
    """
    Integrand for the Heston call price integral.

    Args:
        x (float): Integration variable.
        spot (float): Current spot price of the asset.
        strike (float): Strike price.
        v0 (float): Initial variance.
        kappa (float): Mean-reversion rate.
        theta (float): Long-term mean of variance.
        eta (float): Volatility of volatility.
        rho (float): Correlation between the asset and volatility.
        lambda_ (float): Market price of volatility risk.
        r (float): Risk-free rate.
        T (float): Time to maturity.

    Returns:
        float: Real part of the integrand.
    """
    args = (spot, v0, kappa, theta, eta, rho, lambda_, r, T)
    numerator = np.exp(r * T) * heston_char_func(
        x - 1j, *args
    ) - strike * heston_char_func(x, *args)
    denominator = 1j * x * strike ** (1j * x)
    return np.real(numerator / denominator)


@dataclass
class HestonAnalytical(Model):
    """
    Analytical pricing for the Heston stochastic volatility model.

    Inherits from Model: spot, strike, sigma, r, T, M, N, eta, kappa, theta, rho.
    The inherited sigma is the initial spot volatility, so the initial variance is sigma**2.

    Attributes:
        lambda_ (float): Market price of volatility risk.
    """

    lambda_: float

    @property
    def v0(self) -> float:
        """
        Initial variance, derived from the initial spot volatility.

        Returns:
            float: Initial variance.
        """
        return self.sigma**2

    def call_price(self) -> float:
        """
        Price a European call option under the Heston model at the model's strike.

        Returns:
            float: Call option price.
        """
        args = (
            self.spot,
            self.strike,
            self.v0,
            self.kappa,
            self.theta,
            self.eta,
            self.rho,
            self.lambda_,
            self.r,
            self.T,
        )
        heston_integral, _ = quad_vec(lambda x: heston_integrand(x, *args), 0, np.inf)
        return (
            0.5 * (self.spot - self.strike * np.exp(-self.r * self.T))
            + (1 / np.pi) * heston_integral
        )


if __name__ == "__main__":
    # Test value (should be around 20.931)
    # sigma is the initial spot volatility, so v0 = 0.3 means sigma = sqrt(0.3).
    # M and N are required by Model but unused by the analytical pricer.
    model = HestonAnalytical(
        spot=100,
        strike=100,
        sigma=np.sqrt(0.010201),
        r=0.0319,
        T=1,
        M=10000,
        N=100,
        eta=0.61,
        kappa=6.21,
        theta=0.019,
        rho=-0.70,
        lambda_=0,
    )
    print(model.call_price())
