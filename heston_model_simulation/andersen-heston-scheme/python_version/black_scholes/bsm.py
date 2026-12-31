"""
The script is used to calculate the analytical formula for the Black-Scholes
option pricing model.
"""

from dataclasses import dataclass
import numpy as np
from scipy.stats import norm

from models import Model


@dataclass
class BlackScholes(Model):
    """
    The analytical Black-Scholes model for European options. Only spot, strike,
    sigma, r and T are used. sigma is the volatility of the underlying itself,
    not the initial volatility of a stochastic volatility model.
    """

    def price(self) -> tuple[float, float]:
        """
        Calculates the prices of a European call and put option.

        Returns : The pair (call price, put price).
        """
        sigma_sqrt_T = self.sigma * np.sqrt(self.T)
        d1 = (
            np.log(self.spot / self.strike) + (self.r + 0.5 * self.sigma**2) * self.T
        ) / sigma_sqrt_T
        d2 = d1 - sigma_sqrt_T
        discount = np.exp(-self.r * self.T)

        call = self.spot * norm.cdf(d1) - self.strike * discount * norm.cdf(d2)
        put = self.strike * discount * norm.cdf(-d2) - self.spot * norm.cdf(-d1)

        return call, put
