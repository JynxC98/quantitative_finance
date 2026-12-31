"""
This script simulates the Heston's stochastic volatility model using Euler's
discretization scheme. The scheme is used to price European option contracts.

Author: Harsh Parikh
"""

from dataclasses import dataclass
from typing import Literal
import numpy as np
from numba import njit

from models import Model


@njit(cache=True)
def _simulate_euler_scheme(
    spot, strike, sigma, r, T, M, N, eta, kappa, theta, rho, var_adjustment, seed
) -> tuple[float, float]:
    """
    The function is used to simulate the Heston model using Euler's discretization.
    The keyword arguments as same as that of `Model`.
    """
    if seed >= 0:
        np.random.seed(seed)

    # Initializing the time-step
    dt = T / N
    sqrt_dt = np.sqrt(dt)

    spot_terminal = np.zeros(M)  # Initializing the terminal value grid

    for i in range(M):
        spot_curr = spot
        var_curr = sigma**2  # Given that the input is volatility, it must be squared

        for _ in range(N):
            Z1 = np.random.standard_normal()
            Z2 = np.random.standard_normal()

            dZ1 = Z1 * sqrt_dt  # Brownian increment for the asset
            dZ2 = (
                rho * Z1 + np.sqrt(1 - rho**2) * Z2
            ) * sqrt_dt  # Correlated increment

            spot_curr = spot_curr * (1 + r * dt + np.sqrt(var_curr) * dZ1)
            var_curr = (
                var_curr
                + kappa * (theta - var_curr) * dt
                + eta * np.sqrt(var_curr) * dZ2
            )

            # Correction term: var_curr stays non-negative, so the next sqrt is safe
            if var_adjustment == "reflection":
                var_curr = np.abs(var_curr)
            else:
                var_curr = np.maximum(var_curr, 0.0)

        spot_terminal[i] = spot_curr

    # Calculating the call and put option values
    call_payoffs = np.maximum(spot_terminal - strike, 0.0)
    put_payoffs = np.maximum(strike - spot_terminal, 0.0)

    call_se = np.std(call_payoffs) / np.sqrt(M)
    put_se = np.std(put_payoffs) / np.sqrt(M)

    call_price = np.exp(-r * T) * np.mean(call_payoffs)
    put_price = np.exp(-r * T) * np.mean(put_payoffs)

    return call_price, call_se, put_price, put_se


@dataclass
class EulerSimulation(Model):
    """
    Simulates the Heston model with an Euler discretization.

    var_adjustment controls how negative variance is handled:
      - "truncation": variance is floored at zero after each step
      - "reflection": variance is replaced by its absolute value after each step
    """

    var_adjustment: Literal["truncation", "reflection"] = "truncation"

    def __post_init__(self) -> None:
        if self.var_adjustment not in ("truncation", "reflection"):
            raise ValueError(
                f"var_adjustment must be 'truncation' or 'reflection', "
                f"got {self.var_adjustment!r}"
            )

    def simulate(self, seed: int = 64) -> tuple[float, float]:
        """
        Return the call and put option prices.
        """
        return _simulate_euler_scheme(
            self.spot,
            self.strike,
            self.sigma,
            self.r,
            self.T,
            self.M,
            self.N,
            self.eta,
            self.kappa,
            self.theta,
            self.rho,
            self.var_adjustment,
            seed,
        )


if __name__ == "__main__":

    call_price, call_se, put_price, put_se = EulerSimulation(
        spot=100.0,
        strike=100.0,
        sigma=0.2,  # initial volatility, so v0 = 0.04
        r=0.05,
        T=1.0,
        M=100_000,  # number of paths
        N=252,  # time steps
        eta=0.5,  # vol of vol
        kappa=2.0,  # mean-reversion speed
        theta=0.04,  # long-run variance
        rho=-0.7,  # spot/vol correlation
        var_adjustment="reflection",  # or "truncation" (default)
    ).simulate()

    print(f"The call price is {call_price} and put price is {put_price}.")
