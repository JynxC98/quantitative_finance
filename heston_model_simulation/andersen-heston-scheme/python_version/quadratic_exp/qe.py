"""
This script simulates the quadratic exponential scheme by Andersen for Heston
model. More details on the same can be found here:
https://www.ressources-actuarielles.net/EXT/ISFA/1226.nsf/0/1826b88b152e65a7c12574b000347c74/$FILE/LeifAndersenHeston.pdf

Author: Harsh Parikh
"""

from dataclasses import dataclass
from typing import Literal
import numpy as np
from numba import njit

from models import Model


@njit(cache=True)
def _simulate_quadratic_exp(
    spot, strike, sigma, r, T, M, N, eta, kappa, theta, rho, seed
):
    """
    The main function to simulate the quadratic exponential scheme. The input
    parameter description can be referred from the `models.py` file.
    """
    # Calculating the time-step
    dt = T / N


@dataclass
class QuadraticExponential(Model):
    """
    The main class to simulate the Heston Model using the Quadratic Exponential
    scheme. The additional parameter is as follows:

    domain_switch   : The threshold at which the regeime change is applied.
    """

    domain_switch: float = 2.0  # Default value from the paper

    def __post_init__(self) -> None:
        if type(self.domain_switch) not in (int, float):
            raise ValueError(
                "The varible `domain_switch` should be either int or float."
            )
