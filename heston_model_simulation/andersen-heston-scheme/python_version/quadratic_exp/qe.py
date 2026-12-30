"""
This script simulates the quadratic exponential scheme by Andersen for Heston
model. More details on the same can be found here:
https://www.ressources-actuarielles.net/EXT/ISFA/1226.nsf/0/1826b88b152e65a7c12574b000347c74/$FILE/LeifAndersenHeston.pdf

Author: Harsh Parikh
"""

from dataclasses import dataclass
import numpy as np
from numba import njit

from models import Model


@njit(cache=True)
def _phi_inverse(U, p, beta):
    """
    Inverse CDF of the exponential branch of the QE scheme.

    Maps a uniform draw U to the next variance value. With probability p the
    variance is zero. Otherwise it follows an exponential distribution with
    rate beta.

    Parameters
    ----------
    U       : Uniform random variable on [0, 1).

    p       : Probability mass at zero, p = (psi - 1) / (psi + 1).

    beta    : Rate of the exponential tail, beta = (1 - p) / m.


    Returns
    -------
    float
        The next variance value.
    """
    if U <= p:
        return 0.0

    return np.log((1.0 - p) / (1.0 - U)) / beta


@njit(cache=True)
def _calculate_variance_step(m, s_sq, threshold):
    """
    Draws the next variance value v_{t+dt} from the QE scheme.

    Uses the quadratic branch when psi = s_sq / m**2 is at most the threshold,
    and the exponential branch otherwise.

    Parameters
    ----------
    m       : Conditional mean of the variance, E[v_{t+dt} | v_t].

    s_sq    : Conditional variance of the variance, Var[v_{t+dt} | v_t].

    threshold: Switching level psi_c, between 1 and 2.

    Returns
    -------
    The next variance value v_{t+dt}.
    """
    # With no variance noise, the variance equals its conditional mean
    if np.isclose(s_sq, 0.0):
        return m

    phi = s_sq / m**2

    if phi <= threshold:
        inv_phi = 2.0 / phi
        b_sq = inv_phi - 1.0 + np.sqrt(inv_phi) * np.sqrt(inv_phi - 1.0)
        a = m / (1.0 + b_sq)
        Z_v = np.random.standard_normal()
        return a * (np.sqrt(b_sq) + Z_v) ** 2

    p = (phi - 1.0) / (phi + 1.0)
    beta = (1.0 - p) / m
    U = np.random.uniform(0.0, 1.0)
    return _phi_inverse(U, p, beta)


@njit(cache=True)
def _calculate_log_spot(spot, dt, kappa, theta, rho, var):
    """
    Calculates the next spot value X_{t+dt} for the QE scheme incorporating
    the martingale adjustment.
    """


@njit(cache=True)
def _simulate_quadratic_exp(
    spot, strike, sigma, r, T, M, N, eta, kappa, theta, rho, threshold, seed
):
    """
    The main function to simulate the quadratic exponential scheme. The input
    parameter description can be referred from the `models.py` file.
    """
    # Calculating the time-step
    dt = T / N

    # Setting up the terminal grid
    spot_prices = np.zeros(size=M)

    # Precomputing constant
    exp_kappa = np.exp(-kappa * dt)

    for i in range(M):
        curr_spot = spot
        curr_var = sigma**2
        prev_var = sigma**2
        for _ in range(N):

            # Calculating m
            m = theta + (curr_var - theta) * exp_kappa

            # Calculating sˆ2
            s_sq = (curr_var * eta**2 * exp_kappa / kappa) * (1 - exp_kappa) + (
                theta * eta**2 / 2 * kappa
            ) * (1 - exp_kappa) ** 2

            # Estimating variance
            var = _calculate_variance_step(m, s_sq, threshold)


@dataclass
class QuadraticExponential(Model):
    """
    The main class to simulate the Heston Model using the Quadratic Exponential
    scheme. The additional parameter is as follows:

    domain_switch   : The threshold at which the regeime change is applied.
    """

    threshold: float = 1.5  # Default value from the paper

    def __post_init__(self) -> None:
        if type(self.threshold) not in (int, float):
            raise ValueError("The varible `threshold` should be either int or float.")
        if not (self.threshold >= 1 and self.threshold <= 2):
            raise ValueError("The critical value should be between 1 and 2")
