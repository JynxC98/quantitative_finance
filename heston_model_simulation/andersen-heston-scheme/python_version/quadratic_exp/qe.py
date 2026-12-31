"""
This script simulates the quadratic exponential scheme by Andersen for Heston
model. More details on the same can be found here:
https://www.ressources-actuarielles.net/EXT/ISFA/1226.nsf/0/1826b88b152e65a7c12574b000347c74/$FILE/LeifAndersenHeston.pdf

Author: Harsh Parikh
"""

from typing import Tuple
from dataclasses import dataclass
import numpy as np
from numba import njit, types
from numba.typed import Dict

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
def _calculate_log_spot(
    log_spot, r, dt, kappa, eta, rho, curr_var, next_var, m, s_sq, threshold
):
    """
    Computes the next log-spot ln S_{t+dt} using the QE log-spot update with
    the martingale correction K0.

    log_spot  : Current log-spot, ln S_t.
    r         : Risk-free rate.
    dt        : Time step.
    kappa     : Mean-reversion rate.
    eta       : Volatility of volatility.
    rho       : Correlation between spot and variance.
    curr_var  : Current variance, v_t.
    next_var  : Next variance, v_{t+dt}, from the variance step.
    m         : Conditional mean of the variance.
    s_sq      : Conditional variance of the variance.
    threshold : Switching level psi_c.

    Returns   : The next log-spot ln S_{t+dt}.
    """
    gamma1 = 0.5
    gamma2 = 0.5

    # Computing the constants
    K1 = gamma1 * dt * (kappa * rho / eta - 0.5) - rho / eta
    K2 = gamma2 * dt * (kappa * rho / eta - 0.5) + rho / eta
    K3 = gamma1 * dt * (1 - rho**2)
    K4 = gamma2 * dt * (1 - rho**2)

    A = K2 + 0.5 * K4

    # Calculating phi
    phi = s_sq / m**2

    # Calculating -ln(M) based on the threshold
    if phi <= threshold:
        inv_phi = 2.0 / phi
        b_sq = inv_phi - 1.0 + np.sqrt(inv_phi) * np.sqrt(inv_phi - 1.0)
        a = m / (1.0 + b_sq)
        ln_M = A * a * b_sq / (1.0 - 2.0 * A * a) - 0.5 * np.log(1.0 - 2.0 * A * a)
        K0 = -ln_M - (K1 + 0.5 * K3) * curr_var

    else:
        p = (phi - 1.0) / (phi + 1.0)
        beta = (1.0 - p) / m
        M_exp = p + (1.0 - p) * beta / (beta - A)
        K0 = -np.log(M_exp) - (K1 + 0.5 * K3) * curr_var

    Z = np.random.standard_normal()

    next_log_spot = (
        log_spot
        + r * dt
        + K0
        + K1 * curr_var
        + K2 * next_var
        + np.sqrt(K3 * curr_var + K4 * next_var) * Z
    )

    return next_log_spot


@njit(cache=True)
def _simulate_quadratic_exp(
    spot, strike, sigma, r, T, M, N, eta, kappa, theta, rho, threshold, seed
):
    """
    The main function to simulate the quadratic exponential scheme. The input
    parameter description can be referred from the `models.py` file.

    Returns   : call price, call standard error, put price, put standard error.
    """
    if seed >= 0:
        np.random.seed(seed)

    # Calculating the time-step
    dt = T / N

    # Setting up the terminal grid
    spot_prices = np.zeros(M)

    # Precomputing constant
    exp_kappa = np.exp(-kappa * dt)

    for i in range(M):
        log_spot = np.log(spot)
        curr_var = sigma**2
        for _ in range(N):

            # Calculating m
            m = theta + (curr_var - theta) * exp_kappa

            # Calculating s^2
            s_sq = (curr_var * eta**2 * exp_kappa / kappa) * (1 - exp_kappa) + (
                theta * eta**2 / (2 * kappa)
            ) * (1 - exp_kappa) ** 2

            # Estimating variance
            next_var = _calculate_variance_step(m, s_sq, threshold)

            # Updating the log-spot
            log_spot = _calculate_log_spot(
                log_spot, r, dt, kappa, eta, rho, curr_var, next_var, m, s_sq, threshold
            )

            # Moving to the next time step
            curr_var = next_var

        spot_prices[i] = np.exp(log_spot)

    disc = np.exp(-r * T)

    call_payoffs = np.maximum(spot_prices - strike, 0.0)
    put_payoffs = np.maximum(strike - spot_prices, 0.0)

    call_price = disc * np.mean(call_payoffs)
    put_price = disc * np.mean(put_payoffs)

    std_err_call = disc * np.std(call_payoffs) / np.sqrt(M)
    std_err_put = disc * np.std(put_payoffs) / np.sqrt(M)

    return call_price, std_err_call, put_price, std_err_put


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

    def simulate(self, seed=64):
        """
        The main function for simulation.
        """
        return _simulate_quadratic_exp(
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
            self.threshold,
            seed,
        )


if __name__ == "__main__":

    call_price, call_se, put_price, put_se = QuadraticExponential(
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
    ).simulate()

    print(f"Call price: {call_price:.4f} (std. err. {call_se:.4f})")
    print(f"Put price:  {put_price:.4f} (std. err. {put_se:.4f})")
