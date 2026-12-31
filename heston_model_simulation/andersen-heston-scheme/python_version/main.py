"""
The main file to execute the scripts for comparision.

Author: Harsh Parikh
"""

import time

import numpy as np
import pandas as pd

from euler import EulerSimulation
from quadratic_exp import QuadraticExponential


def main():
    """
    This script is used to evaluate the Euler Scheme and QE scheme. The parameters
    of this paper are taken from Broadie-Kaya scheme.
    """

    num_paths = np.array([10_000, 40_000, 160_000, 640_000, 2_560_000])

    # Time steps grow with the square root of the number of paths
    # num_steps = np.sqrt(num_paths).astype(np.int64)
    num_steps = 512 * np.ones(num_paths.size)

    # The following parameters are taken from BK paper
    spot = 100.0
    strike = 100.0
    v0 = 0.010201
    kappa = 6.21
    theta = 0.019
    eta = 0.61
    rho = -0.7
    r = 0.0319
    T = 1.0

    true_price = 6.8061  # BK paper reference value for the European call

    # The models take volatility, not variance, so convert v0 to sigma
    sigma = np.sqrt(v0)

    common = dict(
        spot=spot,
        strike=strike,
        sigma=sigma,
        r=r,
        T=T,
        eta=eta,
        kappa=kappa,
        theta=theta,
        rho=rho,
    )

    # Warm-up call so Numba compilation is not counted in the timings
    EulerSimulation(M=5, N=5, var_adjustment="truncation", **common).simulate()
    QuadraticExponential(M=5, N=5, threshold=1.5, **common).simulate()

    euler_rows, qe_rows = [], []
    for M, N in zip(num_paths, num_steps):
        print(f"Currently on path {M}")
        M, N = int(M), int(N)

        start = time.perf_counter()
        euler_call, euler_se, _, _ = EulerSimulation(
            M=M, N=N, var_adjustment="truncation", **common
        ).simulate()
        euler_time = time.perf_counter() - start

        start = time.perf_counter()
        qe_call, qe_se, _, _ = QuadraticExponential(
            M=M, N=N, threshold=1.5, **common
        ).simulate()
        qe_time = time.perf_counter() - start

        euler_rows.append(
            {
                "Num Simulations": M,
                "Num Time Steps": N,
                "Model Price": euler_call,
                "Abs Difference (True - Model)": np.abs(true_price - euler_call),
                "Std Error": euler_se,
                "Computing time": euler_time,
            }
        )
        qe_rows.append(
            {
                "Num Simulations": M,
                "Num Time Steps": N,
                "Model Price": qe_call,
                "Abs Difference (True - Model)": np.abs(true_price - qe_call),
                "Std Error": qe_se,
                "Computing time": qe_time,
            }
        )

    euler_df = pd.DataFrame(euler_rows)
    qe_df = pd.DataFrame(qe_rows)

    fmt = lambda x: f"{x:.4f}"

    print(f"Reference call price: {true_price}\n")
    print("Euler Scheme")
    print(euler_df.to_string(index=False, float_format=fmt))
    print("\nQuadratic Exponential (QE) Scheme")
    print(qe_df.to_string(index=False, float_format=fmt))

    euler_df.insert(0, "Scheme", "Euler")
    qe_df.insert(0, "Scheme", "QE")
    pd.concat([euler_df, qe_df]).to_csv("comparison_results.csv", index=False)


if __name__ == "__main__":
    main()
