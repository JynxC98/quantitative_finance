"""
This script simulates the Heston's stochastic volatility model using Euler's
discretization scheme. The scheme is used to price European option contracts.

Author: Harsh Parikh
"""

from dataclasses import dataclass
import numpy as np
from numba import jit

from ..models import Model


class EulerSimulation(Model):
    """
    This class is used to simulate the Heston model using Euler's
    discretization scheme. The parameter details can be refferred from
    `Model` class.
    """

    super().__init__(Model)
