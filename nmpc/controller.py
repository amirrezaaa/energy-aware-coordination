"""Tracking NMPC for one vehicle with the kinematic bicycle model.

State [x, y, heading, speed, steering angle], input [acceleration, steering rate].
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from coordination.parameters import A_MAX, A_MIN, V_MAX


@dataclass
class Settings:
    dt: float = 0.1
    horizon: int = 30
    wheelbase: float = 2.0
    max_steering: float = np.deg2rad(50)
    max_steering_rate: float = 0.8
    max_lateral_acceleration: float = 6.0
    # weights on the state error, the terminal error, the input and the input change
    Q: tuple = (50, 50, 10, 2000, 1)
    Q_final: tuple = (70, 70, 30, 6000, 0)
    R: tuple = (0.5, 0.1)
    S: tuple = (10, 10)


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def step(x, u, cfg):
    px, py, psi, v, delta = x
    return np.array([px + cfg.dt * v * np.cos(psi), py + cfg.dt * v * np.sin(psi),
                     psi + cfg.dt * v * np.tan(delta) / cfg.wheelbase, v + cfg.dt * u[0], delta + cfg.dt * u[1]])


def rollout(x0, U, cfg):
    """Predicted states and their derivatives with respect to the stacked inputs."""
    H, h = len(U), cfg.dt
    X = np.empty((H + 1, 5))
    D = np.zeros((H + 1, 5, 2 * H))
    X[0] = x0
    for k in range(H):
        X[k + 1] = step(X[k], U[k], cfg)
        psi, v, delta = X[k, 2:]
        A = np.eye(5)
        A[0, 2], A[0, 3] = -h * v * np.sin(psi), h * np.cos(psi)
        A[1, 2], A[1, 3] = h * v * np.cos(psi), h * np.sin(psi)
        A[2, 3], A[2, 4] = h * np.tan(delta) / cfg.wheelbase, h * v / cfg.wheelbase / np.cos(delta) ** 2
        D[k + 1] = A @ D[k]
        D[k + 1, 3, 2 * k] += h
        D[k + 1, 4, 2 * k + 1] += h
    return X, D


class _Problem:
    """Cost, constraints and gradients. SLSQP asks for them separately, so the last one is kept."""

    def __init__(self, x0, reference, last_input, cfg):
        self.x0, self.reference, self.last_input, self.cfg = x0, reference, last_input, cfg
        self.z = None

    def _evaluate(self, z):
        if self.z is not None and np.array_equal(z, self.z):
            return
        cfg = self.cfg
        U = z.reshape(-1, 2)
        X, D = rollout(self.x0, U, cfg)
        error = X - self.reference
        error[:, 2] = wrap(error[:, 2])
        dU = np.diff(np.vstack([self.last_input, U]), axis=0)
        Q, Qf, R, S = (np.array(w, dtype=float) for w in (cfg.Q, cfg.Q_final, cfg.R, cfg.S))

        cost = np.sum(error[:-1] ** 2 * Q) + np.sum(error[-1] ** 2 * Qf) + np.sum(U ** 2 * R) + np.sum(dU ** 2 * S)
        grad = np.einsum("ki,kij->j", 2 * error[:-1] * Q, D[:-1]) + 2 * (error[-1] * Qf) @ D[-1]
        input_grad = 2 * U * R + 2 * dU * S
        input_grad[:-1] -= 2 * dU[1:] * S
        grad += input_grad.ravel()

        v, delta, dv, dd = X[1:, 3], X[1:, 4], D[1:, 3], D[1:, 4]
        lateral = v ** 2 * np.tan(delta) / cfg.wheelbase
        dlateral = ((2 * v * np.tan(delta) / cfg.wheelbase)[:, None] * dv
                    + (v ** 2 / cfg.wheelbase / np.cos(delta) ** 2)[:, None] * dd)
        self.margins = np.concatenate([
            v, V_MAX - v, delta + cfg.max_steering, cfg.max_steering - delta,
            cfg.max_lateral_acceleration - lateral, cfg.max_lateral_acceleration + lateral])
        self.margin_jacobian = np.vstack([dv, -dv, dd, -dd, -dlateral, dlateral])
        self.cost, self.gradient = float(cost), grad
        self.z = z.copy()

    def objective(self, z):
        self._evaluate(z)
        return self.cost, self.gradient

    def constraints(self, z):
        self._evaluate(z)
        return self.margins

    def jacobian(self, z):
        self._evaluate(z)
        return self.margin_jacobian


def solve(x0, reference, last_solution, last_input, cfg):
    """Optimal input sequence, warm-started with the shifted previous solution."""
    H = cfg.horizon
    guess = np.zeros((H, 2)) if last_solution is None else np.vstack([last_solution[1:], np.zeros(2)])
    problem = _Problem(x0, reference, last_input, cfg)
    res = minimize(problem.objective, guess.ravel(), jac=True, method="SLSQP",
                   bounds=[(A_MIN, A_MAX), (-cfg.max_steering_rate, cfg.max_steering_rate)] * H,
                   constraints={"type": "ineq", "fun": problem.constraints, "jac": problem.jacobian},
                   options={"maxiter": 200, "ftol": 1e-3})
    if np.all(np.isfinite(res.x)) and np.min(problem.constraints(res.x)) >= -1e-6:
        return res.x.reshape(H, 2)

    # Otherwise take the best feasible of: previous plan, braking to a stop, no input.
    braking, x = np.zeros((H, 2)), np.array(x0)
    for k in range(H):
        braking[k, 0] = max(A_MIN, -max(x[3], 0.0) / cfg.dt)
        x = step(x, braking[k], cfg)
    candidates = [U for U in (guess, braking, np.zeros((H, 2)))
                  if np.min(problem.constraints(U.ravel())) >= -1e-6]
    if not candidates:
        raise RuntimeError("NMPC infeasible")
    return min(candidates, key=lambda U: problem.objective(U.ravel())[0])
