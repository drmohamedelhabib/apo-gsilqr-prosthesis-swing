"""Linearization and integral-LQR design.

Error state of the integral LQR: x = [q - q_r, dq - dq_r, z], with z the integral of q - q_r.
The control law is u = tau_ff - K x, where K = R^-1 B' P solves the continuous algebraic
Riccati equation of the augmented linearized model.
"""
import numpy as np
from scipy.linalg import solve_continuous_are

from .model import Model


def linearize(model: Model, q0, dq0, tau0, eps=1e-6):
    """Joint-space linearization ddq = f(q, dq, tau) at (q0, dq0, tau0); returns A (4x4), B (4x2)."""
    x0 = np.concatenate([np.ravel(q0), np.ravel(dq0)])
    u0 = np.ravel(tau0)

    def f(x, u):
        return model.accel_joint(x[0:2, None], x[2:4, None], u[:, None])[:, 0]

    Jx = np.zeros((2, 4))
    Ju = np.zeros((2, 2))
    for i in range(4):
        d = np.zeros(4)
        d[i] = eps
        Jx[:, i] = (f(x0 + d, u0) - f(x0 - d, u0)) / (2 * eps)
    for i in range(2):
        d = np.zeros(2)
        d[i] = eps
        Ju[:, i] = (f(x0, u0 + d) - f(x0, u0 - d)) / (2 * eps)
    A = np.zeros((4, 4))
    A[0:2, 2:4] = np.eye(2)
    A[2:4, :] = Jx
    B = np.zeros((4, 2))
    B[2:4, :] = Ju
    return A, B


def augment(A, B):
    """Augment with the integral of the position error."""
    Aa = np.zeros((6, 6))
    Aa[0:4, 0:4] = A
    Aa[4:6, 0:2] = np.eye(2)
    Ba = np.zeros((6, 2))
    Ba[0:4, :] = B
    return Aa, Ba


def ilqr_gain(Aa, Ba, qdiag, rdiag):
    """Integral-LQR gain K (2x6) for Q = diag(qdiag) (or a full 6x6 matrix) and R = diag(rdiag)."""
    Q = np.diag(qdiag) if np.ndim(qdiag) == 1 else np.asarray(qdiag)
    R = np.diag(rdiag)
    P = solve_continuous_are(Aa, Ba, Q, R)
    return np.linalg.solve(R, Ba.T @ P)


def weights_from_log(theta):
    """theta = log10 [q_pos_hip, q_pos_knee, q_vel_hip, q_vel_knee, q_int_hip, q_int_knee, r_knee]."""
    th = np.asarray(theta, dtype=float)
    q = 10.0 ** th[[0, 1, 2, 3, 4, 5]]
    qdiag = np.array([q[0], q[1], q[2], q[3], q[4], q[5]])
    rdiag = np.array([1.0, 10.0 ** th[6]])
    return qdiag, rdiag
