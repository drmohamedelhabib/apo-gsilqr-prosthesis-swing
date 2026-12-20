"""Sensor models sampled at the controller rate.

Joint encoders: additive white noise followed by quantization (absolute encoders).
Joint velocities: backward difference of the encoder angles, then a second-order Butterworth
low-pass filter (bilinear transform), as typically done on embedded prosthesis controllers.
Pylon load cell: ground-reaction force (normal and tangential) with additive white noise.
"""
import numpy as np
from scipy.signal import butter


class Sensors:
    def __init__(self, n, dt=1e-3, bits=14, enc_noise=np.radians(0.01), f_cut=40.0,
                 load_noise=2.0, rng=None):
        self.n = n
        self.dt = dt
        self.res = 2 * np.pi / 2 ** bits
        self.enc_noise = enc_noise
        self.load_noise = load_noise
        self.rng = np.random.default_rng() if rng is None else rng
        b, a = butter(2, f_cut, fs=1.0 / dt)
        self.b, self.a = b, a
        self.z = np.zeros((2, 2, n))      # filter memory (stage, joint, batch)
        self.q_prev = None

    def _quantize(self, q):
        return self.res * np.round(q / self.res)

    def reset(self, q0, dq0):
        """Start from a known steady state: previous reading q0 - dq0*dt and filter at dq0."""
        self.q_prev = self._quantize(q0 - dq0 * self.dt)
        # direct-form-II-transposed memory for a constant input dq0 (unit DC gain, output dq0)
        b, a = self.b, self.a
        self.z[1] = (b[2] - a[2]) * dq0
        self.z[0] = (b[1] - a[1]) * dq0 + self.z[1]

    def measure(self, q_true, grf=None, n_q=None, n_f=None):
        """Measured angles, filtered velocities and (optionally) load-cell force.

        n_q (2, B) and n_f (B,) are standard-normal samples; if omitted they are drawn here.
        Passing them allows the same noise realization to be reused across controllers.
        """
        if n_q is None:
            n_q = self.rng.standard_normal(q_true.shape)
        q_m = self._quantize(q_true + self.enc_noise * n_q)
        x = (q_m - self.q_prev) / self.dt
        self.q_prev = q_m
        b, a, z = self.b, self.a, self.z
        y = b[0] * x + z[0]
        z[0] = b[1] * x - a[1] * y + z[1]
        z[1] = b[2] * x - a[2] * y
        out = [q_m, y]
        if grf is not None:
            if n_f is None:
                n_f = self.rng.standard_normal(np.shape(grf))
            out.append(grf + self.load_noise * n_f)
        return out
