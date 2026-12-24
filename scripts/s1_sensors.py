"""Stage 1c: errors of the simulated sensors along the nominal swing.

The reference motion of the nominal swing is passed through the encoder model and the velocity
filter (src/gsilqr/sensors.py) for 200 noise sequences. The script reports the RMS error of the
measured angles and of the estimated velocities, the delay of the velocity estimate (the shift in
whole milliseconds that minimizes the RMS difference from the true velocity) and the standard
deviation of the velocity estimate over the noise sequences.

Usage: python3 -I scripts/s1_sensors.py   (from the repository root)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gsilqr.reference import Reference                                       # noqa: E402
from gsilqr.sensors import Sensors                                           # noqa: E402

N_SEQ, SEED, DT = 200, 1, 1e-3

ref = Reference.from_json(ROOT / "data/processed/reference.json")
N = int(np.ceil(ref.duration / DT - 1e-9)) + 1
q, dq, _ = ref.swing(np.arange(N) * DT)                       # (N, 2)

sens = Sensors(N_SEQ, dt=DT, rng=np.random.default_rng(SEED))
sens.reset(np.repeat(q[0][:, None], N_SEQ, 1), np.repeat(dq[0][:, None], N_SEQ, 1))
qm, vm = np.zeros((N, 2, N_SEQ)), np.zeros((N, 2, N_SEQ))
for k in range(N):
    qm[k], vm[k] = sens.measure(np.repeat(q[k][:, None], N_SEQ, 1))


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


err_v = np.degrees(vm - dq[..., None])
shift = [rms(np.degrees(vm[d:] - dq[:N - d][..., None])) for d in range(21)]
res = dict(angle_err_rms_deg=rms(np.degrees(qm - q[..., None])),
           vel_err_rms_deg_s=rms(err_v),
           vel_err_rms_deg_s_hip=rms(err_v[:, 0]),
           vel_err_rms_deg_s_knee=rms(err_v[:, 1]),
           vel_delay_ms=float(np.argmin(shift) * DT * 1e3),
           vel_noise_std_deg_s=float(np.degrees(vm).std(axis=2).mean()))
json.dump(res, open(ROOT / "results/stage1/sensors.json", "w"), indent=2)
print(json.dumps(res, indent=2))
