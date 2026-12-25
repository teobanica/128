"""Europium in a weak field along the axis of the trap: vortex against the states without symmetry. b = 55 a0."""
import numpy as np
from europium import lam, u, a, Cloud
from space import Space
rng = np.random.default_rng(4)
b = 55 / 60
nT = 110 / (6.9769 / 6 * 13.9962449)                                  # field for p = 1 (110 Hz)
print("p = 1 corresponds to %.3f nT" % nT)
for N, cut, ps in ((15000, 18, (0., .05, .1, .15, .2, .3, .45, .6)),):
    x = N * u; S = Space(cut=cut, om=(1, 1, lam), nk=22, kmax=8.5)
    CC = {J: Cloud(s=6, J=J, lam=lam, cut=cut, nr=44, nz=66, nk=70, nq=70, kmax=10) for J in range(7)}
    for p in ps:
        rows = []
        for J in range(7):
            C = CC[J]
            r = min((C.minimize(C.seed({J: 1., min(J + 1, 6): .5, J - 1: .5}, .2, rng), (a, b, 1, p), x, maxiter=1500) for _ in range(2)), key=lambda q: q[0])
            rows.append((r[0], J))
        rows.sort(); r3 = []
        for _ in range(2):
            r = S.minimize(S.random(rng), (a, b, 1., p), x, maxiter=600, tol=1e-7); F = S.energy(r[1], (a, b, 1., p), full=True)
            r3.append((r[0], F['S'][2] / x, F['M2'] / F['I2']))
        print("N %d field %.2f nT  lowest with symmetry: %s   3D: %s" % (N, p * nT, ' '.join("J=%d %.5f" % (q[1], q[0]) for q in rows[:2]),
              '; '.join("%.5f spin %.2f M2 %.3f" % q for q in r3)), flush=True)
