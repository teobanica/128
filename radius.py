"""Mean radius of the vortex of europium, b = 55 a0 and b = 0, against a gas without spin of scattering length 110 a0."""
import json, numpy as np
from threshold import Scalar
from europium import u, a, lam

eu = json.load(open('europium.json')); S = Scalar(lam=lam, cut=44)
for N in (10000, 50000, 100000):
    _, _, rho, _ = S.ground(4 * np.pi * a, N * u); w = S.w.ravel(); r = np.repeat(S.r, len(S.z)); z = np.tile(S.z, len(S.r))
    R = np.sqrt((w * rho * (r * r + z * z)).sum() / (N * u))
    for k in ('55', '0'):
        q = [q for q in eu['energy'][k] if q['N'] == N][0]; V = np.sqrt(2 * q['rx'] ** 2 + q['rz'] ** 2)
        print("N %6d b %s: root mean square radius %.4f, without spin %.4f, difference %.2f percent" % (N, k, V, R, 100 * (1 - V / R)))
