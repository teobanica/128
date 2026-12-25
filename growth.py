"""The growth of the vortex from the state |0>, for europium in the trap 110, 110, 130 Hz and b = 55 a0:
omega^2 is the lowest eigenvalue of L(L - kappa f^2) on the functions u(r,z) exp(i phi)."""
import numpy as np, scipy.linalg as sl
from threshold import Scalar
from europium import u, lam, a, s, f0

if __name__ == '__main__':
    for bb in (55, 0):
        b = bb / 60; G = 4 * np.pi * (a - b); k = 4 * np.pi * (s + 1) / s * (1 - b)
        for N in (3000, 5000, 6500, 7000, 8000, 10000, 15000, 20000, 30000, 50000, 100000):
            x = N * u; S = Scalar(lam=lam, cut=int(26 + .5 * (15 * x * a) ** .4))
            c, mu, rho, e = S.ground(G, x)
            w2 = []
            for odd in (0, 1):                                     # even and odd in z
                sel = S.B[1, 'k'] % 2 == odd; B, E = S.B[1][sel], S.e[1][sel]
                F = (B * rho) @ B.T; L = np.diag(E - mu) + G * F
                w2.append(np.sort(np.linalg.eigvals(L @ (L - k * F)).real)[0])
            say = lambda w: "growth time 1/gamma = %.2f ms" % (1e3 / (2 * np.pi * f0 * np.sqrt(-w))) if w < 0 else "stable, frequency %.1f Hz, field %.2f nT" % (np.sqrt(w) * f0, 6.759 * np.sqrt(w))
            print("b = %d a0, N = %6d  omega^2 = %+.4f  %s   odd in z: %s" % (bb, N, w2[0], say(w2[0]), say(w2[1])), flush=True)

print("% frequency (below the critical number) and growth rate (above), in Hz, for b = 55 a0, against the number of atoms in thousands")
rows = []
for N in (1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000, 6400, 6700, 6800, 6900, 7000, 7300, 7700, 8200, 9000, 10000, 11000, 12000, 13500, 15000):
    b = 55 / 60; _, mu, rho, _ = S.ground(4 * np.pi * (a - b), N * u)
    sel = S.B[1, 'k'] % 2 == 0; B, E = S.B[1][sel], S.e[1][sel]
    F = (B * rho) @ B.T; L = np.diag(E - mu) + 4 * np.pi * (a - b) * F
    w2 = np.sort(np.linalg.eigvals(L @ (L - 4 * np.pi * (s + 1) / s * (1 - b) * F)).real)[0]
    rows.append((N / 1000, np.sign(w2) * np.sqrt(abs(w2)) * f0))
print("frequency", ' '.join("(%.4g,%.4g)" % r for r in rows if r[1] > 0)); print("rate", ' '.join("(%.4g,%.4g)" % (r[0], -r[1]) for r in rows if r[1] < 0))
