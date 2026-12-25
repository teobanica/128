"""Europium with total angular momentum 6 and b = 55 a0: the states of lowest energy which are even under x -> -x,
as the initial state of the experiment, against the ones of rotation.py without this condition."""
import numpy as np
from cloud import Cloud
from europium import u, a, lam, rng


class Even(Cloud):
    def __init__(self, **k):
        super().__init__(**k)
        self.even = np.concatenate([np.tile((self.J - m + np.arange(self.Nz)) % 2 == 0, N) for m, N in zip(self.ms, self.nn)])

    def energy(self, c, par, **k):
        r = super().energy(c * self.even, par, **k)
        return (r[0], r[1] * self.even) if isinstance(r, tuple) else r


if __name__ == '__main__':
    for b in (55, 0):
        for N in (5000, 10000, 20000, 50000, 100000):
            x = N * u; cut = 34 if N < 30000 else 44; res = {}
            for kind in (Cloud, Even):
                C = kind(s=6, J=6, lam=lam, cut=cut, nr=30 + cut, nz=40 + int(1.8 * cut), nk=90, nq=90, kmax=9 + cut / 7); best = None
                for i in range(3):
                    c = C.seed({6: 1}, .05, rng)
                    if i:
                        for m in range(6): c[C.index(m, k=m % 2 if kind is Even else 0)] += .62 ** (6 - m) * 1j ** ((6 - m) * i)
                    if kind is Even: c = c * C.even
                    q = C.minimize(c, (a, b / 60, 1., 0.), x, maxiter=3000, tol=1e-9)
                    if best is None or q[0] < best[0]: best = q
                F = C.energy(best[1], (a, b / 60, 1., 0.), full=True)
                res[kind.__name__] = (best[0], 6 * (C.w * F['Mz']).sum() / x, (C.w * F['Mp'].imag ** 2).sum() / F['I2'], (C.w * F['Mp'].real ** 2).sum() / F['I2'])
            p, q = res['Cloud'], res['Even']
            print("b %d N %6d   energy %.5f spin %.3f circulation %.3f radial %.3f   even: energy %.5f (%.2f Hz higher) spin %.3f circulation %.1e radial %.3f"
                  % (b, N, *p, q[0], 110 * (q[0] - p[0]), *q[1:]), flush=True)
