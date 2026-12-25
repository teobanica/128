"""Europium 151 in the trap 110, 110, 130 Hz. Lengths a, b, ad in units of 60 Bohr radii, x = N ad/l."""
import json, numpy as np
from scipy import constants as K
from scipy.optimize import brentq
from cloud import Cloud
from threshold import Scalar

m = 150.9198 * K.atomic_mass
muB = K.physical_constants['Bohr magneton'][0]; a0 = K.physical_constants['Bohr radius'][0]
s, lam, a, f0 = 6, 130 / 110, 11 / 6, 110.
l = np.sqrt(K.hbar / (m * 2 * np.pi * f0))
u = 60 * a0 / l
rng = np.random.default_rng(1)


def scalar_length(e, x, S):
    """the scattering length (units 60 a0) of the scalar gas with energy e per atom"""
    return brentq(lambda q: S.ground(4 * np.pi * q, x)[3] - e, .3, 2.2, xtol=1e-7)


def make(J, x):
    cut = int(14 + 1.75 * 0.5 * (15 * x * a * lam) ** .4); cut += cut % 2
    return Cloud(s=s, J=J, lam=lam, cut=cut, nr=30 + cut, nz=40 + int(1.8 * cut), nk=90, nq=90, kmax=9 + cut / 7)


def data(C, c, par, x):
    F = C.energy(c, par, full=True); w = C.w
    pop = [float((w * abs(q) ** 2).sum() / x) for q in F['psi']]
    return dict(E=F['E'] / x, Sz=6 * (w * F['Mz']).sum() / x, curl=(w * F['Mp'].imag ** 2).sum() / F['I2'],
                M2=F['M2'] / F['I2'], L2=F['L2'] / F['I2'], rx=np.sqrt((w * F['rho'] * C.r[:, None] ** 2).sum() / x / 2),
                rz=np.sqrt((w * F['rho'] * C.z ** 2).sum() / x), rho0=F['rho'].max(), pop=pop)


if __name__ == '__main__':
    mu = 1.9934 * 3.5 * muB
    print("moment %.4f muB, dipolar length %.2f a0" % (mu / muB, K.mu_0 * mu ** 2 * m / (12 * np.pi * K.hbar ** 2) / a0))
    print("l = %.4f um, ad/l = %.6f" % (l * 1e6, u))
    out = dict(critical=[], energy={}, u=u)
    S = Scalar(lam=lam, cut=34)

    def critical(b, ad=1.):
        G = 4 * np.pi * (a - b); k = 4 * np.pi * (s + 1) / s * (ad - b)
        return np.exp(brentq(lambda L: S.kappa(G, np.exp(L))['kappa'] - k, np.log(.5), np.log(400), xtol=1e-7))
    Lam = 13.0248
    for bb in (0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 48, 50, 52, 54, 55, 56, 57, 58, 58.5):
        b = bb / 60; X = critical(b); muc = S.kappa(4 * np.pi * (a - b), X)['mu']
        mt = .5 * np.sqrt(Lam * s * (a - b) / ((s + 1) * (1 - b)))
        nt = (2 * mt) ** 2.5 / (15 * (a - b) * lam) / u
        out['critical'].append((bb, X / u, nt)); print("b = %4.1f a0: critical number %.0f, chemical potential %.3f; formula %.0f, %.3f" % (bb, X / u, muc, nt, mt), flush=True)
    for ad in (59., 59.4, 59.5, 60., 60.5, 61.):
        print("ad = %.1f a0, b = 55 a0: critical number %.0f" % (ad, critical(55 / 60, ad / 60) / u), flush=True)
    for bb in (0, 55):
        b = bb / 60; rows = []
        for N in (1000, 2000, 3000, 5000, 7000, 10000, 20000, 50000, 100000, 200000, 500000):
            x = N * u; Q = Scalar(lam=lam, cut=int(24 + 1.5 * .5 * (15 * x * a) ** .4))
            C = make(0, x)
            q = min((C.minimize(C.seed({0: 1, 1: .5, -1: -.5}, .15, rng), (a, b, 1, 0), x, maxiter=3000) for _ in range(2)), key=lambda t: t[0])
            d = data(C, q[1], (a, b, 1, 0), x)
            d['length'] = 60 * scalar_length(d['E'], x, Q); d['N'] = N
            d['E0'] = Q.ground(4 * np.pi * (a - b), x)[3]
            rows.append(d)
            print("b = %d a0, N = %6d: E = %.4f, unmagnetized %.4f, effective length %.2f a0, M2 %.4f, longitudinal %.1e, sizes %.3f %.3f, max density %.3f, populations %s"
                  % (bb, N, d['E'], d['E0'], d['length'], d['M2'], d['L2'], d['rx'], d['rz'], d['rho0'], ' '.join('%.3f' % p for p in d['pop'][:7])), flush=True)
        out['energy'][str(bb)] = rows
    json.dump(out, open('europium.json', 'w'))
