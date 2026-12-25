"""Coordinates of the points in the pictures of the paper, from the files written by the other programs.
The curves for kappa1 and its bounds are printed by ball.py."""
import json, numpy as np
from europium import make, u, a, lam, rng

P = lambda pts, f="(%.4g,%.4g)": ' '.join(f % tuple(p) for p in pts)
ph, mx, eu, ro, sh = (json.load(open(n + '.json')) for n in ('phases', 'mixture', 'europium', 'rotation', 'shape'))

print("% phase diagram, x = N ad/l and b/ad")
print("second:", P([p for p in ph['second'] if p[0] >= 2.4 and p[0] <= 14]))
print("lower:", P([(0, 0)] + [p for p in mx['lower'] if 0 < p[1] < 1]))
print("upper:", P([(0, 0)] + mx['upper']))
print("mixture/vortex:", P(mx['vortex']))
print("flower/vortex:", P([p for p in ph['third'] if p[0] > 3.6]))
print("% mixture at x = 2: b/ad, spin"); print(P([(q[0], q[1]) for q in mx['sample']]))
print("% critical number of europium, b in Bohr radii, log10 N; then the formula")
print(P([(q[0], np.log10(q[1])) for q in eu['critical']])); print(P([(q[0], np.log10(q[2])) for q in eu['critical']]))
print("% effective length, log10 N")
for k in ('0', '55'): print(k, P([(np.log10(q['N']), q['length']) for q in eu['energy'][k]]))
print("% spin in the sector J = 6, log10 N")
for k in ('0', '55'): print(k, P([(np.log10(q['N']), q['Sz']) for q in ro[k][::-1]]))
print("% shape"); print("curl", P([(q[0], q[1]) for q in sh if q[0] <= 2])); print("loops", P([(q[0], q[2]) for q in sh if q[0] <= 1.3]))
print("% mixture of small clouds: tau and q, with the 2 ends from cubic.py")
tm, tp = -.2467, -.1238; print(P([(tp - (tp - tm) * q * q, q) for q in np.linspace(0, 1, 11)]))
print("% birth of the vortex: x / xc and int |M|^2 / int rho^2, from phases.txt")
import os, re                                                  # the output of phases.py, if it is there
for b in ('0.300', '0.600', '0.917') if os.path.exists('phases.txt') else ():
    print(b, P([(1, 0)] + [(float(p), float(q)) for p, q in re.findall("b %s xc .*?x/xc ([0-9.]+) .*?int rho.2 ([0-9.]+)" % re.escape(b), open('phases.txt').read())]))
print("% vortex of 50000 atoms: fractions of the atoms in the states m = 6, ..., 0")
for k in ('55', '0'): print(k, ' '.join("%.3f" % p for q in eu['energy'][k] if q['N'] == 50000 for p in q['pop'][:7]))
print("% Majorana points on the sphere, seen from a point 20 degrees above the horizontal plane: x, y in the picture, +1 if visible; multiplicity")
def majorana(c):
    """points of the state sum c_m |m>, c given for m = 6, ..., -6: roots of sum c_m sqrt(binom(12,6+m)) z^(6+m), with z = tan(theta/2) exp(i phi), and the roots at infinity"""
    from math import comb
    p = np.array([c[k] * comb(12, k) ** .5 for k in range(13)]); n = np.nonzero(p)[0]
    z = np.roots(p[n[0]:n[-1] + 1]); pts = [(0, 0, 1.)] * (12 - n[-1]) + [(0, 0, -1.)] * n[0]
    return pts + [(2 * w.real / (1 + abs(w) ** 2), 2 * w.imag / (1 + abs(w) ** 2), (1 - abs(w) ** 2) / (1 + abs(w) ** 2)) for w in z]
def seen(pts, turn):
    t, q = np.radians(20), np.radians(turn); out = {}
    for x, y, z in pts:
        x, y = x * np.cos(q) - y * np.sin(q), x * np.sin(q) + y * np.cos(q)
        k = (float(round(x, 2)) + 0., float(round(z * np.cos(t) + y * np.sin(t), 2)) + 0., 1 if -y * np.cos(t) + z * np.sin(t) > 0 else -1); out[k] = out.get(k, 0) + 1
    return out
# coefficients in the order m = 6, ..., -6
for name, c, turn in (("|0>", {6: 1}, 0), ("icosahedron", {1: 7 ** .5, 6: 11 ** .5, 11: -7 ** .5}, 8), ("|2> and |-4>", {4: 2 ** .5, 10: 1}, 8)):
    v = [c.get(k, 0) for k in range(13)]; print(name, seen(majorana(v), turn))
print("% profiles of |M|/rho in the plane z = 0, b = 55 a0, against r in micrometers; and arrows")
l = .7802866
for N in (7000, 8000, 10000, 20000, 50000, 200000):
    x = N * u; C = make(0, x)
    q = C.minimize(C.seed({0: 1, 1: .5, -1: -.5}, .15, rng), (a, 55 / 60, 1, 0), x, maxiter=3000)
    F = C.energy(q[1], (a, 55 / 60, 1, 0), full=True); i = np.argmin(abs(C.z))
    rho, M = F['rho'][:, i], abs(F['Mp'][:, i]); ok = rho > 1e-2 * rho.max()
    pts = [(r * l, m / p) for r, m, p, o in zip(C.r, M, rho, ok) if o]
    print("N", N, P([(0, 0)] + pts[::max(1, len(pts) // 28)]))
print("% flower, 5000 atoms, J = 6, b = 0: points (x,z) in the plane y = 0 and the direction of the spin")
x = 5000 * u; C = make(6, x); q = C.minimize(C.seed({6: 1}, .05, rng), (a, 0, 1, 0), x, maxiter=3000)
F = C.energy(q[1], (a, 0, 1, 0), full=True)
for zz in (-2, -1, 0, 1, 2):
    i = np.argmin(abs(C.z - zz)); row = []
    for rr in (0., .9, 1.8, 2.7):
        j = np.argmin(abs(C.r - rr)); row.append((C.r[j], C.z[i], F['Mp'][j, i].real / F['rho'][j, i], F['Mz'][j, i] / F['rho'][j, i], F['rho'][j, i] / F['rho'].max()))
    print(P(row, "(%.2f,%.2f: %.3f,%.3f; %.2f)"))
print("% J = 6 and 50000 atoms, b = 0, plane z = 0: r (um), radial, curl and axial parts of M/rho")
x = 50000 * u; C = make(6, x); best = None
for sd in (C.seed({6: 1, 5: .5, 4: .4, 3: .3}, .3, rng), C.seed({6: 1, 5: .5j, 4: -.4}, .1, rng)):
    q = C.minimize(sd, (a, 0, 1, 0), x, maxiter=4000)
    if best is None or q[0] < best[0]: best = q
F = C.energy(best[1], (a, 0, 1, 0), full=True); i = np.argmin(abs(C.z)); rho = F['rho'][:, i]
print(P([(r * l, F['Mp'][j, i].real / rho[j], F['Mp'][j, i].imag / rho[j], F['Mz'][j, i] / rho[j]) for j, r in enumerate(C.r) if rho[j] > .01 * rho.max()][::3], "(%.2f: %.2f %.2f %.2f)"))
