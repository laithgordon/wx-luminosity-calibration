"""Figure 3 (M=8 core width): estimator systematic measured on the M=8 runs (data/slice_*_<tag>_PK_*.csv), exponent fit
ln(1/w) = a + q ln D_y with sigma_ln = (s.e. (+) max estimator deviation) / w, compared with the systematic carried over
from the original PQ/PQ2 runs; per-variation refits (fully correlated alternative); ratio slope; M=16 substitution.
    python pk_core_width_fit.py"""
import math, sys, json
sys.path.insert(0, '.')
import nmreq as Q, core_width_syst as C, pk_convergence as P
runs = {e: d[8] for e, d in P.pk_runs().items()}
A = C.analysis()
D = {e: Q.D_y(e) for e in Q.EYS}
base = {e: C.point(e, runs[e], C.BASELINE) for e in Q.EYS}
var = {n: {e: C.point(e, runs[e], s) for e in Q.EYS} for n, s in C.VARIATIONS.items()}
syst = {}
print(f"{'ey':>4} {'w_M8':>7} " + ' '.join(f"{n[:9]:>9}" for n in C.VARIATIONS) + f" {'max%M8':>7} {'max%orig':>8} {'rms%M8':>7}")
for e in Q.EYS:
    dev = {n: var[n][e]['value'] - base[e]['value'] for n in C.VARIATIONS}
    syst[e] = dict(max=max(abs(v) for v in dev.values()), rms=math.sqrt(sum(v * v for v in dev.values()) / 6))
    print(f"{e:4g} {base[e]['value']:7.4f} " + ' '.join(f"{100*dev[n]/base[e]['value']:+9.2f}" for n in C.VARIATIONS)
          + f" {100*syst[e]['max']/base[e]['value']:7.2f} {100*A['syst'][e]['max']/A['base'][e]['value']:8.2f} {100*syst[e]['rms']/base[e]['value']:7.2f}")
def fit(pts, sy, key='max'):
    f = C.power_fit([D[e] for e in Q.EYS], [1 / pts[e]['value'] for e in Q.EYS],
                    [math.hypot(pts[e]['se'], sy[e][key]) / pts[e]['value'] for e in Q.EYS])
    return f
out = {}
for lab, sy in [('carried-over syst (paper)', A['syst']), ('M=8 own syst', syst)]:
    for key in ('max', 'rms'):
        f = fit(base, sy, key)
        out[f'{lab} {key}'] = (f['b'], f['sb'], f['chi2'], (Q.Q_P - f['b']) / f['sb'])
        print(f"{lab:28s} {key}: q = {f['b']:.3f} +- {f['sb']:.3f}  chi2/ndf = {f['chi2']:.2f}/{f['ndf']}  (q_p-q)/sigma = {(Q.Q_P - f['b'])/f['sb']:.2f}")
f0 = fit(base, syst)
sh = {n: fit(var[n], syst)['b'] - f0['b'] for n in C.VARIATIONS}
rms = math.sqrt(sum(v * v for v in sh.values()) / 6)
print('M=8 per-variation q shifts', {n: round(v, 3) for n, v in sh.items()}, f'rms {rms:.3f}', f'range {min(sh.values()):+.3f}..{max(sh.values()):+.3f}')
print('per-variation q on M=8:', {n: round(f0['b'] + v, 3) for n, v in sh.items()})
import numpy as np
Dt, R1t = (np.load(C.DATA / 'R1_table.npz')[k] for k in ('D', 'R1'))
R1 = {e: float(np.interp(D[e], Dt, R1t)) for e in Q.EYS}
for lab, sy in [('carried', A['syst']), ('own', syst)]:
    sig = [math.hypot(base[e]['se'], sy[e]['max']) / base[e]['value'] for e in Q.EYS]
    r = C.power_fit([D[e] for e in Q.EYS], [base[e]['value'] * R1[e] for e in Q.EYS], sig)
    print(f'ratio slope ({lab}): {r["b"]:+.3f} +- {r["sb"]:.3f}')
    allr = P.pk_runs(); pts = dict(base)
    for e in (12, 16, 20):
        pts[e] = C.point(e, allr[e][16], C.BASELINE)
    f = C.power_fit([D[e] for e in Q.EYS], [1 / pts[e]['value'] for e in Q.EYS],
                    [math.hypot(pts[e]['se'], sy[e]['max']) / pts[e]['value'] for e in Q.EYS])
    print(f'M=16 at 12/16/20 nm ({lab}): q = {f["b"]:.3f} +- {f["sb"]:.3f}')
