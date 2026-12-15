#!/usr/bin/env python3
"""Pinch convergence ladder (phase PK): core width vs resolution rung M = n_y / n_y^rec, n_m = M n_m^rec.

Observable and arithmetic are those of core_width_syst.point at BASELINE (minimum over dumps of the central-slice
Gaussian-core width, beams averaged, / sigma_y0; mean over seeds with the standard error of the mean).
Step change Delta_M = w(2M)/w(M) - 1 for M = 1, 2, 4, with sigma from the two rungs' standard errors in quadrature.
Criterion (spec): at every emittance |Delta_4| < 2% and the published 4 n_y^rec value (PQ2 locus, 10 seeds) within
2% of the M = 8 result. Converged-from rung: lowest M at which this and every later step have |Delta| < 2%.

    python pk_convergence.py [--json out.json]
Reads only data/joblist.csv and the caches data/slice_{widths,fiterr}_hw010_<label>.csv.
"""
import csv, json, math, sys
import numpy as np
import nmreq as Q
import core_width_syst as C

TOL = 0.02


def pk_runs():
    """{e_y: {M: [labels in seed order]}} of the PK rows."""
    out = {}
    for r in csv.DictReader(open(C.DATA / "joblist.csv")):
        if r["phase"] != "PK":
            continue
        e = float(r["e_y_nm"]); M = int(r["ny"]) // Q.n_y_cons(e)
        if int(r["ny"]) != M * Q.n_y_cons(e) or abs(float(r["nm"]) / (M * Q.n_m_cons(e)) - 1) > 0.01:
            raise RuntimeError(f"{r['label']}: n_y/n_m not on the M ladder")
        out.setdefault(e, {}).setdefault(M, []).append((int(r["seed"]), r["label"]))
    return {e: {M: [l for _, l in sorted(v)] for M, v in d.items()} for e, d in out.items()}


def ratio(a, b):
    """b/a - 1 and its sigma from the two standard errors."""
    d = b["value"] / a["value"] - 1
    s = (b["value"] / a["value"]) * math.hypot(a["se"] / a["value"], b["se"] / b["value"])
    return d, s


def main():
    runs = pk_runs(); pub_runs = C.locus_runs()
    # use the seeds whose caches exist; an extension rung may still be running (needs >= 3 seeds to enter)
    runs = {e: {M: [l for l in v if (C.DATA / f"slice_fiterr_hw010_{l}.csv").exists()] for M, v in d.items()}
            for e, d in runs.items()}
    runs = {e: {M: v for M, v in d.items() if len(v) >= 3} for e, d in runs.items()}
    res = {}
    for e in Q.EYS:
        w = {M: C.point(e, runs[e][M], C.BASELINE) for M in sorted(runs[e])}
        pub = C.point(e, pub_runs[e], C.BASELINE)
        Ms = sorted(w)
        steps = {M: ratio(w[M], w[2 * M]) for M in Ms if 2 * M in w}
        conv = None
        for M in Ms[:-1]:
            if all(abs(steps[m][0]) < TOL for m in steps if m >= M):
                conv = M; break
        top = max(Ms)
        dpub = ratio(w[8], pub)          # published / M8 - 1 (the spec criterion)
        dtop = ratio(w[top], pub)        # published / finest rung - 1
        dnm = ratio(w[4], pub)           # same n_y, published has 1/4 the n_m
        res[e] = dict(w={M: (w[M]["value"], w[M]["se"], len(runs[e][M])) for M in Ms},
                      pub=(pub["value"], pub["se"], len(pub_runs[e])), steps=steps, converged_from=conv,
                      pub_vs_M8=dpub, pub_vs_top=dtop, pub_vs_M4=dnm, top=top, n_seeds={M: len(v) for M, v in runs[e].items()},
                      pass_step=abs(steps[4][0]) < TOL, pass_pub=abs(dpub[0]) < TOL)
    MS = sorted({M for r in res.values() for M in r["w"]})
    cell = lambda r, M: f"{r['w'][M][0]:8.4f}+-{r['w'][M][1]:.4f}" if M in r["w"] else f"{'-':>15}"
    hdr = f"{'e_y':>5} " + " ".join(f"{'M=' + str(M):>15}" for M in MS) + f" {'pub (4n_y,1n_m)':>16}"
    print("core width sigma_min / sigma_y0, mean +- s.e. over seeds (published: 10 seeds)")
    print(hdr)
    for e, r in res.items():
        print(f"{e:5g} " + " ".join(cell(r, M) for M in MS)
              + f" {r['pub'][0]:9.4f}+-{r['pub'][1]:.4f}")
    print("\nstep changes Delta_M = w(2M)/w(M) - 1 [%], published-vs-rung [%], verdict (|.| < 2%)")
    print(f"{'e_y':>5} {'D1 (1->2)':>12} {'D2 (2->4)':>12} {'D4 (4->8)':>12} {'D8 (8->16)':>12} {'pub/M8-1':>12} {'pub/M4-1':>12} {'conv. M':>8}  verdict")
    for e, r in res.items():
        f = lambda t: f"{100 * t[0]:+6.2f}+-{100 * t[1]:.2f}"
        v = "PASS" if r["pass_step"] and r["pass_pub"] else (
            "FAIL step" if not r["pass_step"] else "FAIL pub")
        d8 = f(r['steps'][8]) if 8 in r['steps'] else '-'
        print(f"{e:5g} {f(r['steps'][1]):>12} {f(r['steps'][2]):>12} {f(r['steps'][4]):>12} {d8:>12} "
              f"{f(r['pub_vs_M8']):>12} {f(r['pub_vs_M4']):>12} {str(r['converged_from']):>8}  {v}")
    allpass = all(r["pass_step"] and r["pass_pub"] for r in res.values())
    print(f"\noverall: {'published pinch values stand (all emittances pass)' if allpass else 'criterion fails somewhere: see table'}")
    if "--json" in sys.argv:
        out = sys.argv[sys.argv.index("--json") + 1]
        json.dump({str(e): {**r, "w": {str(M): v for M, v in r["w"].items()},
                            "steps": {str(M): v for M, v in r["steps"].items()},
                            "n_seeds": {str(M): v for M, v in r["n_seeds"].items()}} for e, r in res.items()},
                  open(out, "w"), indent=1)
    return res


if __name__ == "__main__":
    main()
