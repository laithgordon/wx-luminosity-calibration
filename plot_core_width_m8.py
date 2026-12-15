#!/usr/bin/env python3
"""WX_core_width_M8 (manuscript Fig. 3): minimum core width of the central slice at M = 8, i.e. (n_y, n_m) = 8 (n_y^rec, n_m^rec),
five seeds per emittance, against the first-waist envelope prediction 1/R_1(D_y). Same panels and styling as
plot_core_width.draw(), but every quantity comes from the M = 8 runs of the pinch-convergence study:
  - widths: data/slice_{widths,fiterr}_hw010_<PK label>.csv (baseline estimator);
  - estimator systematic: largest |shift| of the 5-seed mean over the six core_width_syst.VARIATIONS, evaluated on the
    same M = 8 runs (data/slice_*_<variation tag>_<PK label>.csv);
  - fit: ln(sigma_y*/sigma_min) = a + q ln D_y, sigma_ln = (s.e. (+) systematic) / w, no chi2 rescaling (as pk_core_width_fit.py).
Reads only the caches.    python plot_core_width_m8.py   ->  plots/WX_core_width_M8.{pdf,png}"""
import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import nmreq as Q
import core_width_syst as C
import pk_convergence as P
from paper_figures import PRL, save_fig, _ticks_in
from plot_core_width import R1_table

M = 8
runs = {e: d[M] for e, d in P.pk_runs().items()}
D = np.array([Q.D_y(e) for e in Q.EYS])
base = {e: C.point(e, runs[e], C.BASELINE) for e in Q.EYS}
var = {n: {e: C.point(e, runs[e], s) for e in Q.EYS} for n, s in C.VARIATIONS.items()}
syst = np.array([max(abs(var[n][e]["value"] - base[e]["value"]) for n in C.VARIATIONS) for e in Q.EYS])
g = np.array([base[e]["value"] for e in Q.EYS])
se = np.array([base[e]["se"] for e in Q.EYS])
sc = np.array([base[e]["seed_scatter"] for e in Q.EYS])        # seed scatter (+) mean Gaussian-fit error
tot = np.hypot(se, syst)                                        # fit weights
Dt, R1t, _, _ = R1_table()
r1 = np.interp(D, Dt, R1t)

F = C.power_fit(D, 1 / g, tot / g)                              # ln(1/w) = a + q ln D
S = C.power_fit(D, g * r1, tot / g)                             # ln(w R_1) = c + slope ln D
nsig = (Q.Q_P - F["b"]) / F["sb"]

with plt.rc_context(PRL):
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(3.4, 5.0), sharex=True)
    dx = np.geomspace(D.min() / 1.15, D.max() * 1.15, 200); lx = np.log(dx)
    ax.plot(dx, np.interp(dx, Dt, 1.0 / R1t), "-", color="0.25", lw=1.0, zorder=4,
            label=fr"first waist: $1/R_1(D_y)$, $R_1\simeq{Q.LAMBDA1}\,D_y^{{{Q.Q_P}}}$")
    yf = np.exp(-(F["a"] + F["b"] * lx))
    sf = np.sqrt(F["sa"] ** 2 + lx ** 2 * F["sb"] ** 2 + 2 * lx * F["cov_ab"])
    ax.fill_between(dx, yf * np.exp(-sf), yf * np.exp(sf), color="C0", alpha=0.18, lw=0, zorder=2)
    ax.plot(dx, yf, "-", color="C0", lw=1.0, zorder=3,
            label=fr"fit $e^{{-a}}D_y^{{-q}}$: $q={F['b']:.3f}\pm{F['sb']:.3f}$, $\chi^2/\mathrm{{ndf}}={F['chi2']:.1f}/{F['ndf']}$")
    ax.errorbar(D, g, yerr=tot, fmt="none", ecolor="0.55", elinewidth=0.8, capsize=0, zorder=4,
                label=r"s.e.m. $\oplus$ estimator systematic (fit weights)")
    ax.plot(D, g, "D", color="C2", ms=3.6, zorder=5, label=fr"WarpX pinched core, $M={M}$ (Gaussian fit)")
    ax.errorbar(D, g, yerr=sc, fmt="none", ecolor="k", elinewidth=0.6, capsize=2.0, capthick=0.6, zorder=6,
                label=r"seed scatter $\oplus$ Gaussian-fit uncertainty")
    for e, d, y in zip(Q.EYS, D, g):
        ax.annotate(fr"${e:g}\,$nm", (d, y), textcoords="offset points", xytext=(3, 3), fontsize=6.3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.yaxis.set_major_locator(mticker.FixedLocator([0.15, 0.2, 0.25, 0.3, 0.35]))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g")); ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_ylabel(r"$\sigma_y^{\min}/\sigma_y^*$")
    ax.legend(loc="lower left", frameon=False, fontsize=6.5, borderaxespad=0.3)
    ax.set_ylim(0.12, None)          # room for the legend under the first-waist curve
    ax.text(0.97, 0.95, "(a)", transform=ax.transAxes, ha="right", va="top", fontsize=7)
    _ticks_in(ax)
    yr = np.exp(S["a"] + S["b"] * lx)
    sr = np.sqrt(S["sa"] ** 2 + lx ** 2 * S["sb"] ** 2 + 2 * lx * S["cov_ab"])
    ax2.fill_between(dx, yr * np.exp(-sr), yr * np.exp(sr), color="C0", alpha=0.18, lw=0, zorder=2)
    ax2.plot(dx, yr, "-", color="C0", lw=1.0, zorder=3,
             label=fr"fit, slope ${S['b']:+.3f}\pm{S['sb']:.3f}$ in $\ln D_y$, $\chi^2/\mathrm{{ndf}}={S['chi2']:.1f}/{S['ndf']}$")
    ax2.errorbar(D, g * r1, yerr=tot * r1, fmt="none", ecolor="0.55", elinewidth=0.8, capsize=0, zorder=4)
    ax2.plot(D, g * r1, "D", color="C2", ms=3.6, zorder=5)
    ax2.axhline(1.0, color="0.35", lw=0.8, ls=":")
    ax2.set_xscale("log")
    ax2.set_xlim(dx[0] / 1.08, dx[-1] * 1.08)
    ax2.xaxis.set_major_locator(mticker.FixedLocator([20, 30, 50, 70, 100, 140]))
    ax2.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax2.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax2.set_xlabel(r"$D_y(\varepsilon_y)$")
    ax2.set_ylabel(r"extracted / $(1/R_1)$")
    ax2.set_ylim(bottom=0.9)
    ax2.legend(loc="lower right", frameon=False, fontsize=6.5)
    ax2.text(0.03, 0.95, "(b)", transform=ax2.transAxes, va="top", fontsize=7)
    _ticks_in(ax2)
    fig.tight_layout()
    save_fig(fig, "WX_core_width_M8"); plt.close(fig)

out = dict(M=M, q=F["b"], sigma_q=F["sb"], chi2=F["chi2"], ndf=F["ndf"], n_sigma_below_q_p=nsig,
           ratio_slope=S["b"], sigma_ratio_slope=S["sb"],
           rows={str(e): dict(D_y=float(d), w=float(w), se=float(s_), seed_scatter=float(c), syst_max=float(sy),
                              syst_rel=float(sy / w), ratio=float(w * r)) for e, d, w, s_, c, sy, r in
                 zip(Q.EYS, D, g, se, sc, syst, r1)})
(C.DATA / "core_width_M8_fit.json").write_text(json.dumps(out, indent=1))
print(f"M={M}: q = {F['b']:.3f} +- {F['sb']:.3f}, chi2/ndf = {F['chi2']:.2f}/{F['ndf']}, (q_p - q)/sigma = {nsig:.2f}; "
      f"ratio slope {S['b']:+.3f} +- {S['sb']:.3f}")
for e, d, w, sy in zip(Q.EYS, D, g, syst):
    print(f"  e_y={e:>4g}  D_y={d:6.1f}  w={w:.4f}  syst={100*sy/w:5.2f}%")
