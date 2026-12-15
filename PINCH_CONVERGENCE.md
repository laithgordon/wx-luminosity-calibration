# Pinch-convergence study (Fig. 3, M = 8 core widths)

Joint refinement (n_y, n_m) = M (n_y^rec, n_m^rec), M = 1, 2, 4, 8 at all eight emittances (+ M = 16 at 12/16/20 nm), five seeds,
(n_x, n_z) = (512, 128). Run on S3DF roma CPU with WarpX 26.06 (CPU build), same deck as input_calib_C3_250.txt except the dump settings (inputs/input_calib_C3_250_pinch.txt).

Files
- data/joblist.csv: 175 added rows, phase PK.
- data/slice_{widths,fiterr}_hw010_PK*.csv: baseline core-width caches for all PK runs.
- data/slice_{widths,fiterr}_<variation tag>_PK_*.csv: the six core_width_syst.VARIATIONS on the 40 M = 8 runs.
- pk_convergence.py -> data/pk_convergence.json: widths per M, step changes, original setup vs M = 8.
- data/pk_lumi.csv: luminosity per PK run (DiffLum).
- pk_core_width_fit.py: Fig. 3 fit; estimator systematic measured on M = 8 vs carried over from PQ/PQ2; per-variation
  refits; ratio slope; M = 16 substitution.
- plot_core_width_m8.py -> plots/WX_core_width_M8.{pdf,png}, data/core_width_M8_fit.json (manuscript Fig. 3).
- inputs/: pinch deck and S3DF CPU/A100 sbatch templates (wxcal.py TEMPLATE/INPUT point at them for these runs only,
  not changed here; the site environment is supplied through WX_SITE_ENV).
- data/pk_lumi.csv holds the luminosity of the PK runs; they are kept out of data/results.csv (wxcal.PINCH_PHASES).

All scripts read only the caches (no dumps needed):
    python pk_convergence.py; python pk_core_width_fit.py; python plot_core_width_m8.py

Result (M = 8, systematic = largest |shift| of the 5-seed mean over the six variations, evaluated on the M = 8 runs;
weights sigma_ln = (s.e. (+) syst) / w, no chi2 rescaling): q = 0.125 +- 0.052, chi2/ndf = 0.53/6, 1.7 sigma below
q_p = 0.215; ratio slope +0.093 +- 0.052; M = 16 at 12/16/20 nm gives q = 0.123. Per-variation q: 0.087-0.159.
