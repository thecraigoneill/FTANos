FTANos Web
==========

Web app for FTAN analysis and surface-wave inversion. Algorithms ported
from FTANos (https://github.com/thecraigoneill/FTANos, MIT licence) by
Craig O'Neill. Forward modelling uses a self-contained Rayleigh/Love
dispersion solver (dispersion.py) — a vendored surf96 / Dunkin's-matrix
port, so there is no external disba dependency. numba is used to speed it
up when installed, but is optional. UI architecture follows
Subground_HVSR_WebApp; layout follows xFTAN.

Layout
------
- TOP LEFT   Waveform, with synthetic-from-inversion overlay (toggle).
- TOP RIGHT  Fourier amplitude spectrum (FTAN band shaded).
- SIDEBAR    Seismogram loading, FTAN parameters, map-type toggle
             (Gaussian MFA / Morlet CWT), digitisation modes.
- CENTRE     FTAN map. Click to digitise; picks, forward and inverted
             dispersion curves are overlaid.
- RIGHT      Structural model table (editable Thk/Vs; D and Vp derived
             from Poisson + Gardner), fundamental-mode table, forward
             and inverse controls.
- FAR RIGHT  Vs-depth profile: initial model, NM best-fit +/- std,
             MCMC percentile fan (68% and 95%).

Usage
-----
1. Install requirements (an anaconda environment is fine):
       pip install eel numpy scipy matplotlib
   (optionally add `numba` for a faster dispersion solver — not required)

2. Run:
       python FTAN_Viewer.py

3. Read SAC (or ASCII / Tromino .dat). dt and distance are auto-filled
   from the SAC header where available (DIST); override in the sidebar
   if needed. example_trace.sac from the FTANos paper is included.
   For a Tromino record, a "Shot" dropdown appears: choose "Stack all"
   (the default — averages every 1 s post-trigger window) or step through
   individual shots. Changing the shot resets the map/picks; recompute.

4. Set the FTAN band (Tmin/Tmax), velocity window, filter count and
   alpha, then Compute Map. Toggle "Wavelet (Morlet)" for a CWT map
   instead of the traditional Gaussian multiple-filter map.

5. Digitize: select "Disp. Curve" and click along the dispersion ridge
   ("snap to ridge" pulls each click to the local amplitude maximum in
   that period column). Upper/Lower Bound picks can also be recorded.
   No origin/axis-calibration clicks are needed (unlike the matplotlib
   version) - clicks map directly to (T, U). Save/load .disp files
   compatible with FTANos.

6. Edit the structural model table and press Forward Model to check the
   table model against the map (fundamental-mode Rayleigh U and C from
   disba fill the mode table).

7. Invert (NM): staggered Nelder-Mead simplex, as in Amoeba_crawl -
   N starting models scaled between 0.1-0.8 of the table model. The
   best model's dispersion curve is overlaid on the map and a synthetic
   seismogram is reconstructed and overlaid on the observed waveform.
   By default the editable table is NOT overwritten (your initial model
   is preserved); tick "write best solution to model table" to have the
   best model written back. Use the Initial / Best-fit toggle above the
   model table to inspect either model; the best-fit view is read-only.

8. MCMC: starts from the NM result if one exists. Acceptance is a proper
   Metropolis-Hastings test (accept downhill; accept uphill with
   probability exp(-dL1/T)). "Adaptive" auto-tunes the temperature T to a
   20-40% acceptance rate (recommended). Defaults that work well:
   step size 0.01, step floor 0.08, alpha 0.51, beta 1.01. The profile
   panel then shows the posterior median and 68/95% percentile fans.

   Velocity bounds (min/max Vs) are enforced throughout the inversion:
   Vs is hard-clipped to the range and models pushed against a bound are
   penalised, so the geologic limits are respected.

9. Export: .disp curve, model CSV (disba format + NM std), full MCMC
   ensemble CSV, FTAN map SVG.

Notes
-----
- Synthetic waveform: built from the observed amplitude spectrum inside
  the FTAN band, with phase from the integrated group delay
  t_g(f) = dist / U_model(f) of the inverted model, cosine-tapered at
  the band edges and amplitude-matched to the observed trace. It is a
  visual check on the group-velocity fit, not a full elastic synthetic.
- Density uses the correctly-scaled Gardner relation
  rho (g/cm3) = 1.74 * Vp(km/s)^0.25 (~2.2-2.5 g/cm3 for typical Vp),
  consistent with the example models in the FTANos paper.
- MCMC inversions are stochastic; results vary run to run. If an
  inversion fails or fits poorly, run it again or adjust step size /
  iterations (as with FTANos).
- SAC files are read with a built-in lightweight reader (no obspy
  dependency); both little- and big-endian files are handled.

Map display
-----------
- Colour-max slider (above the map): pull the colour ceiling down so the
  high-amplitude fundamental ridge stands out from weaker energy.
- Overtones toggle: overlays modes 1 and 2 (dashed/dotted) of the table
  and best-fit models, to help distinguish the fundamental from higher
  harmonics.
- Top-right Fourier plot overlays the synthetic's spectral response
  (amber) on the observed spectrum when a synthetic is available.

Requirements
------------
Python 3.8+, numpy, scipy, matplotlib, eel. numba optional (faster
dispersion solver). tkinter for file dialogs (standard on most installs).
No external disba dependency — the solver is vendored in dispersion.py.
