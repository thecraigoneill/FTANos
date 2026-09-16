# FTAN_Viewer.py
# Web app for FTAN analysis and surface-wave inversion.
# Algorithms ported from thecraigoneill/FTANos (MIT licence). Forward model uses
# the vendored, self-contained dispersion solver in dispersion.py (no disba dep).
# UI architecture follows Subground_HVSR_WebApp (Eel + matplotlib->base64).

import eel
import io
import os
import sys
import base64
import struct
import subprocess
import traceback
import warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numpy.fft import fft, ifft, fftfreq, rfft, rfftfreq, irfft
from scipy.interpolate import interp1d
# Self-contained dispersion solver (vendored surf96/Dunkin's matrix — no external
# disba dependency). Uses numba if available, otherwise pure NumPy.
from dispersion import PhaseDispersion, GroupDispersion

# ══════════════════════════════════════════════════════════════════════════════
# FILE DIALOG SUBPROCESS HELPER (same pattern as HVSR app)
# ══════════════════════════════════════════════════════════════════════════════
HERE          = os.path.dirname(os.path.abspath(__file__))
DIALOG_SCRIPT = os.path.join(HERE, '_filedialog.py')
PYTHON_EXE    = sys.executable


def _run_dialog(args):
    try:
        proc = subprocess.run([PYTHON_EXE, DIALOG_SCRIPT] + args,
                              capture_output=True, text=True, timeout=300)
        return (proc.stdout or '').strip()
    except Exception as e:
        print(f"Dialog subprocess error: {e}")
        return ''


def _open_dialog(title, filetypes):
    return _run_dialog(['open', title, filetypes])


def _save_dialog(title, initial_name, filetypes):
    return _run_dialog(['save', title, initial_name, filetypes])


# ══════════════════════════════════════════════════════════════════════════════
# APP STATE
# ══════════════════════════════════════════════════════════════════════════════
# Default starting model (thickness m, Vs m/s) — mirrors Examples/run_FTAN.py
_DEF_THK = [2, 2, 2, 2, 2, 2.5, 2.5, 2.5, 2.5, 5, 5, 5, 5, 5, 5, 5]
_DEF_VS  = [1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000,
            1500, 1500, 1500, 1500, 1500, 1500, 1500, 1500]

state = {
    'file_path':  None,
    'file_kind':  None,       # 'SAC' | 'ASCII' | 'TROMINO'
    'x':          None,       # trace (numpy)
    'dt':         0.00025,
    'dist':       30.0,       # source-receiver distance (m)
    'meta':       {},         # header info for the Info button
    # FTAN parameters
    'Tmin':       0.01,
    'Tmax':       0.1,
    'vel1':       100.0,      # m/s
    'vel2':       1400.0,
    'nfilt':      40,
    'alpha':      25.0,
    'ftan_sc':    60.0,
    'map_kind':   'ftan',     # 'ftan' | 'cwt'
    'w0':         6.0,        # Morlet omega0
    # Computed map
    'amp_grid':   None,       # (n_v, n_T)
    'v_grid':     None,
    'periods':    None,
    # Digitised picks: lists of [T, U(m/s)]
    'picks':      {'disp': [], 'upper': [], 'lower': []},
    # Structural model (UI units: thickness m, Vs m/s)
    'thk_m':      list(_DEF_THK),
    'vs_ms':      list(_DEF_VS),
    'poisson':    0.4,
    'min_vs':     50.0,       # hard floor on Vs (m/s) — no zero/negative Vs
    'max_vs':     4000.0,     # hard ceiling on Vs (m/s) — geologic upper bound
    # Forward result
    'fwd_T':      None, 'fwd_U': None, 'fwd_C': None,
    'fwd_modes':  None,       # [(T,U) mode0, mode1, mode2] for table model
    'inv_modes':  None,       # [(T,U) mode0, mode1, mode2] for best model
    # Tromino raw cache (for stepping through shots)
    'tromino':    None,       # {'Z','w','idc','freq','header_lines'}
    # Inversion results
    'inv_velmod': None,       # best NM model, disba units
    'inv_vs_std': None,
    'inv_best':   None,       # NM scores per instance
    'inv_disp':   None,       # (T, U m/s) of best model
    'init_vs':    None,       # starting Vs (m/s) snapshot at inversion time
    'init_thk':   None,
    # MCMC
    'mcmc_ens':   None,       # (n_kept, n_layers) Vs km/s
    'mcmc_L1':    None,
    'mcmc_acc':   None,
    'mcmc_disp':  None,       # ensemble-median model dispersion (T, U m/s)
    'mcmc_pct':   None,       # dict of percentile profiles (km/s)
    # Synthetic waveform
    'syn':        None,
    'stop_flag':  False,
}


# ══════════════════════════════════════════════════════════════════════════════
# FILE READERS
# ══════════════════════════════════════════════════════════════════════════════
def _read_sac(path):
    """Lightweight pure-python binary SAC reader (no obspy dependency).
    Returns (data float array, dt, meta dict)."""
    with open(path, 'rb') as f:
        raw = f.read()
    if len(raw) < 632:
        raise ValueError("File too short to be a SAC file")

    def parse(endian):
        floats = np.frombuffer(raw[:280],     dtype=endian + 'f4')
        ints   = np.frombuffer(raw[280:440],  dtype=endian + 'i4')
        return floats, ints

    floats, ints = parse('<')
    nvhdr = ints[6]
    if nvhdr not in (6, 7):
        floats, ints = parse('>')
        nvhdr = ints[6]
        endian = '>'
        if nvhdr not in (6, 7):
            raise ValueError("Not a valid SAC file (bad NVHDR)")
    else:
        endian = '<'

    delta = float(floats[0])
    b     = float(floats[5])
    dist  = float(floats[50])      # km, -12345 if unset
    npts  = int(ints[9])
    kstnm = raw[440:448].decode('ascii', 'ignore').strip('\x00 ').strip()

    data = np.frombuffer(raw[632:632 + 4 * npts], dtype=endian + 'f4').astype(float)
    if len(data) < npts:
        raise ValueError("SAC data section truncated")

    # linear detrend
    t = np.arange(npts)
    p = np.polyfit(t, data, 1)
    data = data - np.polyval(p, t)

    meta = {'npts': npts, 'delta': delta, 'b': b, 'station': kstnm,
            'duration': npts * delta}
    if dist is not None and dist > -12000:
        meta['dist_km'] = dist
    return data, delta, meta


def _read_ascii(path, dt_default):
    """ASCII: 2 columns (t, amp) -> dt from t; 1 column (amp) -> dt from UI."""
    arr = np.genfromtxt(path, encoding='unicode_escape')
    arr = np.atleast_2d(arr)
    if arr.shape[0] == 1:
        arr = arr.T
    if arr.shape[1] >= 2 and np.all(np.diff(arr[:, 0]) > 0):
        t = arr[:, 0]; x = arr[:, 1]
        dt = float(np.median(np.diff(t)))
    else:
        x = arr[:, 0]
        dt = float(dt_default)
    x = x - np.polyval(np.polyfit(np.arange(len(x)), x, 1), np.arange(len(x)))
    return x.astype(float), dt, {'npts': len(x), 'delta': dt, 'duration': len(x) * dt}


def _read_tromino(path, header_lines=34, z_col=2, w_col=3, freq=1024):
    """Port of FTANos.import_HVSR. Reads the raw Z channel and trigger (weight)
    column, caches them, and returns the stacked-shot trace by default.
    Individual shots can then be selected via select_tromino_shot()."""
    freq = int(freq)
    Z = np.genfromtxt(path, skip_header=header_lines, usecols=z_col,
                      encoding='unicode_escape')
    w = np.genfromtxt(path, skip_header=header_lines, usecols=w_col,
                      encoding='unicode_escape')
    idc = np.argwhere(w != 0)[:, 0]
    if len(idc) == 0:
        raise ValueError("No triggers found in weight column")
    # cache raw so we can step through shots without re-reading
    state['tromino'] = {'Z': Z, 'w': w, 'idc': idc, 'freq': freq,
                        'header_lines': int(header_lines)}
    # -1 => stack all complete windows (original behaviour)
    return _tromino_trace(-1)


def _tromino_trace(shot):
    """Build a trace from the cached Tromino record.
    shot == -1  -> average (stack) every complete 1 s window (default).
    shot >= 0   -> the single 1 s window that begins at trigger #shot."""
    tr = state['tromino']
    if tr is None:
        raise ValueError("No Tromino record loaded")
    Z, idc, freq = tr['Z'], tr['idc'], tr['freq']
    dt = 1.0 / float(freq)
    n_shots = int(len(idc))

    if shot is not None and shot >= 0:
        if shot >= n_shots:
            raise ValueError("Shot index out of range")
        n1 = int(idc[shot]); n2 = n1 + freq
        if n2 > len(Z):
            raise ValueError("Selected shot window runs past end of record")
        zz = Z[n1:n2].astype(float)
        used = [shot]
    else:
        zz = np.zeros(freq, dtype=float)
        used = []
        for i in range(n_shots):
            n1 = int(idc[i]); n2 = n1 + freq
            if n2 > len(Z):
                continue
            zz = zz + Z[n1:n2]
            used.append(i)
        if not used:
            raise ValueError("No complete trigger windows")
        zz = zz / len(used)

    zz = zz - np.mean(zz)
    meta = {'npts': len(zz), 'delta': dt, 'duration': len(zz) * dt,
            'n_shots': n_shots,
            'shot': ('stack' if shot is None or shot < 0 else int(shot)),
            'stacked_windows': len(used)}
    return zz.astype(float), dt, meta


def _post_load(x, dt, meta, path, kind):
    state.update({'x': x, 'dt': dt, 'meta': meta,
                  'file_path': path, 'file_kind': kind})
    if kind != 'TROMINO':
        state['tromino'] = None
    if 'dist_km' in meta:
        state['dist'] = meta['dist_km'] * 1000.0
    # reset downstream products
    state['amp_grid'] = None
    state['picks'] = {'disp': [], 'upper': [], 'lower': []}
    for k in ('fwd_T', 'fwd_U', 'fwd_C', 'inv_velmod', 'inv_disp',
              'mcmc_ens', 'mcmc_disp', 'mcmc_pct', 'syn'):
        state[k] = None
    return {"success": True, "file": os.path.basename(path),
            "dt": dt, "dist": state['dist'], "meta": meta}


@eel.expose
def open_sac_file():
    fp = _open_dialog("Open SAC file", "SAC files=*.sac|All files=*.*")
    if not fp:
        return {"success": False, "error": "Cancelled"}
    try:
        x, dt, meta = _read_sac(fp)
        return _post_load(x, dt, meta, fp, 'SAC')
    except Exception as e:
        traceback.print_exc()
        return {"success": False, "error": str(e)}


@eel.expose
def open_ascii_file(dt_default):
    fp = _open_dialog("Open ASCII trace",
                      "Text files=*.txt|Data files=*.dat|All files=*.*")
    if not fp:
        return {"success": False, "error": "Cancelled"}
    try:
        x, dt, meta = _read_ascii(fp, dt_default)
        return _post_load(x, dt, meta, fp, 'ASCII')
    except Exception as e:
        traceback.print_exc()
        return {"success": False, "error": str(e)}


@eel.expose
def open_tromino_file(header_lines, z_col, w_col, freq):
    fp = _open_dialog("Open Tromino .dat file",
                      "Tromino files=*.dat|All files=*.*")
    if not fp:
        return {"success": False, "error": "Cancelled"}
    try:
        x, dt, meta = _read_tromino(fp, int(header_lines), int(z_col),
                                    int(w_col), float(freq))
        return _post_load(x, dt, meta, fp, 'TROMINO')
    except Exception as e:
        traceback.print_exc()
        return {"success": False, "error": str(e)}


@eel.expose
def select_tromino_shot(shot):
    """Switch the active trace to a single Tromino shot (>=0) or the stack (-1).
    Reuses the cached record — no file re-read."""
    if state['tromino'] is None:
        return {"success": False, "error": "No Tromino record loaded"}
    try:
        shot = int(shot)
        x, dt, meta = _tromino_trace(shot)
        return _post_load(x, dt, meta, state['file_path'], 'TROMINO')
    except Exception as e:
        traceback.print_exc()
        return {"success": False, "error": str(e)}


@eel.expose
def get_info():
    if state['x'] is None:
        return {"success": False, "error": "No data loaded"}
    m = dict(state['meta'])
    m['file'] = os.path.basename(state['file_path'] or '')
    m['kind'] = state['file_kind']
    m['dist_m'] = state['dist']
    return {"success": True, "meta": m}


@eel.expose
def set_params(p):
    """Update FTAN / trace parameters from the UI."""
    for key in ('Tmin', 'Tmax', 'vel1', 'vel2', 'alpha', 'dist', 'dt',
                'poisson', 'w0'):
        if key in p and p[key] is not None:
            try:
                state[key] = float(p[key])
            except (TypeError, ValueError):
                pass
    if 'nfilt' in p:
        try:
            state['nfilt'] = max(8, int(p['nfilt']))
        except (TypeError, ValueError):
            pass
    if 'map_kind' in p and p['map_kind'] in ('ftan', 'cwt'):
        state['map_kind'] = p['map_kind']
    return {"success": True}


# ══════════════════════════════════════════════════════════════════════════════
# FTAN / CWT MAP  (ported from FTANos.FTAN_a + plot_FTAN)
# ══════════════════════════════════════════════════════════════════════════════
def _times():
    return np.arange(len(state['x'])) * state['dt'] + 1e-12


def _period_array():
    return np.linspace(state['Tmin'], state['Tmax'], state['nfilt'])


def _log_normalise(env, ref):
    """FTANos amplitude scaling: log10, shift so max=100, floor at 40."""
    with np.errstate(divide='ignore', invalid='ignore'):
        a = state['ftan_sc'] * np.log10(env / ref)
    a[~np.isfinite(a)] = -1e10
    a = a + 100.0 - np.max(a)
    a[a < 40.0] = 40.0
    return a


def _ftan_amplitude():
    """Gaussian multiple-filter analysis (classic FTAN). Returns (nT, nt)."""
    x = state['x']
    xi = fft(x)
    freq = fftfreq(len(xi), d=state['dt'])
    periods = _period_array()
    amp = np.zeros((len(periods), len(x)))
    for i, T0 in enumerate(periods):
        f0 = 1.0 / T0
        xi_f0 = xi * np.exp(-state['alpha'] * ((freq - f0) / f0) ** 2)
        env = np.abs(ifft(xi_f0)) / len(x)
        ref = np.max(env) - np.min(np.abs(xi_f0))     # as in FTANos
        amp[i, :] = _log_normalise(env, ref if ref > 0 else np.max(env))
    return amp


def _cwt_amplitude():
    """Continuous Morlet wavelet transform alternative to Gaussian MFA."""
    x = state['x']
    n = len(x)
    xi = fft(x)
    w = 2.0 * np.pi * fftfreq(n, d=state['dt'])
    periods = _period_array()
    w0 = state['w0']
    amp = np.zeros((len(periods), n))
    for i, T0 in enumerate(periods):
        f0 = 1.0 / T0
        s = (w0 + np.sqrt(2.0 + w0 ** 2)) / (4.0 * np.pi * f0)
        psi = np.zeros_like(w)
        pos = w > 0
        psi[pos] = (np.pi ** -0.25) * np.exp(-0.5 * (s * w[pos] - w0) ** 2)
        Wt = ifft(xi * psi * np.sqrt(s))
        env = np.abs(Wt)
        amp[i, :] = _log_normalise(env, np.max(env))
    return amp


@eel.expose
def compute_map():
    """Compute FTAN or CWT amplitude and regrid time->group velocity."""
    if state['x'] is None:
        return {"success": False, "error": "Load a trace first"}
    try:
        amp = _ftan_amplitude() if state['map_kind'] == 'ftan' else _cwt_amplitude()
        t = _times()
        v_grid = np.linspace(state['vel1'], state['vel2'], 700)
        t_q = state['dist'] / v_grid                 # descending in v ascending
        periods = _period_array()
        A = np.zeros((len(v_grid), len(periods)))
        # interp per period column (regular grid — no scattered griddata needed)
        order = np.argsort(t_q)
        for i in range(len(periods)):
            A[order, i] = np.interp(t_q[order], t, amp[i, :],
                                    left=40.0, right=40.0)
        state['amp_grid'] = A
        state['v_grid'] = v_grid
        state['periods'] = periods
        return plot_ftan_map()
    except Exception as e:
        traceback.print_exc()
        return {"success": False, "error": str(e)}


# ══════════════════════════════════════════════════════════════════════════════
# DIGITISATION
# ══════════════════════════════════════════════════════════════════════════════
@eel.expose
def add_pick(T, U, kind='disp', snap=False):
    if kind not in state['picks']:
        return {"success": False, "error": "bad pick kind"}
    T = float(T); U = float(U)
    if snap and state['amp_grid'] is not None:
        # snap U to local amplitude maximum in the nearest period column
        iT = int(np.argmin(np.abs(state['periods'] - T)))
        col = state['amp_grid'][:, iT]
        v = state['v_grid']
        win = (v > U - 0.12 * (state['vel2'] - state['vel1'])) & \
              (v < U + 0.12 * (state['vel2'] - state['vel1']))
        if np.any(win):
            idx = np.where(win)[0]
            U = float(v[idx[np.argmax(col[idx])]])
    state['picks'][kind].append([T, U])
    state['picks'][kind].sort(key=lambda p: p[0])
    return {"success": True, "picks": state['picks'], "T": T, "U": U}


@eel.expose
def undo_pick(kind='disp'):
    if state['picks'].get(kind):
        state['picks'][kind].pop()
    return {"success": True, "picks": state['picks']}


@eel.expose
def clear_picks(kind=None):
    if kind in state['picks']:
        state['picks'][kind] = []
    else:
        state['picks'] = {'disp': [], 'upper': [], 'lower': []}
    return {"success": True, "picks": state['picks']}


@eel.expose
def get_picks():
    return state['picks']


# ══════════════════════════════════════════════════════════════════════════════
# VELOCITY MODEL HELPERS  (ported from FTANos.get_velmod)
# ══════════════════════════════════════════════════════════════════════════════
def _vp_rho_from_vs(Vs_kms, poisson):
    """Vp from Poisson's ratio; density from Gardner's relation.
    rho (g/cm3) = 1.74 * Vp(km/s)^0.25 — the correctly-scaled form of the
    1740*(Vp_m/s)^0.25 kg/m3 relation used in FTANos/Subground_HVSR."""
    Vp = Vs_kms * np.sqrt((1 - poisson) / (0.5 - poisson))
    rho = 1.740 * (np.abs(Vp) + 1e-6) ** 0.25
    return Vp, rho


def _build_velmod(thk_m, vs_ms, poisson):
    """Return disba-format model: [thickness km, Vp km/s, Vs km/s, rho g/cm3]."""
    thk = np.asarray(thk_m, dtype=float) / 1000.0
    Vs = np.asarray(vs_ms, dtype=float) / 1000.0
    Vp, rho = _vp_rho_from_vs(Vs, poisson)
    return np.column_stack([thk, Vp, Vs, rho])


def _get_velmod(velMod, Vs, poisson):
    """In-place Vs update with consistent Vp/rho (port of get_velmod).
    Vs is hard-clipped to [min_vs, max_vs] — negative/zero Vs impossible and the
    geologic upper bound is never exceeded (item viii)."""
    Vs = np.clip(np.abs(np.asarray(Vs, dtype=float)),
                 state['min_vs'] / 1000.0, state['max_vs'] / 1000.0)
    Vp, rho = _vp_rho_from_vs(Vs, poisson)
    velMod[:, 2] = Vs
    velMod[:, 1] = Vp
    velMod[:, 3] = rho
    return velMod


@eel.expose
def set_model(thk_m, vs_ms, poisson):
    try:
        thk = [float(v) for v in thk_m]
        vs  = [float(v) for v in vs_ms]
        if len(thk) != len(vs) or len(thk) < 2:
            return {"success": False, "error": "Need >= 2 layers, equal lengths"}
        state['thk_m'] = thk
        state['vs_ms'] = vs
        state['poisson'] = float(poisson)
        return get_model()
    except Exception as e:
        return {"success": False, "error": str(e)}


def _velmod_rows(vm):
    depth = np.concatenate([[0], np.cumsum(vm[:, 0])])[:-1] * 1000.0
    rows = []
    for i in range(len(vm)):
        rows.append({
            "depth": round(float(depth[i]), 2),
            "thk":   round(float(vm[i, 0] * 1000), 2),
            "rho":   round(float(vm[i, 3] * 1000.0), 0),   # kg/m3 (SI)
            "vp":    round(float(vm[i, 1] * 1000), 1),
            "vs":    round(float(vm[i, 2] * 1000), 1),
        })
    return rows


@eel.expose
def get_model():
    vm = _build_velmod(state['thk_m'], state['vs_ms'], state['poisson'])
    return {"success": True, "rows": _velmod_rows(vm), "poisson": state['poisson']}


@eel.expose
def get_model_view(which='table'):
    """Return model rows for the Initial/Best table toggle (item i).
    which: 'table' (current editable), 'initial' (snapshot at inversion start),
    or 'best' (last NM/MCMC best-fit). 'editable' flags whether the UI should
    allow edits for this view."""
    p = state['poisson']
    if which == 'best' and state['inv_velmod'] is not None:
        vm = np.array(state['inv_velmod'], dtype=float)
        return {"success": True, "rows": _velmod_rows(vm),
                "poisson": p, "editable": False, "which": "best"}
    if which == 'initial' and state['init_vs'] is not None:
        vm = _build_velmod(state['init_thk'], state['init_vs'], p)
        return {"success": True, "rows": _velmod_rows(vm),
                "poisson": p, "editable": False, "which": "initial"}
    # default: current editable table model
    vm = _build_velmod(state['thk_m'], state['vs_ms'], p)
    return {"success": True, "rows": _velmod_rows(vm),
            "poisson": p, "editable": True, "which": "table"}


# ══════════════════════════════════════════════════════════════════════════════
# FORWARD MODEL (vendored dispersion solver)
# ══════════════════════════════════════════════════════════════════════════════
def _forward_disp(velMod, T):
    """Group and phase dispersion for model at periods T (s). Returns m/s."""
    T = np.asarray(T, dtype=float)
    gd = GroupDispersion(*velMod.T)
    cg = gd(T, mode=0, wave="rayleigh")
    U = interp1d(cg[0], cg[1], fill_value="extrapolate")(T) * 1000.0
    try:
        pdisp = PhaseDispersion(*velMod.T)
        cp = pdisp(T, mode=0, wave="rayleigh")
        C = interp1d(cp[0], cp[1], fill_value="extrapolate")(T) * 1000.0
    except Exception:
        C = np.full_like(U, np.nan)
    return U, C


def _model_modes(velMod, nmodes=3, npts=60):
    """Group-velocity dispersion for modes 0..nmodes-1 over a dense period axis.
    Returns a list of (T[s], U[m/s]) tuples (empty arrays where a mode does not
    exist across part of the band). Used to overlay higher harmonics on the FTAN
    map so the fundamental ridge can be told apart from overtones (item ii)."""
    T = np.linspace(state['Tmin'], state['Tmax'], npts)
    out = []
    for m in range(nmodes):
        try:
            gd = GroupDispersion(*velMod.T)
            cg = gd(T, mode=m, wave="rayleigh")
            Tm = np.asarray(cg[0], dtype=float)
            Um = np.asarray(cg[1], dtype=float) * 1000.0
            if len(Tm) >= 2:
                out.append((Tm, Um))
            else:
                out.append((np.array([]), np.array([])))
        except Exception:
            out.append((np.array([]), np.array([])))
    return out


@eel.expose
def forward_model():
    """Forward-model dispersion of the current table model."""
    try:
        vm = _build_velmod(state['thk_m'], state['vs_ms'], state['poisson'])
        if state['picks']['disp']:
            T = np.array([p[0] for p in state['picks']['disp']])
        else:
            T = np.linspace(state['Tmin'], state['Tmax'], 25)
        U, C = _forward_disp(vm, T)
        state['fwd_T'], state['fwd_U'], state['fwd_C'] = T, U, C
        state['fwd_modes'] = _model_modes(vm)          # overtones (item ii)
        rows = [{"f": round(1.0 / t, 3), "T": round(float(t), 4),
                 "U": round(float(u), 1),
                 "C": (round(float(c), 1) if np.isfinite(c) else None)}
                for t, u, c in zip(T, U, C)]
        return {"success": True, "rows": rows}
    except Exception as e:
        traceback.print_exc()
        return {"success": False, "error": str(e)}


# ══════════════════════════════════════════════════════════════════════════════
# OBJECTIVE + NELDER-MEAD  (faithful port of FTANos.fit_disp / nelder_mead /
# Amoeba_crawl, restructured without the class)
# ══════════════════════════════════════════════════════════════════════════════
def _disp_obs():
    """Digitised dispersion: t (s), v (km/s)."""
    pk = state['picks']['disp']
    if len(pk) < 4:
        raise ValueError("Digitise at least 4 dispersion points first")
    arr = np.array(pk, dtype=float)
    return arr[:, 0], arr[:, 1] / 1000.0


def _bounds_penalty(velMod):
    """Multiplicative misfit penalty (>=1) for a model that has to be pushed
    against the geologic Vs bounds. _get_velmod hard-clips Vs to
    [min_vs, max_vs], so the bounds can never be exceeded; this term additionally
    discourages solutions that *want* to leave the range by penalising every
    layer pinned to a rail (item viii)."""
    vs = velMod[:, 2]
    hi = state['max_vs'] / 1000.0
    lo = state['min_vs'] / 1000.0
    pinned = (int(np.count_nonzero(vs >= hi * 0.9999)) +
              int(np.count_nonzero(vs <= lo * 1.0001)))
    return 1.0 + 0.75 * pinned


def _fit_disp(velMod, t_obs, v_obs, max_vs):
    v2 = np.ones_like(v_obs)
    try:
        pd = GroupDispersion(*velMod.T)
        cpr = pd(t_obs, mode=0, wave="rayleigh")
        fm = interp1d(cpr[0], cpr[1], fill_value="extrapolate")
        v2 = fm(t_obs)
    except Exception:
        v2 = 1e9 * (np.copy(v_obs) + 0.5)
    try:
        diff  = np.sqrt(np.mean((v_obs - v2) ** 2))
        diff2 = 6.0 * np.sqrt(np.mean((np.gradient(v_obs) - np.gradient(v2)) ** 2))
        grad  = 8.5 * np.mean(np.abs(np.gradient(v2)))
    except Exception:
        diff  = 2 * np.sqrt((np.mean(v_obs) - np.mean(v2)) ** 2)
        diff2 = np.sqrt(np.mean((np.gradient(v_obs) - np.gradient(v2)) ** 2))
        grad  = 5.5 * (np.sum(np.abs(np.gradient(v2))) / np.size(v2))
    if np.any(v2 > max_vs):
        diff *= 1e2; diff2 *= 1e2
    if np.mean(np.gradient(v2)) < 1e-6:
        diff *= 1e2; diff2 *= 1e2; grad *= 1e2
    return (diff + diff2 + grad) * _bounds_penalty(velMod)


def _L1_norm(velMod, t_obs, v_obs, sigma=None):
    """L1 misfit; if sigma (per-point uncertainty, km/s) is given, residuals
    are inverse-sigma weighted (from FTAN upper/lower bound picks)."""
    try:
        pd = GroupDispersion(*velMod.T)
        cpr = pd(t_obs, mode=0, wave="rayleigh")
        fm = interp1d(cpr[0], cpr[1], fill_value="extrapolate")
        v2 = fm(t_obs)
    except Exception:
        v2 = np.ones_like(t_obs) * 1e9
    grad = np.sum(np.abs(np.gradient(v2))) / np.size(v2)
    resid = np.abs(v_obs - v2)
    if sigma is not None:
        resid = resid / (sigma / np.mean(sigma))   # keeps L1 scale comparable
    return (np.sum(resid) + grad) * _bounds_penalty(velMod)


def _nelder_mead(velMod0, t_obs, v_obs, poisson, max_vs, nm):
    """Port of FTANos.nelder_mead. nm = dict of NM parameters."""
    step   = nm['step'];   alpha = nm['alpha']; gamma = nm['gamma']
    rho    = nm['rho'];    sigma = nm['sigma']
    no_improve_thr  = nm['no_improve_thr']
    no_improv_break = nm['no_improv_break']
    max_iter        = nm['max_iter']

    velMod = np.copy(velMod0)
    x_start = np.copy(velMod[:, 2])
    dim = len(x_start)
    prev_best = _fit_disp(velMod, t_obs, v_obs, max_vs)
    no_improv = 0
    res = [[x_start, prev_best]]

    for i in range(dim):
        x = np.copy(x_start)
        x[i] += step
        vM = _get_velmod(np.copy(velMod), x, poisson)
        res.append([x, _fit_disp(vM, t_obs, v_obs, max_vs)])

    iters = 0
    while True:
        res.sort(key=lambda r: r[1])
        best = res[0][1]
        if max_iter and iters >= max_iter:
            return res[0]
        iters += 1
        if best < prev_best - no_improve_thr:
            no_improv = 0
            prev_best = best
        else:
            no_improv += 1
        if no_improv >= no_improv_break:
            return res[0]

        x0 = np.zeros(dim)
        for tup in res[:-1]:
            x0 += tup[0] / (len(res) - 1)

        xr = x0 + alpha * (x0 - res[-1][0])
        vM = _get_velmod(np.copy(velMod), xr, poisson)
        rscore = _fit_disp(vM, t_obs, v_obs, max_vs)
        if res[0][1] <= rscore < res[-2][1]:
            res[-1] = [xr, rscore]
            continue

        if rscore < res[0][1]:
            xe = x0 + gamma * (x0 - res[-1][0])
            vM = _get_velmod(np.copy(velMod), xe, poisson)
            escore = _fit_disp(vM, t_obs, v_obs, max_vs)
            res[-1] = [xe, escore] if escore < rscore else [xr, rscore]
            continue

        xc = x0 + rho * (x0 - res[-1][0])
        vM = _get_velmod(np.copy(velMod), xc, poisson)
        cscore = _fit_disp(vM, t_obs, v_obs, max_vs)
        if cscore < res[-1][1]:
            res[-1] = [xc, cscore]
            continue

        x1 = res[0][0]
        nres = []
        for tup in res:
            redx = x1 + sigma * (tup[0] - x1)
            vM = _get_velmod(np.copy(velMod), redx, poisson)
            nres.append([redx, _fit_disp(vM, t_obs, v_obs, max_vs)])
        res = nres


@eel.expose
def run_inversion(params):
    """Staggered Nelder-Mead: port of Amoeba_crawl with progress callbacks."""
    try:
        t_obs, v_obs = _disp_obs()
    except Exception as e:
        return {"success": False, "error": str(e)}
    try:
        state['stop_flag'] = False
        poisson  = float(params.get('poisson', state['poisson']))
        state['min_vs'] = float(params.get('min_vs', state['min_vs']))
        state['max_vs'] = float(params.get('max_vs', state['max_vs']))
        max_vs   = state['max_vs'] / 1000.0                        # UI in m/s
        write_table = bool(params.get('write_table', False))
        n_inst   = int(params.get('nm_instances', 18))
        nm = {
            'step':            float(params.get('nm_step', 0.11)),
            'no_improve_thr':  1e-6,
            'no_improv_break': int(params.get('nm_no_improv_break', 100)),
            'max_iter':        int(params.get('nm_max_iter', 500)),
            'alpha':           float(params.get('nm_alpha', 8.0)),
            'gamma':           float(params.get('nm_gamma', 6.0)),
            'rho':             float(params.get('nm_rho', 0.55)),
            'sigma':           float(params.get('nm_sigma', 0.51)),
        }
        velMod = _build_velmod(state['thk_m'], state['vs_ms'], poisson)
        state['init_vs']  = list(state['vs_ms'])
        state['init_thk'] = list(state['thk_m'])
        Vs_original = np.copy(velMod[:, 2])
        nlay = len(Vs_original)

        instances = np.linspace(0.1, 0.8, n_inst)
        Vs_all = np.zeros((n_inst, nlay))
        best = np.zeros(n_inst)
        ultimate_best = np.inf
        ultimate_velMod = None

        for i, f in enumerate(instances):
            if state['stop_flag']:
                break
            velModa = np.copy(velMod)
            velModa[:, 2] = f * Vs_original
            if nlay > 10:
                velModa[10:, 2] *= 2.0        # as in Amoeba_crawl
            velModa = _get_velmod(velModa, velModa[:, 2], poisson)
            result = _nelder_mead(velModa, t_obs, v_obs, poisson, max_vs, nm)
            Vs_all[i, :] = np.clip(np.abs(result[0]),
                                   state['min_vs'] / 1000.0, None)
            best[i] = result[1]
            if best[i] < ultimate_best:
                ultimate_best = best[i]
                ultimate_velMod = _get_velmod(np.copy(velModa),
                                              Vs_all[i, :], poisson)
            try:
                eel.nmProgress(i + 1, n_inst, float(best[i]),
                               float(ultimate_best))
            except Exception:
                pass
            eel.sleep(0.001)

        if ultimate_velMod is None:
            return {"success": False, "error": "No NM instance converged"}

        done = max(1, i + 1 if not state['stop_flag'] else i)
        std = np.std(Vs_all[:done], axis=0)
        state['inv_velmod'] = ultimate_velMod
        state['inv_vs_std'] = std
        state['inv_best'] = best[:done].tolist()

        try:
            U, _C = _forward_disp(ultimate_velMod, t_obs)
            state['inv_disp'] = (t_obs, U)
        except Exception:
            state['inv_disp'] = None
        state['inv_modes'] = _model_modes(ultimate_velMod)   # overtones (item ii)

        _make_synthetic(ultimate_velMod)

        # Only overwrite the editable (initial) table if the user opted in;
        # otherwise the best model lives in inv_velmod and is viewable via the
        # Initial/Best toggle (item i).
        if write_table:
            state['vs_ms'] = [float(v) * 1000.0 for v in ultimate_velMod[:, 2]]

        return {"success": True, "best": float(ultimate_best),
                "scores": state['inv_best'],
                "wrote_table": write_table,
                "L1": float(_L1_norm(ultimate_velMod, t_obs, v_obs))}
    except Exception as e:
        traceback.print_exc()
        return {"success": False, "error": str(e)}


# ══════════════════════════════════════════════════════════════════════════════
# MCMC (port of go_for_a_walk, with optional adaptive acceptance tuning)
# ══════════════════════════════════════════════════════════════════════════════
def _moving_average(a, n=3):
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    return ret[n - 1:] / n


@eel.expose
def run_mcmc(params):
    try:
        t_obs, v_obs = _disp_obs()
    except Exception as e:
        return {"success": False, "error": str(e)}
    try:
        state['stop_flag'] = False
        poisson    = float(params.get('poisson', state['poisson']))
        n_ite      = int(params.get('n_ite', 2000))
        n_burn     = int(params.get('n_burn', 1))
        step_size  = float(params.get('step_size', 0.01))
        step_floor = float(params.get('step_floor', 0.08))
        m_alpha    = float(params.get('mc_alpha', 0.51))
        m_beta     = float(params.get('mc_beta', 1.01))
        adaptive   = bool(params.get('adaptive', True))
        temper     = float(params.get('temper', 0.15))   # temperature fraction
        start_from = params.get('start_from', 'nm')
        use_bounds = bool(params.get('use_bounds', True))
        write_table = bool(params.get('write_table', False))
        state['min_vs'] = float(params.get('min_vs', state['min_vs']))
        state['max_vs'] = float(params.get('max_vs', state['max_vs']))

        # starting model: NM result (default) or the current table model
        if start_from == 'nm' and state['inv_velmod'] is not None:
            vel_v = np.copy(state['inv_velmod'])
            start_used = 'NM result'
        else:
            vel_v = _build_velmod(state['thk_m'], state['vs_ms'], poisson)
            start_used = 'table model'
            if start_from == 'nm':
                start_used += ' (no NM result available)'

        # per-point sigma from digitised FTAN upper/lower bounds (km/s)
        sigma = None
        up, lo = state['picks']['upper'], state['picks']['lower']
        if use_bounds and len(up) >= 2 and len(lo) >= 2:
            au, al = np.array(up, dtype=float), np.array(lo, dtype=float)
            Uu = np.interp(t_obs, au[:, 0], au[:, 1] / 1000.0)
            Ul = np.interp(t_obs, al[:, 0], al[:, 1] / 1000.0)
            sigma = np.clip(np.abs(Uu - Ul) / 2.0, 0.005, None)
        used_bounds = sigma is not None
        if state['init_vs'] is None:
            state['init_vs']  = list(state['vs_ms'])
            state['init_thk'] = list(state['thk_m'])

        nlay = vel_v.shape[0]
        Vs0 = np.copy(vel_v[:, 2])
        step_1 = step_size
        L1_old = _L1_norm(vel_v, t_obs, v_obs, sigma)
        # Metropolis temperature: fixed, scaled to the starting misfit so the
        # exp(-ΔL1/T) test is well conditioned. Acceptance is steered to the
        # target band by adapting the proposal *step* (below), not T — with a
        # tiny fixed step the downhill fraction alone pins acceptance near 0.5,
        # so the step must be free to grow to reach 20–40%.
        T = max(temper * max(L1_old, 1e-9), 1e-9)
        L1_lowest = np.inf
        vel_lowest = np.copy(vel_v)
        ens = [np.copy(vel_v[:, 2])]
        L1array = []
        acc_hist = []
        n_acc_win = 0; n_win = 0

        total = n_burn + n_ite
        for it in range(total):
            if state['stop_flag']:
                break
            production = it >= n_burn
            L1 = _L1_norm(vel_v, t_obs, v_obs, sigma)
            # ── proper Metropolis-Hastings acceptance ─────────────────────────
            # Accept any downhill move; accept an uphill move with probability
            # exp(-ΔL1 / T). (The previous heuristic inverted this — it rejected
            # small uphill steps and accepted large ones, which stalled the walk.)
            accepted = False
            if np.isfinite(L1):
                if L1 <= L1_old:
                    accepted = True
                else:
                    p_acc = np.exp(-(L1 - L1_old) / T)
                    if np.random.uniform(0.0, 1.0) < p_acc:
                        accepted = True

            if accepted:
                L1_old = L1
                Vs0 = np.copy(vel_v[:, 2])
                if production and np.all(np.isfinite(Vs0)):
                    ens.append(np.copy(Vs0))
                    L1array.append(L1)
                if L1 < L1_lowest:
                    L1_lowest = L1
                    vel_lowest = np.copy(vel_v)

            n_win += 1
            n_acc_win += int(accepted)

            # ── step control: tune the proposal scale to a 20–40% acceptance
            # rate. Bigger steps -> bigger ΔL1 -> fewer uphill accepts, so this
            # is a stable negative feedback that self-tunes the walk. ──────────
            if adaptive and n_win >= 50:
                acc = n_acc_win / n_win
                acc_hist.append(acc)
                if acc > 0.40:
                    step_1 = min(step_1 * 1.15, 8.0)   # too many accepts -> larger step
                elif acc < 0.20:
                    step_1 = max(step_1 * 0.85, 1e-3)  # too few accepts -> smaller step
                n_win = 0; n_acc_win = 0

            # propose (FTANos local-mean-drift proposal), clipped to [min,max] Vs
            Vs0a = Vs0
            stdv = step_floor + m_alpha * np.abs(Vs0a) ** m_beta
            local_mean = _moving_average(Vs0a)
            means = -0.5 * (Vs0a[1:-1] - local_mean) / local_mean
            means2 = np.hstack(([0], means, [0]))
            noise = np.random.normal(means2, stdv, nlay) * step_1
            tmp = np.clip(np.abs(Vs0a + noise),
                          state['min_vs'] / 1000.0, state['max_vs'] / 1000.0)
            if np.all(np.isfinite(tmp)) and np.sum(tmp) > 0:
                vel_v = _get_velmod(vel_v, tmp, poisson)

            if it % 25 == 0:
                try:
                    eel.mcmcProgress(it, total, float(L1_old),
                                     float(L1_lowest),
                                     float(acc_hist[-1]) if acc_hist else None,
                                     float(step_1))
                except Exception:
                    pass
                eel.sleep(0.001)

        ens = np.array(ens)
        if len(ens) < 5:
            return {"success": False,
                    "error": "Too few accepted models — increase iterations "
                             "or step size"}
        half = ens[max(1, len(ens) // 2):]        # post burn-half statistics
        pct = {p: np.percentile(half, p, axis=0)
               for p in (2.5, 16, 50, 84, 97.5)}
        state['mcmc_ens'] = ens
        state['mcmc_L1'] = np.array(L1array)
        state['mcmc_acc'] = acc_hist
        state['mcmc_pct'] = pct

        # ensemble-median forward model + synthetic from best
        med_model = _get_velmod(np.copy(vel_v), pct[50], poisson)
        try:
            U, _ = _forward_disp(med_model, t_obs)
            state['mcmc_disp'] = (t_obs, U)
        except Exception:
            state['mcmc_disp'] = None
        state['inv_velmod'] = vel_lowest
        try:
            U, _ = _forward_disp(vel_lowest, t_obs)
            state['inv_disp'] = (t_obs, U)
        except Exception:
            pass
        state['inv_modes'] = _model_modes(vel_lowest)     # overtones (item ii)
        _make_synthetic(vel_lowest)
        # preserve the editable (initial) table unless the user opted in (item i)
        if write_table:
            state['vs_ms'] = [float(v) * 1000.0 for v in vel_lowest[:, 2]]

        return {"success": True,
                "n_kept": int(len(ens)),
                "L1_best": float(L1_lowest),
                "acc": (float(np.mean(acc_hist)) if acc_hist else None),
                "start_used": start_used,
                "wrote_table": write_table,
                "used_bounds": used_bounds}
    except Exception as e:
        traceback.print_exc()
        return {"success": False, "error": str(e)}


@eel.expose
def stop_run():
    state['stop_flag'] = True
    return {"success": True}


# ══════════════════════════════════════════════════════════════════════════════
# SYNTHETIC WAVEFORM  (dispersed synthetic from model group delays)
# ══════════════════════════════════════════════════════════════════════════════
def _make_synthetic(velMod):
    """Build a synthetic trace: observed amplitude spectrum in the FTAN band,
    phase from integrated group delay t_g(f) = dist / U(f) of the model."""
    try:
        x = state['x']; dt = state['dt']; n = len(x)
        T_dense = np.linspace(state['Tmin'], state['Tmax'], 80)
        gd = GroupDispersion(*velMod.T)
        cpr = gd(T_dense, mode=0, wave="rayleigh")
        Tm, Um = cpr[0], cpr[1] * 1000.0          # m/s
        if len(Tm) < 3:
            state['syn'] = None
            return
        f_m = 1.0 / Tm
        idx = np.argsort(f_m)
        f_m, U_m = f_m[idx], Um[idx]
        tg_m = state['dist'] / U_m                # group delay (s)

        freqs = rfftfreq(n, dt)
        X = rfft(x)
        f_lo, f_hi = 1.0 / state['Tmax'], 1.0 / state['Tmin']
        band = (freqs >= f_lo) & (freqs <= f_hi)
        tg = np.interp(freqs, f_m, tg_m,
                       left=tg_m[0], right=tg_m[-1])
        # integrate group delay -> phase
        phi = -2.0 * np.pi * np.concatenate(
            [[0.0], np.cumsum(0.5 * (tg[1:] + tg[:-1]) * np.diff(freqs))])
        # cosine taper at band edges
        taper = np.zeros_like(freqs)
        bw = max(f_hi - f_lo, 1e-9)
        ramp = 0.1 * bw
        fb = freqs[band]
        tp = np.ones_like(fb)
        lo_edge = fb < f_lo + ramp
        hi_edge = fb > f_hi - ramp
        tp[lo_edge] = 0.5 * (1 - np.cos(np.pi * (fb[lo_edge] - f_lo) / ramp))
        tp[hi_edge] = 0.5 * (1 - np.cos(np.pi * (f_hi - fb[hi_edge]) / ramp))
        taper[band] = tp
        S = np.abs(X) * taper * np.exp(1j * phi)
        syn = irfft(S, n)
        m_obs = np.max(np.abs(x)); m_syn = np.max(np.abs(syn))
        if m_syn > 0:
            syn = syn * (m_obs / m_syn)
        state['syn'] = syn
    except Exception:
        traceback.print_exc()
        state['syn'] = None


# ══════════════════════════════════════════════════════════════════════════════
# PLOTS
# ══════════════════════════════════════════════════════════════════════════════
BG = '#16181d'
FG = '#a0a0b0'


def _dark_ax(ax):
    ax.set_facecolor('#1a1d22')
    ax.tick_params(colors=FG, labelsize=8)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    for sp in ax.spines.values():
        sp.set_edgecolor('#444')
    ax.grid(True, alpha=0.18, color='#888')


def _render_to_b64(fig):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode()


def _axes_bbox(ax):
    bb = ax.get_position()
    return {"x0": bb.x0, "y0": bb.y0, "x1": bb.x1, "y1": bb.y1}


@eel.expose
def plot_waveform(show_syn=True):
    if state['x'] is None:
        return {"success": False, "error": "No data"}
    try:
        t = _times()
        x = state['x']
        stride = max(1, len(t) // 8000)
        fig, ax = plt.subplots(figsize=(7.4, 2.1))
        fig.patch.set_facecolor(BG)
        _dark_ax(ax)
        ax.plot(t[::stride], x[::stride], color='#60a5fa', lw=0.6,
                label='Observed', zorder=3)
        if show_syn and state['syn'] is not None:
            ax.plot(t[::stride], state['syn'][::stride], color='#fbbf24',
                    lw=0.7, alpha=0.85, label='Synthetic (inverted model)',
                    zorder=2)
        ax.set_xlabel("Time (s)", fontsize=8)
        ax.set_ylabel("Amp", fontsize=8)
        ax.set_xlim(t[0], t[-1])
        leg = ax.legend(fontsize=7, framealpha=0.15, loc='upper right')
        for txt in leg.get_texts():
            txt.set_color('#d0d0d8')
        fig.canvas.draw()
        ymin, ymax = ax.get_ylim()
        return {"success": True, "image": _render_to_b64(fig),
                "axes_norm": _axes_bbox(ax),
                "data_bounds": {"xmin": float(t[0]), "xmax": float(t[-1]),
                                "ymin": float(ymin), "ymax": float(ymax)}}
    except Exception as e:
        traceback.print_exc()
        return {"success": False, "error": str(e)}


@eel.expose
def plot_spectrum(show_syn=True):
    if state['x'] is None:
        return {"success": False, "error": "No data"}
    try:
        x = state['x']
        freqs = rfftfreq(len(x), state['dt'])
        A = np.abs(rfft(x)) / len(x)
        fig, ax = plt.subplots(figsize=(4.6, 2.1))
        fig.patch.set_facecolor(BG)
        _dark_ax(ax)
        pos = freqs > 0
        ax.semilogx(freqs[pos], A[pos], color='#6bcb77', lw=0.8,
                    label='Observed')
        # synthetic spectral response of the inverted-model synthetic (item vii)
        if show_syn and state['syn'] is not None and len(state['syn']) == len(x):
            As = np.abs(rfft(state['syn'])) / len(x)
            ax.semilogx(freqs[pos], As[pos], color='#fbbf24', lw=0.8,
                        alpha=0.85, label='Synthetic')
            leg = ax.legend(fontsize=6.5, framealpha=0.15, loc='upper right')
            for txt in leg.get_texts():
                txt.set_color('#d0d0d8')
        # highlight FTAN band
        ax.axvspan(1.0 / state['Tmax'], 1.0 / state['Tmin'],
                   color='#3b82f6', alpha=0.12)
        ax.set_xlabel("Frequency (Hz)", fontsize=8)
        ax.set_ylabel("Fourier Amp", fontsize=8)
        fig.canvas.draw()
        ymin, ymax = ax.get_ylim()
        xmin, xmax = ax.get_xlim()
        return {"success": True, "image": _render_to_b64(fig),
                "axes_norm": _axes_bbox(ax),
                "data_bounds": {"xmin": float(np.log10(max(xmin, 1e-12))),
                                "xmax": float(np.log10(xmax)),
                                "ymin": float(ymin), "ymax": float(ymax),
                                "logx": True}}
    except Exception as e:
        traceback.print_exc()
        return {"success": False, "error": str(e)}


@eel.expose
def plot_ftan_map(vmax=None, show_overtones=True):
    if state['amp_grid'] is None:
        return {"success": False, "error": "Compute the map first"}
    try:
        A = state['amp_grid']
        T1, T2 = state['Tmin'], state['Tmax']
        v1, v2 = state['vel1'], state['vel2']
        # colour range: floor fixed at 40 (the FTANos amplitude floor); vmax is
        # slider-controlled so the fundamental ridge can be made to stand out by
        # pulling the ceiling down (item vi).
        amp_lo, amp_hi = 40.0, float(np.nanmax(A))
        if vmax is not None:
            try:
                vmax = float(vmax)
                if amp_lo < vmax <= amp_hi:
                    amp_hi = vmax
            except (TypeError, ValueError):
                pass
        fig, ax = plt.subplots(figsize=(6.4, 5.4))
        fig.patch.set_facecolor(BG)
        im = ax.imshow(A, origin='lower', extent=[T1, T2, v1, v2],
                       aspect='auto', cmap='magma', vmin=amp_lo, vmax=amp_hi)
        _dark_ax(ax)
        ax.grid(False)
        cb = fig.colorbar(im, ax=ax, orientation='horizontal', pad=0.13,
                          fraction=0.05)
        cb.ax.tick_params(colors=FG, labelsize=7)
        cb.outline.set_edgecolor('#444')
        title = ('FTAN (Gaussian MFA)' if state['map_kind'] == 'ftan'
                 else 'CWT (Morlet)')
        ax.set_title(title, color=FG, fontsize=9)
        ax.set_xlabel("Period (s)", fontsize=9)
        ax.set_ylabel("Group velocity (m/s)", fontsize=9)

        # overlays: picks
        styles = {'disp':  dict(marker='o', c='#22d3ee', s=16, label='Disp. curve'),
                  'upper': dict(marker='v', c='#a3e635', s=14, label='Upper bound'),
                  'lower': dict(marker='^', c='#f472b6', s=14, label='Lower bound')}
        for kind, stl in styles.items():
            pk = state['picks'][kind]
            if pk:
                arr = np.array(pk)
                ax.scatter(arr[:, 0], arr[:, 1], zorder=5,
                           edgecolors='k', linewidths=0.3, **stl)

        # overlays: higher-order harmonics (modes 1,2) to identify the
        # fundamental (item ii). Mode 0 is drawn by the dispersion lines below.
        if show_overtones:
            mode_ls = {1: '--', 2: ':'}
            for src, col, tag in ((state['fwd_modes'], '#cbd5e1', 'table'),
                                  (state['inv_modes'], '#fb923c', 'best')):
                if not src:
                    continue
                for m in (1, 2):
                    if m < len(src) and len(src[m][0]) >= 2:
                        Tm, Um = src[m]
                        ax.plot(Tm, Um, color=col, lw=1.0, ls=mode_ls[m],
                                alpha=0.8, zorder=3,
                                label='%s mode %d' % (tag, m))

        # overlays: forward + inverted dispersion (fundamental, mode 0)
        if state['fwd_T'] is not None:
            ax.plot(state['fwd_T'], state['fwd_U'], color='#e0e0e0', lw=1.4,
                    ls='--', label='Forward (table model)', zorder=4)
        if state['inv_disp'] is not None:
            ax.plot(state['inv_disp'][0], state['inv_disp'][1],
                    color='#fbbf24', lw=1.8, label='Best inversion', zorder=4)
        if state['mcmc_disp'] is not None:
            ax.plot(state['mcmc_disp'][0], state['mcmc_disp'][1],
                    color='#34d399', lw=1.4, ls=':',
                    label='MCMC median', zorder=4)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            leg = ax.legend(fontsize=7, framealpha=0.2, loc='upper right')
            for txt in leg.get_texts():
                txt.set_color('#d0d0d8')
        ax.set_xlim(T1, T2)
        ax.set_ylim(v1, v2)
        fig.canvas.draw()
        return {"success": True, "image": _render_to_b64(fig),
                "axes_norm": _axes_bbox(ax),
                "data_bounds": {"xmin": T1, "xmax": T2,
                                "ymin": v1, "ymax": v2}}
    except Exception as e:
        traceback.print_exc()
        return {"success": False, "error": str(e)}


@eel.expose
def plot_profile(v_min=None, v_max=None, d_min=None, d_max=None):
    """Vs-depth profile: initial model, NM best +/- std, MCMC percentile fan."""
    try:
        fig, ax = plt.subplots(figsize=(3.1, 5.4))
        fig.patch.set_facecolor(BG)
        _dark_ax(ax)

        def stair(thk_m, vs_ms):
            thk = np.asarray(thk_m, dtype=float)
            d1 = np.cumsum(thk)
            dd = np.empty(2 * len(thk))
            dd[0::2] = d1 - thk
            dd[1::2] = d1
            return np.repeat(np.asarray(vs_ms, dtype=float), 2), dd

        plotted = False
        # current/table model
        v, d = stair(state['thk_m'], state['vs_ms'])
        ax.plot(v, d, color='#e0e0e0', lw=1.6, label='Current model')
        plotted = True
        # initial model at inversion time
        if state['init_vs'] is not None:
            v0, d0 = stair(state['init_thk'], state['init_vs'])
            ax.plot(v0, d0, color='#6b7280', lw=1.2, ls='--', label='Initial')
        # NM best ± std
        if state['inv_velmod'] is not None:
            vm = state['inv_velmod']
            thk = vm[:, 0] * 1000.0
            vs = vm[:, 2] * 1000.0
            vb, db = stair(thk, vs)
            if state['inv_vs_std'] is not None:
                sd = np.repeat(state['inv_vs_std'] * 1000.0, 2)
                ax.fill_betweenx(db, vb - sd, vb + sd, color='#fbbf24',
                                 alpha=0.18)
            ax.plot(vb, db, color='#fbbf24', lw=1.8, label='Best fit')
        # MCMC fan
        if state['mcmc_pct'] is not None and state['inv_velmod'] is not None:
            thk = state['inv_velmod'][:, 0] * 1000.0
            p = state['mcmc_pct']
            v05, d05 = stair(thk, p[2.5] * 1000.0)
            v95, _   = stair(thk, p[97.5] * 1000.0)
            v16, _   = stair(thk, p[16] * 1000.0)
            v84, _   = stair(thk, p[84] * 1000.0)
            v50, _   = stair(thk, p[50] * 1000.0)
            ax.fill_betweenx(d05, v05, v95, color='#34d399', alpha=0.10)
            ax.fill_betweenx(d05, v16, v84, color='#34d399', alpha=0.18)
            ax.plot(v50, d05, color='#34d399', lw=1.4, ls=':',
                    label='MCMC median')

        ax.set_xlabel("Vs (m/s)", fontsize=8)
        ax.set_ylabel("Depth (m)", fontsize=8)
        dmax_data = float(np.sum(state['thk_m']))
        ax.set_ylim(dmax_data if d_max is None else float(d_max),
                    0 if d_min is None else float(d_min))
        if v_min is not None or v_max is not None:
            lo = float(v_min) if v_min is not None else 0
            hi = float(v_max) if v_max is not None else None
            ax.set_xlim(lo, hi)
        if plotted:
            leg = ax.legend(fontsize=6.5, framealpha=0.15, loc='lower left')
            for txt in leg.get_texts():
                txt.set_color('#d0d0d8')
        return {"success": True, "image": _render_to_b64(fig)}
    except Exception as e:
        traceback.print_exc()
        return {"success": False, "error": str(e)}


# ══════════════════════════════════════════════════════════════════════════════
# SAVE / EXPORT
# ══════════════════════════════════════════════════════════════════════════════
@eel.expose
def save_dispersion():
    pk = state['picks']['disp']
    if not pk:
        return {"success": False, "error": "No dispersion picks"}
    base = os.path.basename(state['file_path'] or 'trace')
    fp = _save_dialog("Save dispersion curve", base + ".disp",
                      "Dispersion files=*.disp|All files=*.*")
    if not fp:
        return {"success": False, "error": "Cancelled"}
    arr = np.array(pk)
    np.savetxt(fp, arr)              # T (s), U (m/s) — FTANos .disp format
    return {"success": True, "path": fp}


@eel.expose
def load_dispersion():
    fp = _open_dialog("Load dispersion curve (.disp)",
                      "Dispersion files=*.disp|All files=*.*")
    if not fp:
        return {"success": False, "error": "Cancelled"}
    try:
        arr = np.atleast_2d(np.genfromtxt(fp))
        state['picks']['disp'] = [[float(a), float(b)] for a, b in arr[:, :2]]
        state['picks']['disp'].sort(key=lambda p: p[0])
        return {"success": True, "picks": state['picks']}
    except Exception as e:
        return {"success": False, "error": str(e)}


@eel.expose
def save_model():
    fp = _save_dialog("Save velocity model", "velocity_model.csv",
                      "CSV files=*.csv")
    if not fp:
        return {"success": False, "error": "Cancelled"}
    try:
        vm = _build_velmod(state['thk_m'], state['vs_ms'], state['poisson'])
        std = state['inv_vs_std']
        # export in SI: m, m/s, kg/m3
        out = np.copy(vm)
        out[:, 0] *= 1000.0   # thickness m
        out[:, 1] *= 1000.0   # Vp m/s
        out[:, 2] *= 1000.0   # Vs m/s
        out[:, 3] *= 1000.0   # rho kg/m3
        hdr = "thickness_m,Vp_ms,Vs_ms,rho_kgm3" + \
              (",Vs_std_ms" if std is not None else "")
        cols = [out]
        if std is not None:
            cols.append(std.reshape(-1, 1) * 1000.0)
        np.savetxt(fp, np.hstack(cols), delimiter=",", header=hdr, comments='')
        return {"success": True, "path": fp}
    except Exception as e:
        return {"success": False, "error": str(e)}


@eel.expose
def save_mcmc():
    if state['mcmc_ens'] is None:
        return {"success": False, "error": "Run MCMC first"}
    fp = _save_dialog("Save MCMC ensemble", "mcmc_ensemble.csv",
                      "CSV files=*.csv")
    if not fp:
        return {"success": False, "error": "Cancelled"}
    try:
        ens = state['mcmc_ens'] * 1000.0     # m/s (SI)
        hdr = ",".join([f"Vs_L{i+1}_ms" for i in range(ens.shape[1])])
        np.savetxt(fp, ens, delimiter=",", header=hdr, comments='')
        return {"success": True, "path": fp, "n": int(len(ens))}
    except Exception as e:
        return {"success": False, "error": str(e)}


@eel.expose
def save_map_svg():
    if state['amp_grid'] is None:
        return {"success": False, "error": "Compute the map first"}
    fp = _save_dialog("Save FTAN map as SVG", "ftan_map.svg", "SVG files=*.svg")
    if not fp:
        return {"success": False, "error": "Cancelled"}
    try:
        A = state['amp_grid']
        fig, ax = plt.subplots(figsize=(7, 5.6))
        fig.patch.set_facecolor(BG)
        im = ax.imshow(A, origin='lower',
                       extent=[state['Tmin'], state['Tmax'],
                               state['vel1'], state['vel2']],
                       aspect='auto', cmap='magma')
        _dark_ax(ax); ax.grid(False)
        fig.colorbar(im, ax=ax, orientation='horizontal', pad=0.12,
                     fraction=0.05)
        ax.set_xlabel("Period (s)"); ax.set_ylabel("Group velocity (m/s)")
        fig.savefig(fp, format='svg', facecolor=fig.get_facecolor())
        plt.close(fig)
        return {"success": True, "path": fp}
    except Exception as e:
        return {"success": False, "error": str(e)}


# ══════════════════════════════════════════════════════════════════════════════
# STARTUP
# ══════════════════════════════════════════════════════════════════════════════
eel.init(os.path.join(HERE, 'web'))

if __name__ == '__main__':
    eel.start('index.html', size=(1560, 1000))
