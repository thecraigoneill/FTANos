# dispersion.py
# ══════════════════════════════════════════════════════════════════════════════
# Self-contained Rayleigh/Love surface-wave dispersion solver.
#
# This vendors the surf96 / Dunkin's-matrix algorithm so FTANos Web no longer
# depends on the external `disba` package. The numerical routines are a faithful
# port of disba's _cps/_surf96.py (Russell & Herrmann, "Computer Programs in
# Seismology", Vol. IV; MIT-licensed disba by Keurfon Luu), lightly reorganised.
#
# numba is OPTIONAL. If numba is installed the inner loops are JIT-compiled for
# speed; if it is not, a no-op `jitted` decorator is used and everything runs in
# pure NumPy/Python (slower, but with zero compiled dependencies).
#
# Public API (drop-in replacement for the disba classes used by FTAN_Viewer):
#     PhaseDispersion(thickness, velocity_p, velocity_s, density)(t, mode, wave)
#     GroupDispersion(thickness, velocity_p, velocity_s, density)(t, mode, wave)
# both return a DispersionCurve namedtuple (period, velocity, mode, wave, type),
# indexable as [0]=period, [1]=velocity — matching disba.
# ══════════════════════════════════════════════════════════════════════════════

from collections import namedtuple
import numpy as np

# ── optional-numba shim ───────────────────────────────────────────────────────
try:
    from numba import jit as _numba_jit
    HAVE_NUMBA = True

    def jitted(*args, **kwargs):
        kwargs.update({"nopython": True, "nogil": True,
                       "fastmath": True, "cache": True})
        return _numba_jit(*args, **kwargs)
except Exception:                                   # numba absent -> no-op
    HAVE_NUMBA = False

    def jitted(*args, **kwargs):
        # Support both @jitted and @jitted(...) usage.
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def _wrap(func):
            return func
        return _wrap


class DispersionError(Exception):
    pass


DispersionCurve = namedtuple(
    "DispersionCurve", ("period", "velocity", "mode", "wave", "type"))

_IFUNC = {"love": 1, "rayleigh": 2}
twopi = 2.0 * np.pi


# ══════════════════════════════════════════════════════════════════════════════
# LOW-LEVEL NUMERICAL KERNELS  (ported from disba _cps/_surf96.py)
# ══════════════════════════════════════════════════════════════════════════════
@jitted
def normc(ee, nmat):
    """Normalize Haskell or Dunkin vectors."""
    t1 = 0.0
    for i in range(nmat):
        t1 = max(t1, np.abs(ee[i]))
    if t1 < 1.0e-40:
        t1 = 1.0
    for i in range(nmat):
        ee[i] /= t1
    ex = np.log(t1)
    return ee, ex


@jitted
def dnka(wvno2, gam, gammk, rho, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz, ca):
    """Dunkin's matrix."""
    gamm1 = gam - 1.0
    twgm1 = gam + gamm1
    gmgmk = gam * gammk
    gmgm1 = gam * gamm1
    gm1sq = gamm1 * gamm1

    rho2 = rho * rho
    a0pq = a0 - cpcq
    t = -2.0 * wvno2

    ca[0, 0] = cpcq - 2.0 * gmgm1 * a0pq - gmgmk * xz - wvno2 * gm1sq * wy
    ca[0, 1] = (wvno2 * cpy - cqx) / rho
    ca[0, 2] = -(twgm1 * a0pq + gammk * xz + wvno2 * gamm1 * wy) / rho
    ca[0, 3] = (cpz - wvno2 * cqw) / rho
    ca[0, 4] = -(2.0 * wvno2 * a0pq + xz + wvno2 * wvno2 * wy) / rho2

    ca[1, 0] = (gmgmk * cpz - gm1sq * cqw) * rho
    ca[1, 1] = cpcq
    ca[1, 2] = gammk * cpz - gamm1 * cqw
    ca[1, 3] = -wz
    ca[1, 4] = ca[0, 3]

    ca[3, 0] = (gm1sq * cpy - gmgmk * cqx) * rho
    ca[3, 1] = -xy
    ca[3, 2] = gamm1 * cpy - gammk * cqx
    ca[3, 3] = ca[1, 1]
    ca[3, 4] = ca[0, 1]

    ca[4, 0] = (
        -(2.0 * gmgmk * gm1sq * a0pq + gmgmk * gmgmk * xz + gm1sq * gm1sq * wy) * rho2
    )
    ca[4, 1] = ca[3, 0]
    ca[4, 2] = (
        -(gammk * gamm1 * twgm1 * a0pq + gam * gammk * gammk * xz + gamm1 * gm1sq * wy)
        * rho
    )
    ca[4, 3] = ca[1, 0]
    ca[4, 4] = ca[0, 0]

    ca[2, 0] = t * ca[4, 2]
    ca[2, 1] = t * ca[3, 2]
    ca[2, 2] = a0 + 2.0 * (cpcq - ca[0, 0])
    ca[2, 3] = t * ca[1, 2]
    ca[2, 4] = t * ca[0, 2]

    return ca


@jitted
def var(p, q, ra, rb, wvno, xka, xkb, dpth):
    """Find variables cosP, cosQ, sinP, sinQ..."""
    pex = 0.0
    if wvno < xka:
        sinp = np.sin(p)
        w = sinp / ra
        x = -ra * sinp
        cosp = np.cos(p)
    elif wvno == xka:
        cosp = 1.0
        w = dpth
        x = 0.0
    elif wvno > xka:
        pex = p
        fac = np.exp(-2.0 * p) if p < 16.0 else 0.0
        cosp = (1.0 + fac) * 0.5
        sinp = (1.0 - fac) * 0.5
        w = sinp / ra
        x = ra * sinp

    sex = 0.0
    if wvno < xkb:
        sinq = np.sin(q)
        y = sinq / rb
        z = -rb * sinq
        cosq = np.cos(q)
    elif wvno == xkb:
        cosq = 1.0
        y = dpth
        z = 0.0
    elif wvno > xkb:
        sex = q
        fac = np.exp(-2.0 * q) if q < 16.0 else 0.0
        cosq = (1.0 + fac) * 0.5
        sinq = (1.0 - fac) * 0.5
        y = sinq / rb
        z = rb * sinq

    exa = pex + sex
    a0 = np.exp(-exa) if exa < 60.0 else 0.0
    cpcq = cosp * cosq
    cpy = cosp * y
    cpz = cosp * z
    cqw = cosq * w
    cqx = cosq * x
    xy = x * y
    xz = x * z
    wy = w * y
    wz = w * z

    qmp = sex - pex
    fac = np.exp(qmp) if qmp > -40.0 else 0.0
    cosq *= fac
    y *= fac
    z *= fac

    return w, cosp, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz


@jitted
def dltar1(wvno, omega, d, a, b, rho, llw):
    """Love-wave period equation."""
    beta1 = b[-1]
    rho1 = rho[-1]
    xkb = omega / beta1
    wvnop = wvno + xkb
    wvnom = np.abs(wvno - xkb)
    rb = np.sqrt(wvnop * wvnom)
    e1 = rho1 * rb
    e2 = 1.0 / (beta1 * beta1)

    for m in range(len(d) - 2, llw, -1):
        beta1 = b[m]
        rho1 = rho[m]
        xmu = rho1 * beta1 * beta1
        xkb = omega / beta1
        wvnop = wvno + xkb
        wvnom = np.abs(wvno - xkb)
        rb = np.sqrt(wvnop * wvnom)
        q = d[m] * rb

        if wvno < xkb:
            sinq = np.sin(q)
            y = sinq / rb
            z = -rb * sinq
            cosq = np.cos(q)
        elif wvno == xkb:
            cosq = 1.0
            y = d[m]
            z = 0.0
        else:
            fac = np.exp(-2.0 * q) if q < 16.0 else 0.0
            cosq = (1.0 + fac) * 0.5
            sinq = (1.0 - fac) * 0.5
            y = sinq / rb
            z = rb * sinq

        e10 = e1 * cosq + e2 * xmu * z
        e20 = e1 * y / xmu + e2 * cosq
        xnor = np.abs(e10)
        ynor = np.abs(e20)
        xnor = max(xnor, ynor)
        if xnor < 1.0e-40:
            xnor = 1.0
        e1 = e10 / xnor
        e2 = e20 / xnor

    return e1


@jitted
def dltar4(wvno, omega, d, a, b, rho, llw, ca):
    """Rayleigh-wave period equation (Dunkin's matrix)."""
    e = np.zeros(5, dtype=np.float64)
    ee = np.zeros(5, dtype=np.float64)

    omega = max(omega, 1.0e-4)
    wvno2 = wvno * wvno
    xka = omega / a[-1]
    xkb = omega / b[-1]
    wvnop = wvno + xka
    wvnom = np.abs(wvno - xka)
    ra = np.sqrt(wvnop * wvnom)
    wvnop = wvno + xkb
    wvnom = np.abs(wvno - xkb)
    rb = np.sqrt(wvnop * wvnom)
    t = b[-1] / omega

    gammk = 2.0 * t * t
    gam = gammk * wvno2
    gamm1 = gam - 1.0
    rho1 = rho[-1]
    e[0] = rho1 * rho1 * (gamm1 * gamm1 - gam * gammk * ra * rb)
    e[1] = -rho1 * ra
    e[2] = rho1 * (gamm1 - gammk * ra * rb)
    e[3] = rho1 * rb
    e[4] = wvno2 - ra * rb

    for m in range(len(d) - 2, llw, -1):
        xka = omega / a[m]
        xkb = omega / b[m]
        t = b[m] / omega
        gammk = 2.0 * t * t
        gam = gammk * wvno2
        wvnop = wvno + xka
        wvnom = np.abs(wvno - xka)
        ra = np.sqrt(wvnop * wvnom)
        wvnop = wvno + xkb
        wvnom = np.abs(wvno - xkb)
        rb = np.sqrt(wvnop * wvnom)

        dpth = d[m]
        rho1 = rho[m]
        p = ra * dpth
        q = rb * dpth

        _, _, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz = var(
            p, q, ra, rb, wvno, xka, xkb, dpth)

        ca = dnka(wvno2, gam, gammk, rho1, a0, cpcq, cpy, cpz, cqw, cqx,
                  xy, xz, wy, wz, ca)

        for i in range(5):
            ee[i] = 0.0
            for j in range(5):
                ee[i] += e[j] * ca[j, i]

        ee, _ = normc(ee, 5)
        for i in range(5):
            e[i] = ee[i]

    if llw == 0:
        xka = omega / a[0]
        wvnop = wvno + xka
        wvnom = np.abs(wvno - xka)
        ra = np.sqrt(wvnop * wvnom)
        dpth = d[0]
        rho1 = rho[0]
        p = ra * dpth
        w, cosp, _, _, _, _, _, _, _, _, _, _ = var(
            p, q, ra, 1.0e-5, wvno, xka, xkb, dpth)
        dlt = cosp * e[0] - rho1 * w * e[1]
    else:
        dlt = e[0]

    return dlt


@jitted
def dltar(wvno, omega, d, a, b, rho, ifunc, llw, ca):
    """Select Rayleigh or Love wave period equation."""
    if ifunc == 1:
        return dltar1(wvno, omega, d, a, b, rho, llw)
    else:
        return dltar4(wvno, omega, d, a, b, rho, llw, ca)


@jitted
def nevill(t, c1, c2, del1, del2, d, a, b, rho, ifunc, llw, ca):
    """Hybrid method for refining root once it has been bracketted."""
    x = np.zeros(20, dtype=np.float64)
    y = np.zeros(20, dtype=np.float64)

    omega = twopi / t
    c3 = 0.5 * (c1 + c2)
    del3 = dltar(omega / c3, omega, d, a, b, rho, ifunc, llw, ca)
    nev = 1
    nctrl = 1

    while True:
        nctrl += 1
        if nctrl >= 100:
            break

        if c3 < min(c1, c2) or c3 > max(c1, c2):
            nev = 0
            c3 = 0.5 * (c1 + c2)
            del3 = dltar(omega / c3, omega, d, a, b, rho, ifunc, llw, ca)

        s13 = del1 - del3
        s32 = del3 - del2

        if np.sign(del3) * np.sign(del1) < 0.0:
            c2 = c3
            del2 = del3
        else:
            c1 = c3
            del1 = del3

        if np.abs(c1 - c2) <= 1.0e-6 * c1:
            break

        if np.sign(s13) != np.sign(s32):
            nev = 0

        ss1 = np.abs(del1)
        s1 = 0.01 * ss1
        ss2 = np.abs(del2)
        s2 = 0.01 * ss2
        if s1 > ss2 or s2 > ss1 or nev == 0:
            c3 = 0.5 * (c1 + c2)
            del3 = dltar(omega / c3, omega, d, a, b, rho, ifunc, llw, ca)
            nev = 1
            m = 1
        else:
            if nev == 2:
                x[m - 1] = c3
                y[m - 1] = del3
            else:
                x[0] = c1
                y[0] = del1
                x[1] = c2
                y[1] = del2
                m = 1

            flag = 1
            for kk in range(m):
                j = m - kk
                denom = y[m] - y[j]
                if np.abs(denom) < 1.0e-10 * np.abs(y[m]):
                    flag = 0
                    break
                else:
                    x[j - 1] = (-y[j - 1] * x[j] + y[m] * x[j - 1]) / denom

            if flag:
                c3 = x[0]
                del3 = dltar(omega / c3, omega, d, a, b, rho, ifunc, llw, ca)
                nev = 2
                m += 1
                m = min(m, 10)
            else:
                c3 = 0.5 * (c1 + c2)
                del3 = dltar(omega / c3, omega, d, a, b, rho, ifunc, llw, ca)
                nev = 1
                m = 1

    return c3


@jitted
def getsol(t1, c1, clow, dc, cm, betmx, ifirst, del1st, d, a, b, rho, ifunc, llw, ca):
    """Bracket dispersion curve and then refine it."""
    omega = twopi / t1
    del1 = dltar(omega / c1, omega, d, a, b, rho, ifunc, llw, ca)
    del1st = del1 if ifirst else del1st
    idir = -1.0 if not ifirst and np.sign(del1st) * np.sign(del1) < 0.0 else 1.0

    while True:
        c2 = c1 + idir * dc

        if c2 <= clow:
            idir = 1.0
            c1 = clow
        else:
            omega = twopi / t1
            del2 = dltar(omega / c2, omega, d, a, b, rho, ifunc, llw, ca)

            if np.sign(del1) != np.sign(del2):
                c1 = nevill(t1, c1, c2, del1, del2, d, a, b, rho, ifunc, llw, ca)
                iret = c1 > betmx
                break

            c1 = c2
            del1 = del2

            iret = c1 < cm or c1 >= betmx + dc
            if iret:
                break

    return c1, del1st, iret


@jitted
def gtsolh(a, b):
    """Starting solution."""
    c = 0.95 * b
    for _ in range(5):
        gamma = b / a
        kappa = c / b
        k2 = kappa ** 2
        gk2 = (gamma * kappa) ** 2
        fac1 = np.sqrt(1.0 - gk2)
        fac2 = np.sqrt(1.0 - k2)
        fr = (2.0 - k2) ** 2 - 4.0 * fac1 * fac2
        frp = -4.0 * (2.0 - k2) * kappa
        frp += 4.0 * fac2 * gamma * gamma * kappa / fac1
        frp += 4.0 * fac1 * kappa / fac2
        frp /= b
        c -= fr / frp
    return c


@jitted
def getc(t, d, a, b, rho, mode, ifunc, dc):
    """Get phase velocity dispersion curve."""
    kmax = len(t)
    c = np.zeros(kmax, dtype=np.float64)
    cg = np.zeros(kmax, dtype=np.float64)
    ca = np.empty((5, 5), dtype=np.float64)

    llw = 0 if b[0] <= 0.0 else -1

    betmx = -1.0e20
    betmn = 1.0e20
    mmax = len(d)
    jmn = 0
    jsol = False
    for i in range(mmax):
        if b[i] > 0.01 and b[i] < betmn:
            betmn = b[i]
            jmn = i
            jsol = False
        elif b[i] < 0.01 and a[i] < betmn:
            betmn = a[i]
            jmn = i
            jsol = True
        betmx = max(betmx, b[i])

    cc = betmn if jsol else gtsolh(a[jmn], b[jmn])
    cc *= 0.9
    c1 = cc
    cm = cc

    one = 1.0e-2
    onea = 1.5
    for iq in range(mode + 1):
        ibeg = 0
        iend = kmax

        del1st = 0.0
        for k in range(ibeg, iend):
            ifirst = k == ibeg
            if ifirst and iq == 0:
                clow = cc
                c1 = cc
            elif ifirst and iq > 0:
                clow = c1
                c1 = c[ibeg] + one * dc
            elif not ifirst and iq > 0:
                clow = c[k] + one * dc
                c1 = max(c[k - 1], clow)
            elif not ifirst and iq == 0:
                clow = cm
                c1 = c[k - 1] - onea * dc

            c1, del1st, iret = getsol(
                t[k], c1, clow, dc, cm, betmx, ifirst, del1st,
                d, a, b, rho, ifunc, llw, ca)

            if iret:
                if iq > 0:
                    for i in range(k, kmax):
                        cg[i] = 0.0
                    if iq == mode:
                        return cg
                    else:
                        c1 = 0.0
                        break
                else:
                    raise DispersionError(
                        "failed to find root for fundamental mode")

            c[k] = c1
            cg[k] = c[k]
            c1 = 0.0

    return cg


@jitted
def surf96(t, d, a, b, rho, mode=0, itype=0, ifunc=2, dc=0.005, dt=0.025):
    """Get phase (itype=0) or group (itype=1) velocity dispersion curve."""
    nt = len(t)
    t1 = np.empty(nt, dtype=np.float64)

    if itype == 1:
        fac = 1.0 + dt
        for i in range(nt):
            t1[i] = t[i] / fac
    else:
        for i in range(nt):
            t1[i] = t[i]

    c1 = getc(t1, d, a, b, rho, mode, ifunc, dc)

    if itype == 1:
        t2 = np.empty(nt, dtype=np.float64)
        fac = 1.0 - dt
        for i in range(nt):
            t2[i] = t[i] / fac

        c2 = getc(t2, d, a, b, rho, mode, ifunc, dc)

        for i in range(nt):
            if c2[i] > 0.0:
                t1i = 1.0 / t1[i]
                t2i = 1.0 / t2[i]
                c1[i] = (t1i - t2i) / (t1i / c1[i] - t2i / c2[i])
            else:
                c1[i] = 0.0

    return c1


# ══════════════════════════════════════════════════════════════════════════════
# PUBLIC CLASSES  (disba-compatible)
# ══════════════════════════════════════════════════════════════════════════════
def _is_sorted(t):
    return np.all(np.diff(np.asarray(t, dtype=float)) >= 0.0)


class _BaseDispersion(object):
    def __init__(self, thickness, velocity_p, velocity_s, density, dc=0.005):
        self._thickness = np.asarray(thickness, dtype=np.float64)
        self._velocity_p = np.asarray(velocity_p, dtype=np.float64)
        self._velocity_s = np.asarray(velocity_s, dtype=np.float64)
        self._density = np.asarray(density, dtype=np.float64)
        self._dc = float(dc)


class PhaseDispersion(_BaseDispersion):
    """Rayleigh/Love phase velocity dispersion (disba-compatible drop-in)."""

    def __call__(self, t, mode=0, wave="rayleigh"):
        t = np.asarray(t, dtype=np.float64)
        if not _is_sorted(t):
            raise ValueError("period axis must be sorted")
        c = surf96(t, self._thickness, self._velocity_p, self._velocity_s,
                   self._density, mode, 0, _IFUNC[wave], self._dc)
        idx = c > 0.0
        return DispersionCurve(t[idx], c[idx], mode, wave, "phase")


class GroupDispersion(_BaseDispersion):
    """Rayleigh/Love group velocity dispersion (disba-compatible drop-in)."""

    def __init__(self, thickness, velocity_p, velocity_s, density,
                 dc=0.005, dt=0.025):
        super().__init__(thickness, velocity_p, velocity_s, density, dc)
        self._dt = float(dt)

    def __call__(self, t, mode=0, wave="rayleigh"):
        t = np.asarray(t, dtype=np.float64)
        if not _is_sorted(t):
            raise ValueError("period axis must be sorted")
        c = surf96(t, self._thickness, self._velocity_p, self._velocity_s,
                   self._density, mode, 1, _IFUNC[wave], self._dc, self._dt)
        idx = c > 0.0
        return DispersionCurve(t[idx], c[idx], mode, wave, "group")
