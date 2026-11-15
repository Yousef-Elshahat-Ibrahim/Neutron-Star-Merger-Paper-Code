r"""
compute.py - runs the authors' code and caches the results. No plotting here.

Part of the back end for the reproduction of Hotokezaka & Nakar (2020), arXiv:1909.02581. It runs the authors'
code (github.com/hotokezaka/HeatingRate) and caches every result as CSV in data/cache/ (see _cached_csv).
Figures live in plots.py, parameter studies in studies.py.

Layout of this file
    1. Paths and constants
    2. Running the authors' code (folder switching, inputs, cache)
    3. Heating rates
    4. Light curve

EDITS MADE TO THE AUTHORS' CODE (nothing else is changed: no physics, constants, tables or numerical methods)
    lightcurve.py (all four copies: repository root and the three HeatingRate_* folders)
        line 64   while(t < 30.*day)   ->  while(t < 100.*day)    (the paper's Figs. 8-9 run to 100 d)
        line 195  elif(j < 10000)      ->  elif(j < 100000)       (output was only recorded for the first ~50 d)
        line 48   print(M,be,len(be_tmps))  ->  commented out     (stray debug print)
    heat.py (lines 75, 340), heat_alpha.py (lines 75, 336), heat_fission.py (lines 75, 340)
        pd.read_csv(filename, delim_whitespace=True, header=None)  ->  pd.read_csv(filename, sep=r"\s+", header=None)
        (delim_whitespace is deprecated in current pandas)
    heat.py (line 15), heat_alpha.py (lines 15, 278), heat_fission.py (lines 15, 279)
        t_final = 1000.*day  ->  t_final = 2000.*day              (Fig. 5 fission panel runs to ~1500 d)
        The three files must use the same t_final, otherwise their time grids differ.
"""
import hashlib
import importlib.util
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from astropy import constants as const

# ======================================================================================================
# 1. Paths and constants
# ======================================================================================================
THIS_DIR = Path(__file__).resolve().parent.parent   # project folder (utils/ is one level below it)
AUTHORS_DIR = THIS_DIR.parent            # folder that holds HeatingRate_beta / _alpha / _fission
DATA_DIR = THIS_DIR / "data";           DATA_DIR.mkdir(exist_ok=True)
CACHE_DIR = DATA_DIR / "cache";         CACHE_DIR.mkdir(exist_ok=True)     # calculation results (see _cached_csv)
RESULTS_DIR = DATA_DIR / "results";     RESULTS_DIR.mkdir(exist_ok=True)   # numbers behind each figure (plots.py)
FIG_DIR = THIS_DIR / "figures";         FIG_DIR.mkdir(exist_ok=True)
OBS_DIR = THIS_DIR / "observations";    OBS_DIR.mkdir(exist_ok=True)

C_CGS = const.c.cgs.value                # speed of light [cm/s]
MSUN_CGS = const.M_sun.cgs.value         # solar mass [g]
DAY_S = 86400.0                          # one day [s]

BETA_DIR, ALPHA_DIR, FISSION_DIR = "HeatingRate_beta", "HeatingRate_alpha", "HeatingRate_fission"
_HEATING_SCRIPTS = {BETA_DIR: "heat.py", ALPHA_DIR: "heat_alpha.py", FISSION_DIR: "heat_fission.py"}

# The authors' folders contain modules with the same names but different content (thermalization.py differs
# in all three), so they are re-imported every time we switch folder.
_COLLIDING_MODULES = ["bateman", "thermalization", "heat", "heat_alpha", "heat_fission"]


_fingerprint = None


def _code_fingerprint():
    """Short hash of the authors' Python files. It is part of every cache file name, so editing the authors'
    code automatically invalidates the cached results (they can never be older than the code)."""
    global _fingerprint
    if _fingerprint is None:
        h = hashlib.md5()
        for p in sorted(AUTHORS_DIR.glob("HeatingRate_*/*.py")):
            h.update(p.name.encode())
            h.update(p.read_bytes())
        _fingerprint = h.hexdigest()[:8]
    return _fingerprint


# ======================================================================================================
# 2. Running the authors' code (folder switching, inputs, cache)
# ======================================================================================================
@contextmanager
def in_authors_folder(folder):
    """Run code 'inside' one of the authors' folders (working directory + import path)."""
    path = AUTHORS_DIR / folder
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    old_cwd, old_path = os.getcwd(), list(sys.path)
    for m in _COLLIDING_MODULES:
        sys.modules.pop(m, None)
    os.chdir(path)
    sys.path.insert(0, str(path))
    try:
        yield path
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path
        for m in _COLLIDING_MODULES:
            sys.modules.pop(m, None)


def _find_input_file(name):
    """Look for input_files/<name> in the current folder, then in the three HeatingRate_* folders."""
    for folder in (Path("."), AUTHORS_DIR / BETA_DIR, AUTHORS_DIR / ALPHA_DIR, AUTHORS_DIR / FISSION_DIR):
        p = folder / "input_files" / name
        if p.exists():
            return p
    raise FileNotFoundError(f"input_files/{name} not found in any of the HeatingRate_* folders")


def _gamma_opacity_file(A_min, A_max):
    """Pick the gamma-ray effective-opacity table that matches the composition.

    The authors ship 5-column tables (A, Z, ., mass- and energy-attenuation opacity; the code uses their geometric
    mean, Eq. 24) for 85<=A<=238, 85<=A<=140 and 140<=A<=238 (compositions of Fig. 6). The 4-column files
    (A141_238, A90_140) hold a single, different opacity and are NOT used. There is no table for A<85, so those
    cases fall back on the 85-238 table (APPROXIMATION)."""
    if A_min >= 140:
        return "effective_kappa_A140_238.dat"
    if A_min >= 85 and A_max <= 140:
        return "effective_kappa_A85_140.dat"
    return "effective_kappa_A85_238.dat"


def _opacity_tag(opacity_file):
    return opacity_file.replace("effective_kappa_", "").replace(".dat", "")


def _load_inputs(opacity_file):
    """Effective gamma-ray opacities and solar r-process abundances (call inside in_authors_folder)."""
    table = pd.read_csv(_find_input_file(opacity_file), sep=r"\s+", header=None)
    kappa_eff = 0.02 * np.ones((240, 100))
    for i in range(len(table)):
        kappa_eff[int(table[0][i])][int(table[1][i])] = np.sqrt(table[3][i] * table[4][i])
    abundances = pd.read_csv(_find_input_file("solar_r_abundance_pattern.dat"), sep=r"\s+", header=None)
    return kappa_eff, abundances


def _cached_csv(name, compute, recompute=False):
    """Return data/cache/<name>_c<code fingerprint>.csv if it exists, else compute and save it."""
    path = CACHE_DIR / f"{name}_c{_code_fingerprint()}.csv"
    if path.exists() and not recompute:
        return pd.read_csv(path)
    df = compute()
    df.to_csv(path, index=False)
    return df


# ======================================================================================================
# 3. Heating rates (erg/s/g)
# ======================================================================================================
# ---- (heating rates) --------------------------------------------------------------------------
Y_ALPHA_DEFAULT = {222: 4.0e-5, 223: 2.7e-5, 224: 4.1e-5, 225: 2.7e-5}   # Wu et al. 2019 (DZ31): 222Rn, 223Ra, 224Ra, 225Ra


def compute_beta_heating(A_min, A_max=209, M_ej=0.05, v_0=0.1, v_max=0.4, n=4.5, opacity_file=None,
                         recompute=False):
    """beta-decay power and deposited heating [erg/s/g]: electrons and gamma-rays."""
    opacity_file = opacity_file or _gamma_opacity_file(A_min, A_max)
    name = f"beta_A{A_min}-{A_max}_M{M_ej}_v{v_0}-{v_max}_n{n}_k{_opacity_tag(opacity_file)}"

    def compute():
        with in_authors_folder(BETA_DIR):
            import heat
            kappa_eff, abundances = _load_inputs(opacity_file)
            out = heat.calc_heating_rate(M_ej * MSUN_CGS, v_0 * C_CGS, A_min, A_max, abundances,
                                         kappa_eff, v_max / v_0, 1.0, n)
        return pd.DataFrame({k: np.asarray(out[k]) for k in
                             ["t", "electron", "electron_th", "gamma", "gamma_th"]})

    return _cached_csv(name, compute, recompute)


def compute_alpha_heating(A_min=85, A_max=209, M_ej=0.05, v_0=0.1, v_max=0.4, n=4.5, Y_alpha=None,
                          opacity_file=None, recompute=False):
    """alpha-decay chains (initial abundances Y_alpha = {A: number fraction}): power and heating."""
    Y_alpha = Y_alpha or Y_ALPHA_DEFAULT
    opacity_file = opacity_file or _gamma_opacity_file(A_min, A_max)
    y_tag = "-".join(f"{A}x{y:g}" for A, y in sorted(Y_alpha.items()))
    name = f"alpha_A{A_min}-{A_max}_M{M_ej}_v{v_0}-{v_max}_n{n}_k{_opacity_tag(opacity_file)}_Y{y_tag}"

    def compute():
        with in_authors_folder(ALPHA_DIR):
            import heat_alpha
            kappa_eff, abundances = _load_inputs(opacity_file)
            Y = np.zeros(239)
            for A, y in Y_alpha.items():
                Y[A] = y
            out = heat_alpha.calc_heating_rate_alpha(M_ej * MSUN_CGS, v_0 * C_CGS, A_min, A_max, abundances, Y,
                                                     kappa_eff, v_max / v_0, 1.0, n)
        return pd.DataFrame({k: np.asarray(out[k]) for k in
                             ["t", "alpha", "alpha_th", "electron", "electron_th", "gamma", "gamma_th"]})

    return _cached_csv(name, compute, recompute)


def compute_fission_heating(A_min=85, A_max=209, M_ej=0.05, v_0=0.1, v_max=0.4, n=4.5, A_sf=254, Y_sf=2.0e-6,
                            opacity_file=None, recompute=False):
    """Spontaneous fission of one nuclide (default 254Cf, Y=2e-6); fission fragments only."""
    opacity_file = opacity_file or _gamma_opacity_file(A_min, A_max)
    name = (f"fission_A{A_sf}_Y{Y_sf:g}_M{M_ej}_v{v_0}-{v_max}_n{n}_k{_opacity_tag(opacity_file)}"
            f"_A{A_min}-{A_max}")

    def compute():
        with in_authors_folder(FISSION_DIR):
            import heat_fission
            kappa_eff, abundances = _load_inputs(opacity_file)
            out = heat_fission.calc_heating_rate_sf(M_ej * MSUN_CGS, v_0 * C_CGS, A_min, A_max, abundances,
                                                    [A_sf], [Y_sf], kappa_eff, v_max / v_0, 1.0, n)
        return pd.DataFrame({k: np.asarray(out[k]) for k in ["t", "fission", "fission_th"]})

    return _cached_csv(name, compute, recompute)


def heating_rates(A_min=85, A_max=209, M_ej=0.05, v_0=0.1, v_max=0.4, n=4.5, with_alpha=False,
                  with_fission=False, Y_alpha=None, A_sf=254, Y_sf=2.0e-6, opacity_file=None, recompute=False):
    """Combine the channels on the common time grid (identical in the three codes).

    Columns (all erg/s/g): beta_* (electrons + gamma), alpha_* (alpha particles + electrons + gamma of the alpha
    chains), fission_*; *_power = radioactive power, *_th = deposited heating. total_th is what drives the light
    curve (the same sum as in the authors' notebooks)."""
    kw = dict(M_ej=M_ej, v_0=v_0, v_max=v_max, n=n, recompute=recompute)
    beta = compute_beta_heating(A_min, A_max, opacity_file=opacity_file, **kw)
    h = pd.DataFrame({"t": beta["t"],
                      "beta_e_power": beta["electron"], "beta_e_th": beta["electron_th"],
                      "beta_g_power": beta["gamma"], "beta_g_th": beta["gamma_th"]})
    h["beta_power"] = h["beta_e_power"] + h["beta_g_power"]
    h["beta_th"] = h["beta_e_th"] + h["beta_g_th"]
    for col in ("alpha_power", "alpha_th", "fission_power", "fission_th"):
        h[col] = 0.0
    if with_alpha:
        a = compute_alpha_heating(A_min, A_max, Y_alpha=Y_alpha, opacity_file=opacity_file, **kw)
        h["alpha_power"] = (a["alpha"] + a["electron"] + a["gamma"]).values
        h["alpha_th"] = (a["alpha_th"] + a["electron_th"] + a["gamma_th"]).values
    if with_fission:
        f = compute_fission_heating(A_min, A_max, A_sf=A_sf, Y_sf=Y_sf, opacity_file=opacity_file, **kw)
        h["fission_power"] = f["fission"].values
        h["fission_th"] = f["fission_th"].values
    h["total_power"] = h["beta_power"] + h["alpha_power"] + h["fission_power"]
    h["total_th"] = h["beta_th"] + h["alpha_th"] + h["fission_th"]
    return h


# ======================================================================================================
# 4. Light curve
# ======================================================================================================
# ---- (light curve) --------------------------------------------------------------------------------------
_light_curve_module_cache = None


def _light_curve_module():
    """The authors' lightcurve.py (identical in the three folders and self-contained); loaded once."""
    global _light_curve_module_cache
    if _light_curve_module_cache is None:
        path = AUTHORS_DIR / BETA_DIR / "lightcurve.py"
        spec = importlib.util.spec_from_file_location("authors_lightcurve", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _light_curve_module_cache = module
    return _light_curve_module_cache


def _compute_light_curve(h, M_ej, v_0, v_max, n, kappa_low, kappa_high, v_kappa):
    out = _light_curve_module().calc_lightcurve(
        M_ej * MSUN_CGS, v_0 * C_CGS, v_max / v_0, 1.0, n, kappa_low, kappa_high, v_kappa,
        np.asarray(h["t"]), np.asarray(h["total_th"]))
    return pd.DataFrame({"t": np.asarray(out["t"]) / DAY_S, "L": np.asarray(out["LC"]),
                         "T": np.asarray(out["T"])})


def light_curve_model(A_min=85, A_max=209, M_ej=0.05, v_0=0.1, v_max=0.4, n=4.5,
                      kappa_low=0.5, kappa_high=3.0, v_kappa=0.2, with_alpha=False, with_fission=False,
                      Y_alpha=None, A_sf=254, Y_sf=2.0e-6, opacity_file=None, recompute=False):
    """Heating rates + bolometric light curve and photospheric temperature.

    kappa_low is the grey opacity [cm^2/g] for v > v_kappa*c, kappa_high for v <= v_kappa*c.
    Returns (heating_df, light_curve_df); light_curve_df has t [day], L [erg/s], T [K]."""
    h = heating_rates(A_min, A_max, M_ej, v_0, v_max, n, with_alpha, with_fission, Y_alpha, A_sf, Y_sf,
                      opacity_file, recompute)
    y_tag = ("-".join(f"{A}x{y:g}" for A, y in sorted((Y_alpha or Y_ALPHA_DEFAULT).items()))
             if with_alpha else "")
    f_tag = f"{A_sf}x{Y_sf:g}" if with_fission else ""
    tag = (f"A{A_min}-{A_max}_M{M_ej}_v{v_0}-{v_max}_n{n}_kap{kappa_low}-{kappa_high}@{v_kappa}"
           f"_a{int(with_alpha)}{y_tag}_f{int(with_fission)}{f_tag}"
           f"_k{_opacity_tag(opacity_file or _gamma_opacity_file(A_min, A_max))}")
    light_curve = _cached_csv("lightcurve_" + tag,
                              lambda: _compute_light_curve(h, M_ej, v_0, v_max, n, kappa_low, kappa_high, v_kappa),
                              recompute)
    return h, light_curve
