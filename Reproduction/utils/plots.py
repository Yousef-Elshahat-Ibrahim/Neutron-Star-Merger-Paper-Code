r"""
plots.py - observation overlays, plot style and the reproduction figures (Figs. 4, 5, 8, 9).

Every figure function saves figures/<name>.png and the plotted numbers as data/results/<name>.csv.
All numbers come from compute.py; nothing here runs the authors' code directly.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .compute import FIG_DIR, MSUN_CGS, OBS_DIR, RESULTS_DIR, heating_rates, light_curve_model

# ======================================================================================================
# GW170817 observations (optional overlays in Figs. 8 and 9)
# ======================================================================================================
OBSERVATION_FILES = {      # key: (file name in observations/, columns)
    "bolometric": ("bolometric_waxman2018.csv", "t_days, L_erg_s   (Waxman et al. 2018)"),
    "temperature": ("temperature_waxman2018_arcavi2018.csv", "t_days, T_K   (Waxman+18, Arcavi 2018; up to day 7)"),
    "spitzer": ("spitzer_kasliwal2019.csv", "t_days, L_erg_s   (Spitzer 4.5um lower limits, Kasliwal+19)"),
}


def _load_observations():
    """Read the observation CSVs that exist; missing ones are simply not drawn."""
    return {key: pd.read_csv(OBS_DIR / fname) for key, (fname, _) in OBSERVATION_FILES.items()
            if (OBS_DIR / fname).exists()}


def _overlay_observations(ax, observations, quantity):
    if quantity == "L":
        d = observations.get("bolometric")
        if d is not None:
            ax.loglog(d["t_days"], d["L_erg_s"], "o", ms=8, color=BLUE, label="Waxman et al. 18", zorder=5)
        d = observations.get("spitzer")
        if d is not None:
            ax.loglog(d["t_days"], d["L_erg_s"], "^", ms=10, color=BLUE,
                      label=r"Spitzer ($\Delta\nu$-$L_\nu$)", zorder=5)
    else:
        d = observations.get("temperature")
        if d is not None:
            ax.loglog(d["t_days"], d["T_K"], "o", ms=6, color=BLUE, label="Waxman et al. 18", zorder=5)


# ======================================================================================================
# Plot style
# Copied from the paper's own figure files (axes limits, colours, line styles, fonts and tick sizes were read
# out of the PDFs). Figs. 4-5 are serif (Computer Modern); Figs. 8-9 are sans-serif.
# ======================================================================================================
BLUE, RED, GREEN, GREY, MAGENTA = "#4C72B0", "#C44E52", "#55A868", "grey", "magenta"   # seaborn 'deep' + names
_INK = "#262626"
_STYLE_COMMON = {
    "axes.edgecolor": _INK, "axes.linewidth": 1.25, "axes.labelcolor": _INK, "text.color": _INK,
    "xtick.color": _INK, "ytick.color": _INK, "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 6, "ytick.major.size": 6, "xtick.minor.size": 3, "ytick.minor.size": 3,
    "xtick.major.width": 1.0, "ytick.major.width": 1.0, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "axes.grid": False, "axes.unicode_minus": False, "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
}
STYLE_HEATING = {**_STYLE_COMMON, "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"],
                 "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                 "xtick.labelsize": 14, "ytick.labelsize": 14, "axes.labelsize": 15.4}          # Figs. 4, 5
STYLE_LIGHTCURVE = {**_STYLE_COMMON, "font.family": "sans-serif",
                    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                    "mathtext.fontset": "dejavusans", "axes.formatter.use_mathtext": False,
                    "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.labelsize": 15.4}      # Figs. 8, 9
FIGSIZE_HEATING = (6.472, 3.92)      # axes 361 x 217 pt, as in the paper's files
FIGSIZE_LIGHTCURVE = (6.472, 4.90)   # axes 361 x 272 pt


def _save_csv(name, df):
    df.to_csv(RESULTS_DIR / f"{name}.csv", index=False)


def _save_and_show(fig, name, tight=False):
    """Save figures/<name>.png and display the figure."""
    if tight:
        fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def _add_reference_line(ax, t, lw=1.0):
    """The paper's reference line 10^10 t_d^(-4/3) (grey, dash-dot)."""
    ax.loglog(t, 1e10 * np.asarray(t) ** (-4 / 3), ls="-.", color=GREY, lw=lw, label=r"$10^{10}t_{d}^{-4/3}$")


# ======================================================================================================
# Reproduction of the paper's figures
# ======================================================================================================
def plot_fig4_beta_heating(M_ej=0.05, v_0=0.1, v_max=0.4, n=4.5, A_max=209, A_mins=(85, 141),
                           xlim=(0.1, 500), ylim=(1e4, 1e12)):
    """Fig. 4, one figure per composition (as in the paper's figure files): beta-decay power and deposited heating
    of electrons and gamma-rays."""
    table = None
    for A_min in A_mins:
        h = heating_rates(A_min, A_max, M_ej, v_0, v_max, n)
        t = h["t"].values
        with mpl.rc_context(STYLE_HEATING):
            fig, ax = plt.subplots(figsize=FIGSIZE_HEATING)
            _add_reference_line(ax, t, lw=1.0)
            ax.loglog(t, h["beta_e_power"], ls="-.", lw=2.5, color=RED, label=r"$\dot{Q}_{\beta}:e^{-}$")
            ax.loglog(t, h["beta_g_power"], ls=":", lw=2.5, color=GREY, label=r"$\dot{Q}_{\beta}:\gamma$")
            ax.loglog(t, h["beta_e_th"], ls="-", lw=2.0, color=BLUE, label=r"$\dot{Q}_{\rm th}:e^{-}$")
            ax.loglog(t, h["beta_g_th"], ls="--", lw=2.0, color=GREEN, label=r"$\dot{Q}_{\rm th}:\gamma$")
            ax.set(xlim=xlim, ylim=ylim, xlabel=r"Time since merger [days]",
                   ylabel=r"$\dot{Q}_{\beta},~\dot{Q}_{\rm th}~[{\rm erg/s/g}]$")
            ax.text(30, 1.0e11, rf"${A_min}\leq A\leq {A_max}$", fontsize=13.5)
            ax.legend(loc="lower left", fontsize=14)
            _save_and_show(fig, f"fig04_heat_A{A_min}")
        cols = h[["beta_e_power", "beta_e_th", "beta_g_power", "beta_g_th"]].add_suffix(f"_Amin{A_min}")
        first = h[["t"]].rename(columns={"t": "t_day"})
        table = pd.concat([first, cols], axis=1) if table is None else pd.concat([table, cols], axis=1)
    _save_csv("fig04_beta_heating", table)


def plot_fig5_alpha_heating(M_ej=0.05, v_0=0.1, v_max=0.4, n=4.5, A_min=85, A_max=209, Y_alpha=None,
                            xlim=(0.1, 150), ylim=(1e4, 1e12)):
    """Fig. 5 (left): alpha-decay chains. Power and heating include the alpha particles AND the electrons and
    gamma-rays of the beta decays inside the chains (this reproduces the paper's panel)."""
    h = heating_rates(A_min, A_max, M_ej, v_0, v_max, n, with_alpha=True, Y_alpha=Y_alpha)
    t = h["t"].values
    with mpl.rc_context(STYLE_HEATING):
        fig, ax = plt.subplots(figsize=FIGSIZE_HEATING)
        _add_reference_line(ax, t, lw=2.0)
        ax.loglog(t, h["alpha_power"], ls=":", lw=2.5, color=BLUE, label=r"$\dot{Q}_{\alpha}$:Wu et al.,DZ31")
        ax.loglog(t, h["alpha_th"], ls="-", lw=2.5, color=BLUE, label=r"$\dot{Q}_{\rm th}$:Wu et al.,DZ31")
        ax.set(xlim=xlim, ylim=ylim, xlabel=r"Time since merger [days]",
               ylabel=r"$\dot{Q}_{\alpha},~\dot{Q}_{\rm th}~[{\rm erg/s/g}]$")
        ax.legend(loc="lower left", fontsize=11.5)
        _save_csv("fig05_alpha", h[["t", "alpha_power", "alpha_th"]].rename(columns={"t": "t_day"}))
        _save_and_show(fig, "fig05_alpha")


def plot_fig5_fission_heating(M_ej=0.05, v_0=0.1, v_max=0.4, n=4.5, A_min=85, A_max=209, A_sf=254, Y_sf=2.0e-6,
                              xlim=(0.1, 1500), ylim=(10, 1e12), guides=False):
    """Fig. 5 (right): spontaneous fission of 254Cf (fission fragments only, as in the paper).
    guides=True adds t^-3 and t^-5 guide lines (NOT in the paper) for the late-time decline."""
    h = heating_rates(A_min, A_max, M_ej, v_0, v_max, n, with_fission=True, A_sf=A_sf, Y_sf=Y_sf)
    t = h["t"].values
    with mpl.rc_context(STYLE_HEATING):
        fig, ax = plt.subplots(figsize=FIGSIZE_HEATING)
        _add_reference_line(ax, t, lw=2.0)
        ax.loglog(t, h["fission_power"], ls=":", lw=2.5, color=BLUE,
                  label=r"$\dot{Q}_{\rm sf}$:$Y_{\rm Cf}=2\cdot10^{-6}$")
        ax.loglog(t, h["fission_th"], ls="-", lw=2.5, color=BLUE,
                  label=r"$\dot{Q}_{\rm th}$:$Y_{\rm Cf}=2\cdot10^{-6}$")
        if guides:
            tg = np.array([100.0, 1000.0])
            ax.loglog(tg, 2e6 * (tg / 100) ** -3, "k:", lw=1, label=r"$\propto t^{-3}$")
            ax.loglog(tg, 2e6 * (tg / 100) ** -5, "k--", lw=1, label=r"$\propto t^{-5}$")
        ax.set(xlim=xlim, ylim=ylim, xlabel=r"Time since merger [days]",
               ylabel=r"$\dot{Q}_{\rm sf},~\dot{Q}_{\rm th}~[{\rm erg/s/g}]$",
               yticks=[10.0 ** k for k in range(1, 12, 2)])        # the paper labels every second decade
        ax.legend(loc="lower left", fontsize=11.5)
        _save_csv("fig05_fission", h[["t", "fission_power", "fission_th"]].rename(columns={"t": "t_day"}))
        _save_and_show(fig, "fig05_fission")


def plot_fig5_alpha_and_fission(**kw):
    """Both panels of Fig. 5, one figure each."""
    kw = {k: v for k, v in kw.items() if k in ("M_ej", "v_0", "v_max", "n", "A_min", "A_max")}
    plot_fig5_alpha_heating(**kw)
    plot_fig5_fission_heating(**kw)


def plot_fig8_light_curve_temperature(M_ej=0.05, v_0=0.1, v_max=0.4, n=4.5, A_min=85, A_max=209,
                                      kappa_low=0.5, kappa_high=3.0, v_kappa=0.2, xlim=(0.1, 100),
                                      ylim_L=(2e37, 1e43), xlim_T=(0.1, 20), ylim_T=(1e3, 2e4)):
    """Fig. 8, one figure per panel as in the paper: bolometric light curve with the total / gamma / electron
    heating rates, and the photospheric temperature. GW170817 data are overlaid if the files listed in
    OBSERVATION_FILES exist in observations/."""
    h, light_curve = light_curve_model(A_min, A_max, M_ej, v_0, v_max, n, kappa_low, kappa_high, v_kappa)
    mass_g = M_ej * MSUN_CGS
    observations = _load_observations()
    model_label = rf"$\beta$-decay: ${M_ej:g}M_\odot$"
    with mpl.rc_context(STYLE_LIGHTCURVE):
        fig, ax = plt.subplots(figsize=FIGSIZE_LIGHTCURVE)
        ax.loglog(h["t"], mass_g * h["beta_th"], color=RED, ls="--", lw=1.75,
                  label=r"$\dot{Q}$: total ($\gamma$ and $e^-$)")
        ax.loglog(h["t"], mass_g * h["beta_g_th"], color="green", ls=":", lw=1.75, label=r"$\dot{Q}$: $\gamma$")
        ax.loglog(h["t"], mass_g * h["beta_e_th"], color=GREY, ls="-.", lw=1.75, label=r"$\dot{Q}$: $e^-$")
        ax.loglog(light_curve["t"], light_curve["L"], color="k", ls="-", lw=1.75, label=model_label)
        _overlay_observations(ax, observations, "L")
        ax.set(xlim=xlim, ylim=ylim_L, xlabel="Time since merger [day]", ylabel=r"L$_{\rm bol}$ [erg/s]")
        ax.legend(loc="lower left", fontsize=14)
        _save_and_show(fig, "fig08_lightcurve")
    with mpl.rc_context(STYLE_LIGHTCURVE):
        fig, ax = plt.subplots(figsize=FIGSIZE_LIGHTCURVE)
        ax.loglog(light_curve["t"], light_curve["T"], color="k", ls="-", lw=1.75, label=model_label)
        _overlay_observations(ax, observations, "T")
        ax.set(xlim=xlim_T, ylim=ylim_T, xlabel="Time since merger [day]", ylabel="T [K]")
        ax.legend(loc="lower left", fontsize=14)
        _save_and_show(fig, "fig08_temperature")
    _save_csv("fig08_lightcurve_temperature",
              light_curve.rename(columns={"t": "t_day", "L": "L_erg_s", "T": "T_K"}))
    _save_csv("fig08_heating_erg_s", pd.DataFrame({
        "t_day": h["t"], "total_heating_erg_s": mass_g * h["beta_th"],
        "gamma_heating_erg_s": mass_g * h["beta_g_th"], "electron_heating_erg_s": mass_g * h["beta_e_th"]}))


FIG9_COMPOSITIONS = [   # masses and opacities from the caption of Fig. 9 (assumptions are listed in the report)
    dict(label=r"$72\leq A\leq 85$", A_min=72, A_max=85, M_ej=0.05, kappa_low=0.3, kappa_high=3.0,
         v_kappa=0.18, color=MAGENTA, ls=":"),
    dict(label=r"$72\leq A\leq 209$", A_min=72, A_max=209, M_ej=0.05, kappa_low=0.3, kappa_high=3.0,
         v_kappa=0.18, color=GREEN, ls="--"),
    dict(label=r"$85\leq A\leq 140$", A_min=85, A_max=140, M_ej=0.05, kappa_low=0.5, kappa_high=3.0,
         v_kappa=0.2, color=RED, ls="-."),
    dict(label=r"$141\leq A\leq 209~(0.1M_\odot)$", A_min=141, A_max=209, M_ej=0.10, kappa_low=0.1,
         kappa_high=3.0, v_kappa=0.18, color=GREY, ls="-"),
]


def plot_fig9_composition(v_0=0.1, v_max=0.4, n=4.5, compositions=None, xlim=(0.1, 100), ylim=(2e37, 1e43)):
    """Fig. 9: bolometric light curves for four nuclear compositions (masses and opacities from the caption)."""
    compositions = compositions or FIG9_COMPOSITIONS
    observations = _load_observations()
    table = None
    with mpl.rc_context(STYLE_LIGHTCURVE):
        fig, ax = plt.subplots(figsize=FIGSIZE_LIGHTCURVE)
        for comp in compositions:
            _, light_curve = light_curve_model(comp["A_min"], comp["A_max"], comp["M_ej"], v_0, v_max, n,
                                               comp["kappa_low"], comp["kappa_high"], comp["v_kappa"])
            ax.loglog(light_curve["t"], light_curve["L"], lw=1.75, color=comp["color"], ls=comp["ls"],
                      label=comp["label"])
            column = pd.DataFrame({"t_day": light_curve["t"].values,
                                   f"L_erg_s_A{comp['A_min']}-{comp['A_max']}": light_curve["L"].values})
            table = column if table is None else table.merge(column, on="t_day", how="outer")
        _overlay_observations(ax, observations, "L")
        ax.set(xlim=xlim, ylim=ylim, xlabel="Time since merger [day]", ylabel=r"L$_{\rm bol}$ [erg/s]")
        ax.legend(loc="lower left", fontsize=14)
        _save_csv("fig09_composition_lightcurves", table)
        _save_and_show(fig, "fig09_composition_lightcurves")
