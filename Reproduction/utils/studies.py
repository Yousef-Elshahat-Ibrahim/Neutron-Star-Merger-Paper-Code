r"""
studies.py - parameter studies, kept separate from the reproduction (used by 02_parameter_study.ipynb).
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

from .compute import MSUN_CGS, Y_ALPHA_DEFAULT, heating_rates, light_curve_model
from .plots import (BLUE, FIGSIZE_HEATING, GREEN, GREY, MAGENTA, RED, STYLE_HEATING, STYLE_LIGHTCURVE,
                    _add_reference_line, _save_and_show, _save_csv)

# ======================================================================================================
# Parameter studies
# All parameters are passed in from the notebook; FIG8_MODEL only supplies defaults (the Fig. 8 model).
# ======================================================================================================
FIG8_MODEL = dict(A_min=85, A_max=209, M_ej=0.05, v_0=0.1, v_max=0.4, n=4.5,
                  kappa_low=0.5, kappa_high=3.0, v_kappa=0.2)
_STUDY_COLORS = [BLUE, RED, GREEN, "k", MAGENTA, GREY]


def _describe_model(model_params, skip=()):
    """Fixed parameters as text for figure titles (so a title can never disagree with the parameters used)."""
    p = {**FIG8_MODEL, **model_params}
    parts = []
    if "M_ej" not in skip:
        parts.append(r"$M_{\rm ej}=%g\,M_\odot$" % p["M_ej"])
    if "v_0" not in skip:
        parts.append(r"$v_0=%gc$" % p["v_0"])
    parts.append(r"$v_{\max}=%gc$" % p["v_max"])
    parts.append("n=%g" % p["n"])
    parts.append(r"$%d\leq A\leq %d$" % (p["A_min"], p["A_max"]))
    parts.append(r"$\kappa=%g/%g$ cm$^2$/g (break at $%gc$)" % (p["kappa_low"], p["kappa_high"], p["v_kappa"]))
    return ", ".join(parts)


def _plot_study(cases, name, title, model_params):
    """cases: list of (label, kwargs for light_curve_model), each overriding model_params. Panels: heating per gram,
    L_bol (dotted: M_ej * heating), photospheric temperature. Same look as the paper's Figs. 8-9."""
    with mpl.rc_context(STYLE_LIGHTCURVE):
        fig, axs = plt.subplots(1, 3, figsize=(17, 4.9))
        heating_table, light_curve_table = None, None
        for i, (label, case_params) in enumerate(cases):
            params = {**FIG8_MODEL, **model_params, **case_params}
            h, light_curve = light_curve_model(**params)
            color = _STUDY_COLORS[i % len(_STUDY_COLORS)]
            mass_g = params["M_ej"] * MSUN_CGS
            axs[0].loglog(h["t"], h["total_th"], color=color, lw=1.75, label=label)
            axs[1].loglog(light_curve["t"], light_curve["L"], color=color, lw=1.75, label=label)
            axs[1].loglog(h["t"], mass_g * h["total_th"], color=color, lw=1.0, ls=":")
            axs[2].loglog(light_curve["t"], light_curve["T"], color=color, lw=1.75, label=label)
            heat_col = h[["t", "total_th"]].rename(
                columns={"t": "t_day", "total_th": f"heating_th_erg_s_g[{label}]"})
            heating_table = heat_col if heating_table is None else heating_table.merge(heat_col, on="t_day",
                                                                                       how="outer")
            lc_col = light_curve.rename(columns={"t": "t_day", "L": f"L_erg_s[{label}]", "T": f"T_K[{label}]"})
            light_curve_table = lc_col if light_curve_table is None else light_curve_table.merge(
                lc_col, on="t_day", how="outer")
        axs[0].set(xlim=(0.01, 1000), ylim=(1e3, 3e13), xlabel="Time since merger [day]",
                   ylabel=r"$\dot{Q}_{\rm th}$ [erg/s/g]", title="heating rate")
        axs[1].set(xlim=(0.1, 100), ylim=(2e37, 1e43), xlabel="Time since merger [day]",
                   ylabel=r"L$_{\rm bol}$ [erg/s]",
                   title=r"bolometric light curve (dotted: $M_{\rm ej}\dot{Q}_{\rm th}$)")
        axs[2].set(xlim=(0.1, 20), ylim=(1e3, 2e4), xlabel="Time since merger [day]",
                   ylabel="T [K]", title="photospheric temperature")
        axs[0].legend(fontsize=12, loc="lower left")
        fig.suptitle(title, y=1.02)
        _save_csv(name + "_heating", heating_table)
        _save_csv(name + "_lightcurves", light_curve_table)
        _save_and_show(fig, name, tight=True)


def study_ejecta_mass(masses=(0.01, 0.03, 0.05, 0.10), **model_params):
    """5(a): vary the ejecta mass; everything else from model_params (M_ej in model_params is ignored)."""
    cases = [(r"%g M$_\odot$" % m, dict(M_ej=m)) for m in masses]
    _plot_study(cases, "study5a_mass", "5(a) ejecta mass: " + _describe_model(model_params, skip=("M_ej",)),
                model_params)


def study_min_velocity(v_0_values=(0.05, 0.10, 0.15), **model_params):
    """5(b): vary the minimum velocity v_0 with v_max fixed (alpha_max = v_max/v_0 is handled internally).
    v_0 in model_params is ignored; the opacity break stays at model_params['v_kappa']."""
    cases = [(r"$v_0=%gc$" % v, dict(v_0=v)) for v in v_0_values]
    _plot_study(cases, "study5b_vmin", "5(b) minimum velocity: " + _describe_model(model_params, skip=("v_0",)),
                model_params)


def study_heating_channels(Y_alpha=None, A_sf=254, Y_sf=2.0e-6, **model_params):
    """5(c): beta only vs beta+alpha chains vs beta+fission of one nuclide (default 254Cf), same ejecta model.
    Also draws every channel's power and deposited heating separately."""
    Y_alpha = Y_alpha or Y_ALPHA_DEFAULT
    p = {**FIG8_MODEL, **model_params}
    fission_label = r"$\beta+^{254}$Cf" if A_sf == 254 else r"$\beta+$fission (A=%d)" % A_sf
    cases = [(r"$\beta$ only", dict()),
             (r"$\beta+\alpha$", dict(with_alpha=True, Y_alpha=Y_alpha)),
             (fission_label, dict(with_fission=True, A_sf=A_sf, Y_sf=Y_sf))]
    _plot_study(cases, "study5c_totals", "5(c) heating channels: " + _describe_model(model_params), model_params)

    h = heating_rates(p["A_min"], p["A_max"], p["M_ej"], p["v_0"], p["v_max"], p["n"], with_alpha=True,
                      with_fission=True, Y_alpha=Y_alpha, A_sf=A_sf, Y_sf=Y_sf)
    t = h["t"]
    fission_name = r"$^{254}$Cf fission" if A_sf == 254 else "fission (A=%d)" % A_sf
    with mpl.rc_context(STYLE_HEATING):
        fig, ax = plt.subplots(figsize=FIGSIZE_HEATING)
        _add_reference_line(ax, t, lw=1.0)
        for key, color, label in [("beta", BLUE, r"$\beta$-decay"), ("alpha", RED, r"$\alpha$ chains"),
                                  ("fission", GREEN, fission_name)]:
            ax.loglog(t, h[f"{key}_power"], ls=":", lw=2.5, color=color, label=rf"$\dot{{Q}}$: {label}")
            ax.loglog(t, h[f"{key}_th"], ls="-", lw=2.0, color=color, label=rf"$\dot{{Q}}_{{\rm th}}$: {label}")
        ax.set(xlim=(0.1, 1500), ylim=(1e3, 1e12), xlabel="Time since merger [days]", ylabel="erg/s/g")
        ax.set_title("5(c) individual contributions: radioactive power (dotted) and deposited heating (solid)\n"
                     + _describe_model(model_params), fontsize=9.5, pad=8)
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=11.5)   # outside: never hides a curve
        _save_csv("study5c_components", h.rename(columns={"t": "t_day"}))
        _save_and_show(fig, "study5c_components")
