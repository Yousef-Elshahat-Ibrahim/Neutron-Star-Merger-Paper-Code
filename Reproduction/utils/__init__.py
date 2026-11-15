"""
utils - back end for the reproduction of Hotokezaka & Nakar (2020), arXiv:1909.02581.

The notebooks only call functions from this package; the public names below are re-exported so that
`import utils` / `from utils import ...` work exactly as they did with the single utils.py.

    compute.py   runs the authors' code, caches results (paths, constants, heating rates, light curve)
    plots.py     observation overlays, plot style, reproduction figures (Figs. 4, 5, 8, 9)
    studies.py   parameter studies
"""
from .compute import (ALPHA_DIR, AUTHORS_DIR, BETA_DIR, C_CGS, CACHE_DIR, DATA_DIR, DAY_S, FIG_DIR,
                      FISSION_DIR, MSUN_CGS, OBS_DIR, RESULTS_DIR, THIS_DIR, Y_ALPHA_DEFAULT, compute_alpha_heating, compute_beta_heating,
                      compute_fission_heating, heating_rates, in_authors_folder, light_curve_model)
from .plots import (BLUE, FIG9_COMPOSITIONS, FIGSIZE_HEATING, FIGSIZE_LIGHTCURVE, GREEN, GREY, MAGENTA,
                    OBSERVATION_FILES, RED, STYLE_HEATING, STYLE_LIGHTCURVE, plot_fig4_beta_heating,
                    plot_fig5_alpha_and_fission, plot_fig5_alpha_heating, plot_fig5_fission_heating,
                    plot_fig8_light_curve_temperature, plot_fig9_composition)
from .studies import FIG8_MODEL, study_ejecta_mass, study_heating_channels, study_min_velocity
