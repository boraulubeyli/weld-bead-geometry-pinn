"""Figures 4.1 to 4.5 and A.6 of the final report (version after the supervisor review).

Figure 4.1: median and fitted profiles of three example conditions (all 39 cases: Figures A.1 to A.5,
fig_results_profiles_and_training.py).

Figure 4.2: fitted profiles of WFR 8 / TS 750 at 0, 45 and 90 degrees with a detail of the top.
Figure 4.3: centroid shift at 45 and 90 degrees against the cross-sectional area at 0 degrees.
Figures 4.4 and 4.5: fitted 45 degree profile (grey area), data-only MLP, centroid-constrained MLP
and linear interpolation of the 0 and 90 degree profiles for the validation and test conditions (seed 42).
Figure A.6: validation profile RMSE during training for both MLP versions and all three seeds.

The scripts read the outputs of run_comparison.py. Set the folder with the environment variable RESULTS_DIR.
"""
import os, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import logging; logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

S = os.environ.get('RESULTS_DIR', '../02_Prediction_Model/sonuclar') + '/'
plt.rcParams.update({'font.family': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                     'axes.spines.top': False, 'axes.spines.right': False})
BLUE, ORANGE, DARK, GREY = '#2166A5', '#E07020', '#4A4A4A', '#C8C8C8'
lab = lambda k: k.replace('WFR', 'WFR ').replace('_TS', ' / TS ')

F = pd.read_csv(S + 'fitted_profile_coordinates.csv')
G = pd.read_csv(S + 'fitted_geometry_summary.csv').set_index(['scenario', 'angle_deg'])


def fitted(s, a):
    return F[(F.scenario == s) & (F.angle_deg == a)].sort_values('xi')


def interpolation(s):
    """Linear interpolation of the 0 and 90 degree profiles (same as interpolation_baseline.py)."""
    p0, p90 = fitted(s, 0), fitted(s, 90)
    w = (G.loc[(s, 0), 'width_mm'] + G.loc[(s, 90), 'width_mm']) / 2
    return p0.xi.values * w / 2, (p0.z_mm.values + p90.z_mm.values) / 2


# Figure 4.2 -----------------------------------------------------------------------------
def fig_4_6(s='WFR8_TS750', out='fig_4_2_example_profiles.png'):
    cols = {0: BLUE, 45: '#D05B20', 90: DARK}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 4.3), dpi=300, gridspec_kw={'width_ratios': [1.55, 1]})
    handles = []
    for a in (0, 45, 90):
        p, g = fitted(s, a), G.loc[(s, a)]
        for ax in (a1, a2):
            ax.plot(p.x_mm, p.z_mm, color=cols[a], lw=2)
        a2.axvline(g.centroid_mm, color=cols[a], ls='--', lw=1.4)
        a2.plot(g.peak_x_mm, g.peak_height_mm, 'o', color=cols[a], ms=5, zorder=5)
        handles.append(Line2D([], [], color=cols[a], lw=2, label=(
            f'{a}°: width {g.width_mm:.2f} mm, height {g.peak_height_mm:.2f} mm, area {g.area_mm2:.1f} mm², '
            f'centroid {g.centroid_mm:+.2f} mm, peak {g.peak_x_mm:+.2f} mm'
        ).replace('+0.00', '0.00').replace('-', '−')))
    for ax in (a1, a2):
        ax.axvline(0, color='k', ls=':', lw=0.8)
        ax.grid(alpha=0.25)
    a1.set_ylim(0, 2.7); a1.set_title('Complete cross-section', fontsize=10)
    a1.set_xlabel('Lateral position from midpoint [mm]'); a1.set_ylabel('Height [mm]')
    a2.set_xlim(-0.4, 0.9); a2.set_ylim(1.9, 2.65); a2.set_title('Detail of the top', fontsize=10)
    a2.set_xlabel('Lateral position [mm]')
    fig.legend(handles=handles, loc='lower center', ncol=1, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.16, 1, 1)); fig.savefig(out); plt.close(fig)


# Figures 4.4 and 4.5 -----------------------------------------------------------------------
def fig_predictions(split, keys, out):
    pred = pd.read_csv(S + 'predictions_seed42.csv')
    fig, axs = plt.subplots(len(keys), 1, figsize=(7.2, 1.95 + 2.45 * len(keys)), dpi=300, squeeze=False)
    for ax, k in zip(axs.flat, keys):
        t = fitted(k, 45)
        ax.fill_between(t.x_mm, 0, t.z_mm, color=GREY, lw=0)
        ax.plot(t.x_mm, t.z_mm, color='#6E6E6E', lw=1)
        for v, c, ls, lw in [('data_only', BLUE, '-', 2.4), ('gravity_centroid', ORANGE, (0, (5, 3)), 1.6)]:
            g = pred[(pred.split == split) & (pred.scenario == k) & (pred.variant == v)].sort_values('xi')
            assert len(g) == 301
            ax.plot(g.x_mm, g.z_mm, color=c, ls=ls, lw=lw)
        xi, zi = interpolation(k)
        ax.plot(xi, zi, color='k', ls=':', lw=1.5)
        ax.set_ylim(bottom=0); ax.set_title(lab(k), loc='left', fontsize=10)
        ax.set_ylabel('Height [mm]'); ax.grid(alpha=0.25)
    axs[-1, 0].set_xlabel('Lateral position from midpoint [mm]')
    handles = [Patch(color=GREY, label='Fitted 45° profile (measured bead)'),
               Line2D([], [], color=BLUE, lw=2.4, label='Data-only MLP'),
               Line2D([], [], color=ORANGE, lw=1.6, ls=(0, (5, 3)), label='Centroid-constrained MLP'),
               Line2D([], [], color='k', lw=1.5, ls=':', label='Linear interpolation')]
    fig.legend(handles=handles, loc='upper center', ncol=2, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / fig.get_size_inches()[1])); fig.savefig(out); plt.close(fig)


# Figure A.6 -------------------------------------------------------------------------------
def fig_A_1(out='fig_A_6_training_curves.png'):
    cols = {42: '#1f77b4', 123: '#ff7f0e', 2026: '#2ca02c'}
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5334), dpi=150)
    for ax, (v, ttl) in zip(axs, [('data_only', 'Data-only MLP'), ('gravity_centroid', 'Centroid-constrained MLP')]):
        for s in (42, 123, 2026):
            h = pd.read_csv(S + f'{v}_seed{s}/training_history.csv')
            h = h[h.validation_profile_rmse_mm.notna()]
            ax.plot(h.epoch, h.validation_profile_rmse_mm, color=cols[s], lw=1.5, label=f'Seed {s}')
            hh = h[h.epoch > 0]; i = hh.validation_profile_rmse_mm.idxmin()
            ax.plot(hh.epoch[i], hh.validation_profile_rmse_mm[i], 'o', color=cols[s], ms=6)
        ax.set_title(ttl, fontsize=12); ax.set_xlabel('Epoch'); ax.set_ylabel('Validation profile RMSE [mm]')
        ax.grid(alpha=0.25); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


# Figure 4.3: centroid shift against bead size ------------------------------------------
def fig_centroid_shift(out='fig_4_3_centroid_shift_vs_area.png'):
    """Centroid position at 45 and 90 degrees against the cross-sectional area at 0 degrees.
    The centroid is measured from the width midpoint; positive values point in the direction of gravity."""
    scen = sorted(G.index.get_level_values(0).unique())
    A0 = np.array([G.loc[(s, 0), 'area_mm2'] for s in scen])
    fig, ax = plt.subplots(figsize=(6.3, 3.7), dpi=300)
    for a, c, m in [(45, BLUE, 'o'), (90, ORANGE, 's')]:
        y = np.array([G.loc[(s, a), 'centroid_mm'] for s in scen])
        r = np.corrcoef(A0, y)[0, 1]
        ax.scatter(A0, y, s=34, marker=m, color=c, edgecolor='white', linewidth=0.8, zorder=3,
                   label=f'{a}° (r = {r:.2f})')
    for s, dx, dy, ha in [('WFR4_TS1350', 0.35, -0.014, 'left'), ('WFR8_TS450', -0.3, 0.0, 'right')]:
        ax.annotate(lab(s), (G.loc[(s, 0), 'area_mm2'], G.loc[(s, 45), 'centroid_mm']),
                    xytext=(G.loc[(s, 0), 'area_mm2'] + dx, G.loc[(s, 45), 'centroid_mm'] + dy),
                    fontsize=8, ha=ha, va='center', color='#333333')
    ax.set_xlabel('Cross-sectional area at 0° [mm²]')
    ax.set_ylabel('Centroid shift [mm]')
    ax.set_xlim(0, 19); ax.set_ylim(0, 0.5)
    ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=9, loc='upper left')
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


# Figure 4.1: three example fits (all 39 fits are shown in Figures A.1 to A.5) --------------
def fig_4_1_example_fits(out='fig_4_1_example_fits.png'):
    """Median and fitted profiles of WFR 4 / TS 1350 (smallest cross-section), WFR 8 / TS 750 and
    WFR 8 / TS 450 (largest cross-section) at 0, 45 and 90 degrees. Same layout as Figures A.1 to A.5
    (fig_results_profiles_and_training.py). Set the folder of review_all_profile_fits.py with PROFILE_DIR."""
    pdir = os.environ.get('PROFILE_DIR', '../01_Profile_Preparation/profile_fit_review_second_half') + '/'
    P = pd.read_csv(pdir + 'profile_and_fit_coordinates.csv', encoding='utf-8-sig')
    fam = {'cubic': 'Cubic', 'circular_arc': 'Circular arc', 'cosine': 'Cosine', 'parabola': 'Parabola'}
    keys = ['WFR4_TS1350', 'WFR8_TS750', 'WFR8_TS450']
    fig, axs = plt.subplots(3, 3, figsize=(14, 15.6), dpi=150, squeeze=False)
    for i, k in enumerate(keys):
        for j, a in enumerate([0, 45, 90]):
            g = P[(P.scenario == k) & (P.angle_deg == a)].sort_values('xi'); ax = axs[i, j]
            ax.plot(g.x_mm, g.measured_median_height_mm, color='#6e6e6e', lw=2.2, label='Median profile')
            ax.plot(g.x_mm, g.selected_fit_height_mm, color='#1f5aa6', lw=2, ls='--', label='Fitted profile')
            ax.set_title(f'{lab(k)} / {a}°\n{fam[g.selected_family.iloc[0]]}', fontsize=13)
            ax.set_xlabel('Lateral position [mm]', fontsize=12)
            if j == 0: ax.set_ylabel('Height [mm]', fontsize=12)
            ax.grid(alpha=.25); ax.tick_params(labelsize=11)
            ax.spines['top'].set_visible(True); ax.spines['right'].set_visible(True)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=2, fontsize=13, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_size_inches()[1])); fig.savefig(out); plt.close(fig)


if __name__ == '__main__':
    if os.path.exists(os.environ.get('PROFILE_DIR', '../01_Profile_Preparation/profile_fit_review_second_half') + '/profile_and_fit_coordinates.csv'):
        fig_4_1_example_fits()
    fig_centroid_shift()
    fig_4_6()
    fig_predictions('validation', ['WFR4_TS750', 'WFR6_TS1350'], 'fig_4_4_validation_predictions.png')
    fig_predictions('test', ['WFR4_TS1050', 'WFR6_TS750', 'WFR8_TS1050'], 'fig_4_5_test_predictions.png')
    if os.path.exists(S + 'data_only_seed42/training_history.csv'):
        fig_A_1()
