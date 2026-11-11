"""Figure 4.9: profile RMSE of the linear interpolation and of both MLP versions
for the five held-out conditions (bars: mean over three seeds; points: individual seeds)."""
import os
RESULTS_DIR = os.environ.get("RESULTS_DIR", "../02_Prediction_Model/sonuclar") + "/"
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
S = RESULTS_DIR
F = pd.read_csv(S + 'fitted_profile_coordinates.csv')
G = pd.read_csv(S + 'fitted_geometry_summary.csv').set_index(['scenario', 'angle_deg'])
M = pd.read_csv(S + 'scenario_metrics.csv')


def prof(s, a):
    g = F[(F.scenario == s) & (F.angle_deg == a)].sort_values('xi'); return g.xi.values, g.z_mm.values


def interp_rmse(s):  # identical to interpolation_baseline.py
    xi, z0 = prof(s, 0); _, z90 = prof(s, 90); xi45, z45 = prof(s, 45)
    w0, w90, w45 = [G.loc[(s, a), 'width_mm'] for a in (0, 90, 45)]
    w = (w0 + w90) / 2; x = xi * w / 2; z = (z0 + z90) / 2; xt = xi45 * w45 / 2
    ext = max(w, w45) / 2; c = np.linspace(-ext, ext, 301)
    return np.sqrt(np.mean((np.interp(c, x, z, left=0, right=0) - np.interp(c, xt, z45, left=0, right=0)) ** 2))


cases = [('WFR4_TS750', 'Validation'), ('WFR6_TS1350', 'Validation'),
         ('WFR4_TS1050', 'Test'), ('WFR6_TS750', 'Test'), ('WFR8_TS1050', 'Test')]
series = [('Linear interpolation', '#8c8c8c', None),
          ('Data-only MLP', '#2368A2', 'data_only'),
          ('Centroid-constrained MLP', '#D05B20', 'gravity_centroid')]
bw, gap = 0.26, 0.02
fig, ax = plt.subplots(figsize=(10.667, 4.6), dpi=150)
xpos = np.array([0, 1, 2.4, 3.4, 4.4])
for j, (name, col, var) in enumerate(series):
    off = (j - 1) * (bw + gap)
    for xp, (s, _) in zip(xpos, cases):
        if var is None:
            v, seeds = interp_rmse(s), None
        else:
            seeds = M[(M.scenario == s) & (M.variant == var)].profile_rmse_mm.values
            assert len(seeds) == 3; v = seeds.mean()
        ax.bar(xp + off, v, bw, color=col, label=name if xp == 0 else None, zorder=2)
        if seeds is not None:
            ax.scatter(np.full(3, xp + off), seeds, s=14, facecolor='white', edgecolor='black', linewidth=0.8, zorder=3,
                       label='Individual seeds' if (xp == 0 and j == 1) else None)
ax.set_xticks(xpos); ax.set_xticklabels([s.replace('WFR', 'WFR ').replace('_TS', ' / TS ') for s, _ in cases], fontsize=11)
ax.axvline(1.7, color='#444444', lw=1, ls=':')
ymax = ax.get_ylim()[1]
ax.text(0.5, ymax * 0.97, 'Validation conditions', ha='center', va='top', fontsize=11)
ax.text(3.4, ymax * 0.97, 'Test conditions', ha='center', va='top', fontsize=11)
ax.set_ylabel('Profile RMSE [mm]', fontsize=12); ax.tick_params(axis='y', labelsize=11)
ax.grid(axis='y', alpha=.25, zorder=0); ax.set_axisbelow(True)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
h, l = ax.get_legend_handles_labels(); o = [l.index(n) for n in ['Linear interpolation', 'Data-only MLP', 'Centroid-constrained MLP', 'Individual seeds']]
fig.legend([h[i] for i in o], [l[i] for i in o], loc='upper center', ncol=4, fontsize=11, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig('fig_4_9.png'); plt.close(fig)
