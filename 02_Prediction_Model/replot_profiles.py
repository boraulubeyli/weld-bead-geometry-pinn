"""Replot stored seed-42 predictions without retraining or changing coordinates."""
import ast
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

# Optional plotting dependencies for the bundled Python are kept outside the report.
if importlib.util.find_spec('matplotlib') is None:
    sys.path.insert(0, str(Path.home()/'AppData/Local/Temp/codex-results-plot-deps'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from fitted_geometry import analytical_height, parameters, reconstruct

HERE = Path(__file__).resolve().parent
OUT = HERE/'sonuclar'

def replot():
    cfg = json.loads((OUT/'config_resolved.json').read_text(encoding='utf8'))
    # Reuse the original target preparation exactly, without importing training libraries.
    source = HERE/'baseline_model.py'
    module = ast.parse(source.read_text(encoding='utf8'))
    names = {'key', 'zero_fit_feet', 'load_cases'}
    functions = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(functions) == 3
    env = {'np':np, 'csv':csv, 'Path':Path,
           'analytical_height':analytical_height,'parameters':parameters,'reconstruct':reconstruct}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), env)
    with (OUT/'predictions_seed42.csv').open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    audit = []
    for role in ['validation', 'test']:
        cases = env['load_cases'](cfg['split_45'][role], cfg, include_45=True)
        fig, axes = plt.subplots(len(cases), 1, figsize=(8, 3.2*len(cases)), squeeze=False)
        for ax, case in zip(axes.flat, cases):
            curves = {}
            for variant in ['data_only', 'gravity_centroid']:
                selected = sorted([r for r in rows if r['split']==role and r['scenario']==case['key'] and r['variant']==variant], key=lambda r:float(r['xi']))
                assert len(selected) == 301
                curves[variant] = np.array([[float(r['xi']),float(r['x_mm']),float(r['z_mm'])] for r in selected])
            target = case['p45']
            ax.plot(target['x'], target['z'], color='black', lw=2.1, zorder=2, label='45° fitted target')
            orange = curves['gravity_centroid']
            blue = curves['data_only']
            ax.plot(orange[:,1], orange[:,2], color='#D05B20', ls='-', lw=2.2, zorder=3, label='Gravity-centroid MLP')
            ax.plot(blue[:,1], blue[:,2], color='#2368A2', ls=(0,(6,3)), lw=2.2, zorder=4, label='Data-only MLP')
            # All physical coordinates are plotted as stored; no visual displacement.
            for line, expected in zip(ax.lines, [np.column_stack([target['x'],target['z']]),orange[:,1:],blue[:,1:]]):
                np.testing.assert_array_equal(line.get_xdata(), expected[:,0])
                np.testing.assert_array_equal(line.get_ydata(), expected[:,1])
            ax.set(title=case['key'].replace('_',' / '), xlabel='Lateral position x [mm]', ylabel='Height z [mm]')
            ax.grid(alpha=.2)
            audit.append({'scenario':case['key'], 'split':role,
                'max_height_difference_on_common_xi_mm':float(np.max(np.abs(blue[:,2]-orange[:,2]))),
                'max_coordinate_difference_mm':float(np.max(np.abs(blue[:,1]-orange[:,1]))),
                'blue_zorder':4, 'orange_zorder':3, 'plotted_arrays_equal_stored_arrays':True})
        handles, labels = axes[0,0].get_legend_handles_labels()
        order = [labels.index(name) for name in ['45° fitted target','Data-only MLP','Gravity-centroid MLP']]
        fig.legend([handles[i] for i in order], [labels[i] for i in order], loc='upper center', ncol=3, fontsize=9)
        fig.tight_layout(rect=(0,0,1,.96))
        fig.savefig(OUT/f'{role}_profiles_seed42.png', dpi=200)
        plt.close(fig)
    return audit

if __name__ == '__main__':
    print(json.dumps(replot(),indent=2))
