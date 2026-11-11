"""Checks of retained curve identity, physical geometry and target isolation."""
import ast
import unittest
from pathlib import Path
import numpy as np
import baseline_model as b
from fitted_geometry import analytical_height, reconstruct


def retained_evaluator():
    path=Path(__file__).resolve().parents[1]/'.calisma/methodology_revision/baseline_preprocessing.py'
    module=ast.parse(path.read_text(encoding='utf8'))
    nodes=[n for n in module.body if isinstance(n,ast.FunctionDef)
           and n.name in {'_split_coordinate','shape_from_parameters'}]
    assert len(nodes)==2
    env={'np':np}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env)
    return env['shape_from_parameters']


class FittedGeometryTests(unittest.TestCase):
    def test_retained_formula_identity_for_all_families(self):
        source=retained_evaluator()
        x=np.linspace(-4,4,1301)
        extra={'k':1.0127,'q_left':.3,'q_right':2.9}
        for family in ['parabola','cosine','circular_arc','cubic']:
            params=dict(family=family,left=-2.2,peak=.34,right=3.1,height=1.8,extra=extra)
            np.testing.assert_allclose(analytical_height(x,**params),source(x,**params),rtol=0,atol=2e-14)

    def test_own_feet_and_known_asymmetric_parabola_geometry(self):
        row=dict(family='parabola',fitted_left_parameter_mm=-1.,fitted_peak_parameter_x_mm=.2,
                 fitted_right_parameter_mm=3.,fitted_height_parameter_mm=1.7,fit_parameters_json='{}',
                 fitted_support_width_mm=4.,measured_width_mm=5.,source_file='synthetic')
        p=reconstruct(row,np.linspace(-1,1,301))
        self.assertEqual(p['width'],4.)
        np.testing.assert_array_equal(p['x'][[0,-1]],[-2.,2.])
        np.testing.assert_array_equal(p['z'][[0,-1]],[0.,0.])
        self.assertAlmostEqual(p['area'],2*1.7*4/3,delta=1e-4)
        expected_centroid=(.2-1)+3*((3-.2)-(.2+1))/8
        self.assertAlmostEqual(p['centroid'],expected_centroid,delta=1e-4)
        self.assertAlmostEqual(p['fitted_peak_parameter_x_mm'],-.8)

    def test_training_materializes_no_test_45_target(self):
        cfg=b.load_config(Path(__file__).with_name('baseline_config.json'))
        inputs,train,val=b.prepare_data(cfg)
        self.assertEqual(len(inputs),13)
        self.assertTrue(all('p45' not in c for c in inputs))
        self.assertEqual([len(train),len(val)],[8,2])
        seen={(c['key'],a) for c in inputs+train+val for a in (0,45,90) if f'p{a}' in c}
        self.assertEqual(len(seen),36)
        self.assertTrue(all((b.key(pair),45) not in seen for pair in cfg['split_45']['test']))
        self.assertTrue(any(abs(c['p0']['width']-c['p0']['measured_width_diagnostic_mm'])>.01 for c in inputs))
        for c in inputs+train+val:
            for a in (0,45,90):
                if f'p{a}' not in c:continue
                p=c[f'p{a}']
                self.assertEqual(p['geometry_source'],'full_analytical_fit')
                self.assertEqual(p['z'][0],0.)
                self.assertEqual(p['z'][-1],0.)


if __name__=='__main__':unittest.main(verbosity=2)
