"""Verify that fitted curves, rather than height samples, condition the MLP."""
import copy
from pathlib import Path
import unittest
import numpy as np
import baseline_model as b
from fit_parameter_features import encode_profile,decode_profile,reconstruct_from_features,FEATURE_NAMES,FAMILIES
from fitted_geometry import analytical_height


class FitParameterInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=b.load_config(Path(__file__).with_name('baseline_config.json'))
        cls.inputs,cls.train,cls.val=b.prepare_data(cls.cfg)

    def test_four_families_can_be_recovered_from_ten_parameters(self):
        x=np.linspace(-2.5,2.5,509)
        for family in FAMILIES:
            original=dict(family=family,left=-2.5,peak=.3,right=2.5,height=1.9,
                          extra={'k':1.03,'q_left':.6,'q_right':2.8})
            encoded=encode_profile({'fit_parameters':original})
            self.assertEqual(len(encoded),10)
            self.assertEqual(encoded[:4].sum(),1)
            if family!='circular_arc':self.assertEqual(encoded[7],0)
            if family!='cubic':np.testing.assert_array_equal(encoded[8:],[0,0])
            np.testing.assert_allclose(analytical_height(x,**decode_profile(encoded)),
                                       analytical_height(x,**original),rtol=0,atol=2e-14)

    def test_all_known_endpoint_curves_reconstruct_from_inputs(self):
        for c in self.inputs:
            encoded=b.endpoint_features(c)
            self.assertEqual(encoded.shape,(22,))
            for angle in (0,90):
                p=c[f'p{angle}']
                np.testing.assert_allclose(reconstruct_from_features(encoded,angle,p['x']),p['z'],rtol=0,atol=2e-13)

    def test_height_samples_and_45_targets_do_not_enter_features(self):
        c=copy.deepcopy(self.train[0]);expected=b.endpoint_features(c)
        for angle in (0,90):
            c[f'p{angle}']['z'][:]=12345
            c[f'p{angle}']['median_z'][:]=-9876
            c[f'p{angle}']['peak']=-100
        c['p45']={'z':np.full(301,1e6),'width':1e6}
        np.testing.assert_array_equal(b.endpoint_features(c),expected)

    def test_scaling_and_encoder_use_22_features(self):
        norm=b.fit_normalization(self.train)
        self.assertEqual(norm['feature_names'],list(FEATURE_NAMES))
        raw=np.stack([b.endpoint_features(c) for c in self.train])
        np.testing.assert_array_equal(raw.mean(0),norm['mean'])
        self.assertEqual(set(norm['source_scenarios']),{c['key'] for c in self.train})
        batch=b.make_batch(self.inputs,norm,self.cfg,target_cases=self.train)
        self.assertEqual(tuple(batch['features'].shape),(13,22))
        self.assertEqual(b.EndpointAnchoredNetwork(self.cfg).encoder[0].in_features,22)
        self.assertTrue(all('p45' not in c for c in self.inputs))


if __name__=='__main__':unittest.main(verbosity=2)
