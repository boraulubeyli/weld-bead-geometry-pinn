"""Fixed-size, lossless description of each centred analytical endpoint fit."""
import numpy as np
from fitted_geometry import analytical_height

FAMILIES=('parabola','cosine','circular_arc','cubic')
PROFILE_FIELDS=tuple('family_'+f for f in FAMILIES)+(
    'width_mm','height_mm','peak_x_mm','circle_k','cubic_q_left','cubic_q_right')
FEATURE_NAMES=('wfr_m_min','ts_mm_min')+tuple(
    f'p{angle}_{field}' for angle in (0,90) for field in PROFILE_FIELDS)


def encode_profile(profile):
    p=profile['fit_parameters'];family=p['family'];extra=p['extra']
    if family not in FAMILIES:raise ValueError('Unsupported analytical family: '+family)
    width=p['right']-p['left']
    centre=(p['left']+p['right'])/2
    values=[float(f==family) for f in FAMILIES]+[
        width,p['height'],p['peak']-centre,
        max(float(extra.get('k',1.25)),1.0001) if family=='circular_arc' else 0.,
        float(np.clip(extra.get('q_left',1.5),0,3)) if family=='cubic' else 0.,
        float(np.clip(extra.get('q_right',1.5),0,3)) if family=='cubic' else 0.]
    result=np.asarray(values,dtype=float)
    assert result.shape==(10,) and np.isfinite(result).all()
    return result


def encode_case(case):
    result=np.concatenate([[case['wfr'],case['ts']],encode_profile(case['p0']),encode_profile(case['p90'])])
    assert result.shape==(22,) and np.isfinite(result).all()
    return result


def decode_profile(values):
    """Recover curve parameters from the raw ten input values, before scaling."""
    values=np.asarray(values,dtype=float)
    assert values.shape==(10,) and np.isfinite(values).all()
    flags=values[:4]
    assert set(flags).issubset({0.,1.}) and flags.sum()==1
    family=FAMILIES[int(np.argmax(flags))]
    width,height,peak,k,ql,qr=values[4:]
    extra={'k':float(k)} if family=='circular_arc' else ({'q_left':float(ql),'q_right':float(qr)} if family=='cubic' else {})
    return dict(family=family,left=-width/2,peak=peak,right=width/2,height=height,extra=extra)


def reconstruct_from_features(features,angle,x):
    assert angle in (0,90)
    offset=2 if angle==0 else 12
    return analytical_height(x,**decode_profile(np.asarray(features)[offset:offset+10]))


def feature_schema():
    return dict(input_representation='analytical_fit_parameters',input_feature_count=22,
                feature_names=list(FEATURE_NAMES),endpoint_parameter_count=10,
                family_encoding=dict(type='one_hot',order=list(FAMILIES)),
                physical_parameters=['width_mm','height_mm','peak_x_mm'],
                family_specific_parameters=['circle_k','cubic_q_left','cubic_q_right'],
                inactive_family_specific_values=0.,coordinate_origin='midpoint_of_fitted_feet',
                fit_curve_reconstructable_from_raw_features=True,sampled_height_features=False,
                target_profile_and_evaluation_points=301)
