"""Evaluate the retained analytical fit on its own foot-to-foot interval.

The family and all parameters are reused, without refitting. Coordinates are
translated to the midpoint of the fitted feet; no peak centring or width stretch
of the archived sampled heights is performed.
"""
import json
import numpy as np


def analytical_height(x, family, left, peak, right, height, extra):
    x = np.asarray(x, dtype=float)
    if not (np.isfinite([left, peak, right, height]).all()
            and left < peak < right and height > 0):
        raise ValueError('Invalid retained fit geometry.')
    z = np.zeros_like(x)
    for side, mask, distance in (
        ('left', (x >= left) & (x <= peak), (peak-x)/(peak-left)),
        ('right', (x > peak) & (x <= right), (x-peak)/(right-peak)),
    ):
        t = distance[mask]
        if family == 'parabola':
            branch = 1-t*t
        elif family == 'cosine':
            branch = np.cos(np.pi*t/2)
        elif family == 'circular_arc':
            k = max(float(extra.get('k', 1.25)), 1.0001)
            edge = np.sqrt(max(k*k-1, 1e-12))
            branch = (np.sqrt(np.maximum(k*k-t*t, 0))-edge)/max(k-edge, 1e-12)
        elif family == 'cubic':
            q = float(np.clip(extra.get('q_'+side, 1.5), 0, 3))
            branch = 1+(q-3)*t*t+(2-q)*t*t*t
        else:
            raise ValueError('Unknown retained family: '+family)
        z[mask] = height*branch
    return np.maximum(z, 0)


def parameters(row):
    return dict(family=row['family'], left=float(row['fitted_left_parameter_mm']),
                peak=float(row['fitted_peak_parameter_x_mm']),
                right=float(row['fitted_right_parameter_mm']),
                height=float(row['fitted_height_parameter_mm']),
                extra=json.loads(row['fit_parameters_json']))


def reconstruct(row, xi):
    params = parameters(row)
    width = params['right']-params['left']
    np.testing.assert_allclose(width, float(row['fitted_support_width_mm']), rtol=0, atol=1e-12)
    xi = np.asarray(xi, dtype=float)
    np.testing.assert_allclose(xi, np.linspace(-1, 1, 301), rtol=0, atol=1e-14)
    source_x = params['left']+(xi+1)*width/2
    source_x[0], source_x[-1] = params['left'], params['right']
    z = analytical_height(source_x, **params)
    endpoint_roundoff = max(abs(float(z[0])), abs(float(z[-1])))
    assert endpoint_roundoff < 1e-12
    z[0] = z[-1] = 0.
    x = xi*width/2
    centre = (params['left']+params['right'])/2
    area = float(np.trapezoid(z, x))
    assert area > 0 and np.isfinite(z).all()
    return dict(xi=xi, x=x, z=z, original_fit_z=z.copy(), width=width, area=area,
                centroid=float(np.trapezoid(x*z, x)/area), peak=float(z.max()),
                family=params['family'], source=row['source_file'],
                source_fit_midpoint_mm=centre, source_fit_x=source_x,
                fitted_peak_parameter_x_mm=params['peak']-centre,
                endpoint_roundoff_removed_mm=endpoint_roundoff,
                fit_parameters=dict(family=params['family'],left=-width/2,
                    peak=params['peak']-centre,right=width/2,height=params['height'],extra=params['extra']),
                geometry_source='full_analytical_fit',
                measured_width_diagnostic_mm=float(row['measured_width_mm']))
