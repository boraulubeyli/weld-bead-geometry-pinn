"""Independent recalculation from saved checkpoints and fitted targets."""
import csv,json,hashlib
from pathlib import Path
import baseline_model as b
from test_fitted_geometry import retained_evaluator
from fitted_geometry import parameters
from fit_parameter_features import FEATURE_NAMES, reconstruct_from_features, feature_schema
np,torch=b.np,b.torch
HERE=Path(__file__).resolve().parent;OUT=HERE/'sonuclar'
def read(name):
    with (OUT/name).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def main():
    cfg=json.loads((OUT/'config_resolved.json').read_text(encoding='utf8'))
    protocol=json.loads((OUT/'protocol_before_training.json').read_text(encoding='utf8'))
    cal=json.loads((OUT/'centroid_calibration.json').read_text(encoding='utf8'))
    norm=json.loads((OUT/'normalization.json').read_text(encoding='utf8'))
    lock=json.loads((OUT/'selection_locked_before_test.json').read_text(encoding='utf8'))
    assert len(lock['selections'])==6 and not lock['test_targets_loaded']
    assert b.sha256(OUT/'protocol_before_training.json')==lock['protocol_sha256']
    torch.set_num_threads(cfg['cpu_threads']);torch.use_deterministic_algorithms(True)
    inputs=b.load_cases(cfg['input_scenarios'],cfg,include_45=False)
    groups={role:b.load_cases(pairs,cfg,include_45=True) for role,pairs in cfg['split_45'].items()}
    assert all('p45' not in c for c in inputs)
    trainnames={c['key'] for c in groups['train']}
    assert len(trainnames)==8 and trainnames==set(norm['source_scenarios'])==set(cal['source_scenarios'])
    assert trainnames.isdisjoint(c['key'] for c in groups['validation']+groups['test'])
    assert cfg['geometry_source']=='full_analytical_fit' and cfg['width_target']=='fitted_support_width'
    with (Path(cfg['profile_dir'])/'selected_fit_summary.csv').open(encoding='utf8',newline='') as stream:
        fitrows={(r['scenario'],int(r['angle_deg'])):r for r in csv.DictReader(stream)}
    original_evaluator=retained_evaluator(); geometry_checks=0
    for cases in groups.values():
        for case in cases:
            for angle in (0,45,90):
                p=case[f'p{angle}'];row=fitrows[case['key'],angle];params=parameters(row)
                assert p['width']==params['right']-params['left']
                np.testing.assert_allclose(p['z'],original_evaluator(p['source_fit_x'],**params),rtol=0,atol=2e-14)
                np.testing.assert_array_equal(p['x'][[0,-1]],[-p['width']/2,p['width']/2])
                assert p['z'][0]==p['z'][-1]==0.
                geometry_checks+=1
    assert geometry_checks==39
    assert cfg['input_representation']=='analytical_fit_parameters' and cfg['input_feature_count']==22
    assert json.loads((OUT/'input_feature_schema.json').read_text())==feature_schema()
    assert norm['feature_names']==list(FEATURE_NAMES)
    input_roundtrips=0
    for c in inputs:
        values=b.endpoint_features(c)
        assert values.shape==(22,)
        for angle in (0,90):
            p=c[f'p{angle}']
            np.testing.assert_allclose(reconstruct_from_features(values,angle,p['x']),p['z'],rtol=0,atol=2e-13)
            input_roundtrips+=1
    assert input_roundtrips==26
    raw=np.stack([b.endpoint_features(c) for c in groups['train']])
    np.testing.assert_allclose(raw.mean(0),norm['mean'],atol=0,rtol=0)
    aa=np.array([[c['wfr'],c['ts']] for c in groups['train']])
    np.testing.assert_array_equal(aa.mean(0),cal['mean']);np.testing.assert_array_equal(aa.std(0),cal['scale'])
    x=np.column_stack([np.ones(8),(aa-cal['mean'])/cal['scale']])
    yy=np.array([c['p45']['centroid']-c['p0']['centroid']-np.sin(np.pi/4)*(c['p90']['centroid']-c['p0']['centroid']) for c in groups['train']])
    np.testing.assert_allclose(np.linalg.lstsq(x,yy,rcond=None)[0],cal['coefficients'],rtol=0,atol=1e-14)
    saved=read('scenario_metrics.csv');assert len(saved)==78
    summaries=read('summary_by_seed.csv');assert len(summaries)==18
    initials={};gradient_audit=[];maxdiff=0.
    for selection in lock['selections']:
        variant,seed=selection['variant'],selection['seed'];folder=OUT/f'{variant}_seed{seed}'
        assert b.sha256(folder/'best_model.pt')==selection['checkpoint_sha256']
        checkpoint=torch.load(folder/'best_model.pt',weights_only=False)
        assert checkpoint['best_epoch']==selection['selected_epoch']
        torch.manual_seed(seed);model=b.EndpointAnchoredNetwork(cfg).to(dtype=b.DTYPE)
        h=hashlib.sha256()
        for name,value in model.state_dict().items():h.update(name.encode());h.update(value.numpy().tobytes())
        assert h.hexdigest()==selection['initial_state_sha256'];initials[variant,seed]=h.hexdigest()
        if variant=='gravity_centroid':
            batch=b.make_batch(groups['train'],norm,cfg);z,w=model(batch,torch.tensor(protocol['collocation_angles_deg'],dtype=b.DTYPE))
            positions=batch['xi'][None,None,:]*w[:,:,None]/2
            area=torch.trapezoid(z,positions,dim=-1);moment=torch.trapezoid(z*positions,positions,dim=-1)
            angles=np.deg2rad(protocol['collocation_angles_deg']);delta=x@cal['coefficients']
            targets=np.array([c['p0']['centroid'] for c in groups['train']])[:,None]+np.sin(angles)[None,:]*np.array([c['p90']['centroid']-c['p0']['centroid'] for c in groups['train']])[:,None]+delta[:,None]*np.sin(2*angles)[None,:]
            ascale=torch.tensor([(c['p0']['area']+c['p90']['area'])/2 for c in groups['train']],dtype=b.DTYPE)
            penalty=(((moment-torch.tensor(targets)*area)/(ascale*batch['width_scale'])[:,None])**2).mean()
            grads=torch.autograd.grad(penalty,list(model.parameters()),allow_unused=True)
            gradnorm=float(torch.sqrt(sum(g.square().sum() for g in grads if g is not None)))
            assert gradnorm>0 and np.isfinite(gradnorm)
            gradient_audit.append(dict(seed=seed,initial_penalty=float(penalty.detach()),initial_penalty_gradient_norm=gradnorm))
        model.load_state_dict(checkpoint['state_dict']);model.eval()
        history=read(f'{variant}_seed{seed}/training_history.csv')
        trained=[r for r in history if int(r['epoch'])>0]
        best=min(trained,key=lambda r:float(r['validation_profile_rmse_mm']))
        assert int(best['epoch'])==selection['selected_epoch']
        for role,cases in groups.items():
            rr=[]
            for case,pred in zip(cases,b.predict_cases(model,cases,norm,cfg,45)):
                target=case['p45'];extent=max(pred['width'],target['width'])/2;grid=np.linspace(-extent,extent,301)
                errors=np.interp(grid,pred['x'],pred['z'],left=0,right=0)-np.interp(grid,target['x'],target['z'],left=0,right=0)
                rmse=float(np.sqrt(np.dot(errors,errors)/len(errors)))
                centroid=float(np.trapezoid(pred['x']*pred['z'],pred['x'])/np.trapezoid(pred['z'],pred['x']))
                vals=dict(profile_rmse_mm=rmse,centroid_abs_error_mm=abs(centroid-target['centroid']),
                    peak_abs_error_mm=abs(float(pred['x'][np.argmax(pred['z'])])-float(target['x'][np.argmax(target['z'])])),width_abs_error_mm=abs(pred['width']-target['width']))
                row=next(r for r in saved if r['variant']==variant and int(r['seed'])==seed and r['split']==role and r['scenario']==case['key'])
                for k,value in vals.items():maxdiff=max(maxdiff,abs(value-float(row[k])));np.testing.assert_allclose(value,float(row[k]),rtol=0,atol=1e-13)
                rr.append(vals)
            summary=next(r for r in summaries if r['variant']==variant and int(r['seed'])==seed and r['split']==role)
            for k in rr[0]:np.testing.assert_allclose(np.mean([r[k] for r in rr]),float(summary[k]),atol=1e-13,rtol=0)
        assert b.audit_endpoints(model,inputs,norm,cfg)['bitwise_equal']
        assert b.audit_lateral_feet(model,inputs,norm,cfg)['all_feet_exactly_zero']
    for seed in protocol['seeds']:assert initials['data_only',seed]==initials['gravity_centroid',seed]
    aggregate=read('summary_across_seeds.csv')
    for row in aggregate:
        subset=[r for r in summaries if r['variant']==row['variant'] and r['split']==row['split']]
        for k in ['profile_rmse_mm','centroid_abs_error_mm','peak_abs_error_mm','width_abs_error_mm']:
            np.testing.assert_allclose(np.mean([float(r[k]) for r in subset]),float(row[k+'_mean']),atol=1e-13,rtol=0)
            np.testing.assert_allclose(np.std([float(r[k]) for r in subset],ddof=1),float(row[k+'_seed_sd']),atol=1e-13,rtol=0)
    for path,expected in json.loads((OUT/'source_sha256.json').read_text(encoding='utf8')).items():assert b.sha256(path)==expected
    result=dict(status='pass',checkpoints_reloaded=6,scenario_metric_rows_recalculated=78,seed_summaries_recalculated=18,
        aggregate_summaries_recalculated=6,maximum_metric_difference_mm=maxdiff,gradient_audit=gradient_audit,
        train_only_calibration_and_normalization_verified=True,locked_checkpoints_verified=True,
        all_endpoint_and_foot_constraints_verified=True,original_sources_unchanged=True,
        complete_fitted_geometries_verified_against_original_evaluator=geometry_checks,
        fitted_widths_and_midpoint_coordinates_verified=True,
        analytical_parameter_input_count=22,endpoint_curves_reconstructed_from_input_parameters=input_roundtrips,
        sampled_height_features_absent=True)
    b.write_json(OUT/'independent_verification.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
