"""Predeclared paired data-only / gravity-centroid MLP comparison.

Run with the bundled Python. No original project file is modified.
Test labels are materialized only after all six checkpoint selections are locked.
"""
import copy, csv, hashlib, html, json, math, platform, time
from pathlib import Path
import baseline_model as b
from fit_parameter_features import feature_schema, FEATURE_NAMES
np, torch, plt = b.np, b.torch, b.plt
HERE = Path(__file__).resolve().parent
OUT = HERE / 'sonuclar'
SEEDS = [42, 123, 2026]
ANGLES = [11.25, 22.5, 33.75, 45., 56.25, 67.5, 78.75]
METRICS = ['profile_rmse_mm','centroid_abs_error_mm','peak_abs_error_mm','width_abs_error_mm']

def digest(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items(): h.update(k.encode()); h.update(v.numpy().tobytes())
    return h.hexdigest()

def calibrate(cases):
    a=np.array([[c['wfr'],c['ts']] for c in cases]); mean=a.mean(0); scale=a.std(0)
    x=np.column_stack([np.ones(len(a)),(a-mean)/scale])
    y=np.array([c['p45']['centroid']-c['p0']['centroid']-np.sin(np.pi/4)*(c['p90']['centroid']-c['p0']['centroid']) for c in cases])
    coef,_,rank,_=np.linalg.lstsq(x,y,rcond=None)
    assert rank==3 and len(cases)==8
    return dict(source_scenarios=[c['key'] for c in cases],mean=mean.tolist(),scale=scale.tolist(),coefficients=coef.tolist(),rank=int(rank),frozen_before_training=True)

def reference(cases,angles,cal):
    a=np.array([[c['wfr'],c['ts']] for c in cases])
    x=np.column_stack([np.ones(len(a)),(a-cal['mean'])/cal['scale']])
    delta=x@cal['coefficients']; r=np.deg2rad(angles)
    c0=np.array([c['p0']['centroid'] for c in cases]); c90=np.array([c['p90']['centroid'] for c in cases])
    return c0[:,None]+(c90-c0)[:,None]*np.sin(r)[None,:]+delta[:,None]*np.sin(2*r)[None,:]

def metrics(pred,case):
    t=case['p45']; raw=b.physical_metrics(pred,t)
    area=float(np.trapezoid(pred['z'],pred['x']))
    assert area>0 and np.isfinite(area)
    centroid=float(np.trapezoid(pred['x']*pred['z'],pred['x'])/area)
    peak=float(pred['x'][np.argmax(pred['z'])]); target_peak=float(t['x'][np.argmax(t['z'])])
    return dict(scenario=case['key'],profile_rmse_mm=raw['union_profile_rmse_mm'],
        centroid_abs_error_mm=abs(centroid-t['centroid']),peak_abs_error_mm=abs(peak-target_peak),
        width_abs_error_mm=abs(pred['width']-t['width']),centroid_error_mm=centroid-t['centroid'],
        peak_error_mm=peak-target_peak,width_error_mm=pred['width']-t['width'],
        predicted_centroid_mm=centroid,target_centroid_mm=t['centroid'],predicted_peak_x_mm=peak,target_peak_x_mm=target_peak,
        predicted_width_mm=pred['width'],target_width_mm=t['width'],area_mm2=area,min_height_mm=float(pred['z'].min()))

def evaluate(model,cases,norm,cfg):
    return [metrics(p,c) for p,c in zip(b.predict_cases(model,cases,norm,cfg,45),cases)]

def loss(model,data,gravity,cfg,ref,ascale,weight):
    data_total,parts=b.supervised_loss(model,data,cfg)
    if weight:
        z,w=model(gravity,torch.tensor(ANGLES,dtype=b.DTYPE))
        x=gravity['xi'][None,None,:]*w[:,:,None]/2
        a=torch.trapezoid(z,x,dim=-1); m=torch.trapezoid(x*z,x,dim=-1)
        assert torch.isfinite(a).all() and torch.all(a>1e-8*ascale[:,None])
        penalty=(((m-ref*a)/(ascale*gravity['width_scale'])[:,None])**2).mean()
    else: penalty=torch.zeros((),dtype=b.DTYPE)
    return data_total+weight*penalty,dict(profile=parts['profile_45'],width=parts['width_45'],centroid=penalty)

def train_variant(seed,variant,inputs,train,val,norm,cfg,cal):
    folder=OUT/f'{variant}_seed{seed}'; folder.mkdir()
    torch.manual_seed(seed); np.random.seed(seed)
    model=b.EndpointAnchoredNetwork(cfg).to(dtype=b.DTYPE)
    initial=digest(model); weight=0. if variant=='data_only' else 1.
    data=b.make_batch(inputs,norm,cfg,target_cases=train); gravity=b.make_batch(train,norm,cfg)
    assert 'target45' not in gravity and len(data['target_indices'])==8
    ref=torch.tensor(reference(train,ANGLES,cal),dtype=b.DTYPE)
    ascale=torch.tensor([(c['p0']['area']+c['p90']['area'])/2 for c in train],dtype=b.DTYPE)
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'],weight_decay=0)
    history=[]; best=math.inf; state=None; best_epoch=None; begin=time.perf_counter()
    if weight:
        _,parts=loss(model,data,gravity,cfg,ref,ascale,weight)
        grads=torch.autograd.grad(parts['centroid'],list(model.parameters()),allow_unused=True)
        assert any(g is not None and torch.isfinite(g).all() and g.abs().max()>0 for g in grads)
    def record(epoch):
        nonlocal best,state,best_epoch
        model.eval()
        with torch.no_grad(): total,parts=loss(model,data,gravity,cfg,ref,ascale,weight)
        valrows=evaluate(model,val,norm,cfg)
        row=dict(epoch=epoch,train_total=float(total),profile_raw=float(parts['profile']),width_raw=float(parts['width']),centroid_raw=float(parts['centroid']))
        row.update({f'validation_{k}':float(np.mean([r[k] for r in valrows])) for k in METRICS})
        assert all(math.isfinite(v) for v in row.values()); history.append(row)
        score=row['validation_profile_rmse_mm']
        # Preserve the original baseline checkpoint rule. Epoch zero is a diagnostic.
        if epoch>0 and score<best: best,state,best_epoch=score,copy.deepcopy(model.state_dict()),epoch
        b.write_json(OUT/'progress.json',dict(phase='training',variant=variant,seed=seed,epoch=epoch,best_epoch=best_epoch,elapsed_seconds=time.perf_counter()-begin))
        if epoch%250==0 or epoch==1: print(f'{variant} seed={seed} epoch={epoch} val={score:.6f} best={best_epoch}',flush=True)
    record(0)
    for epoch in range(1,cfg['epochs']+1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        total,_=loss(model,data,gravity,cfg,ref,ascale,weight)
        assert torch.isfinite(total); total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip_norm'],error_if_nonfinite=True)
        optimizer.step()
        if epoch==1 or epoch%cfg['validation_interval']==0 or epoch==cfg['epochs']: record(epoch)
    model.load_state_dict(state); model.eval()
    bundle=dict(state_dict=state,normalization=norm,config=cfg,seed=seed,variant=variant,centroid_weight=weight,
        best_epoch=best_epoch,best_validation_rmse_mm=best,initial_state_sha256=initial,centroid_calibration=cal)
    torch.save(bundle,folder/'best_model.pt'); b.write_csv(folder/'training_history.csv',history)
    b.write_json(folder/'selection.json',dict(variant=variant,seed=seed,selected_epoch=best_epoch,validation_profile_rmse_mm=best,
        epoch0_validation_rmse_mm=history[0]['validation_profile_rmse_mm'],initial_state_sha256=initial,
        checkpoint_sha256=b.sha256(folder/'best_model.pt'),training_seconds=time.perf_counter()-begin,test_targets_loaded=False))
    return model,bundle,history

def main():
    if OUT.exists(): raise FileExistsError('Use the existing run; do not overwrite or repeat after seeing tests.')
    OUT.mkdir(); cfg=b.load_config(HERE/'baseline_config.json')
    cfg['output_dir']=str(OUT); torch.set_num_threads(cfg['cpu_threads']); torch.use_deterministic_algorithms(True)
    previous_cfg=json.loads((HERE.parent/'.calisma/fit_parameter_inputs/previous_code/baseline_config.json').read_text(encoding='utf8'))
    representation_keys={'output_dir','feature_samples','input_representation','input_feature_count'}
    assert {k:v for k,v in previous_cfg.items() if k not in representation_keys}=={k:v for k,v in cfg.items() if k not in representation_keys}
    inputs,train,val=b.prepare_data(cfg); norm=b.fit_normalization(train); cal=calibrate(train)
    assert set(norm['source_scenarios'])==set(cal['source_scenarios'])=={c['key'] for c in train}
    protocol=dict(split_45=cfg['split_45'],seeds=SEEDS,variants={'data_only':0,'gravity_centroid':1},collocation_angles_deg=ANGLES,
        collocation_scenarios=cal['source_scenarios'],reference='c0 + sin(theta)*(c90-c0) + b(WFR,TS)*sin(2*theta)',
        checkpoint_rule='Minimum mean validation physical RMSE among epoch 1 and multiples of 25 through 2500',
        epoch0='Diagnostic only; excluded from trained-checkpoint selection',test_use='After every checkpoint is selected and locked',
        peak_metric='Maximum sampled height on 301 lateral points, no quadratic interpolation',
        historical_holdout=True,area_loss=False,gravity_weight_tuned=False,
        geometry_source='full_analytical_fit',width_target='fitted_support_width',
        coordinate_origin='midpoint_of_fitted_feet',fit_parameters_reoptimized=False,
        target_foot_offset_correction=False,training_settings_unchanged=True,
        input_representation='analytical_fit_parameters',input_feature_count=22,
        sampled_endpoint_height_features=False,fit_parameter_schema=feature_schema(),
        architecture_change='Encoder input dimension only; hidden and output branches unchanged')
    b.write_json(OUT/'protocol_before_training.json',protocol); b.write_json(OUT/'config_resolved.json',cfg)
    b.write_json(OUT/'centroid_calibration.json',cal); b.write_json(OUT/'normalization.json',norm)
    b.write_json(OUT/'input_feature_schema.json',feature_schema())
    b.write_csv(OUT/'input_fit_parameters.csv',[dict(scenario=c['key'],**dict(zip(FEATURE_NAMES,b.endpoint_features(c)))) for c in inputs])
    paths=[HERE/name for name in ['baseline_model.py','baseline_config.json','fitted_geometry.py','fit_parameter_features.py','run_comparison.py','verify_comparison.py','test_fit_parameter_inputs.py']]
    paths.extend([Path(cfg['profile_dir'])/'selected_fit_summary.csv',Path(cfg['profile_dir'])/'profile_and_fit_coordinates.csv'])
    source_hashes={str(p):b.sha256(p) for p in paths}; b.write_json(OUT/'source_sha256.json',source_hashes)
    models={}; bundles={}; histories={}; locks=[]
    for seed in SEEDS:
        for variant in ['data_only','gravity_centroid']:
            model,bundle,history=train_variant(seed,variant,inputs,train,val,norm,cfg,cal)
            models[variant,seed]=model; bundles[variant,seed]=bundle; histories[variant,seed]=history
            locks.append(json.loads((OUT/f'{variant}_seed{seed}'/'selection.json').read_text()))
        assert bundles['data_only',seed]['initial_state_sha256']==bundles['gravity_centroid',seed]['initial_state_sha256']
    b.write_json(OUT/'selection_locked_before_test.json',dict(selections=locks,protocol_sha256=b.sha256(OUT/'protocol_before_training.json'),test_targets_loaded=False))
    # First and only materialization of the three test 45-degree targets.
    test=b.load_cases(cfg['split_45']['test'],cfg,include_45=True)
    rows=[]; summaries=[]; predictions=[]; audits=[]; refrows=[]
    for role,cases in [('train',train),('validation',val),('test',test)]:
        ref45=reference(cases,[45],cal)[:,0]
        for case,value in zip(cases,ref45):
            simple=case['p0']['centroid']+np.sin(np.pi/4)*(case['p90']['centroid']-case['p0']['centroid'])
            refrows.append(dict(split=role,scenario=case['key'],target_centroid_mm=case['p45']['centroid'],calibrated_reference_mm=float(value),
                calibrated_abs_error_mm=abs(float(value)-case['p45']['centroid']),uncalibrated_abs_error_mm=abs(simple-case['p45']['centroid'])))
        for (variant,seed),model in models.items():
            rr=[dict(variant=variant,seed=seed,split=role,**r) for r in evaluate(model,cases,norm,cfg)]; rows.extend(rr)
            summaries.append(dict(variant=variant,seed=seed,split=role,n=len(cases),selected_epoch=bundles[variant,seed]['best_epoch'],
                **{k:float(np.mean([r[k] for r in rr])) for k in METRICS}))
            if seed==42:
                for case,pred in zip(cases,b.predict_cases(model,cases,norm,cfg,45)):
                    predictions.extend(dict(variant=variant,split=role,scenario=case['key'],xi=float(xi),x_mm=float(x),z_mm=float(z)) for xi,x,z in zip(case['p0']['xi'],pred['x'],pred['z']))
    for (variant,seed),model in models.items():
        endpoint=b.audit_endpoints(model,inputs,norm,cfg); feet=b.audit_lateral_feet(model,inputs,norm,cfg)
        assert endpoint['bitwise_equal'] and feet['all_feet_exactly_zero']
        restored=b.EndpointAnchoredNetwork(cfg).to(dtype=b.DTYPE)
        saved=torch.load(OUT/f'{variant}_seed{seed}'/'best_model.pt',weights_only=False)
        restored.load_state_dict(saved['state_dict'])
        for p,q in zip(b.predict_cases(model,val,norm,cfg,45),b.predict_cases(restored,val,norm,cfg,45)):
            np.testing.assert_array_equal(p['z'],q['z']); assert p['width']==q['width']
        audits.append(dict(variant=variant,seed=seed,endpoint=endpoint,feet=feet,reloaded_predictions_identical=True))
    b.write_csv(OUT/'scenario_metrics.csv',rows); b.write_csv(OUT/'summary_by_seed.csv',summaries)
    b.write_csv(OUT/'predictions_seed42.csv',predictions); b.write_csv(OUT/'reference_agreement.csv',refrows)
    aggregate=[]
    for role in ['train','validation','test']:
        for variant in ['data_only','gravity_centroid']:
            rr=[r for r in summaries if r['split']==role and r['variant']==variant]
            aggregate.append(dict(variant=variant,split=role,n_scenarios=rr[0]['n'],n_seeds=3,
                **{q:float(v) for k in METRICS for q,v in [(k+'_mean',np.mean([r[k] for r in rr])),(k+'_seed_sd',np.std([r[k] for r in rr],ddof=1))]}))
    b.write_csv(OUT/'summary_across_seeds.csv',aggregate)
    # Targets changed by user decision; the former numerical reproduction no
    # longer applies. Reuse the declared architecture/settings without tuning.
    geometry_rows=[]; coordinate_rows=[]
    for role,cases in [('train',train),('validation',val),('test',test)]:
        for case in cases:
            for angle in (0,45,90):
                p=case[f'p{angle}']
                geometry_rows.append(dict(scenario=case['key'],angle_deg=angle,
                    role='known_input' if angle!=45 else role,family=p['family'],width_mm=p['width'],
                    source_fit_midpoint_mm=p['source_fit_midpoint_mm'],
                    area_mm2=p['area'],centroid_mm=p['centroid'],
                    peak_x_mm=float(p['x'][np.argmax(p['z'])]),peak_height_mm=p['peak'],
                    left_foot_height_mm=float(p['z'][0]),right_foot_height_mm=float(p['z'][-1]),
                    original_measured_width_diagnostic_mm=p['measured_width_diagnostic_mm'],
                    endpoint_roundoff_removed_mm=p['endpoint_roundoff_removed_mm'],source_file=p['source']))
                coordinate_rows.extend(dict(scenario=case['key'],angle_deg=angle,xi=float(xi),
                    x_mm=float(x),z_mm=float(z)) for xi,x,z in zip(p['xi'],p['x'],p['z']))
    assert len(geometry_rows)==39 and all(r['width_mm']>0 for r in geometry_rows)
    b.write_csv(OUT/'fitted_geometry_summary.csv',geometry_rows)
    b.write_csv(OUT/'fitted_profile_coordinates.csv',coordinate_rows)
    assert all(b.sha256(p)==h for p,h in source_hashes.items())
    b.write_json(OUT/'verification.json',dict(status='pass',paired_initializations_identical=True,training_only_normalization_and_calibration=True,
        test_labels_loaded_after_all_six_selections=True,no_test_tuning=True,
        full_fitted_geometry=True,fitted_profile_count=39,training_settings_unchanged=True,
        input_representation='analytical_fit_parameters',input_feature_count=22,
        archived_baseline_reproduction_applicable=False,constraint_audits=audits,
        sources_unchanged=True,versions=dict(torch=torch.__version__,numpy=np.__version__,python=platform.python_version())))
    # Clear comparison graphics. All profile examples use predeclared seed 42.
    for role,cases in [('validation',val),('test',test)]:
        fig,axes=plt.subplots(len(cases),1,figsize=(8,3.2*len(cases)),squeeze=False)
        for ax,case in zip(axes.flat,cases):
            ax.plot(case['p45']['x'],case['p45']['z'],color='black',lw=2.1,label='45° fitted target')
            for variant,color,style,label,zorder in [('gravity_centroid','#D05B20','-','Gravity-centroid MLP',3),('data_only','#2368A2',(0,(6,3)),'Data-only MLP',4)]:
                pred=b.predict_cases(models[variant,42],[case],norm,cfg,45)[0]
                ax.plot(pred['x'],pred['z'],color=color,ls=style,lw=2.2,label=label,zorder=zorder)
            ax.set(title=case['key'].replace('_',' / '),xlabel='Lateral position x [mm]',ylabel='Height z [mm]'); ax.grid(alpha=.2)
        handles,labels=axes[0,0].get_legend_handles_labels()
        order=[labels.index(x) for x in ['45° fitted target','Data-only MLP','Gravity-centroid MLP']]
        fig.legend([handles[i] for i in order],[labels[i] for i in order],loc='upper center',ncol=3,fontsize=9)
        fig.tight_layout(rect=(0,0,1,.96)); fig.savefig(OUT/f'{role}_profiles_seed42.png',dpi=200); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,3.4))
    for ax,variant in zip(axes,['data_only','gravity_centroid']):
        for seed in SEEDS:
            hh=histories[variant,seed]; ax.plot([r['epoch'] for r in hh],[r['validation_profile_rmse_mm'] for r in hh],label=f'Seed {seed}')
            best=bundles[variant,seed]; ax.scatter([best['best_epoch']],[best['best_validation_rmse_mm']],s=25)
        ax.set(title=variant.replace('_',' ').title(),xlabel='Epoch',ylabel='Validation profile RMSE [mm]'); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT/'learning_curves.png',dpi=200); plt.close(fig)
    b.write_json(OUT/'progress.json',dict(phase='complete',six_runs_completed=True,summary=aggregate))
    print(json.dumps(dict(status='complete',summary=aggregate,full_fitted_geometry=True),indent=2),flush=True)

if __name__=='__main__': main()
