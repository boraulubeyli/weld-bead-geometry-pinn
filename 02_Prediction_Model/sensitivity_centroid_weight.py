"""Sensitivity of the centroid-constrained MLP to the weight of the centroid loss.

Supplementary analysis. The main comparison in ./sonuclar is NOT changed or overwritten.
Everything that is not the centroid weight is identical to run_comparison.py:
same split, same three seeds, same network, same training settings, same calibrated
centroid reference and the same checkpoint rule (minimum validation profile RMSE).
The test targets are loaded only after all checkpoints have been selected.

Weight 0 is the data-only MLP and weight 1 the centroid-constrained MLP of the thesis;
both are retrained here to check that the main results are reproduced exactly.
Results are written to ./sonuclar_sensitivity.
"""
import copy, json, math, time
from pathlib import Path
import run_comparison as rc
b = rc.b; np, torch = rc.np, rc.torch

HERE = Path(__file__).resolve().parent
OUT = HERE / 'sonuclar_sensitivity'
MAIN = HERE / 'sonuclar'
WEIGHTS = [0, 1, 10, 100, 1000]
SEEDS = rc.SEEDS
METRICS = rc.METRICS


def train(seed, weight, inputs, train_cases, val, norm, cfg, cal):
    torch.manual_seed(seed); np.random.seed(seed)
    model = b.EndpointAnchoredNetwork(cfg).to(dtype=b.DTYPE)
    initial = rc.digest(model)
    data = b.make_batch(inputs, norm, cfg, target_cases=train_cases)
    gravity = b.make_batch(train_cases, norm, cfg)
    ref = torch.tensor(rc.reference(train_cases, rc.ANGLES, cal), dtype=b.DTYPE)
    ascale = torch.tensor([(c['p0']['area'] + c['p90']['area']) / 2 for c in train_cases], dtype=b.DTYPE)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'], weight_decay=0)
    best, state, best_epoch, history = math.inf, None, None, []

    def record(epoch):
        nonlocal best, state, best_epoch
        model.eval()
        with torch.no_grad():
            _, parts = rc.loss(model, data, gravity, cfg, ref, ascale, weight)
            # centroid penalty is also evaluated for weight 0 (diagnostic only)
            _, parts1 = rc.loss(model, data, gravity, cfg, ref, ascale, 1.0)
        valrows = rc.evaluate(model, val, norm, cfg)
        profile = 10.0 * float(parts['profile']); width = 1.0 * float(parts['width'])
        cen = weight * float(parts1['centroid'])
        row = dict(epoch=epoch, weighted_profile=profile, weighted_width=width, weighted_centroid=cen,
                   centroid_raw=float(parts1['centroid']))
        row.update({f'validation_{k}': float(np.mean([r[k] for r in valrows])) for k in METRICS})
        history.append(row)
        score = row['validation_profile_rmse_mm']
        if epoch > 0 and score < best:
            best, state, best_epoch = score, copy.deepcopy(model.state_dict()), epoch

    record(0)
    for epoch in range(1, cfg['epochs'] + 1):
        model.train(); opt.zero_grad(set_to_none=True)
        total, _ = rc.loss(model, data, gravity, cfg, ref, ascale, weight)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip_norm'], error_if_nonfinite=True)
        opt.step()
        if epoch == 1 or epoch % cfg['validation_interval'] == 0 or epoch == cfg['epochs']:
            record(epoch)
    model.load_state_dict(state); model.eval()
    h0 = history[0]; tot0 = h0['weighted_profile'] + h0['weighted_width'] + h0['weighted_centroid']
    sel = dict(weight=weight, seed=seed, selected_epoch=best_epoch, validation_profile_rmse_mm=best,
               initial_state_sha256=initial,
               epoch0_share_profile=h0['weighted_profile'] / tot0, epoch0_share_width=h0['weighted_width'] / tot0,
               epoch0_share_centroid=h0['weighted_centroid'] / tot0)
    folder = OUT / f'weight{weight}_seed{seed}'; folder.mkdir()
    b.write_csv(folder / 'training_history.csv', history); b.write_json(folder / 'selection.json', sel)
    return model, sel


def main():
    if OUT.exists():
        raise FileExistsError(f'{OUT} already exists; it is not overwritten.')
    OUT.mkdir()
    cfg = b.load_config(HERE / 'baseline_config.json'); cfg['output_dir'] = str(OUT)
    torch.set_num_threads(cfg['cpu_threads']); torch.use_deterministic_algorithms(True)
    inputs, train_cases, val = b.prepare_data(cfg)
    norm = b.fit_normalization(train_cases); cal = rc.calibrate(train_cases)
    b.write_json(OUT / 'protocol.json', dict(
        purpose='Sensitivity of the centroid-constrained MLP to the centroid loss weight',
        weights=WEIGHTS, seeds=SEEDS, split_45=cfg['split_45'], checkpoint_rule='minimum validation profile RMSE',
        test_use='after all checkpoints are selected', main_results_unchanged=True))
    models, sels = {}, []
    for w in WEIGHTS:
        for s in SEEDS:
            t = time.perf_counter()
            models[w, s], sel = train(s, w, inputs, train_cases, val, norm, cfg, cal)
            sels.append(sel)
            print(f'weight={w:<5} seed={s:<5} epoch={sel["selected_epoch"]:<5} '
                  f'val_rmse={sel["validation_profile_rmse_mm"]:.4f}  ({time.perf_counter()-t:.0f} s)', flush=True)
    b.write_json(OUT / 'selections_locked_before_test.json', sels)

    # reproduction check against the main comparison
    repro = []
    for w, variant in [(0, 'data_only'), (1, 'gravity_centroid')]:
        for s in SEEDS:
            main_sel = json.loads((MAIN / f'{variant}_seed{s}' / 'selection.json').read_text())
            mine = next(x for x in sels if x['weight'] == w and x['seed'] == s)
            ok = (main_sel['selected_epoch'] == mine['selected_epoch'] and
                  abs(main_sel['validation_profile_rmse_mm'] - mine['validation_profile_rmse_mm']) < 1e-9)
            repro.append(dict(weight=w, seed=s, identical_to_main_run=ok))
    b.write_json(OUT / 'reproduction_check.json', repro)

    test = b.load_cases(cfg['split_45']['test'], cfg, include_45=True)
    rows, summary = [], []
    for role, cases in [('train', train_cases), ('validation', val), ('test', test)]:
        for (w, s), m in models.items():
            rr = rc.evaluate(m, cases, norm, cfg)
            rows.extend(dict(weight=w, seed=s, split=role, **r) for r in rr)
        for w in WEIGHTS:
            per_seed = [{k: float(np.mean([r[k] for r in rows if r['weight'] == w and r['seed'] == s and r['split'] == role]))
                         for k in METRICS} for s in SEEDS]
            summary.append(dict(weight=w, split=role,
                                **{q: v for k in METRICS for q, v in
                                   [(k + '_mean', float(np.mean([p[k] for p in per_seed]))),
                                    (k + '_seed_sd', float(np.std([p[k] for p in per_seed], ddof=1)))]}))
    for w in WEIGHTS:
        sh = [x['epoch0_share_centroid'] for x in sels if x['weight'] == w]
        for r in summary:
            if r['weight'] == w: r['epoch0_centroid_share_mean'] = float(np.mean(sh))
    b.write_csv(OUT / 'scenario_metrics.csv', rows); b.write_csv(OUT / 'summary_across_seeds.csv', summary)

    print('\nReproduction of the main run:', 'OK' if all(r['identical_to_main_run'] for r in repro) else 'DIFFERENT (see reproduction_check.json)')
    print('\nMean over three seeds [mm]')
    print(f'{"weight":>7} {"split":>11} {"profile":>8} {"centroid":>9} {"peak":>7} {"width":>7} {"cent.share":>10}')
    for r in summary:
        print(f'{r["weight"]:>7} {r["split"]:>11} {r["profile_rmse_mm_mean"]:8.4f} {r["centroid_abs_error_mm_mean"]:9.4f} '
              f'{r["peak_abs_error_mm_mean"]:7.4f} {r["width_abs_error_mm_mean"]:7.4f} {100*r["epoch0_centroid_share_mean"]:9.2f}%')
    print(f'\nResults written to {OUT}')


if __name__ == '__main__':
    main()
