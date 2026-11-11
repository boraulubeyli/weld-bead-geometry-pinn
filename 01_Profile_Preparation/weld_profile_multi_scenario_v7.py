"""One conditional model for angles in [0,90], with measured 0/45/90 supervision.

Train:   python weld_profile_multi_scenario_v7.py train --config v7_config.json
Test:    python weld_profile_multi_scenario_v7.py evaluate-test --model scenario_results_v7_second_half/best_model.pt
Predict: python weld_profile_multi_scenario_v7.py predict --model scenario_results_v7_second_half/best_model.pt --wfr 4 --travel-speed 1050

Inference requires measured 0/90-degree profiles for the requested WFR/TS.
The requested angle is continuous; 45 degrees is the measured interior check.
Only training scenarios contribute gradients. Validation chooses the epoch.
Test 45-degree measurements are opened only after loading the chosen model.
See MODEL_V7_VE_LOSSLAR.md for equations, assumptions, and usage.
"""

import argparse
import copy
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from weld_profile_single_scenario_v6 import (
    XI_POINTS, find_files, representative, fit_and_select_endpoint,
    compare_prediction_to_measured, safe_save_figure,
    PREPROCESSING_VERSION, COMPLETE_PREPROCESSING_VERSION, LEGACY_PREPROCESSING_VERSION,
)

ROOT = Path(__file__).resolve().parent
SCENARIOS = [(2, 450)] + [(w, ts) for w in (4, 6, 8) for ts in (450, 750, 1050, 1350)]
LOSS_NAMES = ("boundary", "profile_45", "width_45", "area", "gravity_centroid", "smooth", "positivity")
FEATURE_SAMPLES = 31
FEATURE_COUNT = 2 * FEATURE_SAMPLES + 10
DTYPE = torch.float64
PREPROCESSING_OPTIONS = {
    LEGACY_PREPROCESSING_VERSION: ("legacy_peak", "full", ""),
    COMPLETE_PREPROCESSING_VERSION: ("complete", "full", "_complete_v2"),
    PREPROCESSING_VERSION: ("complete", "second_half", "_complete_second_half_v3"),
}


def scenario_key(pair):
    return f"WFR{pair[0]:g}_TS{pair[1]:g}"


def validate_split(split):
    """A full WFR/TS group belongs to exactly one nonempty partition."""
    if set(split) != {"train", "validation", "test"}:
        raise ValueError("split must contain train, validation, and test.")
    partitions = {name: [tuple(map(float, pair)) for pair in pairs]
                  for name, pairs in split.items()}
    for name, pairs in partitions.items():
        if not pairs or any(len(pair) != 2 for pair in pairs):
            raise ValueError(f"Invalid or empty {name} split.")
    flat = [pair for pairs in partitions.values() for pair in pairs]
    if len(flat) != len(set(flat)):
        raise ValueError("A WFR/TS scenario appears more than once: data leakage.")
    if set(flat) != set(SCENARIOS):
        raise ValueError("The split must contain all 13 original scenarios exactly once.")
    return partitions


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    config.setdefault("preprocessing_version", PREPROCESSING_VERSION)
    if config["preprocessing_version"] not in PREPROCESSING_OPTIONS:
        raise ValueError("Unsupported preprocessing_version.")
    validate_split(config["split"])
    weights = config["loss_weights"]
    if set(weights) != set(LOSS_NAMES):
        raise ValueError(f"loss_weights must contain exactly {LOSS_NAMES}.")
    if any(not math.isfinite(v) or v < 0 for v in weights.values()):
        raise ValueError("Loss weights must be finite and nonnegative.")
    if weights["profile_45"] <= 0:
        raise ValueError("profile_45 must be positive to learn labelled 45-degree profiles.")
    if config["learn_width"] and weights["width_45"] <= 0:
        raise ValueError("Learning width requires a positive width_45 weight.")
    for key in ("epochs", "max_sections", "log_every", "cpu_threads"):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    if not math.isfinite(config["learning_rate"]) or config["learning_rate"] <= 0:
        raise ValueError("learning_rate must be positive and finite.")
    for key in ("data_dir", "cache_dir", "output_dir"):
        value = Path(config[key])
        config[key] = str(value if value.is_absolute() else path.parent / value)
    return config


def cached_profile(path, angle, max_sections, cache_dir, fit_endpoint=False,
                   preprocessing_version=PREPROCESSING_VERSION):
    """Cache each measurement independently; no population statistics are fitted."""
    path = Path(path).resolve()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    metadata = dict(source=str(path), size=path.stat().st_size,
                    mtime_ns=path.stat().st_mtime_ns, angle=angle,
                    max_sections=max_sections, preprocessing=preprocessing_version,
                    fit_endpoint=fit_endpoint)
    if preprocessing_version not in PREPROCESSING_OPTIONS:
        raise ValueError("Unsupported preprocessing_version.")
    selection, section_region, suffix = PREPROCESSING_OPTIONS[preprocessing_version]
    cache_path = cache_dir / f"{path.stem}_{angle}deg_s{max_sections}{suffix}.npz"
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cached:
            if json.loads(str(cached["metadata"])) == metadata:
                profile = {key: cached[key].copy() for key in ("xi", "z")}
                profile.update({key: float(cached[key]) for key in
                                ("width", "area", "centroid", "peak_x", "max_height")})
                profile.update(angle=float(angle), file=str(path))
                for key in ("sampled_sections", "accepted_sections", "used_start_column",
                            "used_end_column", "trim_columns", "source_columns"):
                    if key in cached:
                        profile[key] = int(cached[key])
                if "calibration_mm" in cached:
                    profile["calibration_mm"] = float(cached["calibration_mm"])
                profile["section_region"] = section_region
                if fit_endpoint:
                    profile["boundary_z"] = cached["boundary_z"].copy()
                    profile["selected_family"] = str(cached["selected_family"])
                return profile
    print(f"Preprocessing {path.name} ({angle} deg)", flush=True)
    profile = representative(path, angle, max_sections, selection=selection,
                             section_region=section_region)
    if fit_endpoint:
        selected, fits = fit_and_select_endpoint(profile, angle)
        profile["boundary_z"] = fits[selected]["z_fit"]
        profile["selected_family"] = selected
    values = {key: value for key, value in profile.items() if key not in ("file", "angle")}
    np.savez_compressed(cache_path, metadata=json.dumps(metadata), **values)
    return profile


def load_scenario(pair, config, include_45=False):
    files = find_files(config["data_dir"], *pair)
    case = dict(key=scenario_key(pair), wfr=float(pair[0]), travel_speed=float(pair[1]))
    # Older checkpoint configs have no version field and keep their original
    # preprocessing. New configurations use complete second-half profiles.
    preprocessing_version = config.get("preprocessing_version", LEGACY_PREPROCESSING_VERSION)
    for angle in (0, 90):
        case[f"p{angle}"] = cached_profile(files[angle], angle, config["max_sections"],
                                          config["cache_dir"], fit_endpoint=True,
                                          preprocessing_version=preprocessing_version)
    if include_45:
        if 45 not in files:
            raise ValueError(f"{case['key']}: a unique measured 45-degree file is required.")
        case["p45"] = cached_profile(files[45], 45, config["max_sections"], config["cache_dir"],
                                     preprocessing_version=preprocessing_version)
    return case


def endpoint_features(case):
    """Inputs use WFR/TS and endpoint measurements ONLY, never p45."""
    p0, p90 = case["p0"], case["p90"]
    height_scale = max(p0["max_height"], p90["max_height"], 1e-6)
    grid = np.linspace(-1, 1, FEATURE_SAMPLES)
    samples = [np.interp(grid, p["xi"], p["z"]) / height_scale for p in (p0, p90)]
    scalars = [case["wfr"], case["travel_speed"], p0["width"], p90["width"],
               p0["area"], p90["area"], p0["centroid"], p90["centroid"],
               p0["max_height"], p90["max_height"]]
    return np.concatenate([*samples, scalars])


def fit_normalization(training_cases):
    features = np.stack([endpoint_features(case) for case in training_cases])
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return dict(mean=features.mean(axis=0).tolist(), scale=scale.tolist())


def make_batch(cases, normalization, with_labels=False):
    """A training batch is explicitly constructed from training cases only."""
    features = np.stack([endpoint_features(case) for case in cases])
    features = (features - np.asarray(normalization["mean"])) / np.asarray(normalization["scale"])
    batch = dict(features=torch.tensor(features, dtype=DTYPE),
                 xi=torch.linspace(-1, 1, XI_POINTS, dtype=DTYPE))
    for name, get in {
        "height_scale": lambda c: max(c["p0"]["max_height"], c["p90"]["max_height"], 1e-6),
        "width_scale": lambda c: max(c["p0"]["width"], c["p90"]["width"], 1e-6),
        "width0": lambda c: c["p0"]["width"],
        "width90": lambda c: c["p90"]["width"],
        "area_ref": lambda c: (c["p0"]["area"] + c["p90"]["area"]) / 2,
        "centroid0": lambda c: c["p0"]["centroid"],
        "centroid90": lambda c: c["p90"]["centroid"],
    }.items():
        batch[name] = torch.tensor([get(case) for case in cases], dtype=DTYPE)
    if with_labels:
        batch["boundary"] = torch.tensor(np.stack([
            np.stack([case["p0"]["boundary_z"], case["p90"]["boundary_z"]]) for case in cases
        ]), dtype=DTYPE) / batch["height_scale"][:, None, None]
        batch["target45"] = torch.tensor(np.stack([case["p45"]["z"] for case in cases]), dtype=DTYPE)
        batch["width45"] = torch.tensor([case["p45"]["width"] for case in cases], dtype=DTYPE)
    return batch


class ConditionalProfileNetwork(torch.nn.Module):
    """A shared network conditioned on two measured profiles and process settings."""
    def __init__(self, learn_width=True):
        super().__init__()
        self.learn_width = learn_width
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(FEATURE_COUNT, 32), torch.nn.Tanh(),
            torch.nn.Linear(32, 16), torch.nn.Tanh())
        self.shape = torch.nn.Sequential(
            torch.nn.Linear(18, 32), torch.nn.Tanh(),
            torch.nn.Linear(32, 32), torch.nn.Tanh(),
            torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
        self.width_head = torch.nn.Sequential(torch.nn.Linear(17, 16), torch.nn.Tanh(),
                                              torch.nn.Linear(16, 1))
        torch.nn.init.normal_(self.shape[-1].weight, mean=0, std=0.01)
        torch.nn.init.constant_(self.shape[-1].bias, 0.8)
        torch.nn.init.zeros_(self.width_head[-1].weight)
        torch.nn.init.zeros_(self.width_head[-1].bias)

    def forward(self, batch, angles):
        """Return normalized height [case,angle,xi] and width [case,angle]."""
        count, n_angles, n_x = len(batch["features"]), len(angles), len(batch["xi"])
        context = self.encoder(batch["features"])
        t = 2 * angles / math.pi
        positions = batch["xi"][None, None, :, None].expand(count, n_angles, -1, -1)
        angle_input = t[None, :, None, None].expand(count, -1, n_x, -1)
        shape_context = context[:, None, None, :].expand(-1, n_angles, n_x, -1)
        inputs = torch.cat((positions, angle_input, shape_context), dim=-1)
        height = (1 - positions[..., 0].square()) * self.shape(inputs).squeeze(-1)
        linear_width = batch["width0"][:, None] + t[None, :] * (
            batch["width90"] - batch["width0"])[:, None]
        if self.learn_width:
            width_input = torch.cat((context[:, None, :].expand(-1, n_angles, -1),
                                     t[None, :, None].expand(count, -1, -1)), dim=-1)
            # Learn an interior correction; endpoint widths stay measured and exact.
            # Bound the log correction for numerical stability, not as a physics law.
            correction = self.width_head(width_input).squeeze(-1).clamp(-2, 2)
            width = linear_width * torch.exp(4 * t * (1 - t) * correction)
        else:
            width = linear_width
        return height, width


def calculate_losses(model, training_batch, weights):
    """All averages give each training scenario equal weight. No held-out input."""
    angles = torch.linspace(0, math.pi / 2, 9, dtype=DTYPE)
    y, widths = model(training_batch, angles)
    z = y * training_batch["height_scale"][:, None, None]
    x = widths[..., None] * training_batch["xi"][None, None, :] / 2
    areas = torch.trapezoid(z, x, dim=-1)
    moments = torch.trapezoid(x * z, x, dim=-1)
    centroid_target = training_batch["centroid0"][:, None] + torch.sin(angles)[None, :] * (
        training_batch["centroid90"] - training_batch["centroid0"])[:, None]
    centroid_residual = (moments - centroid_target * areas) / (
        training_batch["area_ref"] * training_batch["width_scale"])[:, None]
    dxi = float(training_batch["xi"][1] - training_batch["xi"][0])
    dtheta = float(angles[1] - angles[0])
    spatial = (y[..., 2:] - 2 * y[..., 1:-1] + y[..., :-2]) / dxi**2
    angular = (y[:, 2:] - 2 * y[:, 1:-1] + y[:, :-2]) / dtheta**2
    parts = dict(
        boundary=(y[:, [0, -1]] - training_batch["boundary"]).square().mean(),
        profile_45=((z[:, 4] - training_batch["target45"]) /
                    training_batch["height_scale"][:, None]).square().mean(),
        width_45=((widths[:, 4] - training_batch["width45"]) /
                  training_batch["width_scale"]).square().mean(),
        area=((areas[:, 1:-1] - training_batch["area_ref"][:, None]) /
              training_batch["area_ref"][:, None]).square().mean(),
        gravity_centroid=centroid_residual.square().mean(),
        smooth=spatial.square().mean() + angular.square().mean(),
        positivity=torch.relu(-y).square().mean())
    total = sum(weights[name] * parts[name] for name in LOSS_NAMES)
    return total, parts


def predict_cases(model, cases, normalization, angle_deg=45):
    batch = make_batch(cases, normalization)
    model.eval()
    with torch.no_grad():
        y, widths = model(batch, torch.tensor([math.radians(angle_deg)], dtype=DTYPE))
        z_all = (y[:, 0] * batch["height_scale"][:, None]).numpy()
    predictions = []
    for index, case in enumerate(cases):
        width = float(widths[index, 0])
        z = z_all[index]
        x = width * batch["xi"].numpy() / 2
        area = float(np.trapezoid(z, x))
        peak = float(x[np.argmax(z)])
        predictions.append(dict(angle=float(angle_deg), xi=batch["xi"].numpy(), x=x, z=z,
                                width=width, area=area, max_height=float(z.max()), peak_x=peak,
                                centroid=float(np.trapezoid(x*z, x) / max(area, 1e-12)),
                                tcp_correction=-peak))
    return predictions


def validation_metrics(prediction, measured):
    metrics = compare_prediction_to_measured(prediction, measured)
    # Unlike V6's overlap-only score, this also includes unequal support widths.
    measured_x = measured["width"] * measured["xi"] / 2
    extent = max(prediction["width"], measured["width"]) / 2
    common = np.linspace(-extent, extent, XI_POINTS)
    pred = np.interp(common, prediction["x"], prediction["z"], left=0, right=0)
    target = np.interp(common, measured_x, measured["z"], left=0, right=0)
    metrics["union_profile_rmse_mm"] = float(np.sqrt(np.mean((pred - target)**2)))
    return metrics


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_prediction(case, prediction, folder):
    folder = Path(folder) / case["key"]
    folder.mkdir(parents=True, exist_ok=True)
    np.savetxt(folder / f"predicted_profile_{prediction['angle']:g}deg.csv",
               np.column_stack((prediction["x"], prediction["z"])), delimiter=",",
               header="x_mm,predicted_height_mm", comments="")
    fig, ax = plt.subplots(figsize=(8, 5))
    for angle in (0, 90):
        profile = case[f"p{angle}"]
        ax.plot(profile["width"] * profile["xi"] / 2, profile["z"], label=f"Measured {angle} deg")
    if "p45" in case and abs(prediction["angle"] - 45) < 1e-9:
        profile = case["p45"]
        ax.plot(profile["width"] * profile["xi"] / 2, profile["z"], label="Measured 45 deg")
    ax.plot(prediction["x"], prediction["z"], "--", linewidth=2.5,
            label=f"Predicted {prediction['angle']:g} deg")
    ax.set(xlabel="Lateral position x [mm]", ylabel="Bead height z [mm]",
           title=f"{case['key']} / {case.get('split', 'inference')}")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    safe_save_figure(fig, folder / f"prediction_{prediction['angle']:g}deg_v7.png")
    plt.close(fig)


def evaluate_partition(model, cases, normalization, folder=None):
    predictions = predict_cases(model, cases, normalization)
    rows = []
    for case, prediction in zip(cases, predictions):
        row = dict(scenario=case["key"], split=case["split"], wfr=case["wfr"],
                   travel_speed=case["travel_speed"],
                   predicted_width_mm=prediction["width"], predicted_area_mm2=prediction["area"],
                   predicted_max_height_mm=prediction["max_height"], predicted_peak_x_mm=prediction["peak_x"],
                   predicted_centroid_x_mm=prediction["centroid"], tcp_correction_mm=prediction["tcp_correction"])
        row.update(validation_metrics(prediction, case["p45"]))
        rows.append(row)
        if folder is not None:
            save_prediction(case, prediction, folder)
    return rows


def train(config):
    torch.set_num_threads(config["cpu_threads"])
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    split = validate_split(config["split"])
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "config_resolved.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    partitions = {}
    for name in ("train", "validation"):
        partitions[name] = []
        for pair in split[name]:
            case = load_scenario(pair, config, include_45=True)
            case["split"] = name
            partitions[name].append(case)
    normalization = fit_normalization(partitions["train"])
    training_batch = make_batch(partitions["train"], normalization, with_labels=True)
    model = ConditionalProfileNetwork(config["learn_width"]).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    history, best_score, best_epoch, best_state = [], float("inf"), 0, None
    print("Training one shared model: 8/2/3 defaults; actual groups:",
          {name: len(pairs) for name, pairs in split.items()}, flush=True)
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        optimizer.zero_grad()
        total, _ = calculate_losses(model, training_batch, config["loss_weights"])
        if not torch.isfinite(total):
            raise RuntimeError(f"Non-finite training loss at epoch {epoch}.")
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10)
        optimizer.step()
        if epoch == 1 or epoch % config["log_every"] == 0 or epoch == config["epochs"]:
            model.eval()
            with torch.no_grad():
                total, parts = calculate_losses(model, training_batch, config["loss_weights"])
            val_rows = evaluate_partition(model, partitions["validation"], normalization)
            val_score = float(np.mean([row["union_profile_rmse_mm"] for row in val_rows]))
            if not math.isfinite(float(total)) or not math.isfinite(val_score):
                raise RuntimeError(f"Non-finite evaluation at epoch {epoch}.")
            row = dict(epoch=epoch, train_total=float(total), validation_rmse_mm=val_score)
            for name, value in parts.items():
                row[f"{name}_raw"] = float(value)
                row[f"{name}_weighted"] = config["loss_weights"][name] * float(value)
            history.append(row)
            if val_score < best_score:
                best_score, best_epoch = val_score, epoch
                best_state = copy.deepcopy(model.state_dict())
            print(f"Epoch {epoch:4d}: train loss={float(total):.6f}; "
                  f"validation RMSE={val_score:.5f} mm; best epoch={best_epoch}", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    bundle = dict(version="v7.0_scenario_supervised", state_dict=best_state,
                  normalization=normalization, learn_width=config["learn_width"],
                  feature_samples=FEATURE_SAMPLES, xi_points=XI_POINTS,
                  best_epoch=best_epoch, best_validation_rmse_mm=best_score, config=config)
    torch.save(bundle, output / "best_model.pt")
    write_csv(output / "training_losses.csv", history)
    summaries, all_rows = {}, []
    for name in ("train", "validation"):
        rows = evaluate_partition(model, partitions[name], normalization, output / name)
        write_csv(output / f"{name}_metrics.csv", rows)
        all_rows.extend(rows)
        summaries[name] = dict(n_scenarios=len(rows),
                              mean_union_profile_rmse_mm=float(np.mean([r["union_profile_rmse_mm"] for r in rows])),
                              mean_overlap_profile_rmse_mm=float(np.mean([r["profile_rmse_mm"] for r in rows])),
                              mean_abs_width_error_mm=float(np.mean([abs(r["width_error_mm"]) for r in rows])))
    write_csv(output / "all_scenario_metrics.csv", all_rows)
    with torch.no_grad():
        best_total, best_parts = calculate_losses(model, training_batch, config["loss_weights"])
    loss_rows = [dict(loss=name, weight=config["loss_weights"][name], raw=float(best_parts[name]),
                      weighted=config["loss_weights"][name] * float(best_parts[name]),
                      contribution_percent=100 * config["loss_weights"][name] * float(best_parts[name]) /
                      max(float(best_total), 1e-12)) for name in LOSS_NAMES]
    write_csv(output / "best_loss_contributions.csv", loss_rows)
    summary = dict(best_epoch=best_epoch, best_validation_rmse_mm=best_score,
                   preprocessing_version=config.get("preprocessing_version", LEGACY_PREPROCESSING_VERSION),
                   section_region=PREPROCESSING_OPTIONS[config.get("preprocessing_version", LEGACY_PREPROCESSING_VERSION)][1],
                   selection_metric="mean scenario RMSE on union of predicted/measured 45-degree supports",
                   split=config["split"], metrics=summaries,
                   test_used_for_gradients=False, test_used_for_epoch_selection=False,
                   test_evaluated=False,
                   normalization_source="training endpoint inputs only",
                   input_angles_deg=[0, 90], supervised_training_angles_deg=[0, 45, 90],
                   loss_weights=config["loss_weights"], learn_width=config["learn_width"])
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_training(history, loss_rows, output)
    if config.get("evaluate_test", False):
        summary = evaluate_test_checkpoint(output / "best_model.pt")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved: {output.resolve()}", flush=True)
    return summary


def evaluate_test_checkpoint(model_path):
    """Explicit final evaluation; never called by default during loss experiments."""
    model_path = Path(model_path).resolve()
    bundle = torch.load(model_path, map_location="cpu", weights_only=True)
    if bundle["version"] != "v7.0_scenario_supervised":
        raise ValueError("Expected a V7 checkpoint.")
    config = bundle["config"]
    torch.set_num_threads(config["cpu_threads"])
    model = ConditionalProfileNetwork(bundle["learn_width"]).double()
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    cases = []
    for pair in config["split"]["test"]:
        case = load_scenario(pair, config, include_45=True)
        case["split"] = "test"
        cases.append(case)
    output = model_path.parent
    rows = evaluate_partition(model, cases, bundle["normalization"], output / "test")
    write_csv(output / "test_metrics.csv", rows)
    existing = []
    for name in ("train", "validation"):
        path = output / f"{name}_metrics.csv"
        if path.exists():
            with path.open(newline="", encoding="utf-8") as stream:
                existing.extend(csv.DictReader(stream))
    write_csv(output / "all_scenario_metrics.csv", existing + rows)
    summary_path = output / "run_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["test_evaluated"] = True
    summary["metrics"]["test"] = dict(
        n_scenarios=len(rows),
        mean_union_profile_rmse_mm=float(np.mean([r["union_profile_rmse_mm"] for r in rows])),
        mean_overlap_profile_rmse_mm=float(np.mean([r["profile_rmse_mm"] for r in rows])),
        mean_abs_width_error_mm=float(np.mean([abs(r["width_error_mm"]) for r in rows])))
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def plot_training(history, loss_rows, output):
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name in LOSS_NAMES:
        values = [row[f"{name}_weighted"] for row in history]
        if max(values) > 0:
            axes[0].semilogy(epochs, np.maximum(values, 1e-12), label=name)
    axes[0].set(xlabel="Epoch", ylabel="Weighted training loss", title="Each loss contribution")
    axes[0].legend(fontsize=7)
    axes[1].plot(epochs, [row["validation_rmse_mm"] for row in history])
    axes[1].set(xlabel="Epoch", ylabel="45-degree validation RMSE [mm]", title="Model selection (test excluded)")
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    safe_save_figure(fig, Path(output) / "training_overview.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar([row["loss"] for row in loss_rows], [row["contribution_percent"] for row in loss_rows])
    ax.set(ylabel="Share of total training loss [%]", title="Loss contributions at selected epoch")
    ax.tick_params(axis="x", labelrotation=25)
    fig.tight_layout()
    safe_save_figure(fig, Path(output) / "best_loss_contributions.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--config", default=str(ROOT / "v7_config.json"))
    training.add_argument("--epochs", type=int, help="Optional override, recorded in resolved config.")
    training.add_argument("--output-dir", help="Optional separate directory for an experiment.")
    testing = commands.add_parser("evaluate-test", help="Evaluate the final frozen model on held-out test cases.")
    testing.add_argument("--model", default=str(ROOT / "scenario_results_v7_second_half" / "best_model.pt"))
    prediction = commands.add_parser("predict")
    prediction.add_argument("--model", default=str(ROOT / "scenario_results_v7_second_half" / "best_model.pt"))
    prediction.add_argument("--data-dir", default=str(ROOT / "training_csv"))
    prediction.add_argument("--cache-dir", default=str(ROOT / "profile_cache_v7"))
    prediction.add_argument("--output-dir", default=str(ROOT / "predictions_v7_second_half"))
    prediction.add_argument("--wfr", type=float, required=True)
    prediction.add_argument("--travel-speed", type=float, required=True)
    prediction.add_argument("--predict-angle", type=float, default=45)
    args = parser.parse_args()
    if args.command == "train":
        config = load_config(args.config)
        if args.epochs is not None:
            if args.epochs < 1:
                parser.error("--epochs must be positive.")
            config["epochs"] = args.epochs
        if args.output_dir is not None:
            config["output_dir"] = str(Path(args.output_dir).resolve())
        train(config)
    elif args.command == "evaluate-test":
        print(json.dumps(evaluate_test_checkpoint(args.model), indent=2))
    else:
        if not 0 <= args.predict_angle <= 90:
            parser.error("--predict-angle must be between 0 and 90 degrees.")
        bundle = torch.load(args.model, map_location="cpu", weights_only=True)
        if bundle["version"] != "v7.0_scenario_supervised":
            raise ValueError("Expected a V7 checkpoint.")
        torch.set_num_threads(bundle["config"]["cpu_threads"])
        model = ConditionalProfileNetwork(bundle["learn_width"]).double()
        model.load_state_dict(bundle["state_dict"])
        config = dict(bundle["config"], data_dir=args.data_dir, cache_dir=args.cache_dir)
        # No 45-degree file is opened or needed for inference.
        case = load_scenario((args.wfr, args.travel_speed), config, include_45=False)
        result = predict_cases(model, [case], bundle["normalization"], args.predict_angle)[0]
        save_prediction(case, result, args.output_dir)
        report = {key: value for key, value in result.items() if key not in ("xi", "x", "z")}
        report.update(wfr=args.wfr, travel_speed=args.travel_speed, model=str(Path(args.model).resolve()))
        report_path = Path(args.output_dir) / case["key"] / "prediction_summary.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
