"""Fit-supervised baseline. Only train 45-degree profile/width enter backward().

Examples (run from 02_calisma):
  python -B 02_model_data_only/model_data_only.py train
  python -B 02_model_data_only/model_data_only.py predict --wfr 4 --ts 750 --angle 32
  python -B 02_model_data_only/model_data_only.py evaluate-test

The test command is deliberately separate. This module imports no legacy code.
"""

import argparse
import copy
import csv
import hashlib
import html
import json
import math
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from fitted_geometry import analytical_height, parameters, reconstruct
from fit_parameter_features import encode_case, FEATURE_NAMES

HERE = Path(__file__).resolve().parent
DTYPE = torch.float64
VERSION = "analytical_fit_parameter_inputs_v5"
SCENARIOS = [(2, 450)] + [(w, ts) for w in (4, 6, 8) for ts in (450, 750, 1050, 1350)]
EXTRA_NAMES = ("boundary", "area", "gravity_centroid", "smooth", "positivity")


def key(pair):
    return f"WFR{pair[0]:g}_TS{pair[1]:g}"


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot write an empty table.")
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_split_45(split):
    """Only measured 45-degree targets have a train/validation/test partition."""
    if set(split) != {"train", "validation", "test"}:
        raise ValueError("Exactly train/validation/test are required.")
    flat = []
    for name, pairs in split.items():
        if not pairs or any(len(p) != 2 for p in pairs):
            raise ValueError(f"Invalid {name} partition.")
        flat.extend(tuple(p) for p in pairs)
    if len(flat) != len(set(flat)) or set(flat) != set(SCENARIOS):
        raise ValueError("All 13 scenarios must occur exactly once, with no overlap.")


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    validate_split_45(config["split_45"])
    inputs = [tuple(pair) for pair in config["input_scenarios"]]
    if len(inputs) != len(set(inputs)) or set(inputs) != set(SCENARIOS):
        raise ValueError("All 13 endpoint input pairs must be present exactly once.")
    if config["input_angles_deg"] != [0, 90]:
        raise ValueError("The complete known input pool consists of 0 and 90 degrees.")
    if config["target_profile"] != "selected_fit" or config["width_target"] != "fitted_support_width":
        raise ValueError("This model uses the complete selected analytical fit, including its width.")
    if config.get("geometry_source") != "full_analytical_fit":
        raise ValueError("A full fitted-geometry configuration is required.")
    if config.get("input_representation") != "analytical_fit_parameters" or config.get("input_feature_count") != len(FEATURE_NAMES):
        raise ValueError("This model requires 22 analytical-fit parameter inputs.")
    if "feature_samples" in config:
        raise ValueError("Sampled endpoint heights are not encoder inputs in this version.")
    if config.get("hard_zero_feet") is not True:
        raise ValueError("This version requires hard zero lateral feet.")
    if config.get("lateral_foot_gate") != "local_quintic":
        raise ValueError("This version uses the local quintic lateral foot gate.")
    fraction = config.get("foot_transition_fraction", 0)
    if not math.isfinite(fraction) or not 0 < fraction < .5:
        raise ValueError("foot_transition_fraction must be between zero and one half.")
    if set(config["data_loss_weights"]) != {"profile_45", "width_45"}:
        raise ValueError("Only the two supervised losses are supported.")
    if any(not math.isfinite(v) or v <= 0 for v in config["data_loss_weights"].values()):
        raise ValueError("Both supervised losses need positive finite coefficients.")
    if set(config["extra_loss_weights"]) != set(EXTRA_NAMES):
        raise ValueError("Extra-loss names are incomplete.")
    if any(v != 0 for v in config["extra_loss_weights"].values()):
        raise ValueError("This baseline implements no auxiliary losses; all must be zero.")
    if config["activation"] != "tanh" or config["optimizer"] != "Adam" or config["weight_decay"] != 0:
        raise ValueError("The baseline uses tanh, Adam and no weight decay.")
    for name in ("epochs", "cpu_threads", "validation_interval", "input_feature_count"):
        if not isinstance(config[name], int) or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer.")
    for name in ("learning_rate", "gradient_clip_norm"):
        if not math.isfinite(config[name]) or config[name] <= 0:
            raise ValueError(f"{name} must be positive and finite.")
    for name in ("encoder_layers", "shape_layers", "width_layers"):
        if not config[name] or any(not isinstance(n, int) or n < 1 for n in config[name]):
            raise ValueError(f"Invalid {name}.")
    for name in ("profile_dir", "raw_data_dir", "output_dir"):
        config[name] = str((path.parent / config[name]).resolve())
    return config


def zero_fit_feet(xi, height, transition_fraction):
    """Remove only endpoint offsets, fading over each outer 5% of the width.

    A quintic smoothstep makes the local adjustment and its first two derivatives
    vanish at the inner edge of the band. Original fits remain in the source CSV.
    """
    band = 2 * transition_fraction
    left = np.clip((xi[0] + band - xi) / band, 0, 1)
    right = np.clip((xi - xi[-1] + band) / band, 0, 1)
    def smoothstep(u):
        return u**3 * (10 - 15*u + 6*u**2)
    prepared = height - height[0] * smoothstep(left) - height[-1] * smoothstep(right)
    prepared[0] = prepared[-1] = 0.0
    return prepared


def load_cases(pairs, config, include_45=False):
    """Materialize requested scenarios/angles only; 45 never becomes an input.

    The review CSV is a combined historical artifact containing all 39 profiles.
    Unrequested rows are skipped before their numeric profile values are parsed.
    """
    requested = {key(p) for p in pairs}
    angles = {0, 90, 45} if include_45 else {0, 90}
    folder = Path(config["profile_dir"])
    metrics = {}
    with (folder / "selected_fit_summary.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["scenario"] not in requested or int(row["angle_deg"]) not in angles:
                continue
            identity = (row["scenario"], int(row["angle_deg"]))
            if identity in metrics:
                raise ValueError(f"Duplicate summary: {identity}.")
            if row["region"] != "second_half" or int(row["accepted_sections"]) != 500:
                raise ValueError(f"Unexpected section extraction: {identity}.")
            metrics[identity] = row
    coordinates = {}
    with (folder / "profile_and_fit_coordinates.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["scenario"] not in requested or int(row["angle_deg"]) not in angles:
                continue
            identity = (row["scenario"], int(row["angle_deg"]))
            coordinates.setdefault(identity, []).append([
                float(row["xi"]), float(row["x_mm"]),
                float(row["selected_fit_height_mm"]), float(row["measured_median_height_mm"]),
            ])
    cases = []
    for pair in pairs:
        case = {"key": key(pair), "wfr": float(pair[0]), "ts": float(pair[1])}
        for angle in sorted(angles):
            identity = (case["key"], angle)
            if identity not in coordinates or identity not in metrics:
                raise ValueError(f"Missing profile {identity}.")
            array = np.array(sorted(coordinates[identity]))
            row = metrics[identity]
            if array.shape != (301, 4) or not np.isfinite(array).all():
                raise ValueError(f"Invalid sampled profile {identity}.")
            measured_width = float(row["measured_width_mm"])
            if not measured_width > 0:
                raise ValueError(f"Invalid width {identity}.")
            np.testing.assert_allclose(array[:, 0], np.linspace(-1, 1, 301), rtol=0, atol=1e-14)
            np.testing.assert_allclose(array[:, 1], array[:, 0] * measured_width / 2, rtol=0, atol=1e-12)
            np.testing.assert_allclose(np.sqrt(np.mean((array[:, 2] - array[:, 3])**2)),
                                       float(row["rmse_mm"]), rtol=0, atol=1e-12)
            area = float(np.trapezoid(array[:, 2], array[:, 1]))
            np.testing.assert_allclose(area, float(row["fitted_sampled_area_mm2"]), rtol=0, atol=1e-12)
            # Confirm the stored parameters reproduce the archived curve before
            # evaluating that same curve on its complete fitted foot interval.
            reproduced = analytical_height(array[:, 1], **parameters(row))
            np.testing.assert_allclose(reproduced, array[:, 2], rtol=0, atol=1e-12)
            profile = reconstruct(row, array[:, 0])
            profile["median_z"] = np.interp(profile["source_fit_x"], array[:, 1], array[:, 3], left=0, right=0)
            case[f"p{angle}"] = profile
        cases.append(case)
    return cases


def endpoint_features(case):
    return encode_case(case)


def fit_normalization(train_cases):
    features = np.stack([endpoint_features(case) for case in train_cases])
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return {"mean": features.mean(axis=0).tolist(), "scale": scale.tolist(), "feature_names": list(FEATURE_NAMES),
            "source_scenarios": [case["key"] for case in train_cases]}


def prepare_data(config):
    """One shared pool of 26 known inputs; only 45-degree labels are partitioned."""
    inputs = load_cases(config["input_scenarios"], config, include_45=False)
    by_key = {case["key"]: case for case in inputs}
    partitions = {}
    for name in ("train", "validation"):
        targets = load_cases(config["split_45"][name], config, include_45=True)
        partitions[name] = [{**by_key[case["key"]], "p45": case["p45"]} for case in targets]
    return inputs, partitions["train"], partitions["validation"]


def make_batch(cases, normalization, config, target_cases=None):
    features = np.stack([endpoint_features(case) for case in cases])
    features = (features - np.asarray(normalization["mean"])) / np.asarray(normalization["scale"])
    batch = {"features": torch.tensor(features, dtype=DTYPE),
             "xi": torch.tensor(cases[0]["p0"]["xi"], dtype=DTYPE)}
    for name, get in {
        "height_scale": lambda c: max(c["p0"]["peak"], c["p90"]["peak"], 1e-6),
        "width_scale": lambda c: max(c["p0"]["width"], c["p90"]["width"], 1e-6),
        "width0": lambda c: c["p0"]["width"],
        "width90": lambda c: c["p90"]["width"],
    }.items():
        batch[name] = torch.tensor([get(c) for c in cases], dtype=DTYPE)
    for angle in (0, 90):
        batch[f"z{angle}"] = torch.tensor(np.stack([c[f"p{angle}"]["z"] for c in cases]), dtype=DTYPE)
    if target_cases is not None:
        positions = {case["key"]: i for i, case in enumerate(cases)}
        names = [case["key"] for case in target_cases]
        if not names or len(names) != len(set(names)) or not set(names).issubset(positions):
            raise ValueError("45-degree labels must map uniquely to the shared input pool.")
        batch["target_indices"] = torch.tensor([positions[name] for name in names], dtype=torch.long)
        batch["target45"] = torch.tensor(np.stack([c["p45"]["z"] for c in target_cases]), dtype=DTYPE)
        batch["width45"] = torch.tensor([c["p45"]["width"] for c in target_cases], dtype=DTYPE)
    return batch


def mlp(inputs, hidden, outputs):
    layers = []
    for neurons in hidden:
        layers.extend([torch.nn.Linear(inputs, neurons), torch.nn.Tanh()])
        inputs = neurons
    layers.append(torch.nn.Linear(inputs, outputs))
    return torch.nn.Sequential(*layers)


class EndpointAnchoredNetwork(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.foot_transition_fraction = config["foot_transition_fraction"]
        context_size = config["encoder_layers"][-1]
        self.encoder = mlp(config["input_feature_count"], config["encoder_layers"][:-1],
                           context_size)
        # Match the former two-layer tanh endpoint encoder.
        self.encoder.append(torch.nn.Tanh())
        self.shape = mlp(context_size + 2, config["shape_layers"], 1)
        self.width_head = mlp(context_size + 1, config["width_layers"], 1)
        # Start at linear endpoint interpolation, then learn corrections from 45.
        for head in (self.shape, self.width_head):
            torch.nn.init.zeros_(head[-1].weight)
            torch.nn.init.zeros_(head[-1].bias)

    def forward(self, batch, angles_deg):
        """Physical height [scenario, angle, xi] and physical width [scenario, angle].

        t=theta/90; g=4t(1-t).
        z=(1-t)z0+t*z90+g*h_ref*B(xi)*NN_shape(xi,t,endpoints,WFR,TS).
        w=((1-t)w0+t*w90)*exp(g*NN_width(t,endpoints,WFR,TS)).
        B is zero at the lateral feet, and exactly one in the middle 90% of width.
        Its quintic transition and the prepared input fits enforce zero feet.
        There is no height clipping or positivity transformation.
        """
        t = angles_deg / 90
        count, n_angles, n_x = len(batch["features"]), len(t), len(batch["xi"])
        context = self.encoder(batch["features"])
        pos = batch["xi"][None, None, :, None].expand(count, n_angles, -1, -1)
        angle = t[None, :, None, None].expand(count, -1, n_x, -1)
        shape_context = context[:, None, None, :].expand(-1, n_angles, n_x, -1)
        residual = self.shape(torch.cat([pos, angle, shape_context], dim=-1)).squeeze(-1)
        gate = 4 * t * (1 - t)
        base_z = ((1 - t)[None, :, None] * batch["z0"][:, None, :] +
                  t[None, :, None] * batch["z90"][:, None, :])
        distance_to_foot = torch.minimum(batch["xi"] + 1, 1 - batch["xi"])
        u = (distance_to_foot / (2*self.foot_transition_fraction)).clamp(0, 1)
        lateral_gate = u**3 * (10 - 15*u + 6*u**2)
        z = base_z + gate[None, :, None] * batch["height_scale"][:, None, None] * lateral_gate[None, None, :] * residual
        width_input = torch.cat([context[:, None, :].expand(-1, n_angles, -1),
                                 t[None, :, None].expand(count, -1, -1)], dim=-1)
        correction = self.width_head(width_input).squeeze(-1)
        linear_width = (1 - t)[None, :] * batch["width0"][:, None] + t[None, :] * batch["width90"][:, None]
        width = linear_width * torch.exp(gate[None, :] * correction)
        return z, width


def supervised_loss(model, batch, config):
    z, widths = model(batch, torch.tensor([45.0], dtype=DTYPE))
    # Forward uses all 13 input pairs; only the 8 labelled training rows enter loss.
    indices = batch["target_indices"]
    parts = {
        "profile_45": ((z[indices, 0] - batch["target45"]) /
                       batch["height_scale"][indices, None]).square().mean(),
        "width_45": ((widths[indices, 0] - batch["width45"]) /
                     batch["width_scale"][indices]).square().mean(),
    }
    # No collocation-angle grid, auxiliary formula or extra penalty is evaluated.
    total = sum(config["data_loss_weights"][name] * value for name, value in parts.items())
    return total, parts


def predict_cases(model, cases, normalization, config, angle):
    if not math.isfinite(angle) or not 0 <= angle <= 90:
        raise ValueError("Angle must be between 0 and 90 degrees.")
    batch = make_batch(cases, normalization, config)
    model.eval()
    with torch.no_grad():
        z, widths = model(batch, torch.tensor([angle], dtype=DTYPE))
    result = []
    for i, case in enumerate(cases):
        height = z[i, 0].numpy()
        width = float(widths[i, 0])
        if not np.isfinite(height).all() or not math.isfinite(width) or width <= 0:
            raise RuntimeError(f"Invalid prediction for {case['key']} at {angle} degrees.")
        result.append({"z": height, "width": width, "x": case["p0"]["xi"] * width / 2})
    return result


def physical_metrics(pred, target):
    extent = max(pred["width"], target["width"]) / 2
    common = np.linspace(-extent, extent, 301)
    prediction = np.interp(common, pred["x"], pred["z"], left=0, right=0)
    expected = np.interp(common, target["x"], target["z"], left=0, right=0)
    return {
        "union_profile_rmse_mm": float(np.sqrt(np.mean((prediction - expected)**2))),
        "normalized_grid_rmse_mm": float(np.sqrt(np.mean((pred["z"] - target["z"])**2))),
        "width_error_mm": pred["width"] - target["width"],
        "predicted_width_mm": pred["width"], "target_width_mm": target["width"],
        "predicted_peak_mm": float(pred["z"].max()), "target_peak_mm": target["peak"],
        "predicted_area_mm2": float(np.trapezoid(pred["z"], pred["x"])), "target_area_mm2": target["area"],
        "min_predicted_height_mm": float(pred["z"].min()),
    }


def evaluate(model, cases, normalization, config, split_45):
    predictions = predict_cases(model, cases, normalization, config, 45)
    rows = []
    for case, pred in zip(cases, predictions):
        row = {"scenario": case["key"], "angle_deg": 45, "split_45": split_45,
               "target_fit_family": case["p45"]["family"]}
        row.update(physical_metrics(pred, case["p45"]))
        linear_width = (case["p0"]["width"] + case["p90"]["width"]) / 2
        reference = {"z": (case["p0"]["z"] + case["p90"]["z"]) / 2, "width": linear_width,
                     "x": case["p0"]["xi"] * linear_width / 2}
        row["linear_reference_rmse_mm"] = physical_metrics(reference, case["p45"])["union_profile_rmse_mm"]
        rows.append(row)
    return rows


def aggregate(rows):
    return {"n_scenarios": len(rows),
            "mean_union_profile_rmse_mm": float(np.mean([r["union_profile_rmse_mm"] for r in rows])),
            "mean_abs_width_error_mm": float(np.mean([abs(r["width_error_mm"]) for r in rows])),
            "mean_linear_reference_rmse_mm": float(np.mean([r["linear_reference_rmse_mm"] for r in rows]))}


def save_profile(path, pred):
    np.savetxt(path, np.column_stack([pred["x"], pred["z"]]), delimiter=",",
               header="x_mm,predicted_height_mm", comments="")


def draw_45(ax, case, pred, target=None):
    if target is None:
        for angle, color in ((0, "#3977a7"), (90, "#cc8032")):
            p = case[f"p{angle}"]
            ax.plot(p["x"], p["z"], color=color, lw=1.6, label=f"Verilen {angle}° fit")
    else:
        ax.plot(target["x"], target["median_z"], color="#adb4be", lw=1.4, label="45° deney medyanı")
        ax.plot(target["x"], target["z"], color="#30343b", lw=2.0, label="45° hedef fit")
    ax.plot(pred["x"], pred["z"], color="#148274", linestyle="--", lw=2.4, label="45° tahmin")
    ax.axhline(0, color="#7a8390", lw=.7, alpha=.6)
    ax.set(xlabel="Kesit ortasına göre x [mm]", ylabel="Yükseklik z [mm]")
    ax.grid(alpha=.2)
    ax.set_aspect("equal", adjustable="box")
    ax.margins(x=.025, y=.10)


def finish_overview(figure, axes, test_is_blind):
    """Keep the line keys visible and separate the two meanings of panel lines."""
    lines = {}
    for ax in axes.flat:
        handles, names = ax.get_legend_handles_labels()
        for handle, name in zip(handles, names):
            lines.setdefault(name, handle)
    figure.suptitle("13 senaryo | 45° tahminleri", fontsize=18, y=.995)
    supervised = ["45° deney medyanı", "45° hedef fit", "45° tahmin"]
    figure.legend([lines[name] for name in supervised], supervised,
                  title="Training ve validation panelleri" if test_is_blind else "Bütün paneller: 45° deney karşılaştırması", loc="upper center",
                  bbox_to_anchor=(.5, .963), ncol=3, fontsize=11, title_fontsize=11,
                  handlelength=3, frameon=True)
    if test_is_blind:
        blind = ["Verilen 0° fit", "Verilen 90° fit", "45° tahmin"]
        figure.legend([lines[name] for name in blind], blind,
                      title="Test panelleri — 45° ölçümü kullanılmadı", loc="upper center",
                      bbox_to_anchor=(.5, .907), ncol=3, fontsize=11, title_fontsize=11,
                      handlelength=3, frameon=True)
    else:
        figure.text(.5, .906, "Test ölçümleri yalnızca karşılaştırma içindir; model eğitimine katılmadı.",
                    ha="center", va="top", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, .855))


def save_held_out_comparisons(inputs, predictions, labels, roles, output):
    """Compare the five non-training 45-degree profiles with fixed predictions."""
    held_out = [(case, pred) for case, pred in zip(inputs, predictions)
                if roles[case["key"]] != "train"]
    if any(case["key"] not in labels for case, _ in held_out):
        return []
    figure, axes = plt.subplots(3, 2, figsize=(13, 13.5))
    rows = []
    for ax, (case, pred) in zip(axes.flat, held_out):
        target = labels[case["key"]]
        measured = {**target, "z": target["median_z"],
                    "peak": float(target["median_z"].max()),
                    "area": float(np.trapezoid(target["median_z"], target["x"]))}
        fitted_metrics = physical_metrics(pred, target)
        measured_metrics = physical_metrics(pred, measured)
        rows.append({"scenario": case["key"], "angle_deg": 45, "split_45": roles[case["key"]],
                     "profile_rmse_to_fit_mm": fitted_metrics["union_profile_rmse_mm"],
                     "profile_rmse_to_experiment_median_mm": measured_metrics["union_profile_rmse_mm"],
                     "width_error_mm": fitted_metrics["width_error_mm"],
                     "predicted_width_mm": pred["width"], "measured_width_mm": target["width"],
                     "predicted_peak_mm": float(pred["z"].max()),
                     "experimental_median_peak_mm": measured["peak"], "fitted_peak_mm": target["peak"]})
        draw_45(ax, case, pred, target)
        ax.set_title(f"{case['key']} | {roles[case['key']]}\n"
                     f"RMSE: deney {measured_metrics['union_profile_rmse_mm']:.4f} mm · "
                     f"fit {fitted_metrics['union_profile_rmse_mm']:.4f} mm\n"
                     f"Width hatası {fitted_metrics['width_error_mm']:+.4f} mm", fontsize=11)
        ax.tick_params(labelsize=10)
    for unused in list(axes.flat)[len(held_out):]:
        unused.set_visible(False)
    handles, names = axes.flat[0].get_legend_handles_labels()
    figure.suptitle("Training dışında kalan 5 senaryo | 45° deney ve tahmin", fontsize=17, y=.995)
    figure.legend(handles, names, loc="upper center", bbox_to_anchor=(.5, .955),
                  ncol=3, fontsize=11, handlelength=3)
    figure.text(.5, .907, "45° hedefleri eğitim lossuna katılmadı. Validation, epoch seçiminde kullanıldı.",
                ha="center", fontsize=10.5)
    figure.subplots_adjust(left=.075, right=.99, bottom=.05, top=.855, wspace=.25, hspace=.65)
    figure.savefig(output / "training_disi_45_karsilastirma.png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    write_csv(output / "training_disi_45_karsilastirma.csv", rows)
    return rows


def save_prediction_graphs(model, inputs, labelled_cases, normalization, config, output):
    """All 13 predictions, with 45-degree targets only when explicitly supplied."""
    labels = {case["key"]: case["p45"] for case in labelled_cases}
    roles = {key(pair): name for name, pairs in config["split_45"].items() for pair in pairs}
    predictions = predict_cases(model, inputs, normalization, config, 45)
    manifest = []
    overview, axes = plt.subplots(5, 3, figsize=(15, 17))
    for index, (case, pred) in enumerate(zip(inputs, predictions)):
        target = labels.get(case["key"])
        role = roles[case["key"]]
        folder = output / "45_tahminler" / case["key"]
        folder.mkdir(parents=True, exist_ok=True)
        save_profile(folder / "predicted_profile_45deg.csv", pred)
        info = {"scenario": case["key"], "angle_deg": 45, "split_45": role,
                "target45_loaded": target is not None, "predicted_width_mm": pred["width"],
                "predicted_peak_mm": float(pred["z"].max()),
                "min_predicted_height_mm": float(pred["z"].min()),
                "plot": f"45_tahminler/{case['key']}/prediction_45deg.png"}
        if target is not None:
            metrics = physical_metrics(pred, target)
            subtitle = (f"Profil RMSE {metrics['union_profile_rmse_mm']:.4f} mm · "
                        f"Width hatası {metrics['width_error_mm']:+.4f} mm")
        else:
            metrics = None
            subtitle = "45° ölçümü kullanılmadan tahmin · test hatası hesaplanmadı"
        fig, ax = plt.subplots(figsize=(9, 6))
        draw_45(ax, case, pred, target)
        fig.suptitle(f"{index+1:02d}/13 | {case['key']} | 45° | {role}", fontsize=16, y=.97)
        fig.text(.5, .90, subtitle, ha="center", fontsize=10.5)
        handles, names = ax.get_legend_handles_labels()
        fig.legend(handles, names, loc="upper center", bbox_to_anchor=(.5, .86), ncol=3, fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, .79))
        fig.savefig(folder / "prediction_45deg.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
        write_json(folder / "prediction_summary.json", {**info, "metrics": metrics})
        manifest.append(info)
        small = axes.flat[index]
        draw_45(small, case, pred, target)
        small.set_title(f"{case['key']} | {role}" +
                        (f"\nRMSE {metrics['union_profile_rmse_mm']:.4f} mm" if metrics else
                         "\n45° ölçümü kullanılmadı"), fontsize=10)
        small.tick_params(labelsize=8)
        small.xaxis.label.set_size(8)
        small.yaxis.label.set_size(8)
    for unused in list(axes.flat)[len(inputs):]:
        unused.set_visible(False)
    test_is_blind = any(row["split_45"] == "test" and not row["target45_loaded"] for row in manifest)
    finish_overview(overview, axes, test_is_blind)
    overview.savefig(output / "45_tahminler_toplu.png", dpi=160, bbox_inches="tight")
    plt.close(overview)
    write_csv(output / "45_prediction_summary.csv", manifest)
    held_out_rows = save_held_out_comparisons(inputs, predictions, labels, roles, output)
    cards = []
    for row in manifest:
        title = html.escape(f"{row['scenario']} | 45° | {row['split_45']}")
        note = ("45° hedef fit ile karşılaştırma" if row["target45_loaded"] else
                "45° ölçümü kullanılmadı; test değerlendirmesi yapılmadı")
        cards.append(f'<article><h2>{title}</h2><p>{note}</p><a href="{row["plot"]}">'
                     f'<img src="{row["plot"]}" alt="{title}" loading="lazy"></a></article>')
    test_note = ("Test grafiklerinde 45° hedef yerine bilinen 0° ve 90° girdileri gösterilir."
                 if test_is_blind else "Test ölçümleri yalnızca karşılaştırmada kullanıldı; eğitim veya epoch seçimine katılmadı.")
    held_out_link = ('<p><a href="training_disi_45_karsilastirma.png">Training dışındaki 5 senaryonun deney karşılaştırması</a> · '
                     '<a href="training_disi_45_karsilastirma.csv">Deney medyanı ve fit için ayrı hata tablosu</a></p>'
                     if held_out_rows else "")
    page = ('<!doctype html><html lang="tr"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>13 senaryo — 45° tahminleri</title><style>'
            'body{font:16px system-ui;margin:30px auto;padding:0 20px;max-width:1400px;background:#f4f6f8;color:#233}'
            'main{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}'
            'article{background:white;border-radius:10px;padding:16px;border:1px solid #dce2e8}'
            'h2{font-size:18px}img{width:100%;height:auto}a{color:#147766}'
            '@media(max-width:800px){main{grid-template-columns:1fr}}</style>'
            '<h1>13 senaryonun 45° tahminleri</h1>'
            '<p>26 adet 0°/90° profil bilinen girdidir. Training/validation/test ayrımı yalnızca 45° hedeflerindedir.</p>'
            '<p>Yeşil kesikli: tahmin. Koyu: 45° hedef fit. Gri: 45° deney medyanı. ' +
            test_note + '</p>'
            '<p><a href="45_tahminler_toplu.png">Bütün grafikleri tek görselde aç</a> · '
            '<a href="SONUCLAR.md">Sayısal sonuç raporu</a></p>' + held_out_link + '<main>' +
            "".join(cards) + "</main></html>")
    (output / "index.html").write_text(page, encoding="utf-8")
    return manifest


def audit_endpoints(model, cases, normalization, config):
    batch = make_batch(cases, normalization, config)
    with torch.no_grad():
        z, width = model(batch, torch.tensor([0.0, 90.0], dtype=DTYPE))
    for j, angle in enumerate((0, 90)):
        if not torch.equal(z[:, j], batch[f"z{angle}"]) or not torch.equal(width[:, j], batch[f"width{angle}"]):
            raise AssertionError("An endpoint changed.")
    return {"scenarios": [c["key"] for c in cases], "height_max_abs_error_mm": 0.0,
            "width_max_abs_error_mm": 0.0, "bitwise_equal": True,
            "compared_to": "selected fits with locally zeroed feet and measured median widths"}


def audit_lateral_feet(model, cases, normalization, config):
    angles = sorted(set(np.linspace(0, 90, 9).tolist() + [32.0, 89.999]))
    batch = make_batch(cases, normalization, config)
    model.eval()
    with torch.no_grad():
        heights, _ = model(batch, torch.tensor(angles, dtype=DTYPE))
    feet = heights[:, :, [0, -1]]
    if not torch.equal(feet, torch.zeros_like(feet)):
        raise AssertionError("A predicted lateral foot is not exactly zero.")
    return {"scenarios": [c["key"] for c in cases], "angles_deg_checked": angles,
            "profile_count_checked": len(cases) * len(angles),
            "max_abs_foot_height_mm": float(feet.abs().max()), "all_feet_exactly_zero": True,
            "constraint": "zero prepared input feet plus local quintic gate times the learned residual",
            "guaranteed_angle_interval_deg": [0, 90], "extra_loss_added": False}


def save_fit_foot_audit(cases, config, output):
    rows = {}
    for case in cases:
        for angle in (0, 45, 90):
            profile = case.get(f"p{angle}")
            if profile is None:
                continue
            original, prepared = profile["original_fit_z"], profile["z"]
            change = prepared - original
            rows[(case["key"], angle)] = {
                "scenario": case["key"], "angle_deg": angle,
                "original_left_foot_mm": float(original[0]), "original_right_foot_mm": float(original[-1]),
                "prepared_left_foot_mm": float(prepared[0]), "prepared_right_foot_mm": float(prepared[-1]),
                "changed_points": int(np.count_nonzero(change)), "max_abs_change_mm": float(np.abs(change).max()),
                "transition_fraction_of_width": config["foot_transition_fraction"],
                "fitted_width_mm": profile["width"],
                "original_area_mm2": float(np.trapezoid(original, profile["x"])),
                "prepared_area_mm2": profile["area"],
                "peak_change_mm": float(prepared.max() - original.max()),
            }
    write_csv(output / "fit_foot_adjustment_audit.csv", list(rows.values()))


def verify_sources(config, inputs, train_cases, validation_cases):
    """Check unchanged raw/review files; local foot preparation is recorded separately."""
    folder = Path(config["profile_dir"])
    restored = json.loads((folder / "RESTORATION_RECORD.json").read_text(encoding="utf-8"))
    raw_hashes = {}
    for case in inputs + train_cases + validation_cases:
        for angle in (0, 45, 90):
            if f"p{angle}" not in case:
                continue
            name = case[f"p{angle}"]["source"]
            digest = sha256(Path(config["raw_data_dir"]) / name)
            if digest != restored["raw_csv_sha256"][name]:
                raise ValueError(f"Raw CSV differs from the reviewed source: {name}.")
            raw_hashes[name] = digest
    return {"review_files_sha256": {name: sha256(folder / name) for name in
                                   ("selected_fit_summary.csv", "profile_and_fit_coordinates.csv")},
            "used_raw_csv_sha256": raw_hashes,
            "review_reused_without_refitting": True, "local_fit_foot_preparation": False,
            "geometry_source": "full_analytical_fit", "width_source": "fitted_support_width",
            "coordinate_origin": "midpoint_of_fitted_feet",
            "foot_transition_fraction": config["foot_transition_fraction"], "section_region": "second_half",
            "accepted_sections_per_profile": 500, "lateral_grid_points": 301,
            "known_input_profiles": {c["key"]: [0, 90] for c in inputs},
            "known_input_profiles_count": 2 * len(inputs),
            "forward_input_scenarios_per_training_step": [c["key"] for c in inputs],
            "training_target45_scenarios": [c["key"] for c in train_cases],
            "validation_target45_scenarios": [c["key"] for c in validation_cases],
            "test_target45_profiles_materialized": [],
            "combined_review_contains_historical_test_profiles": True,
            "test_used_for_gradients": False, "test_used_for_checkpoint_selection": False}


def plot_history(history, best_epoch, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = [r["epoch"] for r in history]
    for name in ("profile_45", "width_45"):
        axes[0].semilogy(epochs, [max(r[f"{name}_weighted"], 1e-16) for r in history], label=name)
    axes[0].set(xlabel="Epoch", ylabel="Ağırlıklı veri hatası")
    axes[0].legend()
    axes[1].plot(epochs, [r["validation_rmse_mm"] for r in history], label="Validation 45° RMSE")
    axes[1].axvline(best_epoch, color="#148274", linestyle="--", label=f"Seçilen epoch: {best_epoch}")
    axes[1].set(xlabel="Epoch", ylabel="RMSE [mm]")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "training_history.png", dpi=150)
    plt.close(fig)


def write_report(summary, rows, output):
    lines = [
        "# İlk model: yalnızca deney verisinden öğrenme", "",
        "**13 senaryonun 26 adet 0°/90° profili tek bir bilinen girdi havuzudur.** "
        "0°/90° profillerinde training/validation/test ayrımı yoktur; çıkışta sabittirler. "
        "Yalnızca 45° hedefleri 8 training, 2 validation, 3 test olarak ayrılmıştır.", "",
        "Area, gravity centroid, smooth, positivity ve boundary loss yoktur. "
        "Area sütunları yalnızca sonuç ölçümüdür; optimizasyona katılmaz.", "",
        "**Sol ve sağ ayaklar artık bütün açılarda tam sıfırdır.** Ağ düzeltmesi, ayaklarda sıfır "
        "ve genişliğin ortadaki %90'ında bir olan yerel `B(xi)` çarpanıyla uygulanır. "
        "Mevcut fitte sıfır olmayan ayak ofsetleri yalnızca genişliğin dıştaki %5'inde yumuşakça kaldırılır. "
        "Ham deneyler ve `01_profil_ve_fitler` kaynak dosyaları değiştirilmez. "
        "0°/90° çıktıları bu şekilde hazırlanmış girdilerle birebir aynıdır. "
        "Ek boundary veya positivity loss eklenmedi; iç noktalarda negatif yükseklik hâlâ mümkündür.", "",
        "[Ayakların sıfır olma kontrolü](zero_feet_audit.json) · "
        "[Fitlere yapılan yerel hazırlama](fit_foot_adjustment_audit.csv)", "",
        f"**Seçilen epoch:** {summary['best_epoch']} / {summary['config']['epochs']}. "
        "**Seçim ölçütü:** iki validation senaryosunun fiziksel x eksenindeki ortalama 45° RMSE'si.", "",
        "| 45° hedef grubu | Senaryo | Ortalama profil RMSE [mm] | Ortalama mutlak width hatası [mm] |",
        "|---|---:|---:|---:|",
    ]
    for name, metrics in summary["metrics"].items():
        lines.append(f"| {name} | {metrics['n_scenarios']} | {metrics['mean_union_profile_rmse_mm']:.5f} "
                     f"| {metrics['mean_abs_width_error_mm']:.5f} |")
    comparison_record = output / "zero_feet_update_record.json"
    if comparison_record.exists():
        record = json.loads(comparison_record.read_text(encoding="utf-8"))
        lines.extend(["", "## Sıfır ayak koşulundan önce ve sonra", "",
                      "Seçilen modellerin 45° fit hedeflerine göre ortalama fiziksel profil RMSE'si:", "",
                      "| 45° grubu | Önce [mm] | Şimdi [mm] |", "|---|---:|---:|"])
        for role in ("validation", "test"):
            if role in record["previous_metrics"] and role in record["new_metrics"]:
                lines.append(f"| {role} | {record['previous_metrics'][role]['mean_union_profile_rmse_mm']:.5f} | "
                             f"{record['new_metrics'][role]['mean_union_profile_rmse_mm']:.5f} |")
        lines.extend(["", "Ayak koşulu tam sağlandı; bu koşul genel tahmin doğruluğunun artmasını garanti etmez. "
                      "Güncel validation ve test hataları önceki modele göre biraz arttı.", "",
                      "[13 senaryo için deney medyanına göre önce/sonra tablosu](ayak_duzeltmesi_karsilastirma.csv) · "
                      "[Değişiklik ve arşiv kaydı](zero_feet_update_record.json)", ""])
    lines.extend(["", "**Test değerlendirmesi henüz yapılmadı.**" if not summary["test_evaluated"] else
                  "Test ölçümleri, kullanıcının istediği başlangıç modeli karşılaştırması için açıldı. "
                  "Seçilen checkpoint değişmedi; bu ölçümler eğitim veya epoch seçiminde kullanılmadı.", "",
                  "0°/90° yükseklik ve genişlikleri, öğrenilen ağırlıklardan bağımsız olarak verilen "
                  "profillerle birebir aynıdır. 0°/90° için öğrenme hatası hesaplanmaz.", "",
                  "![Eğitim ve validation](training_history.png)", "",
                  "## 13 senaryonun 45° tahmin grafikleri", "",
                  "[13 ayrı grafiğin galerisi](index.html) · "
                  "[Toplu görsel](45_tahminler_toplu.png)", "",
                  "Grafiklerde 45° deney medyanı, hedef fit ve tahmin birlikte gösterilir. "
                  "Test değerlendirmesi açılmadıysa test grafiklerinde yalnızca verilen 0°/90° "
                  "fitleri ve 45° tahmin vardır; 45° deney profili veya test hatası gösterilmez.", ""])
    comparison = output / "training_disi_45_karsilastirma.csv"
    if summary["test_evaluated"] and comparison.exists():
        with comparison.open(newline="", encoding="utf-8") as stream:
            held_out = list(csv.DictReader(stream))
        lines.extend(["## Training dışındaki 5 senaryonun 45° deney karşılaştırması", "",
                      "45° hedefleri eğitim lossuna katılmadı. İki validation hedefi epoch seçiminde kullanıldı. "
                      "Üç test hedefi yalnızca bu karşılaştırmada açıldı. Hatalar, genişlik farkını da içeren "
                      "ortak fiziksel x ekseninde hesaplanır; deney medyanı ve fit ayrı raporlanır.", "",
                      "![Training dışındaki deney karşılaştırmaları](training_disi_45_karsilastirma.png)", "",
                      "[Sayısal karşılaştırma CSV'si](training_disi_45_karsilastirma.csv)", "",
                      "| Senaryo | 45° grubu | Deney medyanına RMSE [mm] | Fite RMSE [mm] | Width hatası [mm] |",
                      "|---|---|---:|---:|---:|"])
        for row in held_out:
            lines.append(f"| {row['scenario']} | {row['split_45']} | "
                         f"{float(row['profile_rmse_to_experiment_median_mm']):.5f} | "
                         f"{float(row['profile_rmse_to_fit_mm']):.5f} | {float(row['width_error_mm']):+.5f} |")
        lines.append("")
    with (output / "45_prediction_summary.csv").open(newline="", encoding="utf-8") as stream:
        predictions = list(csv.DictReader(stream))
    negative = [row for row in predictions if float(row["min_predicted_height_mm"]) < 0]
    if negative:
        lines.extend([
            f"**Başlangıç modelinde gözlenen davranış:** {len(predictions)} tahminin "
            f"{len(negative)} tanesinde 45° tahmininde negatif yükseklik var. "
            f"En düşük değer {min(float(row['min_predicted_height_mm']) for row in predictions):.5f} mm. "
            "Serbest yükseklik çıktısı kırpılmadı ve positivity loss eklenmedi. Bu sürüm, "
            "ek lossların etkisini daha sonra karşılaştırmak için saklanan başlangıç modelidir.", "",
        ])
    metrics_by_key = {row["scenario"]: row for row in rows}
    for prediction in predictions:
        name = prediction["scenario"]
        row = metrics_by_key.get(name)
        caption = (f"45° fiziksel profil RMSE: **{row['union_profile_rmse_mm']:.5f} mm**; "
                   f"width hatası: **{row['width_error_mm']:+.5f} mm**." if row else
                   "**45° ölçümü kullanılmadan üretilen tahmin. Test hatası hesaplanmadı.**")
        lines.extend([f"### {name} — 45° {prediction['split_45']}", "", caption, "",
                      f"![{name} 45 derece]({prediction['plot']})", ""])
    lines.extend(["## Ara açılar hakkında", "",
                  "Ağ 0°–90° arasında açı alabilir. Eğitimde ölçümlü tek ara açı 45°'dir. "
                  "Diğer açılardaki şekil değişimi mimariye bağlı bir tahmindir; o açılarda deney "
                  "olmadan doğruluğu gösterilmiş sayılmaz.", ""])
    (output / "SONUCLAR.md").write_text("\n".join(lines), encoding="utf-8")


def train(config, output_dir=None):
    output = Path(output_dir or config["output_dir"]).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Output folder already contains a run; choose a new output_dir.")
    torch.set_num_threads(config["cpu_threads"])
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    torch.use_deterministic_algorithms(True)
    inputs, train_cases, validation_cases = prepare_data(config)
    provenance = verify_sources(config, inputs, train_cases, validation_cases)
    normalization = fit_normalization(train_cases)
    batch = make_batch(inputs, normalization, config, target_cases=train_cases)
    model = EndpointAnchoredNetwork(config).to(dtype=DTYPE)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=0)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config_resolved.json", config)
    write_json(output / "data_audit.json", provenance)
    write_csv(output / "input_profiles.csv", [
        {"scenario": case["key"], "angle_deg": angle, "role": "known_input",
         "anchored_output": True, "source_file": case[f"p{angle}"]["source"],
         "fit_family": case[f"p{angle}"]["family"], "width_mm": case[f"p{angle}"]["width"]}
        for case in inputs for angle in (0, 90)])
    write_csv(output / "split_45.csv", [
        {"scenario": key(p), "angle_deg": 45, "split_45": name, "wfr": p[0], "ts": p[1]}
        for name, pairs in config["split_45"].items() for p in pairs])
    history, best_score, best_state, best_epoch = [], math.inf, None, 0
    start = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss, _ = supervised_loss(model, batch, config)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at epoch {epoch}.")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip_norm"],
                                              error_if_nonfinite=True)
        optimizer.step()
        if epoch == 1 or epoch % config["validation_interval"] == 0 or epoch == config["epochs"]:
            model.eval()
            with torch.no_grad():
                total, parts = supervised_loss(model, batch, config)
            val_rows = evaluate(model, validation_cases, normalization, config, "validation")
            score = aggregate(val_rows)["mean_union_profile_rmse_mm"]
            if not math.isfinite(score) or not torch.isfinite(total):
                raise RuntimeError(f"Non-finite evaluation at epoch {epoch}.")
            row = {"epoch": epoch, "train_total": float(total), "validation_rmse_mm": score,
                   "validation_abs_width_error_mm": aggregate(val_rows)["mean_abs_width_error_mm"],
                   "gradient_norm_before_clip": float(norm)}
            for name, value in parts.items():
                row[f"{name}_raw"] = float(value)
                row[f"{name}_weighted"] = config["data_loss_weights"][name] * float(value)
            history.append(row)
            if score < best_score:
                best_score, best_epoch, best_state = score, epoch, copy.deepcopy(model.state_dict())
            print(f"Epoch {epoch:4}: train={float(total):.7f} val_RMSE={score:.5f} mm "
                  f"best={best_epoch}", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    elapsed = time.perf_counter() - start
    bundle = {"version": VERSION, "state_dict": best_state, "normalization": normalization,
              "config": config, "best_epoch": best_epoch, "best_validation_rmse_mm": best_score,
              "provenance": provenance}
    torch.save(bundle, output / "best_model.pt")
    write_csv(output / "training_history.csv", history)
    all_rows, summaries = [], {}
    for name, cases in (("train", train_cases), ("validation", validation_cases)):
        rows = evaluate(model, cases, normalization, config, name)
        write_csv(output / f"{name}_metrics.csv", rows)
        all_rows.extend(rows)
        summaries[name] = aggregate(rows)
    write_csv(output / "all_scenario_metrics.csv", all_rows)
    endpoint_audit = audit_endpoints(model, inputs, normalization, config)
    write_json(output / "endpoint_audit.json", endpoint_audit)
    feet_audit = audit_lateral_feet(model, inputs, normalization, config)
    write_json(output / "zero_feet_audit.json", feet_audit)
    save_fit_foot_audit(inputs + train_cases + validation_cases, config, output)
    with torch.no_grad():
        total, parts = supervised_loss(model, batch, config)
    contributions = [
        {"loss": name, "weight": config["data_loss_weights"][name], "raw": float(value),
         "weighted": config["data_loss_weights"][name] * float(value), "active": True}
        for name, value in parts.items()]
    contributions.extend({"loss": name, "weight": 0.0, "raw": "", "weighted": 0.0, "active": False}
                         for name in EXTRA_NAMES)
    write_csv(output / "loss_contributions.csv", contributions)
    summary = {"version": VERSION, "best_epoch": best_epoch, "best_validation_rmse_mm": best_score,
               "selection_metric": "mean validation union-support 45-degree profile RMSE in mm",
               "metrics": summaries, "config": config, "training_seconds": elapsed,
               "trainable_parameters": sum(p.numel() for p in model.parameters()),
               "test_evaluated": False, "test_used_for_gradients": False,
               "test_used_for_checkpoint_selection": False, "hard_endpoint_anchors": True,
               "hard_zero_lateral_feet": True,
               "foot_transition_fraction": config["foot_transition_fraction"],
               "lateral_foot_gate": config["lateral_foot_gate"],
               "active_losses": ["profile_45", "width_45"],
               "extra_losses_implemented": False, "training_angles_deg": [45],
               "input_angles_deg": [0, 90], "target_profile": "selected_fit",
               "known_input_scenarios": [case["key"] for case in inputs],
               "known_input_profile_count": 2 * len(inputs),
               "partition_applies_to": "45_degree_targets_only",
               "forward_inputs_per_training_step": len(inputs),
               "gradient_target_count": len(train_cases),
               "width_target": "fitted_support_width", "lateral_grid_points": 301,
               "normalization_source_scenarios": normalization["source_scenarios"],
               "library_versions": {"torch": torch.__version__, "numpy": np.__version__,
                                    "matplotlib": matplotlib.__version__, "python": platform.python_version()}}
    write_json(output / "run_summary.json", summary)
    plot_history(history, best_epoch, output)
    save_prediction_graphs(model, inputs, train_cases + validation_cases, normalization, config, output)
    write_report(summary, all_rows, output)
    restored = load_model(output / "best_model.pt")
    reloaded = predict_cases(restored[0], validation_cases, restored[1]["normalization"], config, 45)
    original = predict_cases(model, validation_cases, normalization, config, 45)
    for one, two in zip(reloaded, original):
        np.testing.assert_array_equal(one["z"], two["z"])
        if one["width"] != two["width"]:
            raise AssertionError("Checkpoint round-trip changed a width.")
    write_json(output / "verification.json", {
        "source_profiles_checked": len(provenance["used_raw_csv_sha256"]),
        "raw_csv_sha256_verified": len(provenance["used_raw_csv_sha256"]),
        "all_13_endpoint_profiles_exact": endpoint_audit["bitwise_equal"],
        "all_lateral_feet_exactly_zero": feet_audit["all_feet_exactly_zero"],
        "lateral_foot_profiles_checked": feet_audit["profile_count_checked"],
        "checkpoint_reload_predictions_identical": True,
        "no_test_45_labels_in_training_or_validation": True,
        "normalization_training_scenarios_only": True,
        "all_26_endpoint_profiles_available_as_inputs": True,
        "only_45_degree_targets_partitioned": True,
        "prediction_45_plot_count": len(inputs),
        "extra_losses_not_computed": True})
    print(json.dumps({"best_epoch": best_epoch, "metrics": summaries,
                      "test_evaluated": False, "output_dir": str(output)}, indent=2), flush=True)
    return summary


def load_model(path):
    bundle = torch.load(Path(path), map_location="cpu", weights_only=True)
    if bundle["version"] != VERSION:
        raise ValueError("Wrong checkpoint version.")
    model = EndpointAnchoredNetwork(bundle["config"]).to(dtype=DTYPE)
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    return model, bundle


def evaluate_test(path):
    model, bundle = load_model(path)
    config = bundle["config"]
    torch.set_num_threads(config["cpu_threads"])
    cases = load_cases(config["split_45"]["test"], config, include_45=True)
    output = Path(path).resolve().parent
    rows = evaluate(model, cases, bundle["normalization"], config, "test")
    write_csv(output / "test_metrics.csv", rows)
    all_rows = []
    for name in ("train", "validation"):
        with (output / f"{name}_metrics.csv").open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                all_rows.append({k: (v if k in ("scenario", "split_45", "target_fit_family") else float(v))
                                 for k, v in row.items()})
    all_rows.extend(rows)
    write_csv(output / "all_scenario_metrics.csv", all_rows)
    summary = json.loads((output / "run_summary.json").read_text(encoding="utf-8"))
    summary["test_evaluated"] = True
    summary["metrics"]["test"] = aggregate(rows)
    summary["test_evaluation_checkpoint_sha256"] = sha256(path)
    summary["test_evaluation_purpose"] = "baseline_experiment_comparison_requested_by_user"
    write_json(output / "run_summary.json", summary)
    inputs, train_cases, validation_cases = prepare_data(config)
    save_fit_foot_audit(inputs + train_cases + validation_cases + cases, config, output)
    save_prediction_graphs(model, inputs, train_cases + validation_cases + cases,
                           bundle["normalization"], config, output)
    write_report(summary, all_rows, output)
    print(json.dumps(summary["metrics"]["test"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--config", type=Path, default=HERE / "config.json")
    fit.add_argument("--output-dir", type=Path, default=None,
                     help="Optional separate output folder, e.g. for a prepared replacement run.")
    predict = commands.add_parser("predict")
    predict.add_argument("--model", type=Path, default=HERE.parent / "03_sonuclar_data_only/best_model.pt")
    predict.add_argument("--wfr", type=float, required=True)
    predict.add_argument("--ts", type=float, required=True)
    predict.add_argument("--angle", type=float, default=45)
    predict.add_argument("--output-dir", type=Path, default=HERE.parent / "04_tahminler_data_only")
    test = commands.add_parser("evaluate-test")
    test.add_argument("--model", type=Path, default=HERE.parent / "03_sonuclar_data_only/best_model.pt")
    args = parser.parse_args()
    if args.command == "train":
        train(load_config(args.config), args.output_dir)
    elif args.command == "evaluate-test":
        evaluate_test(args.model)
    else:
        model, bundle = load_model(args.model)
        config = bundle["config"]
        torch.set_num_threads(config["cpu_threads"])
        cases = load_cases([(args.wfr, args.ts)], config, include_45=False)
        pred = predict_cases(model, cases, bundle["normalization"], config, args.angle)[0]
        folder = args.output_dir / cases[0]["key"]
        folder.mkdir(parents=True, exist_ok=True)
        save_profile(folder / f"predicted_profile_{args.angle:g}deg.csv", pred)
        fig, ax = plt.subplots(figsize=(9, 5))
        for angle in (0, 90):
            endpoint = cases[0][f"p{angle}"]
            ax.plot(endpoint["x"], endpoint["z"], label=f"Verilen {angle}° fit")
        ax.plot(pred["x"], pred["z"], "--", color="#148274", lw=2, label=f"Tahmin {args.angle:g}°")
        ax.set(xlabel="Kesit ortasına göre x [mm]", ylabel="Yükseklik z [mm]", title=cases[0]["key"])
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=.2)
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder / f"prediction_{args.angle:g}deg.png", dpi=150)
        plt.close(fig)
        write_json(folder / f"prediction_summary_{args.angle:g}deg.json",
                   {"scenario": cases[0]["key"], "angle_deg": args.angle, "width_mm": pred["width"],
                    "peak_mm": float(pred["z"].max()), "test_45_label_loaded": False,
                    "model_sha256": sha256(args.model)})
        print(folder.resolve())


if __name__ == "__main__":
    main()
