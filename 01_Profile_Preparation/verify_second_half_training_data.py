"""Verify/export the actual second-half profiles after model selection.

This audits per-file preprocessing for all 39 files. It never scores the
new model on test labels or fits population statistics to held-out data.
"""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import weld_profile_multi_scenario_v7 as v7
from audit_cross_sections import write_csv


ROOT = Path(__file__).resolve().parent


def hashes(paths):
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def main():
    config = v7.load_config(ROOT / "v7_config.json")
    assert config["preprocessing_version"] == v7.PREPROCESSING_VERSION
    output = Path(config["output_dir"])
    checkpoint = output / "best_model.pt"
    assert checkpoint.is_file(), "Choose the model on validation before this audit."
    summary = json.loads((output / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["section_region"] == "second_half"
    assert not summary["test_used_for_epoch_selection"]
    old_paths = sorted((ROOT / "profile_cache_v7").glob("*_s500.npz"))
    old_paths.append(ROOT / "scenario_results_v7" / "best_model.pt")
    before = hashes(old_paths)
    partitions = {tuple(pair): name for name, pairs in config["split"].items() for pair in pairs}
    cases, rows, coordinates = [], [], []
    for pair in v7.SCENARIOS:
        case = v7.load_scenario(pair, config, include_45=True)
        cases.append(case)
        for angle in (0, 45, 90):
            p = case[f"p{angle}"]
            assert p["section_region"] == "second_half"
            n, trim = p["source_columns"], p["trim_columns"]
            assert p["used_start_column"] > (n - 1) / 2
            assert p["used_end_column"] == n - trim - 1
            assert p["sampled_sections"] == min(config["max_sections"], n - trim - p["used_start_column"])
            assert 20 <= p["accepted_sections"] <= p["sampled_sections"]
            x = p["width"] * p["xi"] / 2
            np.testing.assert_allclose(np.trapezoid(p["z"], x), p["area"], atol=1e-12, rtol=0)
            assert np.isfinite(p["z"]).all() and np.min(p["z"]) >= 0
            assert p["z"][0] == p["z"][-1] == 0
            rows.append(dict(scenario=case["key"], split=partitions[pair], angle_deg=angle,
                source_file=Path(p["file"]).name, preprocessing_version=config["preprocessing_version"],
                region=p["section_region"], sampled_sections=p["sampled_sections"],
                accepted_sections=p["accepted_sections"], source_columns=n, trim_columns=trim,
                start_column=p["used_start_column"], end_column=p["used_end_column"],
                start_position_mm=p["used_start_column"]*p["calibration_mm"],
                end_position_mm=p["used_end_column"]*p["calibration_mm"],
                width_mm=p["width"], area_mm2=p["area"], height_mm=p["max_height"], centroid_mm=p["centroid"]))
            for xx, zz in zip(x, p["z"]):
                coordinates.append(dict(scenario=case["key"], angle_deg=angle, x_mm=float(xx), height_mm=float(zz)))
    # Regression against an actual saved prediction from the original model.
    old = torch.load(ROOT / "scenario_results_v7" / "best_model.pt", map_location="cpu", weights_only=True)
    torch.set_num_threads(old["config"]["cpu_threads"])
    model = v7.ConditionalProfileNetwork(old["learn_width"]).double()
    model.load_state_dict(old["state_dict"])
    legacy = v7.load_scenario((8, 450), old["config"], include_45=False)
    assert legacy["p0"]["section_region"] == "full"
    pred = v7.predict_cases(model, [legacy], old["normalization"])[0]
    with (ROOT / "scenario_results_v7" / "train_metrics.csv").open(encoding="utf-8", newline="") as stream:
        reference = next(r for r in csv.DictReader(stream) if r["scenario"] == "WFR8_TS450")
    for key, field in (("width", "predicted_width_mm"), ("area", "predicted_area_mm2"),
                       ("max_height", "predicted_max_height_mm"), ("centroid", "predicted_centroid_x_mm")):
        np.testing.assert_allclose(pred[key], float(reference[field]), atol=1e-10, rtol=0)
    assert hashes(old_paths) == before, "An old model/cache artifact changed."
    write_csv(output / "second_half_profile_manifest.csv", rows)
    write_csv(output / "second_half_experimental_profiles.csv", coordinates)
    (output / "previous_artifacts_sha256.json").write_text(json.dumps(before, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(4, 4, figsize=(16, 12), constrained_layout=True)
    for axis, case in zip(axes.flat, cases):
        for angle, color in ((0, "#2563eb"), (45, "#15803d"), (90, "#d97706")):
            p = case[f"p{angle}"]
            axis.plot(p["width"] * p["xi"] / 2, p["z"], color=color, lw=1.7, label=f"{angle} derece")
        axis.set(title=case["key"], xlabel="Kesit ortasina gore x [mm]", ylabel="Yukseklik [mm]")
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=.2)
        axis.tick_params(labelsize=8)
    for axis in list(axes.flat)[len(cases):]:
        axis.set_visible(False)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Guncel deneysel medyanlar: kirpilan araligin ikinci yarisindan en fazla 500 kesit\n13 kosula ayni kural uygulanir. Cizgiler deneysel hedeflerdir; sinir agi tahmini degildir.", fontsize=13)
    fig.savefig(output / "second_half_experimental_profiles.png", dpi=150)
    plt.close(fig)
    audit = dict(files=len(rows), sampled_sections=sum(r["sampled_sections"] for r in rows),
                 accepted_sections=sum(r["accepted_sections"] for r in rows),
                 all_regions_second_half=True, legacy_artifacts_unchanged=True,
                 old_checkpoint_prediction_unchanged=True,
                 new_model_test_evaluated=bool(summary["test_evaluated"]))
    (output / "second_half_data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
