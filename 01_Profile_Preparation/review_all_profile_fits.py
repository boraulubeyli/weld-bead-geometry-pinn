"""Review frozen second-half experimental profiles and all four fit families.

No training, prediction scoring, cache writes, or model/config changes.
The 45-degree fits are diagnostic outputs, not new training targets.
"""

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from weld_profile_single_scenario_v6 import (
    CANDIDATE_FAMILIES, PREPROCESSING_VERSION, XI_POINTS, fit_shape_family,
)


ROOT = Path(__file__).resolve().parent
SCENARIOS = [(2, 450)] + [(w, ts) for w in (4, 6, 8) for ts in (450, 750, 1050, 1350)]
COLORS = dict(parabola="#dc762c", cosine="#8753a5",
              circular_arc="#387fc3", cubic="#148274")
FAMILY_LABELS = dict(parabola="Parabola", cosine="Cosine",
                     circular_arc="Circular arc", cubic="Cubic")


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def hashes(paths):
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def cache_path(row, config):
    return (Path(config["cache_dir"]) /
            f"{Path(row['source_file']).stem}_{row['angle_deg']}deg_s{config['max_sections']}"
            "_complete_second_half_v3.npz")


def fit_metrics(order, row, profile, family, fit, selected):
    x = profile["width"] * profile["xi"] / 2
    z_fit = fit["z_fit"]
    fitted_peak_x = float(x[np.argmax(z_fit)])
    fitted_peak = float(z_fit.max())
    return dict(
        scenario_order=order, scenario=row["scenario"], split=row["split"],
        angle_deg=int(row["angle_deg"]), family=family, selected=(family == selected),
        rmse_mm=fit["rmse"], mae_mm=fit["mae"], max_abs_error_mm=fit["max_abs_error"],
        r2=fit["r2"], measured_width_mm=profile["width"], fitted_support_width_mm=fit["width"],
        measured_area_mm2=profile["area"], fitted_sampled_area_mm2=fit["area"],
        area_change_percent=100 * (fit["area"] / profile["area"] - 1),
        measured_peak_mm=profile["max_height"], fitted_sampled_peak_mm=fitted_peak,
        peak_change_mm=fitted_peak - profile["max_height"],
        fitted_height_parameter_mm=fit["height"],
        measured_peak_x_mm=profile["peak_x"], fitted_sampled_peak_x_mm=fitted_peak_x,
        fitted_peak_parameter_x_mm=fit["peak"],
        measured_centroid_mm=profile["centroid"], fitted_sampled_centroid_mm=fit["centroid"],
        centroid_change_mm=fit["centroid"] - profile["centroid"],
        fitted_left_parameter_mm=fit["left"], fitted_right_parameter_mm=fit["right"],
        fitted_left_sample_height_mm=float(z_fit[0]),
        fitted_right_sample_height_mm=float(z_fit[-1]),
        source_file=row["source_file"], region=row["region"],
        accepted_sections=int(row["accepted_sections"]),
        fit_parameters_json=json.dumps(fit["extra"], sort_keys=True),
    )


def plot_case(case, path, candidates=False):
    fig, axes = plt.subplots(1, 3, figsize=(14.1, 4.9), sharex=True, sharey=True)
    max_width = max(p["profile"]["width"] for p in case["profiles"])
    max_height = max(max(p["profile"]["z"].max(),
                         *(fit["z_fit"].max() for fit in p["fits"].values()))
                     for p in case["profiles"])
    for ax, item in zip(axes, case["profiles"]):
        profile = item["profile"]
        x = profile["width"] * profile["xi"] / 2
        ax.plot(x, profile["z"], color="#30343b", lw=2.0,
                label="Deney medyani", zorder=5)
        if candidates:
            for family, fit in item["fits"].items():
                chosen = family == item["selected"]
                ax.plot(x, fit["z_fit"], color=COLORS[family],
                        linestyle="--" if chosen else "-", lw=2.5 if chosen else 1.2,
                        alpha=1 if chosen else .75,
                        label=f"{FAMILY_LABELS[family]}{' *' if chosen else ''} | R²={fit['r2']:.4f}",
                        zorder=6 if chosen else 3)
            ax.set_title(f"{item['angle']}° | * secilen fit", fontsize=12)
        else:
            family = item["selected"]
            fit = item["fits"][family]
            metric = item["selected_metrics"]
            ax.plot(x, fit["z_fit"], color="#148274", linestyle="--", lw=2.5,
                    label=f"Secilen fit: {FAMILY_LABELS[family]}", zorder=6)
            ax.set_title(
                f"{item['angle']}° | {FAMILY_LABELS[family]}\n"
                f"RMSE {fit['rmse']:.4f} mm | R² {fit['r2']:.4f}\n"
                f"Alan farki {metric['area_change_percent']:+.2f}% | "
                f"Tepe farki {metric['peak_change_mm']:+.4f} mm", fontsize=10)
        ax.set_xlim(-max_width * .55, max_width * .55)
        ax.set_ylim(-max_height * .025, max_height * 1.19)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=.22)
        ax.set_xlabel("Kesit ortasina gore x [mm]", fontsize=10)
        ax.tick_params(labelsize=9)
        ax.legend(loc="upper left", fontsize=8 if candidates else 9, framealpha=.94)
    axes[0].set_ylabel("Yukseklik z [mm]", fontsize=10)
    title = "Tum fit adaylari" if candidates else "Deney profilleri ve secilen fitler"
    fig.suptitle(f"{case['order']:02d}/13 | {case['key']} | {title}", fontsize=16, y=.97)
    fig.text(.5, .035,
             "Ikinci yaridan 500 kesit: medyan + mevcut hafif yumusatma. "
             "Ayni senaryonun 3 panelinde eksenler ortaktir. Sinir agi tahmini yoktur.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .08, 1, .91))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def html_report(cases):
    navigation = " ".join(
        f'<a href="#case-{c["order"]}">{c["order"]:02d}. {html.escape(c["key"])}</a>'
        for c in cases)
    sections = []
    for case in cases:
        metrics = []
        for item in case["profiles"]:
            m = item["selected_metrics"]
            metrics.append(
                f'<tr><td>{item["angle"]}°</td><td>{FAMILY_LABELS[item["selected"]]}</td>'
                f'<td>{m["rmse_mm"]:.4f}</td><td>{m["r2"]:.5f}</td>'
                f'<td>{m["measured_peak_mm"]:.4f} → {m["fitted_sampled_peak_mm"]:.4f}</td>'
                f'<td>{m["area_change_percent"]:+.2f}%</td>'
                f'<td>{m["fitted_left_sample_height_mm"]:.4f} / '
                f'{m["fitted_right_sample_height_mm"]:.4f}</td></tr>')
        folder = case["folder"]
        sections.append(f'''<section id="case-{case['order']}">
<h2>{case['order']:02d}/13 — {html.escape(case['key'])}</h2>
<a href="{folder}/profiles_and_selected_fits.png"><img src="{folder}/profiles_and_selected_fits.png"
alt="{html.escape(case['key'])}: 0, 45, 90 derece deney medyanı ve seçilen fit"></a>
<div class="table"><table><thead><tr><th>Açı</th><th>Seçilen fit</th><th>RMSE [mm]</th>
<th>R²</th><th>Tepe: medyan → fit [mm]</th><th>Alan farkı</th><th>Fit uç yükseklikleri [mm]</th>
</tr></thead><tbody>{''.join(metrics)}</tbody></table></div>
<details><summary>Dört fit adayını birlikte göster</summary>
<a href="{folder}/all_fit_candidates.png"><img src="{folder}/all_fit_candidates.png"
alt="Dört fit ailesinin karşılaştırması"></a></details>
<p><a href="{folder}/selected_fit_metrics.csv">Bu senaryonun sayısal özeti</a> ·
<a href="#top">Senaryo listesine dön</a></p></section>''')
    return f'''<!doctype html><html lang="tr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>13 senaryo — deney profilleri ve fitler</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;color:#263244;background:#f4f6f8;margin:0}}
main{{max-width:1500px;margin:auto;padding:24px}}h1,h2{{line-height:1.25}}
section,.intro{{background:white;padding:22px;margin:22px 0;border-radius:10px;border:1px solid #dce3e8}}
img{{width:100%;height:auto}}a{{color:#146b70}}nav{{display:flex;gap:10px 18px;flex-wrap:wrap}}
table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:9px;border-bottom:1px solid #dde4e8;text-align:left}}
.table{{overflow:auto}}summary{{cursor:pointer;font-weight:600;padding:12px 0}}</style>
<main id="top"><h1>13 senaryo: deney profilleri ve fit edilmiş halleri</h1>
<div class="intro"><p>Her senaryoda sırasıyla <b>0°, 45°, 90°</b> gösterilir.
Koyu çizgi: mevcut ikinci-yarı deney medyanı. Yeşil kesikli çizgi: en yüksek R² ile seçilen fit.
Parabola, cosine, circular arc ve cubic bütün profillere ayrı ayrı uygulanır.
Buradaki deney çizgisi tek bir ham kesit değil, 500 kesitten hazırlanmış mevcut temsil profilidir.</p>
<p><b>Uç profiller henüz sabitlenmedi; eğitim ve losslar değiştirilmedi.</b>
0°/90° fitleri mevcut cache hedefleriyle doğrulandı. 45° fitleri bu rapor için oluşturuldu;
mevcut 45° eğitim hedefi hâlâ deney medyanıdır. Test senaryolarının görüntüleri veri incelemesidir;
sinir ağına ait test başarımı hesaplanmadı.</p>
<p>Fitler ölçümün 301 noktalı destek aralığında çizilir. Fit'in sol/sağ destek parametreleri
ölçülen destekten farklı olabilir; bu yüzden örneklenen uç yüksekliği her fit için sıfır olmayabilir.
Bu değerler de tabloda ve CSV'de ayrıca verilir.</p>
<p><a href="selected_fit_summary.csv">39 profil: seçilen fit özeti</a> ·
<a href="all_fit_family_metrics.csv">156 fit: bütün adayların sonuçları</a> ·
<a href="profile_and_fit_coordinates.csv">Profillerin ve dört fit'in koordinatları</a></p>
<nav>{navigation}</nav></div>{''.join(sections)}</main></html>'''


def markdown_report(cases):
    lines = [
        "# 13 senaryo: deney profilleri ve fit edilmiş halleri", "",
        "Grafiklerde soldan sağa 0°, 45°, 90° gösterilir. Koyu çizgi mevcut ikinci-yarı "
        "deney medyanı; yeşil kesikli çizgi seçilen fit'tir. Deney profili, 500 kesitten "
        "hazırlanan ve mevcut hafif yumuşatmayı içeren temsil profilidir.", "",
        "Fit ailesi her profil için parabola, cosine, circular arc ve cubic arasından "
        "en yüksek R² ile seçilir. Grafikler sinir ağı tahmini değildir.", "",
        "0°/90° fitleri mevcut hedeflerle aynı çıktı. 45° fitleri yalnızca bu inceleme "
        "için hesaplandı. Model, losslar ve training hedefleri değiştirilmedi.", "",
        "[39 profilin seçilen fit özeti](selected_fit_summary.csv) · "
        "[156 fit adayının sonuçları](all_fit_family_metrics.csv) · "
        "[Bütün eğrilerin koordinatları](profile_and_fit_coordinates.csv) · "
        "[Tarayıcı raporu](index.html)", "",
        "## İncelemede görülen iki nokta", "",
        "WFR6/TS450–90° fit'i ölçülen kesit aralığının sağ ucunda 0,190 mm; "
        "WFR8/TS450–45° fit'i 0,165 mm yükseklikte kalıyor. Fit'in hesapladığı sağ ayak "
        "ölçülen aralığın biraz dışında olduğu için çizilen 301 noktada sıfıra ulaşmıyor. "
        "Bu, açı sınırı değil, enine kesitin sağ ayağıyla ilgili bir farktır. "
        "Sabit referans profilleri hazırlamadan önce değerlendirilmelidir.", "",
    ]
    for case in cases:
        folder = case["folder"]
        lines.extend([f"## {case['order']:02d}/13 — {case['key']}", "",
                      f"![{case['key']}: deney medyanı ve seçilen fitler]({folder}/profiles_and_selected_fits.png)", "",
                      "| Açı | Seçilen fit | RMSE [mm] | R² | Alan farkı | Tepe farkı [mm] |",
                      "|---|---|---:|---:|---:|---:|"])
        for item in case["profiles"]:
            m = item["selected_metrics"]
            lines.append(f"| {item['angle']}° | {FAMILY_LABELS[item['selected']]} | "
                         f"{float(m['rmse_mm']):.4f} | {float(m['r2']):.5f} | "
                         f"{float(m['area_change_percent']):+.2f}% | {float(m['peak_change_mm']):+.4f} |")
        lines.extend(["", f"[Dört fit adayını birlikte gör]({folder}/all_fit_candidates.png)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "profile_fit_review_second_half")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    source = ROOT / "scenario_results_v7_second_half"
    config = json.loads((source / "config_resolved.json").read_text(encoding="utf-8"))
    assert config["preprocessing_version"] == PREPROCESSING_VERSION
    manifest = read_rows(source / "second_half_profile_manifest.csv")
    manifest_map = {(row["scenario"], int(row["angle_deg"])): row for row in manifest}
    assert len(manifest_map) == len(manifest) == 39
    exported = {}
    for row in read_rows(source / "second_half_experimental_profiles.csv"):
        exported.setdefault((row["scenario"], int(row["angle_deg"])), []).append(
            (float(row["x_mm"]), float(row["height_mm"])))
    protected = [ROOT / "v7_config.json", ROOT / "weld_profile_multi_scenario_v7.py",
                 ROOT / "weld_profile_single_scenario_v6.py",
                 ROOT / "scenario_results_v7" / "best_model.pt", source / "best_model.pt",
                 source / "config_resolved.json", source / "run_summary.json",
                 source / "second_half_profile_manifest.csv", source / "second_half_experimental_profiles.csv"]
    protected.extend(sorted((ROOT / "profile_cache_v7").glob("*.npz")))
    before = hashes(protected)
    output.mkdir(parents=True, exist_ok=True)
    cases, family_rows, selected_rows, coordinate_rows = [], [], [], []
    endpoint_checks = []
    for order, pair in enumerate(SCENARIOS, 1):
        key = f"WFR{pair[0]}_TS{pair[1]}"
        folder = f"{order:02d}_{key}"
        case_output = output / folder
        case_output.mkdir(exist_ok=True)
        case = dict(order=order, key=key, folder=folder, profiles=[])
        for angle in (0, 45, 90):
            row = manifest_map[(key, angle)]
            assert row["region"] == "second_half"
            with np.load(cache_path(row, config), allow_pickle=False) as cache:
                metadata = json.loads(str(cache["metadata"]))
                assert metadata["preprocessing"] == PREPROCESSING_VERSION
                profile = {name: cache[name].copy() for name in ("xi", "z")}
                profile.update({name: float(cache[name]) for name in
                                ("width", "area", "centroid", "peak_x", "max_height")})
                existing_fit = cache["boundary_z"].copy() if angle in (0, 90) else None
                existing_family = str(cache["selected_family"]) if angle in (0, 90) else None
            assert len(profile["xi"]) == XI_POINTS == 301
            x = profile["width"] * profile["xi"] / 2
            np.testing.assert_allclose(np.asarray(exported[(key, angle)]),
                                       np.column_stack((x, profile["z"])), atol=1e-12, rtol=0)
            np.testing.assert_allclose(float(row["width_mm"]), profile["width"], atol=1e-12, rtol=0)
            fits = {family: fit_shape_family(profile, family) for family in CANDIDATE_FAMILIES}
            selected = max(fits, key=lambda family: fits[family]["r2"])
            if existing_fit is not None:
                assert selected == existing_family
                np.testing.assert_allclose(fits[selected]["z_fit"], existing_fit, atol=1e-10, rtol=0)
                endpoint_checks.append(dict(scenario=key, angle_deg=angle, family=selected,
                                            max_error_mm=float(np.max(np.abs(fits[selected]["z_fit"]-existing_fit)))))
            rows = []
            for family, fit in fits.items():
                assert np.isfinite(fit["z_fit"]).all() and np.min(fit["z_fit"]) >= 0
                assert fit["left"] < fit["peak"] < fit["right"]
                assert all(np.isfinite(fit[name]) for name in ("rmse", "r2", "area", "height"))
                rows.append(fit_metrics(order, row, profile, family, fit, selected))
            selected_metrics = next(r for r in rows if r["selected"])
            family_rows.extend(rows)
            selected_rows.append(selected_metrics)
            case["profiles"].append(dict(angle=angle, profile=profile, fits=fits,
                                         selected=selected, selected_metrics=selected_metrics))
            for i, (xx, zz) in enumerate(zip(x, profile["z"])):
                coords = dict(scenario_order=order, scenario=key, angle_deg=angle,
                              xi=float(profile["xi"][i]), x_mm=float(xx), measured_median_height_mm=float(zz),
                              selected_family=selected, selected_fit_height_mm=float(fits[selected]["z_fit"][i]))
                coords.update({f"{family}_height_mm": float(fit["z_fit"][i]) for family, fit in fits.items()})
                coordinate_rows.append(coords)
        plot_case(case, case_output / "profiles_and_selected_fits.png")
        plot_case(case, case_output / "all_fit_candidates.png", candidates=True)
        write_rows(case_output / "selected_fit_metrics.csv", [item["selected_metrics"] for item in case["profiles"]])
        cases.append(case)
        print(f"{order:02d}/13 {key}: " + ", ".join(
            f"{item['angle']}deg={item['selected']} (RMSE {item['selected_metrics']['rmse_mm']:.4f} mm)"
            for item in case["profiles"]), flush=True)
    assert len(selected_rows) == 39 and len(family_rows) == 156
    assert len(coordinate_rows) == 39 * XI_POINTS
    assert len(endpoint_checks) == 26
    assert hashes(protected) == before, "A protected input/model/config artifact changed."
    write_rows(output / "selected_fit_summary.csv", selected_rows)
    write_rows(output / "all_fit_family_metrics.csv", family_rows)
    write_rows(output / "profile_and_fit_coordinates.csv", coordinate_rows)
    (output / "index.html").write_text(html_report(cases), encoding="utf-8")
    (output / "PROFIL_VE_FIT_INCELEMESI.md").write_text(markdown_report(cases), encoding="utf-8")
    summary = dict(
        scenarios=13, profiles=39, candidate_fits=156, coordinate_rows=len(coordinate_rows),
        preprocessing_version=PREPROCESSING_VERSION, region="second_half",
        fit_selection="maximum per-profile R2; same four families and fitting code as current endpoints",
        selected_family_counts={family: sum(r["family"] == family for r in selected_rows)
                                for family in CANDIDATE_FAMILIES},
        mean_selected_rmse_mm=float(np.mean([r["rmse_mm"] for r in selected_rows])),
        worst_selected_rmse=max(selected_rows, key=lambda r: r["rmse_mm"]),
        max_absolute_area_change_percent=max(abs(r["area_change_percent"]) for r in selected_rows),
        existing_endpoint_fit_checks=endpoint_checks,
        protected_input_hashes=before, protected_inputs_unchanged=True,
        training_performed=False, model_endpoint_anchoring_changed=False,
        loss_configuration_changed=False, fitted_45_training_targets_changed=False,
        neural_test_performance_evaluated=False,
    )
    (output / "review_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("scenarios", "profiles", "candidate_fits",
          "selected_family_counts", "mean_selected_rmse_mm", "max_absolute_area_change_percent",
          "protected_inputs_unchanged")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
