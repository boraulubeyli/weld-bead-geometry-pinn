"""Read-only audit of experimental cross-section extraction, with example plots.

Run: python audit_cross_sections.py
Writes diagnostic artifacts to cross_section_audit; no model/config changes.
"""

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d

import weld_profile_single_scenario_v6 as v6

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "cross_section_audit"
EXAMPLES = {(4, 750), (6, 750), (8, 450)}
COLORS = {0: "#2563eb", 45: "#15803d", 90: "#d97706"}


def header(path):
    meta = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream, delimiter=";"):
            if row and row[0].strip() == "Height":
                return meta
            if row:
                meta[row[0].strip()] = row[1:]
    raise ValueError(f"No Height marker: {path}")


def independent_read(path):
    """Preserve the original image grid, including entirely missing rows."""
    meta = header(path)
    rows, in_height = [], False
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream, delimiter=";"):
            if not in_height:
                in_height = bool(row and row[0].strip() == "Height")
                continue
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            text = ";".join(cell.strip().replace(",", ".") if cell.strip() else "nan"
                            for cell in row)
            values = np.fromstring(text, sep=";")
            if len(values) != len(row):
                raise ValueError(f"Unexpected nonnumeric height cell: {path}")
            rows.append(values)
    full = np.full((len(rows), max(map(len, rows))), np.nan)
    for index, row in enumerate(rows):
        full[index, :len(row)] = row
    declared = (int(meta["Vertical"][0]), int(meta["Horizontal"][0]))
    if full.shape != declared:
        raise ValueError(f"Header/grid mismatch: {path}: {full.shape} versus {declared}")
    if meta["Unit"][0] != "um" or meta["XY calibration"][1] != "um":
        raise ValueError(f"Unexpected measurement units: {path}")
    return full / 1000, float(meta["XY calibration"][0].replace(",", ".")) / 1000, meta


def trace_section(raw, cal, xi, threshold_factor=1.0, peak_index=None):
    """Expose V6 preprocessing stages; default result checked against V6."""
    filled = v6.fill_nan(raw)
    if filled is None:
        return None
    scan_x = np.arange(len(filled)) * cal
    smooth = gaussian_filter1d(filled, 2., mode="nearest")
    base = v6.baseline(scan_x, smooth)
    corrected = smooth - base
    edge_n = max(8, int(.18 * len(corrected)))
    edge_values = np.r_[corrected[:edge_n], corrected[-edge_n:]]
    noise = 1.4826 * np.median(np.abs(edge_values - np.median(edge_values))) + 1e-9
    threshold = max(.035, 4 * noise) * threshold_factor
    peak = int(np.argmax(corrected)) if peak_index is None else int(peak_index)
    if corrected[peak] < .08 or corrected[peak] > 8:
        return None
    component = v6.largest_component(corrected > threshold, peak)
    if component is None:
        return None
    left, right = component
    tol = max(.5 * threshold, 2 * noise)
    while left > 0 and corrected[left-1] > tol:
        left -= 1
    while right < len(corrected)-1 and corrected[right+1] > tol:
        right += 1
    left, right = max(0, left-1), min(len(corrected)-1, right+1)
    width = (right-left)*cal
    if width < .5 or width > 16:
        return None
    support_x = scan_x[left:right+1]
    support_z = corrected[left:right+1].copy()
    line = np.linspace(support_z[0], support_z[-1], len(support_z))
    cleaned = np.maximum(support_z-line, 0)
    cleaned[[0,-1]] = 0
    middle = (support_x[0]+support_x[-1])/2
    local_x = support_x-middle
    normalized = np.interp(xi, 2*local_x/width, cleaned, left=0, right=0)
    normalized[[0,-1]] = 0
    final_area = float(np.trapezoid(normalized, width*xi/2))
    before_area = float(np.trapezoid(np.maximum(support_z, 0), support_x))
    native_area = float(np.trapezoid(cleaned, local_x))
    return dict(raw=raw, filled=filled, scan_x=scan_x, smooth=smooth, baseline=base,
                corrected=corrected, noise=float(noise), threshold=float(threshold),
                edge_tol=float(tol), left=left, right=right, midpoint=float(middle),
                width=float(width), local_x=local_x, cleaned=cleaned, normalized=normalized,
                area=final_area, before_area=before_area, native_area=native_area,
                endpoint_left_mm=float(support_z[0]), endpoint_right_mm=float(support_z[-1]))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cached(path, angle):
    target = ROOT / "profile_cache_v7" / f"{path.stem}_{angle}deg_s500.npz"
    with np.load(target, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def save_figure(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def example_figures(scenario, angle, full, matrix, kept_rows, kept_cols, cal,
                    indices, profiles, widths, rep, traces):
    folder = OUT / scenario
    folder.mkdir(exist_ok=True)
    color = COLORS[angle]
    selected = [0, len(indices)//2, len(indices)-1]
    fig, axes = plt.subplots(3, 3, figsize=(16, 10.5), constrained_layout=True)
    for row, section in enumerate(selected):
        t = traces[section]
        original_col = kept_cols[indices[section]]
        original_x = kept_rows*cal
        position = original_col*cal
        axis = axes[row,0]
        axis.plot(original_x, t["raw"], color="#94a3b8", lw=1, label="Ham CSV kesiti")
        axis.plot(original_x, t["smooth"], color=color, lw=1.4, label="Yumusatilmis")
        axis.plot(original_x, t["baseline"], color="#dc2626", ls="--", lw=1.2, label="Tahmini taban")
        axis.set(ylabel="Ham yukseklik [mm]", title=f"Kaynak boyunca {position:.2f} mm / sutun {original_col}")
        axis = axes[row,1]
        axis.plot(original_x, t["corrected"], color=color, lw=1.5)
        axis.axhline(0, color="black", lw=.7)
        axis.axhline(t["threshold"], color="#dc2626", ls="--", label="Tespit esigi")
        axis.axhline(t["edge_tol"], color="#a855f7", ls=":", label="Kenar esigi")
        for edge in (t["left"], t["right"]):
            axis.axvline(original_x[edge], color="black", ls=":", lw=1)
        axis.set(ylabel="Taban ustu yukseklik [mm]", title=f"Secilen genislik: {t['width']:.3f} mm")
        axis = axes[row,2]
        axis.plot(t["local_x"], t["cleaned"], color=color, lw=2, label="Tek kesit (kendi genisligi)")
        axis.plot(rep["xi"]*float(rep["width"])/2, rep["z"], color="black", lw=1.7,
                  ls="--", label="Modelin temsili profili")
        if "boundary_z" in rep:
            axis.plot(rep["xi"]*float(rep["width"])/2, rep["boundary_z"], color="#db2777",
                      ls=":", lw=1.5, label=f"Endpoint fit: {str(rep['selected_family'])}")
        axis.set(ylabel="Islenmis yukseklik [mm]", title=f"Islenmis alan: {t['area']:.3f} mm2")
        axis.set_aspect("equal", adjustable="box")
        for col in (0,1):
            axes[row,col].axvspan(original_x[t["left"]], original_x[t["right"]], color=color, alpha=.08)
        for col in range(3):
            axes[row,col].grid(alpha=.2)
            axes[row,col].set_xlabel("Tarama enine konumu [mm]" if col<2 else "Kesit ortasina gore x [mm]")
            if row == 0:
                axes[row,col].legend(fontsize=8)
    fig.suptitle(f"{scenario} / {angle} derece: ham veriden model profiline\n"
                 "Satirlar: kullanilan bolgenin baslangici, ortasi, sonu. Gercek deney kesitleri.", fontsize=14)
    save_figure(fig, folder / f"processing_{angle}deg.png")

    fig, (axis, side) = plt.subplots(1, 2, figsize=(14, 5.2), constrained_layout=True)
    stride_r = max(1, full.shape[0]//400)
    stride_c = max(1, full.shape[1]//1000)
    image = axis.imshow(full[::stride_r,::stride_c], origin="lower", aspect="equal",
                        extent=(-cal/2,(full.shape[1]-.5)*cal,-cal/2,(full.shape[0]-.5)*cal),
                        cmap="viridis", vmin=float(np.nanpercentile(full,1)),
                        vmax=float(np.nanpercentile(full,99)))
    fig.colorbar(image, ax=axis, shrink=.8, label="Ham yukseklik [mm]")
    trim = math.ceil(v6.TRIM_MM/cal)
    for a,b in [(0,kept_cols[trim]*cal),(kept_cols[-trim]*cal,(full.shape[1]-1)*cal)]:
        axis.axvspan(a,b,color="white",alpha=.4)
    for section in selected:
        axis.axvline(kept_cols[indices[section]]*cal,color="#f43f5e",ls="--",lw=1)
    mids = [kept_rows[0]*cal+traces[j]["midpoint"] for j in range(len(indices))]
    axis.plot(kept_cols[indices]*cal,mids,color="white",lw=1,label="Tespit edilen kesit ortasi")
    axis.set(xlabel="Kaynak boyunca tarama konumu [mm]",ylabel="Enine tarama konumu [mm]",
             title="Ham yukseklik haritasi ve kesit cizgileri")
    axis.legend(fontsize=8,loc="upper right")
    positions=kept_cols[indices]*cal
    areas=[traces[j]["area"] for j in range(len(indices))]
    side.plot(positions,areas,color=color,lw=1)
    side.axhline(float(rep["area"]),color="black",ls="--",label="Temsili profil alani")
    side.scatter(positions[selected],np.asarray(areas)[selected],color="#f43f5e",zorder=5,label="Gosterilen kesitler")
    side.set(xlabel="Kaynak boyunca tarama konumu [mm]",ylabel="Kesit alani [mm2]",
             title="500 kesitte alan degisimi")
    side.legend(fontsize=8)
    side.grid(alpha=.2)
    fig.suptitle(f"{scenario} / {angle} derece — acik alanlar: kirpilan uc bolgeler",fontsize=13)
    save_figure(fig, folder / f"heightmap_{angle}deg.png")

    export=[]
    for section in selected:
        t=traces[section]
        for j,value in enumerate(t["normalized"]):
            export.append(dict(scenario=scenario,angle_deg=angle,original_column=int(kept_cols[indices[section]]),
                               longitudinal_position_mm=float(positions[section]),xi=float(rep["xi"][j]),
                               x_centered_mm=float(t["width"]*rep["xi"][j]/2),height_mm=float(value),
                               section_width_mm=t["width"]))
    write_csv(folder / f"example_sections_{angle}deg.csv",export)


def overview(cache_profiles, example_profiles):
    scenarios=list(cache_profiles)
    fig, axes=plt.subplots(4,4,figsize=(16,12),constrained_layout=True)
    for axis,scenario in zip(axes.flat,scenarios):
        for angle,p in cache_profiles[scenario].items():
            axis.plot(p["xi"]*float(p["width"])/2,p["z"],color=COLORS[angle],lw=1.8,label=f"{angle} derece")
        axis.set(title=scenario,xlabel="Kesit ortasina gore x [mm]",ylabel="Yukseklik [mm]")
        axis.set_aspect("equal",adjustable="box")
        axis.grid(alpha=.2)
        axis.tick_params(labelsize=8)
    for axis in list(axes.flat)[len(scenarios):]:
        axis.set_visible(False)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("13 kosulun deneysel temsili profilleri / 0, 45, 90 derece\n"
                 "Her profil: en fazla 500 islenmis kesitin normalize eksendeki mediani",fontsize=15)
    save_figure(fig,OUT/"all_experimental_profiles.png")

    fig,axes=plt.subplots(3,3,figsize=(15,10),constrained_layout=True)
    for row,scenario in enumerate(example_profiles):
        for col,angle in enumerate((0,45,90)):
            axis=axes[row,col]
            sections,widths=example_profiles[scenario][angle]
            p=cache_profiles[scenario][angle]
            for j in np.linspace(0,len(sections)-1,80).round().astype(int):
                axis.plot(p["xi"]*widths[j]/2,sections[j],color="#94a3b8",alpha=.25,lw=.65)
            for fraction,style in ((0,"--"),(.5,"-."),(1,":")):
                j=round(fraction*(len(sections)-1))
                axis.plot(p["xi"]*widths[j]/2,sections[j],color=COLORS[angle],ls=style,lw=1.2,
                          label={0:"Bolge basi",.5:"Bolge ortasi",1:"Bolge sonu"}[fraction])
            axis.plot(p["xi"]*float(p["width"])/2,p["z"],color="black",lw=2.4,label="Temsili median profil")
            axis.set(title=f"{scenario} / {angle} derece",xlabel="Kesit ortasina gore x [mm]",ylabel="Yukseklik [mm]")
            axis.set_aspect("equal",adjustable="box")
            axis.grid(alpha=.2)
            if row==0 and col==0:
                axis.legend(fontsize=7)
    fig.suptitle("Ornek deneysel kesit sekilleri\nGri: 80 ayri kesit, her biri kendi fiziksel genisliginde. Siyah: deneysel temsili profil.",fontsize=15)
    save_figure(fig,OUT/"example_profile_shapes.png")


def refresh_examples_and_review_anomaly():
    """Refresh plot labels and investigate the observed off-bead selection.

    Alternative component selection and omission are diagnostics only.
    No training cache or production preprocessing is updated.
    """
    xi=np.linspace(-1,1,v6.XI_POINTS)
    cache_profiles,examples={},{}
    for wfr,ts in [(2,450)]+[(w,t) for w in (4,6,8) for t in (450,750,1050,1350)]:
        scenario=f"WFR{wfr}_TS{ts}"
        cache_profiles[scenario]={angle:cached(path,angle) for angle,path in
                                   sorted(v6.find_files(ROOT/"training_csv",wfr,ts).items())}
    target_data=None
    for wfr,ts in sorted(EXAMPLES):
        scenario=f"WFR{wfr}_TS{ts}"
        examples[scenario]={}
        for angle,path in sorted(v6.find_files(ROOT/"training_csv",wfr,ts).items()):
            print(f"Refresh examples {path.name}",flush=True)
            full,cal,_=independent_read(path)
            kr=np.flatnonzero(np.any(np.isfinite(full),axis=1))
            kc=np.flatnonzero(np.any(np.isfinite(full),axis=0))
            matrix=full[np.ix_(kr,kc)]
            trim=math.ceil(v6.TRIM_MM/cal)
            indices=np.unique(np.linspace(trim,matrix.shape[1]-trim-1,500).round().astype(int))
            results=[v6.preprocess_section(matrix[:,j],cal,xi,selection="legacy_peak") for j in indices]
            assert all(result is not None for result in results)
            profiles=np.stack([r[0] for r in results])
            widths=np.array([r[1] for r in results])
            examples[scenario][angle]=(profiles,widths)
            np.savez_compressed(OUT/scenario/f"sampled_sections_{angle}deg.npz",
                                xi=xi,z=profiles,width_mm=widths,original_columns=kc[indices])
            if scenario=="WFR8_TS450" and angle==0:
                target_data=(full,matrix,kr,kc,cal,indices,profiles,widths)
    overview(cache_profiles,examples)
    with (OUT/"section_diagnostics.csv").open(encoding="utf-8",newline="") as stream:
        records=list(csv.DictReader(stream))
    groups={}
    for row in records:
        groups.setdefault((row["scenario"],row["angle_deg"]),[]).append(row)
    suspicious=[]
    for group in groups.values():
        median_area=np.median([float(r["area_mm2"]) for r in group])
        median_width=np.median([float(r["width_mm"]) for r in group])
        suspicious.extend(r for r in group if float(r["area_mm2"])<.5*median_area
                          and float(r["width_mm"])<.5*median_width)
    full,matrix,kr,kc,cal,indices,profiles,widths=target_data
    specific=[r for r in suspicious if r["scenario"]=="WFR8_TS450" and r["angle_deg"]=="0"]
    specific.sort(key=lambda row:int(row["original_column"]))
    verified=[]
    alternatives={}
    for row in specific:
        original=int(row["original_column"])
        column=int(np.flatnonzero(kc==original)[0])
        current=trace_section(matrix[:,column],cal,xi)
        mask=current["corrected"]>current["threshold"]
        changes=np.diff(np.r_[False,mask,False].astype(int))
        starts,ends=np.flatnonzero(changes==1),np.flatnonzero(changes==-1)-1
        longest=int(np.argmax(ends-starts))
        a,b=starts[longest],ends[longest]
        peak=int(a+np.argmax(current["corrected"][a:b+1]))
        alternative=trace_section(matrix[:,column],cal,xi,peak_index=peak)
        assert alternative is not None
        alternatives[original]=(current,alternative)
        verified.append(dict(scenario=row["scenario"],angle_deg=0,original_column=original,
            longitudinal_position_mm=original*cal,
            current_width_mm=current["width"],current_area_mm2=current["area"],
            current_left_scan_mm=float(kr[current["left"]]*cal),
            current_right_scan_mm=float(kr[current["right"]]*cal),
            touches_image_edge=bool(current["left"]==0 or current["right"]==matrix.shape[0]-1),
            candidate_width_mm=alternative["width"],candidate_area_mm2=alternative["area"],
            candidate_left_scan_mm=float(kr[alternative["left"]]*cal),
            candidate_right_scan_mm=float(kr[alternative["right"]]*cal)))
    write_csv(OUT/"suspect_component_selections.csv",verified)
    original=min(alternatives,key=lambda column:alternatives[column][0]["area"])
    current,alternative=alternatives[original]
    fig,axes=plt.subplots(1,3,figsize=(16,5.2),constrained_layout=True)
    scan_x=kr*cal
    for i,values in enumerate((current["raw"],current["corrected"])):
        axis=axes[i]
        axis.plot(scan_x,values,color="#334155",lw=1.5)
        for t,color,label in ((current,"#dc2626","Kodun sectigi kenar bolgesi"),
                              (alternative,"#16a34a","Ana kaynak kabartisi adayi")):
            axis.axvspan(scan_x[t["left"]],scan_x[t["right"]],color=color,alpha=.15,label=label)
        axis.set(xlabel="Enine tarama konumu [mm]",ylabel="Yukseklik [mm]",
                 title="Ham CSV kesiti" if i==0 else "Taban cikarildiktan sonra")
        axis.grid(alpha=.2)
        if i==0:
            axis.legend(fontsize=8)
    axes[2].plot(xi*current["width"]/2,current["normalized"],color="#dc2626",lw=2,
                 label=f"Mevcut secim: {current['area']:.3f} mm2")
    axes[2].plot(xi*alternative["width"]/2,alternative["normalized"],color="#16a34a",lw=2,
                 label=f"Ana kabarti adayi: {alternative['area']:.3f} mm2")
    axes[2].set(xlabel="Her secimin kendi ortasina gore x [mm]",ylabel="Islenmis yukseklik [mm]",
                title="Iki secimin olusturdugu profiller")
    axes[2].set_aspect("equal",adjustable="box")
    axes[2].grid(alpha=.2)
    axes[2].legend(fontsize=8)
    fig.suptitle(f"WFR8_TS450 / 0 derece / sutun {original} / {original*cal:.3f} mm\n"
                 "Kenar secimi sorunu: yesil profil yalniz teshis icin, modele uygulanmadi.",fontsize=14)
    save_figure(fig,OUT/"incorrect_component_example.png")
    bad_columns={r["original_column"] for r in verified}
    keep=np.array([int(kc[j]) not in bad_columns for j in indices])
    diagnostic=gaussian_filter1d(np.median(profiles[keep],axis=0),1.)
    diagnostic=np.maximum(diagnostic,0)
    diagnostic[[0,-1]]=0
    new_width=float(np.median(widths[keep]))
    area=float(np.trapezoid(diagnostic,new_width*xi/2))
    p=cache_profiles["WFR8_TS450"][0]
    areas=np.array([float(r["area_mm2"]) for r in groups[("WFR8_TS450","0")]])
    omission=dict(omitted_sections=int(np.sum(~keep)),remaining_sections=int(np.sum(keep)),
        max_height_difference_mm=float(np.max(np.abs(diagnostic-p["z"]))),
        original_representative_area_mm2=float(p["area"]),diagnostic_representative_area_mm2=area,
        representative_area_change_pct=100*(area/float(p["area"])-1),
        representative_width_change_mm=new_width-float(p["width"]),
        original_section_cv_pct=float(100*areas.std(ddof=1)/areas.mean()),
        diagnostic_section_cv_pct=float(100*areas[keep].std(ddof=1)/areas[keep].mean()))
    summary_path=OUT/"summary.json"
    summary=json.loads(summary_path.read_text(encoding="utf-8"))
    summary.update(suspicious_low_area_and_narrow_sections=len(suspicious),
                   verified_off_bead_component_selections=verified,
                   diagnostic_omission_only=omission)
    summary_path.write_text(json.dumps(summary,indent=2),encoding="utf-8")
    report=OUT/"KESIT_KONTROLU.md"
    addition=["", "## Bulunan gerçek kesit seçimi sorunu", "",
        f"19.500 kesitte hem alanı hem genişliği dosya medianının yarısından küçük olan {len(suspicious)} kesit "
        "işaretlendi. Bu tarama bütün hata tiplerini yakalayan bir kalite filtresi değildir.", "",
        "WFR8/TS450, 0° dosyasında 4032, 4039, 4045, 4052 numaralı sütunlar (94.937–95.408 mm) "
        "kaynak kabartısı yerine enine taramanın en sağındaki yüksek bölgeyi seçiyor. Seçilen bölge görüntü sınırına temas ediyor. "
        "Mevcut filtreler bu kesitleri kabul ediyor.", "",
        "Neden: `largest_component()` önce global maksimum yüksekliği içeren bileşene öncelik veriyor; "
        "bunun ana kaynak kabartısı olduğunu veya sınırda kesilmediğini doğrulamıyor. Kenarda daha yüksek bir bölge olduğunda "
        "asıl kaynak profili yerine bu bölge seçilebiliyor. Uçları sıfırlama işlemi de açık kalan bu yanlış bölgeyi kapalı bir profil gibi gösteriyor.", "",
        f"Örnek: sütun {original}, mevcut alan {current['area']:.4f} mm² ve genişlik {current['width']:.4f} mm; "
        f"ham verideki ana kabartı adayı için aynı işleme ile alan {alternative['area']:.4f} mm², genişlik {alternative['width']:.4f} mm. "
        "Yeşil aday yalnızca teşhis örneğidir; gerçek ayak koordinatlarının bağımsız doğrulaması değildir ve modele uygulanmadı.", "",
        "Görsel: `incorrect_component_example.png`. Sayısal kayıtlar: `suspect_component_selections.csv`.", "",
        f"Bu dört kesit yalnızca teşhis hesabında dışarıda bırakılırsa, temsili profilin en büyük yükseklik farkı "
        f"{omission['max_height_difference_mm']:.5f} mm, alan değişimi %{omission['representative_area_change_pct']:.4f}; "
        f"kesit CV'si %{omission['original_section_cv_pct']:.3f}'ten %{omission['diagnostic_section_cv_pct']:.3f}'e iner. "
        "Median profil az etkileniyor; bu durum kesitlerin doğru seçildiği anlamına gelmez. Kaynak boyunca büyük alan değişimi bu dört kesit dışında da devam ediyor.", "",
        "Sonuç: birim ve veri okuma kontrolü geçti; bütün kesit seçimleri doğru değil. "
        "Ana kaynak bölgesini takip etme, görüntü sınırına temas kontrolü ve uç yüksekliği kontrolü için üretim ön işlemesinde ayrıca karar verilmesi gerekiyor. "
        "Bu incelemede üretim kodu, önbellek ve model değiştirilmedi.", ""]
    report.write_text(report.read_text(encoding="utf-8")+"\n".join(addition),encoding="utf-8")
    print(json.dumps(dict(suspicious=len(suspicious),verified=verified,diagnostic_omission=omission),indent=2),flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    grid=np.linspace(-1,1,v6.XI_POINTS)
    metadata_rows,section_rows,sensitivity_rows=[],[],[]
    cache_profiles,example_profiles={},{}
    cache_error=0.
    source_error=0.
    native_resampling_errors=[]
    scenarios=[(2,450)]+[(w,t) for w in (4,6,8) for t in (450,750,1050,1350)]
    for wfr,ts in scenarios:
        scenario=f"WFR{wfr}_TS{ts}"
        cache_profiles[scenario]={}
        for angle,path in sorted(v6.find_files(ROOT/"training_csv",wfr,ts).items()):
            if angle not in (0,45,90):
                continue
            print(f"Audit {path.name}",flush=True)
            full,cal,meta=independent_read(path)
            kept_rows=np.flatnonzero(np.any(np.isfinite(full),axis=1))
            kept_cols=np.flatnonzero(np.any(np.isfinite(full),axis=0))
            matrix=full[np.ix_(kept_rows,kept_cols)]
            model_matrix,model_cal=v6.read_csv(path)
            np.testing.assert_allclose(matrix,model_matrix,atol=0,rtol=0,equal_nan=True)
            assert cal==model_cal
            del model_matrix
            row_gaps=int(np.sum(np.diff(kept_rows)>1))
            col_gaps=int(np.sum(np.diff(kept_cols)>1))
            trim=math.ceil(v6.TRIM_MM/cal)
            count=min(500,matrix.shape[1]-2*trim)
            indices=np.unique(np.linspace(trim,matrix.shape[1]-trim-1,count).round().astype(int))
            profiles,widths,traces=[],[],{}
            valid_indices=[]
            selected_pair=(wfr,ts) in EXAMPLES
            for j in indices:
                result=v6.preprocess_section(matrix[:,j],cal,grid,selection="legacy_peak")
                if result is None:
                    continue
                profile,width=result
                record=dict(scenario=scenario,angle_deg=angle,original_column=int(kept_cols[j]),
                            longitudinal_position_mm=float(kept_cols[j]*cal),width_mm=float(width),
                            area_mm2=float(np.trapezoid(profile,width*grid/2)))
                if selected_pair:
                    t=trace_section(matrix[:,j],cal,grid)
                    np.testing.assert_allclose(profile,t["normalized"],atol=0,rtol=0)
                    assert width==t["width"]
                    source_error=max(source_error,float(np.max(np.abs(profile-t["normalized"]))))
                    traces[len(profiles)]=t
                    record.update(endpoint_left_before_chord_mm=t["endpoint_left_mm"],
                                  endpoint_right_before_chord_mm=t["endpoint_right_mm"],
                                  baseline_area_before_chord_mm2=t["before_area"],
                                  area_after_chord_mm2=t["area"],
                                  chord_area_change_pct=100*(t["area"]/t["before_area"]-1),
                                  resampling_area_change_pct=100*(t["area"]/t["native_area"]-1),
                                  detected_midpoint_scan_mm=float(kept_rows[0]*cal+t["midpoint"]))
                    native_resampling_errors.append(record["resampling_area_change_pct"])
                section_rows.append(record)
                profiles.append(profile)
                widths.append(width)
                valid_indices.append(j)
            if not profiles:
                raise ValueError(f"No valid sections: {path}")
            profiles,widths=np.asarray(profiles),np.asarray(widths)
            representative=gaussian_filter1d(np.median(profiles,axis=0),1.)
            representative=np.maximum(representative,0)
            representative[[0,-1]]=0
            p=cached(path,angle)
            err=float(np.max(np.abs(representative-p["z"])))
            cache_error=max(cache_error,err)
            np.testing.assert_allclose(representative,p["z"],atol=1e-12,rtol=0)
            np.testing.assert_allclose(np.median(widths),p["width"],atol=1e-12,rtol=0)
            cache_profiles[scenario][angle]=p
            metadata_rows.append(dict(scenario=scenario,angle_deg=angle,file=path.name,
                declared_rows=int(meta["Vertical"][0]),declared_columns=int(meta["Horizontal"][0]),
                model_rows=matrix.shape[0],model_columns=matrix.shape[1],calibration_mm=cal,
                removed_empty_rows=len(full)-len(kept_rows),removed_empty_columns=full.shape[1]-len(kept_cols),
                internal_removed_row_gaps=row_gaps,internal_removed_column_gaps=col_gaps,
                raw_missing_pct=float(100*np.mean(~np.isfinite(full))),
                raw_min_mm=float(np.nanmin(full)),raw_max_mm=float(np.nanmax(full)),
                source_vs_declared_min_mm=float(np.nanmin(full))-float(meta["Minimum value"][0].replace(",","."))/1000,
                source_vs_declared_max_mm=float(np.nanmax(full))-float(meta["Maximum value"][0].replace(",","."))/1000,
                used_start_original_column=int(kept_cols[indices[0]]),used_end_original_column=int(kept_cols[indices[-1]]),
                used_length_mm=float((kept_cols[indices[-1]]-kept_cols[indices[0]])*cal),
                sampled_sections=len(indices),valid_sections=len(profiles),cache_height_max_error_mm=err,
                width_median_mm=float(np.median(widths)),height_representative_max_mm=float(representative.max())))
            if selected_pair:
                example_profiles.setdefault(scenario,{})[angle]=(profiles,widths)
                indices=np.asarray(valid_indices)
                example_figures(scenario,angle,full,matrix,kept_rows,kept_cols,cal,
                                indices,profiles,widths,p,traces)
                for section in (0,len(indices)//2,len(indices)-1):
                    current=traces[section]
                    for factor in (.5,1.,1.5):
                        alternative=trace_section(matrix[:,indices[section]],cal,grid,factor)
                        if alternative is None:
                            continue
                        sensitivity_rows.append(dict(scenario=scenario,angle_deg=angle,
                            original_column=int(kept_cols[indices[section]]),threshold_factor=factor,
                            width_mm=alternative["width"],area_mm2=alternative["area"],
                            width_change_pct=100*(alternative["width"]/current["width"]-1),
                            area_change_pct=100*(alternative["area"]/current["area"]-1)))
            del full,matrix,profiles,traces
    # Dictionaries have optional fields; use a union schema for all sections.
    fields=list(dict.fromkeys(key for row in section_rows for key in row))
    for row in section_rows:
        for name in fields:
            row.setdefault(name,"")
    write_csv(OUT/"source_grid_audit.csv",metadata_rows)
    write_csv(OUT/"section_diagnostics.csv",section_rows)
    write_csv(OUT/"edge_threshold_sensitivity.csv",sensitivity_rows)
    profile_exports=[]
    for scenario,angles in cache_profiles.items():
        for angle,p in angles.items():
            for x,z,xi in zip(float(p["width"])*p["xi"]/2,p["z"],p["xi"]):
                profile_exports.append(dict(scenario=scenario,angle_deg=angle,x_centered_mm=float(x),
                                             height_mm=float(z),xi=float(xi),width_mm=float(p["width"])))
    write_csv(OUT/"representative_profiles.csv",profile_exports)
    overview(cache_profiles,example_profiles)
    # Synthetic tilted plate + known asymmetric bead sanity check.
    cal=.023546
    x=np.arange(1001)*cal
    center=x[len(x)//2]
    s=(x-center)/3
    truth=np.maximum(1-s*s,0)*(1+.2*s)
    truth[np.abs(s)>1]=0
    raw=.25+.018*x+truth
    result=trace_section(raw,cal,grid)
    expected_area=float(np.trapezoid(truth,x))
    synthetic=dict(true_width_mm=6.,detected_width_mm=result["width"],
                   true_area_mm2=expected_area,processed_area_mm2=result["area"],
                   area_change_pct=100*(result["area"]/expected_area-1),
                   true_peak_height_mm=float(truth.max()),processed_peak_height_mm=float(result["normalized"].max()))
    # Metadata min/max are rounded by the instrument export; allow 0.1 um.
    assert all(abs(r["source_vs_declared_min_mm"])<=.00011 for r in metadata_rows)
    assert all(abs(r["source_vs_declared_max_mm"])<=.00011 for r in metadata_rows)
    summary=dict(files=len(metadata_rows),sampled_sections=sum(r["sampled_sections"] for r in metadata_rows),
        valid_sections=sum(r["valid_sections"] for r in metadata_rows),
        internal_row_gap_files=sum(r["internal_removed_row_gaps"]>0 for r in metadata_rows),
        internal_column_gap_files=sum(r["internal_removed_column_gaps"]>0 for r in metadata_rows),
        maximum_cache_height_difference_mm=cache_error,maximum_trace_vs_original_difference_mm=source_error,
        detailed_example_files=len(example_profiles)*3,
        max_abs_resampling_area_change_pct=float(np.max(np.abs(native_resampling_errors))),
        max_abs_threshold_width_change_pct=max(abs(r["width_change_pct"]) for r in sensitivity_rows),
        max_abs_threshold_area_change_pct=max(abs(r["area_change_pct"]) for r in sensitivity_rows),
        synthetic_check=synthetic)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    details=[r for r in section_rows if r["area_after_chord_mm2"]!=""]
    chord_changes=np.array([r["chord_area_change_pct"] for r in details])
    lines=["# Deneysel kesit çıkarma kontrolü", "",
        "Model, loss ayarları ve önbellek değiştirilmedi. Bu klasör yalnızca teşhis çıktılarıdır.","",
        f"39 ham CSV bağımsız olarak okundu ve mevcut `read_csv()` sonucu ile sayı sayı karşılaştırıldı. "
        f"Kaynak grid boyutları metadata ile aynı; yükseklik ve XY birimleri `um`. Kalibrasyon 0.023546 mm/piksel.","",
        f"{summary['sampled_sections']} kesit yeniden işlendi; {summary['valid_sections']} kesit mevcut kod filtrelerinden geçti. "
        f"39 temsili profilin önbellekle en büyük farkı {cache_error:g} mm. "
        f"Orijinal fonksiyon ve aşamaları açığa çıkaran kontrol fonksiyonu {len(details)} örnek kesitte birebir aynı.","",
        f"Tamamen boş satır/sütunların kaldırılması: iç satır boşluğu bulunan dosya {summary['internal_row_gap_files']}; "
        f"iç sütun boşluğu bulunan dosya {summary['internal_column_gap_files']}. "
        "Dıştaki boş satırlar koordinat başlangıcını etkileyebilir; yerel kesit genişliğini sıkıştırmaz. "
        "Ham tarama konumları bu analizde orijinal piksel indeksleriyle ayrıca saklandı.","",
        "## Grafikler nasıl okunur?","",
        "- `all_experimental_profiles.png`: 13 koşulun 0/45/90 deneysel temsili profilleri. Her profil kendi genişliğiyle mm ekseninde.",
        "- `example_profile_shapes.png`: 4/750, 6/750 ve 8/450 için 9 örnek panel. Gri çizgiler tek tek kesitler; siyah modelin kullandığı median profil.",
        "- Koşul klasörlerindeki `processing_*deg.png`: ham kesit + tahmini taban, taban çıkarılmış kesit + kenar eşikleri, son kesit + temsili profil. Başlangıç, orta ve son kesit gösterilir.",
        "- `heightmap_*deg.png`: ham yükseklik haritası, gerçek kesit çizgileri, 20 mm kırpılmış bölgeler ve alanın kaynak boyunca değişimi.",
        "- `representative_profiles.csv`: 39 profilin 301 noktalı fiziksel koordinatları. `example_sections_*deg.csv`: örnek tek kesitlerin koordinatları.","",
        "## Geometriyi değiştiren işlemler","",
        "1. Tarama sütunlarından enine kesit alınır. Görsel haritalar kaynak ekseninin genel olarak yatay olduğunu değerlendirmek içindir; kod yerel kaynak eğimine göre kesiti döndürmez.",
        "2. Başlangıç ve sondan 20 mm çıkarılır; kalan bölgeden eşit aralıklarla en fazla 500 kesit seçilir.",
        "3. Eksik değerler enterpole edilir; Gaussian sigma=2 piksel (~0.0471 mm) yumuşatma yapılır.",
        "4. Doğrusal taban çıkarılır. Eşikle bulunan bölge kenarlara doğru genişletilir.",
        "5. Seçilen iki uç yüksekliğini birleştiren doğru tekrar çıkarılır; negatif yükseklikler sıfırlanır. Alan, taban çıkarılmış ham profil alanıyla bu nedenle aynı olmak zorunda değildir.",
        "6. Her kesitin kenarlarının orta noktası x=0 yapılır. Bu, kaynak boyunca gerçek lateral yer değiştirmeyi kaldırır. Makinenin gerçek TCP'si ölçülmüş değildir.",
        "7. Her kesit kendi genişliğine göre xi=[-1,1] ekseninde 301 noktaya örneklenir. Temsili profil nokta bazında median; genişlik ayrı median; son Gaussian sigma=1 normalize grid adımıdır.","",
        "## İşleme hassasiyeti","",
        f"4500 ayrıntılı kesitte, uçları sıfırlayan doğru ve negatif kırpma sonrası alanın önceki taban üstü alana göre "
        f"median farkı %{float(np.median(chord_changes)):.3f}; aralığı %{float(chord_changes.min()):.3f} ile %{float(chord_changes.max()):.3f}. "
        "Bu aşama farkıdır, bağımsız gerçek alan hatası değildir.","",
        f"301 noktaya yeniden örneklemenin, aynı temizlenmiş kesitin yerel grid alanına göre en büyük mutlak alan farkı "
        f"%{summary['max_abs_resampling_area_change_pct']:.4f}.","",
        f"9 örnek dosyanın başlangıç/orta/son kesitlerinde (27 kesit) tespit eşiği 0.5 ve 1.5 ile çarpıldı. "
        f"En büyük genişlik değişimi %{summary['max_abs_threshold_width_change_pct']:.3f}, "
        f"en büyük alan değişimi %{summary['max_abs_threshold_area_change_pct']:.3f}. "
        "Bu bir hassasiyet denemesidir; alternatif eşiklerin daha doğru olduğu anlamına gelmez.","",
        f"Sentetik eğimli düzlem + asimetrik parabol kontrolü: gerçek genişlik 6 mm, bulunan {synthetic['detected_width_mm']:.4f} mm; "
        f"gerçek alan {expected_area:.4f} mm², işlenmiş alan {synthetic['processed_area_mm2']:.4f} mm² "
        f"(%{synthetic['area_change_pct']:.3f}).", "",
        "## Sonucun sınırı","",
        "Sayısal CSV okuması, birim dönüşümü ve mevcut işleme akışının tekrar üretilebilirliği kontrol edildi. "
        "Kenarın fiziksel bead ayağına tam karşılık geldiğini ve tarama x=0 noktasının gerçek TCP olduğunu "
        "CSV tek başına kanıtlamaz. Bunun için tarama yazılımındaki bilinen bir kesitle veya elle işaretlenmiş ayak noktalarıyla karşılaştırma gerekir. "
        "Görsel inceleme ve eşik hassasiyeti bu belirsizliği gösterir; model yeniden eğitilmedi."]
    (OUT/"KESIT_KONTROLU.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    main()
    refresh_examples_and_review_anomaly()
