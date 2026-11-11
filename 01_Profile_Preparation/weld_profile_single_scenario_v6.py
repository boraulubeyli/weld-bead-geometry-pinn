"""V6 endpoint-supervised neural weld profile model.

Requires numpy>=2.0, scipy, matplotlib, torch.
Example:
  python weld_profile_single_scenario_v6.py --data-dir DATA --wfr 4 --travel-speed 750
Training settings: --epochs 2500 --seed 42 (fixed before seeing validation).
Losses are soft constraints; inspect neural_training.json for residuals.
The two endpoint profiles plus these constraints do not uniquely determine
the intermediate profile. Width is a temporary endpoint-only convention.
"""

import argparse
import csv
import io
import math
import re
import json
from pathlib import Path

# TEK SENARYO AYARLARI: sadece bu uc degeri degistirip Run'a basin.
WFR = 4.0              # m/min
TS = 750.0             # mm/min
PREDICT_ANGLE = 45.0    # derece, 0 ile 90 arasinda

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "training_csv"
OUTPUT_DIR = SCRIPT_DIR / "scenario_results_v6"

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from scipy.ndimage import gaussian_filter1d


TRIM_MM = 20.0
XI_POINTS = 301
LEGACY_PREPROCESSING_VERSION = "v6_301_median_v1"
COMPLETE_PREPROCESSING_VERSION = "v6_301_median_complete_v2"
PREPROCESSING_VERSION = "v6_301_median_complete_second_half_v3"


def dec(s):
    return float(s.strip().replace(",", "."))


def read_csv(path):
    meta = {}
    rows = []
    in_height = False

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        errors="replace",
        newline=""
    ) as f:

        reader = csv.reader(
            f,
            delimiter=";",
            quotechar='"'
        )

        for row in reader:

            if not in_height:

                key = (
                    row[0].strip()
                    if row
                    else ""
                )

                if key == "Height":
                    in_height = True
                    continue

                if (
                    key == "XY calibration"
                    and len(row) > 1
                ):
                    meta["cal_um"] = dec(
                        row[1]
                    )

                elif (
                    key == "Horizontal"
                    and len(row) > 1
                ):
                    meta["H"] = int(
                        row[1]
                    )

                elif (
                    key == "Vertical"
                    and len(row) > 1
                ):
                    meta["V"] = int(
                        row[1]
                    )

                continue

            if any(
                c.strip()
                for c in row
            ):
                rows.append(row)

    if not rows:
        raise ValueError(
            f"No Height data found in {path}"
        )

    max_cols = max(
        len(r)
        for r in rows
    )

    arr = np.full(
        (
            len(rows),
            max_cols
        ),
        np.nan
    )

    for i, row in enumerate(rows):

        for j, cell in enumerate(row):

            cell = cell.strip()

            if not cell:
                continue

            try:
                arr[i, j] = dec(cell)

            except ValueError:
                pass

    arr = arr[
        np.any(
            np.isfinite(arr),
            axis=1
        )
    ]

    arr = arr[
        :,
        np.any(
            np.isfinite(arr),
            axis=0
        )
    ]

    V = meta.get(
        "V",
        arr.shape[0]
    )

    H = meta.get(
        "H",
        arr.shape[1]
    )

    direct_error = (
        abs(
            arr.shape[0] - V
        )
        +
        abs(
            arr.shape[1] - H
        )
    )

    transpose_error = (
        abs(
            arr.shape[1] - V
        )
        +
        abs(
            arr.shape[0] - H
        )
    )

    if (
        transpose_error
        < direct_error
    ):
        arr = arr.T

    cal_mm = (
        meta.get(
            "cal_um",
            23.546
        )
        / 1000.0
    )

    return (
        arr / 1000.0,
        cal_mm
    )


def fill_nan(z):

    good = np.isfinite(z)

    if good.mean() < 0.80:
        return None

    idx = np.arange(
        len(z)
    )

    out = z.copy()

    out[~good] = np.interp(
        idx[~good],
        idx[good],
        z[good]
    )

    return out


def baseline(x, z):

    n = len(z)

    edge_n = max(
        8,
        int(
            0.18 * n
        )
    )

    edge_mask = np.zeros(
        n,
        dtype=bool
    )

    edge_mask[:edge_n] = True
    edge_mask[-edge_n:] = True

    q = np.nanquantile(
        z,
        0.55
    )

    mask = (
        edge_mask
        |
        (
            z <= q
        )
    )

    for _ in range(4):

        coef = np.polyfit(
            x[mask],
            z[mask],
            1
        )

        base = np.polyval(
            coef,
            x
        )

        residual = (
            z - base
        )

        med = np.median(
            residual[mask]
        )

        mad = (
            1.4826
            *
            np.median(
                np.abs(
                    residual[mask]
                    - med
                )
            )
            +
            1e-9
        )

        mask = (
            edge_mask
            |
            (
                residual
                <
                med
                +
                1.8 * mad
            )
        )

    coef = np.polyfit(
        x[mask],
        z[mask],
        1
    )

    return np.polyval(
        coef,
        x
    )


def largest_component(
    mask,
    peak_idx
):

    components = []
    start = None

    for i, value in enumerate(mask):

        if (
            value
            and start is None
        ):
            start = i

        elif (
            not value
            and start is not None
        ):

            components.append(
                (
                    start,
                    i - 1
                )
            )

            start = None

    if start is not None:

        components.append(
            (
                start,
                len(mask) - 1
            )
        )

    if not components:
        return None

    containing = [
        c
        for c in components
        if (
            c[0]
            <= peak_idx
            <= c[1]
        )
    ]

    if containing:

        return max(
            containing,
            key=lambda c:
            c[1] - c[0]
        )

    return max(
        components,
        key=lambda c:
        c[1] - c[0]
    )


def complete_bead_component(corrected, threshold, edge_tol, calibration_mm):
    """Choose a height component with both observed feet.

    A component still above the foot tolerance at an image boundary is an
    incomplete profile. Height and width limits apply to each candidate,
    so a taller, incomplete neighbouring weld cannot hide a complete one.
    Among complete candidates keep the existing highest-peak preference.
    """
    mask = corrected > threshold
    transitions = np.diff(np.r_[False, mask, False].astype(int))
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1) - 1
    candidates = []
    for start, end in zip(starts, ends):
        left, right = int(start), int(end)
        while left > 0 and corrected[left - 1] > edge_tol:
            left -= 1
        while right < len(corrected) - 1 and corrected[right + 1] > edge_tol:
            right += 1
        left = max(0, left - 1)
        right = min(len(corrected) - 1, right + 1)
        if corrected[left] > edge_tol or corrected[right] > edge_tol:
            continue
        width = (right - left) * calibration_mm
        height = float(np.max(corrected[start:end + 1]))
        if not (0.5 <= width <= 16.0 and 0.08 <= height <= 8.0):
            continue
        candidates.append((height, int(start), int(end)))
    if not candidates:
        return None
    _, start, end = max(candidates)
    return start, end


def preprocess_section(
    z_raw,
    calibration_mm,
    xi_grid,
    selection="complete"
):

    if selection not in ("complete", "legacy_peak"):
        raise ValueError("selection must be complete or legacy_peak")

    z = fill_nan(
        z_raw
    )

    if z is None:
        return None

    x = (
        np.arange(
            len(z)
        )
        *
        calibration_mm
    )

    z_smooth = gaussian_filter1d(
        z,
        2.0,
        mode="nearest"
    )

    corrected = (
        z_smooth
        -
        baseline(
            x,
            z_smooth
        )
    )

    edge_n = max(
        8,
        int(
            0.18
            *
            len(corrected)
        )
    )

    edge_residual = np.r_[
        corrected[:edge_n],
        corrected[-edge_n:]
    ]

    noise = (
        1.4826
        *
        np.median(
            np.abs(
                edge_residual
                -
                np.median(
                    edge_residual
                )
            )
        )
        +
        1e-9
    )

    threshold = max(
        0.035,
        4.0 * noise
    )

    if selection == "complete":
        candidate = complete_bead_component(
            corrected, threshold, max(0.5 * threshold, 2.0 * noise), calibration_mm
        )
        if candidate is None:
            return None
        start, end = candidate
        peak_idx = int(start + np.argmax(corrected[start:end + 1]))
    else:
        # Retained to reproduce previously trained checkpoints and diagnostics.
        peak_idx = int(np.argmax(corrected))

    peak_height = float(
        corrected[
            peak_idx
        ]
    )

    if (
        peak_height < 0.08
        or
        peak_height > 8.0
    ):
        return None

    component = largest_component(
        corrected > threshold,
        peak_idx
    )

    if component is None:
        return None

    left, right = component

    edge_tol = max(
        0.5 * threshold,
        2.0 * noise
    )

    while (
        left > 0
        and
        corrected[
            left - 1
        ]
        >
        edge_tol
    ):
        left -= 1

    while (
        right
        <
        len(corrected) - 1
        and
        corrected[
            right + 1
        ]
        >
        edge_tol
    ):
        right += 1

    left = max(
        0,
        left - 1
    )

    right = min(
        len(corrected) - 1,
        right + 1
    )

    width_mm = (
        right - left
    ) * calibration_mm

    if (
        width_mm < 0.5
        or
        width_mm > 16.0
    ):
        return None

    x_local = x[
        left:
        right + 1
    ]

    z_local = corrected[
        left:
        right + 1
    ].copy()

    z_local -= np.linspace(
        z_local[0],
        z_local[-1],
        len(z_local)
    )

    z_local = np.maximum(
        z_local,
        0.0
    )

    z_local[0] = 0.0
    z_local[-1] = 0.0

    # Assumption:
    # bead-width midpoint = TCP = x=0
    midpoint = (
        0.5
        *
        (
            x_local[0]
            +
            x_local[-1]
        )
    )

    x_tcp = (
        x_local
        -
        midpoint
    )

    xi_local = (
        2.0
        *
        x_tcp
        /
        width_mm
    )

    z_xi = np.interp(
        xi_grid,
        xi_local,
        z_local,
        left=0.0,
        right=0.0
    )

    z_xi[0] = 0.0
    z_xi[-1] = 0.0

    return (
        z_xi,
        width_mm
    )


def section_columns(column_count, calibration_mm, max_sections=500,
                    section_region="second_half"):
    """Trim both scan ends, then sample the requested longitudinal region.

    The second half starts strictly after the midpoint of the trimmed
    column interval. It is selected before the max_sections sampling.
    """
    if section_region not in ("full", "second_half"):
        raise ValueError("section_region must be full or second_half")
    if not math.isfinite(calibration_mm) or calibration_mm <= 0:
        raise ValueError("calibration_mm must be positive and finite")
    if max_sections < 1:
        raise ValueError("max_sections must be positive")
    trim_columns = math.ceil(TRIM_MM / calibration_mm)
    start, stop = trim_columns, column_count - trim_columns
    if stop - start <= 20:
        raise ValueError("Not enough weld length after trimming 20 mm.")
    if section_region == "second_half":
        start = (start + stop - 1) // 2 + 1
    if stop - start < 20:
        raise ValueError("Not enough weld length in the selected region.")
    count = min(max_sections, stop - start)
    offsets = np.unique(np.linspace(0, stop - start - 1, count).round().astype(int))
    return offsets + start


def representative(
    path,
    angle,
    max_sections=500,
    selection="complete",
    section_region="second_half"
):

    matrix, cal = read_csv(
        path
    )

    try:
        indices = section_columns(matrix.shape[1], cal, max_sections, section_region)
    except ValueError as error:
        raise ValueError(f"{Path(path).name}: {error}") from error

    xi = np.linspace(
        -1.0,
        1.0,
        XI_POINTS
    )

    profiles = []
    widths = []

    for j in indices:

        result = preprocess_section(
            matrix[:, j],
            cal,
            xi,
            selection=selection
        )

        if result is None:
            continue

        z_xi, width = result

        profiles.append(
            z_xi
        )

        widths.append(
            width
        )

    if (
        len(profiles)
        < 20
    ):

        raise RuntimeError(
            f"{Path(path).name}: "
            "too few valid cross-sections."
        )

    z = np.median(
        np.vstack(
            profiles
        ),
        axis=0
    )

    z = gaussian_filter1d(
        z,
        1.0
    )

    z = np.maximum(
        z,
        0.0
    )

    z[0] = 0.0
    z[-1] = 0.0

    width = float(
        np.median(
            widths
        )
    )

    x = (
        0.5
        *
        width
        *
        xi
    )

    area = float(
        np.trapezoid(
            z,
            x
        )
    )

    centroid = float(
        np.trapezoid(
            x * z,
            x
        )
        /
        (
            area
            +
            1e-12
        )
    )

    peak_x = float(
        x[
            np.argmax(
                z
            )
        ]
    )

    return {

        "angle":
        float(angle),

        "xi":
        xi,

        "z":
        z,

        "width":
        width,

        "area":
        area,

        "centroid":
        centroid,

        "peak_x":
        peak_x,

        "max_height":
        float(
            np.max(
                z
            )
        ),

        "file":
        str(path),

        "section_region": section_region,
        "sampled_sections": len(indices),
        "accepted_sections": len(profiles),
        "used_start_column": int(indices[0]),
        "used_end_column": int(indices[-1]),
        "trim_columns": math.ceil(TRIM_MM / cal),
        "source_columns": matrix.shape[1],
        "calibration_mm": float(cal)
    }


def find_files(
    folder,
    wfr,
    travel_speed
):

    wfr_s = f"{wfr:g}"
    ts_s = f"{travel_speed:g}"

    patterns = {

        0:
        re.compile(
            rf"^F{re.escape(wfr_s)}_{re.escape(ts_s)}(?:_.*)?\.csv$",
            re.I
        ),

        45:
        re.compile(
            rf"^FF{re.escape(wfr_s)}_{re.escape(ts_s)}(?:_.*)?\.csv$",
            re.I
        ),

        90:
        re.compile(
            rf"^H{re.escape(wfr_s)}_{re.escape(ts_s)}(?:_.*)?\.csv$",
            re.I
        )
    }

    all_csv = list(
        Path(folder).rglob(
            "*.csv"
        )
    )

    found = {}

    for angle, pattern in patterns.items():

        matches = [
            f
            for f in all_csv
            if pattern.match(
                f.name
            )
        ]

        if (
            len(matches)
            != 1
        ):

            if angle == 45:
                continue  # Missing/ambiguous validation cannot gate prediction.
            raise RuntimeError(
                f"{angle}°: "
                f"expected 1 file, "
                f"found {len(matches)}"
            )

        found[angle] = (
            matches[0]
        )

    return found





def safe_save_figure(fig, output_path, dpi=220):
    """
    Windows-safe PNG saving:
    render into memory first, then write bytes to disk.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    safe_filename = (
        output_path.name
        .replace("°", "deg")
        .replace(" ", "_")
        .replace(":", "_")
    )
    safe_path = output_path.parent / safe_filename

    buffer = io.BytesIO()
    fig.savefig(
        buffer,
        format="png",
        dpi=dpi,
        bbox_inches="tight"
    )
    buffer.seek(0)
    # pathlib/open() can fail on some Windows setups even for an
    # apparently valid path. Save the already-rendered PNG bytes
    # through a low-level OS file descriptor instead.
    png_bytes = buffer.getvalue()
    buffer.close()

    import os
    fd = os.open(
        str(safe_path),
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
    )
    try:
        os.write(fd, png_bytes)
    finally:
        os.close(fd)

    return safe_path


# V6: endpoint analytical fits supply boundary supervision only.
# Interior profiles are learned by a neural network; no analytical blending.
from scipy.optimize import least_squares


CANDIDATE_FAMILIES = (
    "parabola",
    "cosine",
    "circular_arc",
    "cubic",
)


def _split_coordinate(x, left, peak, right):
    """Normalized distance t=0 at peak and t=1 at the corresponding edge."""
    x = np.asarray(x, dtype=float)
    t = np.zeros_like(x)
    left_mask = (x >= left) & (x <= peak)
    right_mask = (x > peak) & (x <= right)

    left_span = max(peak - left, 1e-9)
    right_span = max(right - peak, 1e-9)

    t[left_mask] = (peak - x[left_mask]) / left_span
    t[right_mask] = (x[right_mask] - peak) / right_span
    return t, left_mask, right_mask


def shape_from_parameters(x, family, left, peak, right, height, extra=None):
    """
    Smooth/non-negative bead shape on [left,right].

    For parabola/cosine the left and right branches use the same
    normalized family but may have different physical spans.

    circular_arc uses a circular-segment branch on each side.

    cubic is a constrained piecewise cubic Hermite-type branch:
        f(t) = 1 + a*t^2 + b*t^3
    with f(0)=1, f'(0)=0, f(1)=0.
    The single free shape parameter controls edge slope while preserving
    peak smoothness and zero height at the edge.
    """
    x = np.asarray(x, dtype=float)
    z = np.zeros_like(x)

    t, left_mask, right_mask = _split_coordinate(
        x, left, peak, right
    )

    def branch(tt, side):
        if family == "parabola":
            return 1.0 - tt**2

        if family == "cosine":
            return np.cos(0.5 * np.pi * tt)

        if family == "circular_arc":
            # Circular segment normalized to f(0)=1 and f(1)=0.
            # k controls the normalized radius; k>1.
            k = 1.25 if extra is None else float(extra.get("k", 1.25))
            k = max(k, 1.0001)
            root0 = np.sqrt(k**2)
            root1 = np.sqrt(max(k**2 - 1.0, 1e-12))
            raw = np.sqrt(np.maximum(k**2 - tt**2, 0.0))
            denom = max(root0 - root1, 1e-12)
            return (raw - root1) / denom

        if family == "cubic":
            # q = edge slope magnitude in normalized coordinates.
            # f(0)=1, f'(0)=0, f(1)=0, f'(1)=-q
            q = 1.5 if extra is None else float(extra.get(
                "q_left" if side == "left" else "q_right", 1.5
            ))
            q = float(np.clip(q, 0.0, 3.0))
            a = q - 3.0
            b = 2.0 - q
            return 1.0 + a * tt**2 + b * tt**3

        raise ValueError(f"Unknown family: {family}")

    if np.any(left_mask):
        z[left_mask] = height * branch(t[left_mask], "left")
    if np.any(right_mask):
        z[right_mask] = height * branch(t[right_mask], "right")

    return np.maximum(z, 0.0)


def initial_shape_parameters(profile):
    width = float(profile["width"])
    peak = float(profile["peak_x"])
    height = max(float(profile["max_height"]), 1e-3)

    left = -0.5 * width
    right = 0.5 * width
    margin = max(0.02 * width, 1e-3)
    peak = float(np.clip(peak, left + margin, right - margin))

    return left, peak, right, height


def fit_shape_family(profile, family):
    xi = np.asarray(profile["xi"], dtype=float)
    x = 0.5 * float(profile["width"]) * xi
    z_measured = np.asarray(profile["z"], dtype=float)

    left0, peak0, right0, height0 = initial_shape_parameters(profile)
    width0 = float(profile["width"])

    # Base geometric parameters.
    lower = [
        -0.80 * width0,
        -0.60 * width0,
         0.05 * width0,
         0.20 * height0,
    ]
    upper = [
        -0.05 * width0,
         0.60 * width0,
         0.80 * width0,
         2.00 * height0,
    ]
    p0 = [left0, peak0, right0, height0]

    # Family-specific shape freedom.
    if family == "circular_arc":
        p0 += [1.25]
        lower += [1.0001]
        upper += [8.0]

    elif family == "cubic":
        # Independent left/right edge slopes.
        p0 += [1.5, 1.5]
        lower += [0.0, 0.0]
        upper += [3.0, 3.0]

    p0 = np.asarray(p0, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    p0 = np.minimum(np.maximum(p0, lower + 1e-6), upper - 1e-6)

    def unpack(params):
        left, peak, right, height = params[:4]
        extra = {}
        if family == "circular_arc":
            extra["k"] = params[4]
        elif family == "cubic":
            extra["q_left"] = params[4]
            extra["q_right"] = params[5]
        return left, peak, right, height, extra

    def residual(params):
        left, peak, right, height, extra = unpack(params)
        if not (left < peak < right):
            return np.full_like(z_measured, 1e3)

        z_fit = shape_from_parameters(
            x, family, left, peak, right, height, extra
        )

        # Cubic is explicitly checked for non-physical behavior.
        # The chosen q bounds already enforce a monotone non-negative branch,
        # but this penalty keeps the condition explicit.
        penalty = 0.0
        if np.any(z_fit < -1e-10):
            penalty = 1e3

        return (z_fit - z_measured) + penalty

    result = least_squares(
        residual,
        p0,
        bounds=(lower, upper),
        max_nfev=10000,
    )

    left, peak, right, height, extra = unpack(result.x)
    z_fit = shape_from_parameters(
        x, family, left, peak, right, height, extra
    )

    err = z_fit - z_measured
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    max_abs_error = float(np.max(np.abs(err)))

    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((z_measured - np.mean(z_measured))**2))
    r2 = float(1.0 - ss_res / (ss_tot + 1e-12))

    area_fit = float(np.trapezoid(z_fit, x))
    centroid_fit = float(
        np.trapezoid(x * z_fit, x) / (area_fit + 1e-12)
    )

    return {
        "family": family,
        "left": float(left),
        "peak": float(peak),
        "right": float(right),
        "height": float(height),
        "width": float(right - left),
        "extra": {k: float(v) for k, v in extra.items()},
        "rmse": rmse,
        "mae": mae,
        "max_abs_error": max_abs_error,
        "r2": r2,
        "area": area_fit,
        "centroid": centroid_fit,
        "x": x,
        "z_fit": z_fit,
    }


def fit_and_select_endpoint(profile, angle_deg):
    fits = {
        family: fit_shape_family(profile, family)
        for family in CANDIDATE_FAMILIES
    }

    selected = max(
        fits,
        key=lambda family: fits[family]["r2"]
    )

    print(f"\nCandidate fits at {angle_deg:g}°")
    print(
        f"{'Model':<16}"
        f"{'RMSE [mm]':>12}"
        f"{'MAE [mm]':>12}"
        f"{'R²':>12}"
    )

    for family in CANDIDATE_FAMILIES:
        f = fits[family]
        tag = "  <-- SELECTED" if family == selected else ""
        print(
            f"{family:<16}"
            f"{f['rmse']:>12.5f}"
            f"{f['mae']:>12.5f}"
            f"{f['r2']:>12.5f}"
            f"{tag}"
        )

    print(
        f"Selected {angle_deg:g}° model: {selected} "
        f"(maximum endpoint R²)"
    )

    return selected, fits


class ProfileNetwork(torch.nn.Module):
    """Free shape network: (xi, theta radians) -> normalized height.

    Multiplication by (1-xi²) enforces zero heights at the support edges.
    No endpoint shape blend, peak target, or analytical interior family.
    """
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(2, 32), torch.nn.Tanh(),
            torch.nn.Linear(32, 32), torch.nn.Tanh(),
            torch.nn.Linear(32, 32), torch.nn.Tanh(),
            torch.nn.Linear(32, 1))
        # Start at a positive, ordinary height scale. This is an initial
        # condition only; all weights remain trainable and no peak is imposed.
        torch.nn.init.normal_(self.layers[-1].weight, mean=0.0, std=0.01)
        torch.nn.init.constant_(self.layers[-1].bias, 0.8)

    def forward(self, xi, theta):
        inputs = torch.stack((xi, 2 * theta / math.pi), dim=-1)
        return (1 - xi.square()) * self.layers(inputs).squeeze(-1)


def predict_neural_profile(fit0, fit90, angle_deg, p0, p90,
                           xi_points=XI_POINTS, epochs=2500, seed=42):
    """Train using endpoints ONLY, then evaluate the requested angle.

    A0/A90 and xc0/xc90 are measured, preprocessed endpoint integrals.
    TEMPORARY WIDTH CONVENTION: w(theta) = w0 + theta/(pi/2)*(w90-w0).
    The support stays centered on the assumed TCP: x=w(theta)*xi/2.
    Width is not learned and never uses measured 45° width.
    Fitted boundaries are sampled on this same physical endpoint support;
    their fitted edge/peak parameters do not set the interior geometry.
    Area loss uses the constant mean endpoint area at interior angles.
    It excludes endpoint angles because their observed areas may differ.
    All weights/settings are fixed a priori; no validation-based stopping.
    """
    if not 0 <= angle_deg <= 90 or epochs < 1:
        raise ValueError('Angle must be in [0,90] and epochs must be positive.')
    torch.manual_seed(seed)
    model = ProfileNetwork().double()
    xi = torch.linspace(-1, 1, xi_points, dtype=torch.float64)
    # Physics collocation includes 45 degrees as an unlabelled angle only.
    angles = torch.linspace(0, math.pi / 2, 9, dtype=torch.float64)
    xx = xi.expand(len(angles), -1)
    tt = angles[:, None].expand_as(xx)
    widths = p0['width'] + (2 * angles / math.pi) * (p90['width'] - p0['width'])
    x = widths[:, None] * xx / 2
    height_scale = max(p0['max_height'], p90['max_height'], 1e-6)
    width_scale = max(p0['width'], p90['width'], 1e-6)
    area_ref = (p0['area'] + p90['area']) / 2
    if area_ref <= 0:
        raise ValueError('Endpoint mean area must be positive.')
    centroid_target = p0['centroid'] + torch.sin(angles) * (p90['centroid'] - p0['centroid'])
    # Resample boundary supervision if a caller requests another grid size.
    boundary = torch.tensor(np.stack([
        np.interp(xi.numpy(), profile['xi'], fit['z_fit'])
        for profile, fit in ((p0, fit0), (p90, fit90))]), dtype=torch.float64) / height_scale
    weights = dict(boundary=10.0, area=1.0, gravity_centroid=1.0,
                   smooth=0.0001, positivity=10.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    history = []
    def losses():
        y = model(xx, tt)
        z = height_scale * y
        areas = torch.trapezoid(z, x, dim=1)
        moments = torch.trapezoid(x * z, x, dim=1)
        # Stable gravity-centroid constraint:
        # M(theta) - xc_target(theta)*A(theta) = 0.
        # For A>0 this is exactly xc=xc_target, without dividing by a
        # predicted area that can be near zero/negative during training.
        # Normalize by fixed endpoint-only physical scales. Area loss
        # independently prevents the zero-area solution at interior angles;
        # boundary supervision supplies the endpoint heights.
        centroid_residual = (moments - centroid_target * areas) / (area_ref * width_scale)
        dxi = float(xi[1] - xi[0])
        dtheta = float(angles[1] - angles[0])
        spatial = (y[:, 2:] - 2*y[:, 1:-1] + y[:, :-2]) / dxi**2
        angular = (y[2:] - 2*y[1:-1] + y[:-2]) / dtheta**2
        parts = dict(
            boundary=(y[[0, -1]] - boundary).square().mean(),
            area=((areas[1:-1] - area_ref) / area_ref).square().mean(),
            gravity_centroid=centroid_residual.square().mean(),
            smooth=spatial.square().mean() + angular.square().mean(),
            positivity=torch.relu(-y).square().mean())
        total = sum(weights[k] * v for k, v in parts.items())
        return total, parts
    for epoch in range(epochs):
        optimizer.zero_grad()
        total, parts = losses()
        if not torch.isfinite(total):
            raise RuntimeError('Non-finite training loss.')
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()
        if epoch % 100 == 0 or epoch == epochs - 1:
            history.append(dict(epoch=epoch + 1, total=float(total.detach()),
                                **{k: float(v.detach()) for k,v in parts.items()}))
    model.eval()
    with torch.no_grad():
        total, parts = losses()
        theta = torch.full_like(xi, math.radians(angle_deg))
        z = (height_scale * model(xi, theta)).numpy()
    width = p0['width'] + angle_deg / 90 * (p90['width'] - p0['width'])
    x_out = width * xi.numpy() / 2
    area = float(np.trapezoid(z, x_out))
    centroid = float(np.trapezoid(x_out*z, x_out) / max(area, 1e-12))
    peak_x = float(x_out[np.argmax(z)])
    training = dict(epochs=epochs, seed=seed, weights=weights,
                    height_scale_mm=height_scale,
                    implementation_version='v6.1_stable_centroid_moment',
                    centroid_loss_convention='mean(((M-xc_target*A)/(A_ref*w_ref))^2)',
                    width_0_mm=p0['width'], width_90_mm=p90['width'],
                    area_reference_mm2=area_ref,
                    centroid_target_mm=p0['centroid'] + math.sin(math.radians(angle_deg))*(p90['centroid']-p0['centroid']),
                    width_convention='linear measured endpoint widths; TCP-centered support',
                    target_source='preprocessed measured 0/90 endpoints only',
                    total_loss=float(total), final_losses={k: float(v) for k,v in parts.items()},
                    history=history, minimum_predicted_height_mm=float(z.min()))
    training['predicted_area_relative_error'] = (area - area_ref) / area_ref
    training['boundary_normalized_rmse'] = math.sqrt(training['final_losses']['boundary'])
    # Report failed optimization explicitly; do not tune using 45-degree data.
    if (abs(training['predicted_area_relative_error']) > 0.1
            or training['boundary_normalized_rmse'] > 0.1):
        print('WARNING: endpoint/area constraints are not well satisfied; '
              'inspect neural_training.json before interpreting the prediction.')
    return dict(angle=float(angle_deg), family_0=fit0['family'], family_90=fit90['family'],
                xi=xi.numpy(), x=x_out, z=z, width=float(width), area=area,
                max_height=float(z.max()), peak_x=peak_x, centroid=centroid,
                tcp_correction=-peak_x, left_edge=-width/2, right_edge=width/2,
                training=training, model_state=model.state_dict())


def save_training(prediction, folder):
    folder = Path(folder)
    (folder / 'neural_training.json').write_text(
        json.dumps(prediction['training'], indent=2), encoding='utf-8')
    torch.save(dict(state_dict=prediction['model_state'],
                    training=prediction['training']), folder / 'profile_network.pt')
    history = prediction['training']['history']
    with (folder / 'training_losses.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def load_validation(path, max_sections):
    """Validation failures cannot prevent prediction outputs being saved."""
    try:
        return representative(path, 45, max_sections)
    except Exception as exc:
        print(f'45-degree validation unavailable: {exc}')
        return None


def compare_prediction_to_measured(prediction, measured):
    x_measured = (
        0.5
        * float(measured["width"])
        * np.asarray(measured["xi"], dtype=float)
    )
    z_measured = np.asarray(measured["z"], dtype=float)

    x_min = max(
        float(np.min(prediction["x"])),
        float(np.min(x_measured)),
    )
    x_max = min(
        float(np.max(prediction["x"])),
        float(np.max(x_measured)),
    )

    if x_max <= x_min:
        profile_rmse = float("nan")
        profile_mae = float("nan")
    else:
        x_common = np.linspace(x_min, x_max, XI_POINTS)
        z_pred = np.interp(x_common, prediction["x"], prediction["z"])
        z_meas = np.interp(x_common, x_measured, z_measured)
        diff = z_pred - z_meas
        profile_rmse = float(np.sqrt(np.mean(diff**2)))
        profile_mae = float(np.mean(np.abs(diff)))

    return {
        "profile_rmse_mm": profile_rmse,
        "profile_mae_mm": profile_mae,
        "width_error_mm":
            float(prediction["width"] - measured["width"]),
        "area_error_mm2":
            float(prediction["area"] - measured["area"]),
        "max_height_error_mm":
            float(prediction["max_height"] - measured["max_height"]),
        "peak_error_mm":
            float(prediction["peak_x"] - measured["peak_x"]),
        "centroid_error_mm":
            float(prediction["centroid"] - measured["centroid"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--wfr", type=float, default=WFR)
    parser.add_argument("--travel-speed", type=float, default=TS)
    parser.add_argument("--predict-angle", type=float, default=PREDICT_ANGLE)
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--max-sections", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not (0.0 <= args.predict_angle <= 90.0):
        raise ValueError("--predict-angle must be between 0 and 90")

    files = find_files(
        args.data_dir,
        args.wfr,
        args.travel_speed
    )

    print("\nAvailable measured files:")
    for angle in [0, 45, 90]:
        print(f"{angle:>3}° -> {files[angle].name if angle in files else 'not available (optional validation)'}")

    print("\nMODEL CONSTRUCTION: 0° AND 90° ONLY")
    print("45° is reserved for independent validation.")

    p0 = representative(files[0], 0, args.max_sections)
    p90 = representative(files[90], 90, args.max_sections)

    selected0, fits0 = fit_and_select_endpoint(p0, 0)
    selected90, fits90 = fit_and_select_endpoint(p90, 90)

    fit0 = fits0[selected0]
    fit90 = fits90[selected90]

    # Prediction occurs BEFORE 45° is loaded.
    prediction = predict_neural_profile(
        fit0,
        fit90,
        args.predict_angle, p0, p90, epochs=args.epochs, seed=args.seed,
    )

    # Independent validation only.
    p45 = None
    if abs(args.predict_angle - 45.0) < 1e-9 and 45 in files:
        p45 = load_validation(files[45], args.max_sections)

    validation = None
    if abs(args.predict_angle - 45.0) < 1e-9 and p45 is not None:
        validation = compare_prediction_to_measured(prediction, p45)

    output_dir = (
        Path(args.output_dir)
        / f"WFR{args.wfr:g}_TS{args.travel_speed:g}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    save_training(prediction, output_dir)

    # Candidate endpoint errors.
    with (
        output_dir / "endpoint_candidate_errors.csv"
    ).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "angle_deg",
            "family",
            "rmse_mm",
            "mae_mm",
            "r2",
            "selected",
        ])
        for angle, fits, selected in [
            (0, fits0, selected0),
            (90, fits90, selected90),
        ]:
            for family in CANDIDATE_FAMILIES:
                fit = fits[family]
                writer.writerow([
                    angle,
                    family,
                    fit["rmse"],
                    fit["mae"],
                    fit["r2"],
                    family == selected,
                ])

    np.savetxt(
        output_dir / f"predicted_profile_{args.predict_angle:g}deg.csv",
        np.column_stack([prediction["x"], prediction["z"]]),
        delimiter=",",
        header="x_mm,predicted_height_mm",
        comments="",
    )

    summary = {
        "wfr": args.wfr,
        "travel_speed": args.travel_speed,
        "model_input_angles_deg": [0, 90],
        "measured_45_used_for_model": False,
        "selected_model_0deg": selected0,
        "selected_model_90deg": selected90,
        "prediction": {
            "angle_deg": prediction["angle"],
            "width_mm": prediction["width"],
            "area_mm2": prediction["area"],
            "max_height_mm": prediction["max_height"],
            "peak_x_mm": prediction["peak_x"],
            "centroid_x_mm": prediction["centroid"],
            "tcp_correction_mm": prediction["tcp_correction"],
        },
    }

    if validation is not None:
        summary["validation_45"] = validation

    (output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # PLOT 1: all candidate fits at each endpoint
    # --------------------------------------------------------
    candidate_x = []
    candidate_z = []

    for profile in (p0, p90):
        candidate_x.append(0.5 * profile["width"] * profile["xi"])
        candidate_z.append(profile["z"])

    for fits in (fits0, fits90):
        for family in CANDIDATE_FAMILIES:
            candidate_x.append(fits[family]["x"])
            candidate_z.append(fits[family]["z_fit"])

    x_abs = max(float(np.max(np.abs(a))) for a in candidate_x)
    y_max = max(float(np.max(a)) for a in candidate_z)

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5.4),
        sharex=True,
        sharey=True,
    )

    for ax, profile, angle, fits, selected in [
        (axes[0], p0, 0, fits0, selected0),
        (axes[1], p90, 90, fits90, selected90),
    ]:
        xm = 0.5 * profile["width"] * profile["xi"]
        ax.plot(
            xm,
            profile["z"],
            linewidth=2.8,
            label=f"Measured {angle}°",
        )

        for family in CANDIDATE_FAMILIES:
            fit = fits[family]
            tag = " [selected]" if family == selected else ""
            ax.plot(
                fit["x"],
                fit["z_fit"],
                linestyle="--",
                label=f"{family}: R²={fit['r2']:.4f}{tag}",
            )

        ax.set_xlim(-1.06 * x_abs, 1.06 * x_abs)
        ax.set_ylim(0.0, 1.06 * y_max)
        ax.set_aspect("equal", adjustable="box")
        ax.xaxis.set_major_locator(MultipleLocator(0.5))
        ax.yaxis.set_major_locator(MultipleLocator(0.5))
        ax.set_xlabel("Lateral position x [mm]")
        ax.set_ylabel("Bead height z [mm]")
        ax.set_title(f"Candidate fits at {angle}°")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.5)

    fig.suptitle(
        f"WFR={args.wfr:g} m/min, "
        f"Travel Speed={args.travel_speed:g} mm/min\n"
        f"Selected: 0°={selected0}, 90°={selected90}"
    )
    fig.tight_layout()
    safe_save_figure(
        fig,
        output_dir / "candidate_fits_0_90_v6.png",
        dpi=220,
    )
    plt.close(fig)

    # --------------------------------------------------------
    # PLOT 2: target-angle prediction + optional 45° validation
    # --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 6))

    x0 = 0.5 * p0["width"] * p0["xi"]
    x90 = 0.5 * p90["width"] * p90["xi"]

    ax.plot(
        x0, p0["z"],
        linewidth=2.0,
        label=f"Measured 0° ({selected0} fit selected)",
    )
    ax.plot(
        x90, p90["z"],
        linewidth=2.0,
        label=f"Measured 90° ({selected90} fit selected)",
    )

    plot_x = [x0, x90, prediction["x"]]
    plot_z = [p0["z"], p90["z"], prediction["z"]]

    if abs(args.predict_angle - 45.0) < 1e-9 and p45 is not None:
        x45 = 0.5 * p45["width"] * p45["xi"]
        ax.plot(
            x45,
            p45["z"],
            linewidth=2.2,
            label="Measured 45° (validation only)",
        )
        plot_x.append(x45)
        plot_z.append(p45["z"])

    ax.plot(
        prediction["x"],
        prediction["z"],
        linestyle="--",
        linewidth=3.0,
        label=(
            f"Predicted {args.predict_angle:g}° "
            f"[{selected0} → {selected90}]"
        ),
    )

    ax.axvline(
        0.0,
        linestyle=":",
        linewidth=1.0,
        label="Bead midpoint / assumed TCP",
    )

    plot_x_abs = max(float(np.max(np.abs(a))) for a in plot_x)
    plot_y_max = max(float(np.max(a)) for a in plot_z)

    ax.set_xlim(-1.06 * plot_x_abs, 1.06 * plot_x_abs)
    ax.set_ylim(0.0, 1.06 * plot_y_max)
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.set_xlabel("Lateral position x [mm]")
    ax.set_ylabel("Bead height z [mm]")
    ax.set_title(
        f"WFR={args.wfr:g} m/min, "
        f"Travel Speed={args.travel_speed:g} mm/min"
    )
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5)
    fig.tight_layout()

    safe_save_figure(
        fig,
        output_dir / f"prediction_{args.predict_angle:g}deg_v6.png",
        dpi=220,
    )
    plt.close(fig)

    print("\n==========================================")
    print("V6 FINAL RESULT")
    print("==========================================")
    print("Model input angles: 0° and 90° ONLY")
    print("Measured 45° used in model: NO")
    print(f"Selected 0° model:  {selected0}")
    print(f"Selected 90° model: {selected90}")
    print(f"Prediction angle: {prediction['angle']:.1f}°")
    print(f"Width: {prediction['width']:.3f} mm")
    print(f"Area: {prediction['area']:.3f} mm²")
    print(f"Max height: {prediction['max_height']:.3f} mm")
    print(f"Peak shift: {prediction['peak_x']:+.3f} mm")
    print(f"Centroid shift: {prediction['centroid']:+.3f} mm")
    print(f"TCP correction: {prediction['tcp_correction']:+.3f} mm")

    if validation is not None:
        print("\n45° INDEPENDENT VALIDATION")
        print(f"Profile RMSE: {validation['profile_rmse_mm']:.4f} mm")
        print(f"Profile MAE: {validation['profile_mae_mm']:.4f} mm")
        print(f"Width error: {validation['width_error_mm']:+.4f} mm")
        print(f"Area error: {validation['area_error_mm2']:+.4f} mm²")
        print(
            f"Max-height error: "
            f"{validation['max_height_error_mm']:+.4f} mm"
        )
        print(f"Peak error: {validation['peak_error_mm']:+.4f} mm")
        print(
            f"Centroid error: "
            f"{validation['centroid_error_mm']:+.4f} mm"
        )

    print(f"\nSaved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
