"""Data models, schema normalization, metric calculation, and CSV/JSON export."""

from __future__ import annotations

import csv
import io
import json
import math
from typing import Any, Optional


PAW_KEYS = ("fl_paw", "fr_paw", "hl_paw", "hr_paw")

KEYPOINT_ALIASES: dict[str, str] = {
    "nose": "nose",
    "snout": "nose",
    "head": "nose",
    "center": "center",
    "centroid": "center",
    "torso": "center",
    "body": "center",
    "body_center": "center",
    "mid_back": "center",
    "fl_paw": "fl_paw",
    "front_left_paw": "fl_paw",
    "left_forepaw": "fl_paw",
    "forepaw_left": "fl_paw",
    "fl": "fl_paw",
    "fr_paw": "fr_paw",
    "front_right_paw": "fr_paw",
    "right_forepaw": "fr_paw",
    "forepaw_right": "fr_paw",
    "fr": "fr_paw",
    "hl_paw": "hl_paw",
    "back_left_paw": "hl_paw",
    "hind_left_paw": "hl_paw",
    "left_hindpaw": "hl_paw",
    "hindpaw_left": "hl_paw",
    "hl": "hl_paw",
    "hr_paw": "hr_paw",
    "back_right_paw": "hr_paw",
    "hind_right_paw": "hr_paw",
    "right_hindpaw": "hr_paw",
    "hindpaw_right": "hr_paw",
    "hr": "hr_paw",
}


def to_native(obj: Any) -> Any:
    """Recursively convert NumPy/non-JSON values into clean JSON-safe Python primitives."""
    if obj is None:
        return None
    if isinstance(obj, bool):
        return bool(obj)
    if isinstance(obj, (int,)):
        return int(obj)
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return round(float(obj), 4)
    if isinstance(obj, str):
        return obj
    if hasattr(obj, "item") and callable(obj.item):
        return to_native(obj.item())
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return to_native(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_native(v) for v in obj]
    return obj


def _safe_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    if value is None:
        return default
    try:
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: Optional[int] = None) -> Optional[int]:
    if value is None:
        return default
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return default


def normalize_ladder_model(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize a calibrated ladder_model.json into a canonical dictionary with precomputed gaps."""
    if not isinstance(raw, dict):
        raise ValueError("A ladder_model.json tartalma érvénytelen JSON objektum.")

    meta = dict(raw.get("metadata") or {})
    rungs_raw = raw.get("rungs")
    if not isinstance(rungs_raw, list) or len(rungs_raw) < 2:
        raise ValueError("A létramodell legalább 2 létrafokot ('rungs') kell tartalmazzon.")

    parsed_rungs: list[dict[str, Any]] = []
    for idx, r in enumerate(rungs_raw):
        if not isinstance(r, dict):
            continue
        x_mm = _safe_float(r.get("x_mm"))
        if x_mm is None:
            continue
        parsed_rungs.append(
            {
                "id": _safe_int(r.get("id"), idx + 1),
                "x_mm": round(x_mm, 3),
                "y_start_mm": round(_safe_float(r.get("y_start_mm"), 0.0) or 0.0, 3),
                "y_end_mm": round(_safe_float(r.get("y_end_mm"), _safe_float(meta.get("width_mm") or raw.get("width_mm"), 50.0)) or 50.0, 3),
                "z_mm": round(_safe_float(r.get("z_mm"), 0.0) or 0.0, 3),
                "gap_from_prev_mm": round(_safe_float(r.get("gap_from_prev_mm"), 0.0) or 0.0, 3),
            }
        )

    parsed_rungs.sort(key=lambda r: r["x_mm"])
    if len(parsed_rungs) < 2:
        raise ValueError("Nem található elég érvényes 'x_mm' koordináta a létrafokok között.")

    width_mm = _safe_float(meta.get("width_mm") or raw.get("width_mm"), 50.0) or 50.0
    max_rung_x = max(r["x_mm"] for r in parsed_rungs)
    length_mm = _safe_float(meta.get("length_mm") or raw.get("length_mm"), max_rung_x + 10.0) or (max_rung_x + 10.0)
    start_gate = _safe_float(meta.get("start_gate_x_mm") if "start_gate_x_mm" in meta else raw.get("start_gate_x_mm"), 0.0)
    if start_gate is None:
        start_gate = 0.0
    end_gate = _safe_float(meta.get("end_gate_x_mm") if "end_gate_x_mm" in meta else raw.get("end_gate_x_mm"), length_mm)
    if end_gate is None:
        end_gate = length_mm

    for i, r in enumerate(parsed_rungs):
        if i == 0:
            r["gap_from_prev_mm"] = round(max(0.0, r["x_mm"] - start_gate), 3)
        else:
            r["gap_from_prev_mm"] = round(max(0.0, r["x_mm"] - parsed_rungs[i - 1]["x_mm"]), 3)
        if "y_end_mm" not in r or r["y_end_mm"] <= r["y_start_mm"]:
            r["y_end_mm"] = round(width_mm, 3)

    gaps: list[dict[str, Any]] = []
    for i in range(len(parsed_rungs) - 1):
        left = parsed_rungs[i]
        right = parsed_rungs[i + 1]
        x0 = left["x_mm"]
        x1 = right["x_mm"]
        gaps.append(
            {
                "index": i,
                "left_rung_id": left["id"],
                "right_rung_id": right["id"],
                "x_start_mm": round(x0, 3),
                "x_end_mm": round(x1, 3),
                "center_mm": round(0.5 * (x0 + x1), 3),
                "width_mm": round(max(0.0, x1 - x0), 3),
            }
        )

    normalized_meta = {
        "name": str(meta.get("name") or raw.get("name") or "Ladder_Model"),
        "date": str(meta.get("date") or raw.get("date") or ""),
        "length_mm": round(float(length_mm), 3),
        "width_mm": round(float(width_mm), 3),
        "start_gate_x_mm": round(float(start_gate), 3),
        "end_gate_x_mm": round(float(end_gate), 3),
        "rung_count": len(parsed_rungs),
    }

    return {
        "metadata": normalized_meta,
        "rungs": parsed_rungs,
        "gaps": gaps,
    }


def find_gap_for_x(ladder: dict[str, Any], x_mm: float) -> tuple[int, float, float]:
    """Return (gap_index, x_start_mm, x_end_mm) containing or closest to x_mm."""
    gaps = ladder.get("gaps") or []
    if not gaps:
        rungs = ladder.get("rungs") or []
        if len(rungs) >= 2:
            for i in range(len(rungs) - 1):
                if rungs[i]["x_mm"] <= x_mm <= rungs[i + 1]["x_mm"]:
                    return i, float(rungs[i]["x_mm"]), float(rungs[i + 1]["x_mm"])
            if x_mm < rungs[0]["x_mm"]:
                return 0, float(rungs[0]["x_mm"]), float(rungs[1]["x_mm"])
            return len(rungs) - 2, float(rungs[-2]["x_mm"]), float(rungs[-1]["x_mm"])
        return 0, 0.0, float(ladder.get("metadata", {}).get("length_mm", 500.0))

    for g in gaps:
        if g["x_start_mm"] <= x_mm <= g["x_end_mm"]:
            return int(g["index"]), float(g["x_start_mm"]), float(g["x_end_mm"])

    best = min(gaps, key=lambda g: abs(float(g["center_mm"]) - x_mm))
    return int(best["index"]), float(best["x_start_mm"]), float(best["x_end_mm"])


def _extract_xy(val: Any) -> Optional[list[float]]:
    if val is None:
        return None
    if isinstance(val, (list, tuple)) and len(val) >= 2:
        x = _safe_float(val[0])
        y = _safe_float(val[1])
        if x is not None and y is not None:
            return [round(x, 3), round(y, 3)]
    if isinstance(val, dict):
        x = _safe_float(val.get("x_mm") if "x_mm" in val else val.get("x"))
        y = _safe_float(val.get("y_mm") if "y_mm" in val else val.get("y"))
        if x is not None and y is not None:
            return [round(x, 3), round(y, 3)]
    return None


def _normalize_paws_and_pose(frame_raw: dict[str, Any]) -> tuple[Optional[list[float]], Optional[list[float]], dict[str, Optional[list[float]]]]:
    """Extract center, nose, and canonical 4-paw coordinates from native or YOLO/DLC schemas."""
    paws: dict[str, Optional[list[float]]] = {k: None for k in PAW_KEYS}
    center_xy: Optional[list[float]] = None
    nose_xy: Optional[list[float]] = None

    mx = _safe_float(frame_raw.get("mouse_x_mm"))
    my = _safe_float(frame_raw.get("mouse_y_mm"))
    if mx is not None and my is not None:
        center_xy = [round(mx, 3), round(my, 3)]

    nx = _safe_float(frame_raw.get("nose_x_mm"))
    ny = _safe_float(frame_raw.get("nose_y_mm"))
    if nx is not None and ny is not None:
        nose_xy = [round(nx, 3), round(ny, 3)]

    for container_key in ("paws", "keypoints", "pose", "landmarks"):
        container = frame_raw.get(container_key)
        if isinstance(container, dict):
            for k, v in container.items():
                canonical = KEYPOINT_ALIASES.get(str(k).lower().strip())
                if not canonical:
                    continue
                xy = _extract_xy(v)
                if xy is None:
                    continue
                if canonical == "center" and center_xy is None:
                    center_xy = xy
                elif canonical == "nose" and nose_xy is None:
                    nose_xy = xy
                elif canonical in paws:
                    paws[canonical] = xy

    # Also allow flat keypoint names at frame level
    for k, v in frame_raw.items():
        canonical = KEYPOINT_ALIASES.get(str(k).lower().strip())
        if canonical in paws and paws[canonical] is None:
            paws[canonical] = _extract_xy(v)
        elif canonical == "nose" and nose_xy is None:
            nose_xy = _extract_xy(v)
        elif canonical == "center" and center_xy is None:
            center_xy = _extract_xy(v)

    return center_xy, nose_xy, paws


def normalize_tracking_data(
    raw: dict[str, Any],
    ladder: Optional[dict[str, Any]] = None,
    fallback_video_info: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Normalize uploaded or computed tracking_data.json into the canonical studio schema."""
    if not isinstance(raw, dict):
        raise ValueError("A tracking_data.json tartalma érvénytelen JSON objektum.")

    v_raw = dict(raw.get("video_info") or {})
    fb = fallback_video_info or {}
    fps = _safe_float(v_raw.get("fps") or fb.get("fps"), 30.0) or 30.0
    if fps <= 0:
        fps = 30.0

    raw_frames = raw.get("frames")
    if not isinstance(raw_frames, list):
        raise ValueError("A tracking_data.json hiányolja a 'frames' listát.")

    total_frames = _safe_int(v_raw.get("total_frames") or fb.get("total_frames"), len(raw_frames)) or len(raw_frames)
    width = _safe_int(v_raw.get("width") or fb.get("width"), 1280) or 1280
    height = _safe_int(v_raw.get("height") or fb.get("height"), 720) or 720

    ladder_len = float((ladder or {}).get("metadata", {}).get("length_mm", 530.0))

    frames: list[dict[str, Any]] = []
    for idx, fr in enumerate(raw_frames):
        if not isinstance(fr, dict):
            continue
        frame_idx = _safe_int(fr.get("frame"), idx)
        if frame_idx is None:
            frame_idx = idx
        t = _safe_float(fr.get("t"), frame_idx / fps)
        center_xy, nose_xy, paws = _normalize_paws_and_pose(fr)

        fov_raw = fr.get("camera_fov_mm")
        if isinstance(fov_raw, (list, tuple)) and len(fov_raw) >= 2:
            f0 = _safe_float(fov_raw[0], 0.0)
            f1 = _safe_float(fov_raw[1], ladder_len)
            fov = [round(f0 or 0.0, 2), round(f1 if f1 is not None else ladder_len, 2)]
        else:
            fov = [0.0, round(ladder_len, 2)]

        homography = fr.get("homography")
        if isinstance(homography, list) and len(homography) == 3:
            h_clean = [[_safe_float(c, 0.0) or 0.0 for c in row] for row in homography]
        else:
            h_clean = None

        entry: dict[str, Any] = {
            "frame": int(frame_idx),
            "t": round(float(t or 0.0), 4),
            "mouse_x_mm": center_xy[0] if center_xy else None,
            "mouse_y_mm": center_xy[1] if center_xy else None,
            "nose_x_mm": nose_xy[0] if nose_xy else None,
            "nose_y_mm": nose_xy[1] if nose_xy else None,
            "speed_cm_s": _safe_float(fr.get("speed_cm_s")),
            "paws": paws,
            "camera_fov_mm": fov,
        }
        if h_clean is not None:
            entry["homography"] = h_clean
        frames.append(entry)

    frames.sort(key=lambda f: f["frame"])

    # Fill missing instantaneous speed_cm_s from mouse_x_mm trajectory
    missing_speed = any(f["speed_cm_s"] is None and f["mouse_x_mm"] is not None for f in frames)
    if missing_speed and len(frames) >= 2:
        for i, f in enumerate(frames):
            if f["speed_cm_s"] is not None:
                continue
            prev_f = frames[max(0, i - 1)]
            next_f = frames[min(len(frames) - 1, i + 1)]
            dt = max(1e-6, next_f["t"] - prev_f["t"])
            if prev_f["mouse_x_mm"] is not None and next_f["mouse_x_mm"] is not None and next_f["frame"] != prev_f["frame"]:
                dx_mm = abs(next_f["mouse_x_mm"] - prev_f["mouse_x_mm"])
                dy_mm = abs((next_f["mouse_y_mm"] or 0.0) - (prev_f["mouse_y_mm"] or 0.0))
                dist_cm = math.hypot(dx_mm, dy_mm) / 10.0
                f["speed_cm_s"] = round(dist_cm / dt, 2)
            else:
                f["speed_cm_s"] = 0.0

    # Normalize slips
    raw_slips = raw.get("slips") or []
    slips: list[dict[str, Any]] = []
    for idx, sl in enumerate(raw_slips):
        if not isinstance(sl, dict):
            continue
        s_frame = _safe_int(sl.get("frame"), 0) or 0
        s_t = _safe_float(sl.get("t") if "t" in sl else sl.get("time_s"), s_frame / fps)
        s_x = _safe_float(sl.get("x_mm"))
        if s_x is None:
            matching = next((f for f in frames if f["frame"] == s_frame), None)
            s_x = matching["mouse_x_mm"] if matching and matching["mouse_x_mm"] is not None else 0.0
        gap_idx = _safe_int(sl.get("gap_index") if "gap_index" in sl else sl.get("rung_gap_index"))
        if gap_idx is None and ladder is not None:
            gap_idx, _, _ = find_gap_for_x(ladder, float(s_x))
        elif gap_idx is None:
            gap_idx = 0

        status = str(sl.get("status") or "auto").lower().strip()
        if status not in {"auto", "confirmed", "manual"}:
            status = "auto"

        slips.append(
            {
                "id": str(sl.get("id") or f"s{idx + 1}"),
                "frame": int(s_frame),
                "t": round(float(s_t or 0.0), 4),
                "time_s": round(float(s_t or 0.0), 4),
                "x_mm": round(float(s_x), 2),
                "gap_index": int(gap_idx),
                "rung_gap_index": int(gap_idx),
                "limb": str(sl.get("limb") or "paw"),
                "confidence": round(float(_safe_float(sl.get("confidence"), 1.0 if status == "manual" else 0.75) or 0.75), 3),
                "status": status,
                "note": str(sl.get("note") or ""),
            }
        )

    slips.sort(key=lambda s: (s["frame"], s["x_mm"]))

    normalized = {
        "video_info": {
            "fps": round(float(fps), 4),
            "total_frames": int(max(total_frames, len(frames))),
            "width": int(width),
            "height": int(height),
        },
        "metrics": dict(raw.get("metrics") or {}),
        "camera_mode": str(raw.get("camera_mode") or "external"),
        "detector_type": str(raw.get("detector_type") or "external"),
        "frames": frames,
        "slips": slips,
    }

    if ladder is not None:
        normalized = recompute_metrics(normalized, ladder, preserve_explicit_gates=True)

    return to_native(normalized)


def _measured_span(frames: list[dict[str, Any]], ladder: dict[str, Any]) -> tuple[float, float, bool, bool]:
    """Start / goal line actually used for timing: the gates, clipped to what the camera sees.

    A static camera often shows only part of the ladder (1st-round side view: -20..291 mm of a 530 mm
    ladder), so the goal gate is never crossed in the image. Then the visible end (15 mm inside the
    frame edge) is used and flagged.
    """
    meta = ladder.get("metadata") or {}
    start_x = float(meta.get("start_gate_x_mm", 0.0))
    end_x = float(meta.get("end_gate_x_mm", meta.get("length_mm", 530.0)))
    lo_gate, hi_gate = min(start_x, end_x), max(start_x, end_x)
    fovs = [f.get("camera_fov_mm") for f in frames if isinstance(f.get("camera_fov_mm"), (list, tuple))]
    if not fovs:
        return lo_gate, hi_gate, True, True
    fov_lo = min(float(v[0]) for v in fovs)
    fov_hi = max(float(v[1]) for v in fovs)
    lo_vis = lo_gate >= fov_lo + 5.0
    hi_vis = hi_gate <= fov_hi - 5.0
    lo = lo_gate if lo_vis else fov_lo + 15.0
    hi = hi_gate if hi_vis else fov_hi - 15.0
    if hi - lo < 50.0:
        return lo_gate, hi_gate, lo_vis, hi_vis
    return lo, hi, lo_vis, hi_vis


def detect_runs(frames: list[dict[str, Any]], ladder: dict[str, Any], fps: float) -> list[dict[str, Any]]:
    """Split a recording into ladder crossings (a session usually holds several runs).

    A run starts when the body leaves the start zone for good (after the nose, else the body centre,
    crossed the start line) and ends at the first frame the nose reaches the goal line. Gaps in tracking up
    to 0.5 s are bridged; longer gaps (mouse carried back to the start) break the run.
    """
    meta = ladder.get("metadata") or {}
    start_x = float(meta.get("start_gate_x_mm", 0.0))
    end_x = float(meta.get("end_gate_x_mm", meta.get("length_mm", 530.0)))
    sign = 1.0 if end_x >= start_x else -1.0
    lo, hi, lo_vis, hi_vis = _measured_span(frames, ladder)
    a_line, b_line = (lo, hi) if sign > 0 else (hi, lo)

    pts: list[tuple[int, float]] = []
    for f in frames:
        x = f.get("nose_x_mm") if f.get("nose_x_mm") is not None else f.get("mouse_x_mm")
        if x is not None:
            pts.append((int(f["frame"]), float(x) * sign))
    if len(pts) < 2:
        return []
    a_s, b_s = a_line * sign, b_line * sign
    max_gap = max(2, int(round(0.5 * fps)))

    # A crossing must hold: the next 3 samples stay on the far side (a one-frame jump of the track
    # onto a shadow / reflection is not a crossing).
    xs_only = [p[1] for p in pts]

    def _holds(k: int, line: float) -> bool:
        nxt = xs_only[k:k + 3]
        return len(nxt) >= 2 and all(v >= line for v in nxt)

    # When a tracked stretch already begins just past the start line (the video starts with the nose
    # out of the start box, or the track is picked up late), the run starts when the mouse sets off:
    # the first frame it is >= 20 mm ahead of where the stretch began.
    depart_mm = 20.0
    near_start = a_s + 60.0  # only a stretch picked up near the start box can start a run this way
    runs: list[dict[str, Any]] = []
    last_start: Optional[int] = None
    origin: Optional[float] = pts[0][1] if a_s <= pts[0][1] < near_start else None
    prev_f, prev_x = pts[0]
    for k in range(1, len(pts)):
        fr, x = pts[k]
        if fr - prev_f > max_gap:
            last_start = None  # tracking lost / mouse carried back: no run spans this
            origin = x if a_s <= x < near_start else None
        elif prev_x < a_s <= x and _holds(k, a_s):
            last_start = fr
            origin = None
        elif last_start is None and origin is not None and x >= origin + depart_mm and _holds(k, origin + depart_mm):
            last_start = fr
            origin = None
        elif last_start is not None and prev_x < b_s <= x and _holds(k, b_s):
            runs.append({"start_frame": int(last_start), "end_frame": int(fr)})
            last_start = None
            origin = None
        elif x < a_s and k + 1 < len(pts) and xs_only[k + 1] < a_s:
            last_start = None
            origin = None
        prev_f, prev_x = fr, x

    # A mouse often waits with its nose out of the start box for many seconds before setting off. The
    # crossing is timed from when the body leaves the start zone for good (body centre > start line +
    # 40 mm, i.e. the whole mouse is on the rungs), not from the first time the nose pokes out.
    body = {int(f["frame"]): float(f["mouse_x_mm"]) * sign for f in frames if f.get("mouse_x_mm") is not None}
    zone = a_s + 40.0
    for r in runs:
        last_in = None
        for fr in range(r["start_frame"], r["end_frame"] + 1):
            bx = body.get(fr)
            if bx is not None and bx < zone:
                last_in = fr
        if last_in is not None and last_in + 1 < r["end_frame"]:
            r["start_frame"] = int(last_in + 1)

    for i, r in enumerate(runs):
        dur = max(1e-6, (r["end_frame"] - r["start_frame"]) / fps)
        r["index"] = i + 1
        r["time_s"] = round(dur, 4)
        r["start_line_mm"] = round(a_line, 2)
        r["goal_line_mm"] = round(b_line, 2)
        r["distance_mm"] = round(abs(b_line - a_line), 2)
        r["avg_speed_cm_s"] = round(abs(b_line - a_line) / 10.0 / dur, 2)
        r["start_gate_visible"] = bool(lo_vis if sign > 0 else hi_vis)
        r["goal_gate_visible"] = bool(hi_vis if sign > 0 else lo_vis)
    return runs


def detect_gate_frames(frames: list[dict[str, Any]], ladder: dict[str, Any]) -> tuple[int, int]:
    """Estimate Start and End gate crossing frames from mouse_x_mm or nose_x_mm."""
    if not frames:
        return 0, 0

    meta = ladder.get("metadata") or {}
    start_x = float(meta.get("start_gate_x_mm", 0.0))
    end_x = float(meta.get("end_gate_x_mm", meta.get("length_mm", 530.0)))

    valid = []
    for f in frames:
        x = f.get("nose_x_mm") if f.get("nose_x_mm") is not None else f.get("mouse_x_mm")
        if x is not None:
            valid.append((int(f["frame"]), float(x)))

    if not valid:
        return int(frames[0]["frame"]), int(frames[-1]["frame"])

    # Determine direction (normally left->right from start_gate toward end_gate)
    going_right = end_x >= start_x
    start_frame = valid[0][0]
    for fr, x in valid:
        if (x >= start_x if going_right else x <= start_x):
            start_frame = fr
            break

    end_frame = valid[-1][0]
    for fr, x in valid:
        if fr < start_frame:
            continue
        if (x >= end_x if going_right else x <= end_x):
            end_frame = fr
            break

    if end_frame < start_frame:
        end_frame = start_frame

    return int(start_frame), int(end_frame)


def recompute_metrics(
    tracking_data: dict[str, Any],
    ladder: dict[str, Any],
    preserve_explicit_gates: bool = True,
) -> dict[str, Any]:
    """Recompute traversal_time_s, avg/max speed, and slip_count for the given gates and slips."""
    frames = tracking_data.get("frames") or []
    slips = tracking_data.get("slips") or []
    v_info = tracking_data.get("video_info") or {}
    fps = float(v_info.get("fps") or 30.0) or 30.0

    existing_metrics = tracking_data.get("metrics") or {}
    runs = detect_runs(frames, ladder, fps)
    if runs:
        auto_start, auto_end = runs[0]["start_frame"], runs[0]["end_frame"]
    else:
        auto_start, auto_end = detect_gate_frames(frames, ladder)

    if preserve_explicit_gates and existing_metrics.get("start_frame") is not None:
        start_frame = int(existing_metrics["start_frame"])
    else:
        start_frame = auto_start

    if preserve_explicit_gates and existing_metrics.get("end_frame") is not None:
        end_frame = int(existing_metrics["end_frame"])
    else:
        end_frame = auto_end

    max_frame_idx = int(frames[-1]["frame"]) if frames else max(0, int(v_info.get("total_frames", 1)) - 1)
    start_frame = max(0, min(start_frame, max_frame_idx))
    end_frame = max(start_frame, min(end_frame, max_frame_idx))

    traversal_time_s = max(0.0, (end_frame - start_frame) / fps)

    speeds_in_run = [
        float(f["speed_cm_s"])
        for f in frames
        if start_frame <= int(f["frame"]) <= end_frame and f.get("speed_cm_s") is not None
    ]
    if not speeds_in_run:
        speeds_in_run = [float(f["speed_cm_s"]) for f in frames if f.get("speed_cm_s") is not None]

    # Prefer physical distance / traversal_time when gates span the ladder, fallback to mean instantaneous
    meta = ladder.get("metadata") or {}
    gate_span_cm = abs(float(meta.get("end_gate_x_mm", 530.0)) - float(meta.get("start_gate_x_mm", 0.0))) / 10.0
    if traversal_time_s > 0.05 and speeds_in_run:
        start_pos = next((f.get("mouse_x_mm") for f in frames if int(f["frame"]) == start_frame and f.get("mouse_x_mm") is not None), None)
        end_pos = next((f.get("mouse_x_mm") for f in frames if int(f["frame"]) == end_frame and f.get("mouse_x_mm") is not None), None)
        if start_pos is not None and end_pos is not None and abs(end_pos - start_pos) > 5.0:
            avg_speed_cm_s = (abs(float(end_pos) - float(start_pos)) / 10.0) / traversal_time_s
        elif gate_span_cm > 0:
            avg_speed_cm_s = sum(speeds_in_run) / len(speeds_in_run)
        else:
            avg_speed_cm_s = 0.0
    elif speeds_in_run:
        avg_speed_cm_s = sum(speeds_in_run) / len(speeds_in_run)
    else:
        avg_speed_cm_s = 0.0

    max_speed_cm_s = max(speeds_in_run) if speeds_in_run else 0.0
    run_match = next((r for r in runs if r["start_frame"] == start_frame and r["end_frame"] == end_frame), None)
    if run_match is not None:
        avg_speed_cm_s = float(run_match["avg_speed_cm_s"])

    # Sync slip gap_index & timestamps
    for idx, sl in enumerate(slips):
        s_frame = int(sl.get("frame", 0))
        sl["t"] = round(s_frame / fps, 4)
        sl["time_s"] = sl["t"]
        x_mm = float(sl.get("x_mm", 0.0))
        gap_idx, _, _ = find_gap_for_x(ladder, x_mm)
        if "gap_index" not in sl or sl["gap_index"] is None:
            sl["gap_index"] = gap_idx
        sl["rung_gap_index"] = int(sl["gap_index"])
        if not sl.get("id"):
            sl["id"] = f"s{idx + 1}"

    slips.sort(key=lambda s: (int(s["frame"]), float(s["x_mm"])))

    for r in runs:
        in_run = [sl for sl in slips if r["start_frame"] <= int(sl.get("frame", -1)) <= r["end_frame"]]
        r["slip_count"] = len(in_run)
    active_run = next(
        (r["index"] for r in runs if r["start_frame"] == start_frame and r["end_frame"] == end_frame), None
    )
    lo, hi, lo_vis, hi_vis = _measured_span(frames, ladder)

    tracking_data["metrics"] = {
        "runs": runs,
        "run_count": len(runs),
        "active_run": active_run,
        "measured_span_mm": [round(lo, 2), round(hi, 2)],
        "goal_gate_visible": bool(hi_vis),
        "start_frame": int(start_frame),
        "end_frame": int(end_frame),
        "traversal_time_s": round(float(traversal_time_s), 4),
        "avg_speed_cm_s": round(float(avg_speed_cm_s), 2),
        "max_speed_cm_s": round(float(max_speed_cm_s), 2),
        "slip_count": len(slips),
        "confirmed_slips": sum(1 for s in slips if s.get("status") == "confirmed"),
        "manual_slips": sum(1 for s in slips if s.get("status") == "manual"),
        "auto_slips": sum(1 for s in slips if s.get("status") == "auto"),
    }
    return to_native(tracking_data)


def export_results_csv(tracking_data: dict[str, Any], ladder: dict[str, Any]) -> bytes:
    """Export validated metrics, slip events, and frame telemetry as UTF-8 BOM CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")

    meta = ladder.get("metadata") or {}
    metrics = tracking_data.get("metrics") or {}
    v_info = tracking_data.get("video_info") or {}
    fps = float(v_info.get("fps") or 30.0) or 30.0
    start_frame = int(metrics.get("start_frame") or 0)
    start_t = start_frame / fps

    writer.writerow(["# Ladder Telemetry & Replay Studio - Validalt Meresi Osszesito"])
    writer.writerow(["Ladder_Name", meta.get("name", "Ladder_Model")])
    writer.writerow(["Length_mm", meta.get("length_mm", "")])
    writer.writerow(["Width_mm", meta.get("width_mm", "")])
    writer.writerow(["FPS", v_info.get("fps", "")])
    writer.writerow(["Start_Gate_Frame", metrics.get("start_frame", 0)])
    writer.writerow(["End_Gate_Frame", metrics.get("end_frame", 0)])
    writer.writerow(["Traversal_Time_s", metrics.get("traversal_time_s", 0.0)])
    writer.writerow(["Avg_Speed_cm_s", metrics.get("avg_speed_cm_s", 0.0)])
    writer.writerow(["Max_Speed_cm_s", metrics.get("max_speed_cm_s", 0.0)])
    writer.writerow(["Total_Slips", metrics.get("slip_count", 0)])
    writer.writerow(["Confirmed_Slips", metrics.get("confirmed_slips", 0)])
    writer.writerow(["Manual_Slips", metrics.get("manual_slips", 0)])
    writer.writerow(["Auto_Slips", metrics.get("auto_slips", 0)])
    span = metrics.get("measured_span_mm") or ["", ""]
    writer.writerow(["Measured_Span_mm", span[0], span[1]])
    writer.writerow(["Goal_Gate_Visible", "igen" if metrics.get("goal_gate_visible", True) else "nem (a látható szakasz végéig mérve)"])
    writer.writerow([])

    writer.writerow(["# Futasok (Runs)"])
    writer.writerow(["run", "start_frame", "end_frame", "start_time_s", "end_time_s", "time_s", "distance_mm", "avg_speed_cm_s", "slips", "goal_gate_visible"])
    for r in metrics.get("runs") or []:
        writer.writerow(
            [
                r.get("index", ""),
                r.get("start_frame", ""),
                r.get("end_frame", ""),
                f"{int(r.get('start_frame', 0)) / fps:.4f}",
                f"{int(r.get('end_frame', 0)) / fps:.4f}",
                r.get("time_s", ""),
                r.get("distance_mm", ""),
                r.get("avg_speed_cm_s", ""),
                r.get("slip_count", ""),
                "igen" if r.get("goal_gate_visible", True) else "nem",
            ]
        )
    writer.writerow([])

    writer.writerow(["# Felrelepesek (Slips)"])
    writer.writerow(["id", "frame", "time_s", "rel_time_s", "x_mm", "gap_index", "limb", "confidence", "status", "note"])
    for sl in tracking_data.get("slips") or []:
        t_val = float(sl.get("t", sl.get("time_s", 0.0)))
        writer.writerow(
            [
                sl.get("id", ""),
                sl.get("frame", ""),
                f"{t_val:.4f}",
                f"{t_val - start_t:.4f}",
                sl.get("x_mm", ""),
                sl.get("gap_index", ""),
                sl.get("limb", ""),
                sl.get("confidence", ""),
                sl.get("status", ""),
                sl.get("note", ""),
            ]
        )
    writer.writerow([])

    writer.writerow(["# Kepkocka Telemetria (Frame Telemetry)"])
    writer.writerow(["frame", "time_s", "rel_time_s", "mouse_x_mm", "mouse_y_mm", "nose_x_mm", "nose_y_mm", "speed_cm_s", "fov_min_mm", "fov_max_mm"])
    for fr in tracking_data.get("frames") or []:
        t_val = float(fr.get("t", 0.0))
        fov = fr.get("camera_fov_mm") or [None, None]
        writer.writerow(
            [
                fr.get("frame", ""),
                f"{t_val:.4f}",
                f"{t_val - start_t:.4f}",
                fr.get("mouse_x_mm", ""),
                fr.get("mouse_y_mm", ""),
                fr.get("nose_x_mm", ""),
                fr.get("nose_y_mm", ""),
                fr.get("speed_cm_s", ""),
                fov[0] if len(fov) > 0 else "",
                fov[1] if len(fov) > 1 else "",
            ]
        )

    return ("\ufeff" + buf.getvalue()).encode("utf-8")


def export_results_json(tracking_data: dict[str, Any], ladder: dict[str, Any]) -> bytes:
    """Export combined ladder metadata and validated tracking_data as formatted JSON."""
    payload = {
        "ladder_metadata": ladder.get("metadata") or {},
        **tracking_data,
    }
    return json.dumps(to_native(payload), indent=2, ensure_ascii=False).encode("utf-8")
