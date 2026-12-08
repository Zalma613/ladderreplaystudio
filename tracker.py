"""Modular video tracking, camera homography registration, and mouse/pose detection.

Architecture:
- `BaseMouseDetector`: abstract detector interface returning ladder-space mouse + paw positions.
- `OpenCVMouseDetector`: built-in rung-masked foreground/contour tracker + rectified gap protrusion extractor.
- `ExternalPoseDetector`: drop-in adapter prepared for YOLO-pose / DeepLabCut keypoint models
  (`nose`, `center`, `fl_paw`, `fr_paw`, `hl_paw`, `hr_paw`).
- `CameraTracker`: supports `static`, `moving_aruco`, and `moving_markerless` (LK optical flow +
  rung-profile drift correction against `ladder_model.json`).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
from scipy.signal import savgol_filter

from models import PAW_KEYS, detect_runs, recompute_metrics, to_native
from slip_detector import ModelBasedSlipDetector
from video_utils import FFmpegVideoWriter


ProgressCB = Optional[Callable[[float, str], None]]

ARUCO_DICTIONARIES: OrderedDict[str, int] = OrderedDict(
    [
        ("DICT_4X4_50", cv2.aruco.DICT_4X4_50),
        ("DICT_4X4_100", cv2.aruco.DICT_4X4_100),
        ("DICT_5X5_100", cv2.aruco.DICT_5X5_100),
        ("DICT_6X6_250", cv2.aruco.DICT_6X6_250),
        ("DICT_APRILTAG_36h11", cv2.aruco.DICT_APRILTAG_36h11),
    ]
)


def project_points(H: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    """Apply 3x3 homography to Nx2 points."""
    pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(pts, H)
    return out.reshape(-1, 2)


def build_homography(src_xy: list[list[float]], dst_xy: list[list[float]]) -> np.ndarray:
    """Compute a 3x3 homography from >=4 point correspondences."""
    src = np.asarray(src_xy, dtype=np.float64)
    dst = np.asarray(dst_xy, dtype=np.float64)
    if src.shape[0] < 4 or dst.shape[0] < 4:
        raise ValueError("Legalább 4 referenciapont szükséges a homográfia számításhoz.")
    H, _ = cv2.findHomography(src, dst, method=0)
    if H is None or not np.all(np.isfinite(H)):
        raise ValueError("Nem sikerült érvényes homográfia mátrixot számolni a megadott pontokból.")
    return H


def compute_camera_fov_mm(H_px_to_ladder: np.ndarray, width: int, height: int, ladder: dict[str, Any]) -> list[float]:
    """Project the visible frame borders onto ladder X_mm coordinates."""
    length_mm = float((ladder.get("metadata") or {}).get("length_mm", 530.0))
    probe_pts = np.array(
        [
            [0.0, height * 0.5],
            [float(width), height * 0.5],
            [0.0, height * 0.25],
            [float(width), height * 0.25],
            [0.0, height * 0.75],
            [float(width), height * 0.75],
        ],
        dtype=np.float64,
    )
    mm_pts = project_points(H_px_to_ladder, probe_pts)
    left_x = float(np.median(mm_pts[[0, 2, 4], 0]))
    right_x = float(np.median(mm_pts[[1, 3, 5], 0]))
    x_min = max(-20.0, min(left_x, right_x))
    x_max = min(length_mm + 20.0, max(left_x, right_x))
    if x_max <= x_min:
        return [0.0, round(length_mm, 2)]
    return [round(x_min, 2), round(x_max, 2)]


def detect_aruco_in_frame(frame_bgr: np.ndarray, dictionary_name: str = "AUTO") -> dict[str, Any]:
    """Detect ArUco markers in a single BGR frame using OpenCV 5.0 ArucoDetector."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

    dict_names = list(ARUCO_DICTIONARIES.keys()) if dictionary_name == "AUTO" else [dictionary_name]
    best_dict = dict_names[0]
    best_markers: list[dict[str, Any]] = []

    for d_name in dict_names:
        if d_name not in ARUCO_DICTIONARIES:
            continue
        dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICTIONARIES[d_name])
        detector = cv2.aruco.ArucoDetector(dictionary, params)
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is not None and len(ids) > len(best_markers):
            best_dict = d_name
            best_markers = []
            for c, m_id in zip(corners, ids.flatten(), strict=True):
                pts = c.reshape(4, 2)
                cx, cy = pts.mean(axis=0)
                best_markers.append(
                    {
                        "id": int(m_id),
                        "corners": [[round(float(x), 2), round(float(y), 2)] for x, y in pts],
                        "center": [round(float(cx), 2), round(float(cy), 2)],
                    }
                )
            if dictionary_name != "AUTO":
                break

    best_markers.sort(key=lambda m: m["id"])
    return {
        "dictionary": best_dict,
        "count": len(best_markers),
        "markers": best_markers,
    }


@dataclass
class MouseDetection:
    """Unified output of any mouse detector for a single frame in ladder mm coordinates."""

    mouse_x_mm: Optional[float] = None
    mouse_y_mm: Optional[float] = None
    nose_x_mm: Optional[float] = None
    nose_y_mm: Optional[float] = None
    paws: dict[str, Optional[list[float]]] = field(default_factory=lambda: {k: None for k in PAW_KEYS})
    bbox_px: Optional[list[int]] = None
    mask_px: Optional[np.ndarray] = None
    gap_evidence: list[dict[str, Any]] = field(default_factory=list)


class BaseMouseDetector(ABC):
    """Abstract base class so OpenCV tracking can be swapped cleanly for YOLO-pose / DLC."""

    detector_name: str = "base"

    def prepare(self, video_path: Path, ladder: dict[str, Any], camera_mode: str) -> None:  # noqa: B027
        """Optional pre-pass (e.g., background model estimation or neural network warmup)."""

    @abstractmethod
    def detect(
        self,
        frame_bgr: np.ndarray,
        H_ladder_to_px: np.ndarray,
        H_px_to_ladder: np.ndarray,
        ladder: dict[str, Any],
        frame_idx: int,
    ) -> MouseDetection:
        """Detect mouse body, optional keypoints, and rung-gap slip evidence for one frame."""


class OpenCVMouseDetector(BaseMouseDetector):
    """Modular OpenCV contour/background mouse detector with rung masking and gap protrusion extraction."""

    detector_name = "opencv_contour"

    def __init__(self) -> None:
        self._bg_gray: Optional[np.ndarray] = None
        self._bg_is_bright: Optional[bool] = None
        self._last_pos_mm: Optional[tuple[float, float]] = None
        self._last_dir_x: float = 1.0
        self._goal_dir: float = 1.0
        self._dx_hist: list[float] = []
        self._lost_frames: int = 0
        self._camera_mode: str = "static"

    def prepare(self, video_path: Path, ladder: dict[str, Any], camera_mode: str) -> None:
        self._camera_mode = camera_mode
        self._last_pos_mm = None
        self._dx_hist = []
        self._lost_frames = 0
        meta = ladder.get("metadata") or {}
        start_x = float(meta.get("start_gate_x_mm", 0.0))
        end_x = float(meta.get("end_gate_x_mm", meta.get("length_mm", 530.0)))
        self._goal_dir = 1.0 if end_x >= start_x else -1.0
        self._last_dir_x = self._goal_dir
        if camera_mode != "static":
            self._bg_gray = None
            return

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sample_count = min(48, max(6, total))
        indices = np.linspace(0, max(0, total - 1), sample_count, dtype=int) if total > 0 else np.arange(15)
        samples: list[np.ndarray] = []
        for idx in np.unique(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, fr = cap.read()
            if ok and fr is not None:
                samples.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
        cap.release()
        if len(samples) >= 3:
            stack = np.stack(samples, axis=0)
            med = np.median(stack, axis=0)
            # The mouse often sits at the same place for a long time (goal end, grooming), so the plain
            # temporal median keeps a dark "ghost" of it; the static background is the brighter
            # (light wall) or darker (dark wall) tail of the per-pixel distribution.
            if float(np.median(med)) >= 110.0:
                self._bg_gray = np.percentile(stack, 85, axis=0).astype(np.uint8)
            else:
                self._bg_gray = np.percentile(stack, 15, axis=0).astype(np.uint8)

    def _build_ladder_roi_and_rung_mask(
        self,
        shape: tuple[int, int],
        H_ladder_to_px: np.ndarray,
        ladder: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build pixel masks for (1) ladder tracking corridor and (2) known rungs to ignore."""
        h, w = shape
        meta = ladder.get("metadata") or {}
        length_mm = float(meta.get("length_mm", 530.0))
        width_mm = float(meta.get("width_mm", 50.0))

        # Generous corridor covering mouse body above/on ladder + paw slips below rungs
        corridor_mm = np.array(
            [
                [-15.0, -width_mm * 0.9],
                [length_mm + 15.0, -width_mm * 0.9],
                [length_mm + 15.0, width_mm * 1.9],
                [-15.0, width_mm * 1.9],
            ],
            dtype=np.float64,
        )
        corridor_px = np.round(project_points(H_ladder_to_px, corridor_mm)).astype(np.int32)
        roi_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(roi_mask, [corridor_px], 255)

        rung_mask = np.zeros((h, w), dtype=np.uint8)
        for r in ladder.get("rungs") or []:
            rx = float(r["x_mm"])
            y0 = float(r.get("y_start_mm", 0.0))
            y1 = float(r.get("y_end_mm", width_mm))
            pts = project_points(H_ladder_to_px, np.array([[rx, y0], [rx, y1]], dtype=np.float64))
            p0 = tuple(np.round(pts[0]).astype(int))
            p1 = tuple(np.round(pts[1]).astype(int))
            if (-100 <= p0[0] <= w + 100 or -100 <= p1[0] <= w + 100):
                cv2.line(rung_mask, p0, p1, 255, thickness=3)

        return roi_mask, rung_mask

    def detect(
        self,
        frame_bgr: np.ndarray,
        H_ladder_to_px: np.ndarray,
        H_px_to_ladder: np.ndarray,
        ladder: dict[str, Any],
        frame_idx: int,
    ) -> MouseDetection:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        roi_mask, rung_mask = self._build_ladder_roi_and_rung_mask((h, w), H_ladder_to_px, ladder)

        if self._bg_gray is not None and self._bg_gray.shape == gray.shape:
            diff = cv2.absdiff(gray, self._bg_gray)
            _, fg = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
        else:
            # Moving camera / backgroundless adaptive foreground segmentation
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            roi_vals = blur[roi_mask > 0]
            if len(roi_vals) < 100:
                return MouseDetection()
            med_val = float(np.median(roi_vals))
            p10 = float(np.percentile(roi_vals, 10))
            p90 = float(np.percentile(roi_vals, 90))
            # Support both dark mice on light background and light mice on dark background
            if self._bg_is_bright is None:
                self._bg_is_bright = (med_val - p10) >= (p90 - med_val)
            if self._bg_is_bright:
                thresh_val = max(12.0, med_val - max(28.0, 0.55 * (med_val - p10)))
                fg = np.where(blur < thresh_val, 255, 0).astype(np.uint8)
            else:
                thresh_val = min(245.0, med_val + max(28.0, 0.55 * (p90 - med_val)))
                fg = np.where(blur > thresh_val, 255, 0).astype(np.uint8)

        fg = cv2.bitwise_and(fg, roi_mask)
        # Mask out stationary rungs so thin rungs don't bridge or pollute silhouette
        if self._bg_gray is None:
            fg = cv2.bitwise_and(fg, cv2.bitwise_not(rung_mask))

        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel_open, iterations=1)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel_close, iterations=2)

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return MouseDetection()

        # Estimate expected mouse area in pixels from the local ladder mm scale
        my_ref = self._last_pos_mm[0] if self._last_pos_mm is not None else 0.5 * float((ladder.get("metadata") or {}).get("length_mm", 530.0))
        probe = project_points(H_ladder_to_px, np.array([[my_ref, 0.0], [my_ref + 10.0, 0.0]]))
        px_per_mm = max(0.5, float(np.linalg.norm(probe[1] - probe[0])) / 10.0)
        # a mouse seen from the side is >1000 mm^2; 400 mm^2 rejects specks, reflections and tape edges
        # (after the mouse left the frame, its reflection on the plexiglass was tracked as the mouse)
        min_area = max(35.0, (px_per_mm ** 2) * 400.0)

        best_cnt = None
        best_score = -1e9
        best_mm = None

        # ...and nothing far larger than a mouse (a person's shadow / reflection on the plexiglass
        # behind the ladder was taken for the mouse once it had left the frame)
        max_area = (px_per_mm ** 2) * 5000.0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            m = cv2.moments(cnt)
            if m["m00"] <= 0:
                continue
            cx_px = m["m10"] / m["m00"]
            cy_px = m["m01"] / m["m00"]
            mm_pt = project_points(H_px_to_ladder, np.array([[cx_px, cy_px]]))[0]
            mx_mm, my_mm = float(mm_pt[0]), float(mm_pt[1])

            # Continuity first: once the mouse is being followed, the nearest plausible blob wins and a
            # blob far away (shadow, hand, reflection) can only take over after the track was lost.
            score = math.sqrt(area / (px_per_mm ** 2))
            if self._last_pos_mm is not None:
                dist = math.hypot(mx_mm - self._last_pos_mm[0], my_mm - self._last_pos_mm[1])
                if dist > 80.0 and self._lost_frames < 15:
                    continue
                score -= dist * 2.0
            if score > best_score:
                best_score = score
                best_cnt = cnt
                best_mm = (mx_mm, my_mm)

        if best_cnt is None or best_mm is None:
            self._lost_frames += 1
            if self._lost_frames >= 15:
                self._last_pos_mm = None
            return MouseDetection()
        self._lost_frames = 0

        mx_mm, my_mm = best_mm
        if self._last_pos_mm is not None:
            dx = mx_mm - self._last_pos_mm[0]
            self._dx_hist.append(dx)
            if len(self._dx_hist) > 60:
                self._dx_hist.pop(0)
            # Heading: the mouse walks toward the goal; the head points backward only when it
            # clearly walks back (> 30 mm over the last ~1-2 s), not on every small drift.
            net = float(sum(self._dx_hist))
            if net * self._goal_dir < -30.0:
                self._last_dir_x = -self._goal_dir
            elif net * self._goal_dir > 5.0:
                self._last_dir_x = self._goal_dir
        self._last_pos_mm = (mx_mm, my_mm)

        x_b, y_b, w_b, h_b = cv2.boundingRect(best_cnt)
        cnt_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(cnt_mask, [best_cnt], -1, 255, thickness=-1)

        # Project contour points to ladder mm space to derive nose + coarse limb extrema + gap protrusion
        pts_px = best_cnt.reshape(-1, 2).astype(np.float64)
        pts_mm = project_points(H_px_to_ladder, pts_px)
        if self._last_dir_x >= 0:
            nose_idx = int(np.argmax(pts_mm[:, 0]))
        else:
            nose_idx = int(np.argmin(pts_mm[:, 0]))
        nose_x_mm = float(pts_mm[nose_idx, 0])
        nose_y_mm = float(pts_mm[nose_idx, 1])

        paws = self._estimate_coarse_paws(pts_mm, mx_mm, my_mm, self._last_dir_x)
        fov_mm = compute_camera_fov_mm(H_px_to_ladder, w, h, ladder)
        gap_evidence = self._extract_gap_evidence(cnt_mask, H_ladder_to_px, ladder, mx_mm, frame_idx, fov_mm)

        return MouseDetection(
            mouse_x_mm=round(mx_mm, 3),
            mouse_y_mm=round(my_mm, 3),
            nose_x_mm=round(nose_x_mm, 3),
            nose_y_mm=round(nose_y_mm, 3),
            paws=paws,
            bbox_px=[int(x_b), int(y_b), int(w_b), int(h_b)],
            mask_px=cnt_mask,
            gap_evidence=gap_evidence,
        )

    def _estimate_coarse_paws(
        self,
        pts_mm: np.ndarray,
        mx_mm: float,
        my_mm: float,
        dir_x: float,
    ) -> dict[str, Optional[list[float]]]:
        """Estimate front/hind ventral/dorsal paw extrema from mouse silhouette in mm space."""
        paws: dict[str, Optional[list[float]]] = {k: None for k in PAW_KEYS}
        if len(pts_mm) < 6:
            return paws

        front_mask = pts_mm[:, 0] >= mx_mm if dir_x >= 0 else pts_mm[:, 0] <= mx_mm
        hind_mask = ~front_mask

        for mask, left_key, right_key in (
            (front_mask, "fl_paw", "fr_paw"),
            (hind_mask, "hl_paw", "hr_paw"),
        ):
            sub = pts_mm[mask]
            if len(sub) < 2:
                continue
            top_pt = sub[int(np.argmin(sub[:, 1]))]
            bot_pt = sub[int(np.argmax(sub[:, 1]))]
            paws[left_key] = [round(float(top_pt[0]), 2), round(float(top_pt[1]), 2)]
            paws[right_key] = [round(float(bot_pt[0]), 2), round(float(bot_pt[1]), 2)]
        return paws

    def _extract_gap_evidence(
        self,
        mouse_mask_px: np.ndarray,
        H_ladder_to_px: np.ndarray,
        ladder: dict[str, Any],
        mouse_x_mm: float,
        frame_idx: int,
        fov_mm: Optional[list[float]] = None,
    ) -> list[dict[str, Any]]:
        """Measure how far the mouse silhouette drops below the rung line inside each rung gap.

        The calibration maps ladder Y 0..width_mm to the vertical band between the top of the mouse
        corridor and the rungs (Y = width_mm is the rung line, larger Y is below the rungs). Only a
        drop *below* the rungs is a slip; the part above the band is the back / a rearing mouse.
        Only gaps under the torso (the silhouette after removing thin legs and tail with a 9 mm
        opening) count, so a tail hanging behind the mouse is not a slip; gaps within 12 mm of the
        visible frame edge are skipped because the silhouette is cut there.
        """
        meta = ladder.get("metadata") or {}
        width_mm = float(meta.get("width_mm", 50.0))
        length_mm = float(meta.get("length_mm", 530.0))
        gaps = ladder.get("gaps") or []
        if not gaps:
            return []

        px_per_mm = 2.0
        x0 = max(-20.0, mouse_x_mm - 70.0)
        x1 = min(length_mm + 20.0, mouse_x_mm + 70.0)
        if x1 - x0 < 10.0:
            return []
        y0 = -width_mm * 0.6
        y1 = width_mm * 1.8

        out_w = max(20, int(round((x1 - x0) * px_per_mm)))
        out_h = max(20, int(round((y1 - y0) * px_per_mm)))
        M_rect_to_mm = np.array(
            [
                [1.0 / px_per_mm, 0.0, x0],
                [0.0, 1.0 / px_per_mm, y0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        M_rect_to_video = H_ladder_to_px @ M_rect_to_mm
        rect_mask = cv2.warpPerspective(
            mouse_mask_px,
            M_rect_to_video,
            (out_w, out_h),
            flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST,
        )
        if not np.any(rect_mask):
            return []

        # torso = silhouette without thin parts (legs, tail): opening with a ~9 mm disc
        k = max(5, int(round(9.0 * px_per_mm)) | 1)
        torso = cv2.morphologyEx(rect_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        torso_cols = np.where(torso.any(axis=0))[0]
        if torso_cols.size == 0:
            return []
        tx0 = x0 + float(torso_cols.min()) / px_per_mm - 3.0
        tx1 = x0 + float(torso_cols.max()) / px_per_mm + 3.0
        # Only while the whole body is on the ladder: in the start / goal box the belly and the box
        # edge sit at rung height and a waiting mouse produced long "slips" at the first gap.
        gate_lo = min(float(meta.get("start_gate_x_mm", 0.0)), float(meta.get("end_gate_x_mm", length_mm)))
        gate_hi = max(float(meta.get("start_gate_x_mm", 0.0)), float(meta.get("end_gate_x_mm", length_mm)))
        if tx0 + 3.0 < gate_lo or tx1 - 3.0 > gate_hi:
            return []

        band_bot = int(round((width_mm - y0) * px_per_mm))
        edge_lo = (fov_mm[0] + 12.0) if fov_mm else -1e9
        edge_hi = (fov_mm[1] - 12.0) if fov_mm else 1e9

        evidence: list[dict[str, Any]] = []
        for g in gaps:
            gx0 = float(g["x_start_mm"])
            gx1 = float(g["x_end_mm"])
            if gx1 < max(x0, tx0) or gx0 > min(x1, tx1):
                continue
            if gx0 < edge_lo or gx1 > edge_hi:
                continue
            c0 = max(gx0 + 1.0, tx0)
            c1 = min(gx1 - 1.0, tx1)
            col0 = max(0, int(round((c0 - x0) * px_per_mm)))
            col1 = min(out_w, int(round((c1 - x0) * px_per_mm)))
            if col1 <= col0:
                continue

            below_slice = rect_mask[min(out_h, band_bot):, col0:col1]
            below_ys = np.where(below_slice > 0)[0]
            if not len(below_ys):
                continue
            depth_mm = (float(below_ys.max()) + 1.0) / px_per_mm
            area_mm2 = float(np.count_nonzero(below_slice)) / (px_per_mm ** 2)

            if depth_mm > 0.5 and area_mm2 > 1.0:
                score = depth_mm * 0.45 + math.sqrt(area_mm2) * 0.25
                evidence.append(
                    {
                        "frame": int(frame_idx),
                        "gap_index": int(g["index"]),
                        "area_mm2": round(area_mm2, 2),
                        "depth_mm": round(depth_mm, 2),
                        "score": round(score, 3),
                    }
                )
        return evidence


class ExternalPoseDetector(BaseMouseDetector):
    """Drop-in adapter for YOLO-pose / DeepLabCut keypoint detectors.

    To plug in a trained Ultralytics YOLO-pose model later, subclass or pass
    `predict_fn(frame_bgr) -> dict[str, [px_x, px_y]]` using keys:
    `nose`, `center`, `fl_paw`, `fr_paw`, `hl_paw`, `hr_paw`.
    """

    detector_name = "yolo_pose_adapter"

    def __init__(self, predict_fn: Optional[Callable[[np.ndarray, int], dict[str, Any]]] = None) -> None:
        self._predict_fn = predict_fn

    def predict_keypoints(self, frame_bgr: np.ndarray, frame_idx: int) -> dict[str, Any]:
        if self._predict_fn is None:
            return {}
        return self._predict_fn(frame_bgr, frame_idx)

    def detect(
        self,
        frame_bgr: np.ndarray,
        H_ladder_to_px: np.ndarray,
        H_px_to_ladder: np.ndarray,
        ladder: dict[str, Any],
        frame_idx: int,
    ) -> MouseDetection:
        raw_kp = self.predict_keypoints(frame_bgr, frame_idx)
        if not raw_kp:
            return MouseDetection()

        def to_mm(val: Any) -> Optional[list[float]]:
            if not isinstance(val, (list, tuple)) or len(val) < 2:
                return None
            if val[0] is None or val[1] is None:
                return None
            pt = project_points(H_px_to_ladder, np.array([[float(val[0]), float(val[1])]]))[0]
            return [round(float(pt[0]), 3), round(float(pt[1]), 3)]

        center = to_mm(raw_kp.get("center"))
        nose = to_mm(raw_kp.get("nose"))
        paws = {k: to_mm(raw_kp.get(k)) for k in PAW_KEYS}
        return MouseDetection(
            mouse_x_mm=center[0] if center else None,
            mouse_y_mm=center[1] if center else None,
            nose_x_mm=nose[0] if nose else None,
            nose_y_mm=nose[1] if nose else None,
            paws=paws,
        )


class CameraTracker:
    """Maintains per-frame ladder<->pixel homographies for static, ArUco, and markerless panning cameras."""

    def __init__(
        self,
        mode: str,
        ladder: dict[str, Any],
        H0_ladder_to_px: np.ndarray,
        aruco_dictionary: str = "AUTO",
        aruco_mm_map: Optional[dict[int, list[list[float]]]] = None,
    ) -> None:
        self.mode = mode
        self.ladder = ladder
        self.H_ladder_to_px = H0_ladder_to_px.astype(np.float64)
        self.H_px_to_ladder = np.linalg.inv(self.H_ladder_to_px)
        self.aruco_dictionary = aruco_dictionary
        self.aruco_mm_map: dict[int, np.ndarray] = {}
        if aruco_mm_map:
            for k, v in aruco_mm_map.items():
                self.aruco_mm_map[int(k)] = np.asarray(v, dtype=np.float64)

        self._prev_gray: Optional[np.ndarray] = None
        self._prev_pts: Optional[np.ndarray] = None
        self._rung_template_x, self._rung_template = self._build_rung_template()
        self._aruco_detector: Optional[cv2.aruco.ArucoDetector] = None
        self._active_aruco_dict_name: str = aruco_dictionary

    def _build_rung_template(self) -> tuple[np.ndarray, np.ndarray]:
        length_mm = float((self.ladder.get("metadata") or {}).get("length_mm", 530.0))
        res = 2.0  # 0.5 mm/bin
        xs = np.linspace(0.0, length_mm, int(round(length_mm * res)) + 1)
        tmpl = np.zeros_like(xs)
        for r in self.ladder.get("rungs") or []:
            rx = float(r["x_mm"])
            tmpl += np.exp(-0.5 * ((xs - rx) / 1.2) ** 2)
        return xs, tmpl

    def initialize_frame0(self, frame0_bgr: np.ndarray) -> None:
        gray0 = cv2.cvtColor(frame0_bgr, cv2.COLOR_BGR2GRAY)
        self._prev_gray = gray0

        if self.mode == "moving_aruco" and not self.aruco_mm_map:
            det = detect_aruco_in_frame(frame0_bgr, self.aruco_dictionary)
            self._active_aruco_dict_name = str(det["dictionary"])
            for m in det["markers"]:
                corners_px = np.asarray(m["corners"], dtype=np.float64)
                corners_mm = project_points(self.H_px_to_ladder, corners_px)
                self.aruco_mm_map[int(m["id"])] = corners_mm

    def update(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        mouse_mask_px: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if frame_idx == 0:
            self.initialize_frame0(frame_bgr)
            return self.H_ladder_to_px.copy(), self.H_px_to_ladder.copy()

        if self.mode == "static":
            return self.H_ladder_to_px.copy(), self.H_px_to_ladder.copy()

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        if self.mode == "moving_aruco":
            updated = self._update_from_aruco(frame_bgr, gray)
            if updated:
                self._prev_gray = gray
                return self.H_ladder_to_px.copy(), self.H_px_to_ladder.copy()
            # Fallback to LK optical flow if markers briefly occluded

        self._update_from_optical_flow(gray, mouse_mask_px)
        if frame_idx % 5 == 0:
            self._correct_drift_with_ladder_model(gray)

        self._prev_gray = gray
        return self.H_ladder_to_px.copy(), self.H_px_to_ladder.copy()

    def _update_from_aruco(self, frame_bgr: np.ndarray, gray: np.ndarray) -> bool:
        d_name = self._active_aruco_dict_name if self._active_aruco_dict_name in ARUCO_DICTIONARIES else "DICT_4X4_50"
        if self._aruco_detector is None:
            params = cv2.aruco.DetectorParameters()
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICTIONARIES[d_name])
            self._aruco_detector = cv2.aruco.ArucoDetector(dictionary, params)

        corners, ids, _ = self._aruco_detector.detectMarkers(gray)
        if ids is None or len(ids) == 0:
            return False

        mm_pts: list[np.ndarray] = []
        px_pts: list[np.ndarray] = []
        unknown_markers: list[tuple[int, np.ndarray]] = []

        for c, m_id_arr in zip(corners, ids.flatten(), strict=True):
            m_id = int(m_id_arr)
            c_px = c.reshape(4, 2).astype(np.float64)
            if m_id in self.aruco_mm_map:
                mm_pts.append(self.aruco_mm_map[m_id])
                px_pts.append(c_px)
            else:
                unknown_markers.append((m_id, c_px))

        if not mm_pts:
            return False

        src_mm = np.vstack(mm_pts)
        dst_px = np.vstack(px_pts)
        if len(src_mm) < 4:
            return False

        H_new, inliers = cv2.findHomography(src_mm, dst_px, cv2.RANSAC, 4.0)
        if H_new is None or not np.all(np.isfinite(H_new)):
            return False
        if abs(np.linalg.det(H_new)) < 1e-8:
            return False

        self.H_ladder_to_px = H_new
        self.H_px_to_ladder = np.linalg.inv(H_new)

        # Register newly entering ArUco markers along the ladder!
        if unknown_markers and (inliers is None or int(inliers.sum()) >= 4):
            for m_id, c_px in unknown_markers:
                self.aruco_mm_map[m_id] = project_points(self.H_px_to_ladder, c_px)

        return True

    def _update_from_optical_flow(self, gray: np.ndarray, mouse_mask_px: Optional[np.ndarray]) -> None:
        if self._prev_gray is None:
            return
        h, w = gray.shape
        feature_mask = np.full((h, w), 255, dtype=np.uint8)
        if mouse_mask_px is not None and mouse_mask_px.shape == gray.shape:
            dilated = cv2.dilate(mouse_mask_px, np.ones((19, 19), np.uint8), iterations=1)
            feature_mask = cv2.bitwise_not(dilated)

        p0 = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=180,
            qualityLevel=0.015,
            minDistance=14,
            mask=feature_mask,
        )
        if p0 is None or len(p0) < 6:
            return

        p1, st1, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, p0, None, winSize=(21, 21), maxLevel=3)
        p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self._prev_gray, p1, None, winSize=(21, 21), maxLevel=3)
        if p1 is None or p0_back is None:
            return

        fb_err = np.linalg.norm((p0 - p0_back).reshape(-1, 2), axis=1)
        valid = (st1.flatten() == 1) & (st2.flatten() == 1) & (fb_err < 1.8)
        if int(valid.sum()) < 6:
            return

        pts_prev = p0.reshape(-1, 2)[valid]
        pts_curr = p1.reshape(-1, 2)[valid]

        M_affine, _ = cv2.estimateAffinePartial2D(pts_prev, pts_curr, method=cv2.RANSAC, ransacReprojThreshold=2.5)
        if M_affine is None or not np.all(np.isfinite(M_affine)):
            return

        H_step = np.eye(3, dtype=np.float64)
        H_step[:2, :] = M_affine
        H_candidate = H_step @ self.H_ladder_to_px
        if abs(np.linalg.det(H_candidate)) > 1e-8 and np.all(np.isfinite(H_candidate)):
            self.H_ladder_to_px = H_candidate
            self.H_px_to_ladder = np.linalg.inv(H_candidate)

    def _correct_drift_with_ladder_model(self, gray: np.ndarray) -> None:
        """Align predicted homography against ladder_model.json rung edge profile (1D cross-correlation)."""
        h, w = gray.shape
        fov = compute_camera_fov_mm(self.H_px_to_ladder, w, h, self.ladder)
        meta = self.ladder.get("metadata") or {}
        length_mm = float(meta.get("length_mm", 530.0))
        width_mm = float(meta.get("width_mm", 50.0))

        x0 = max(0.0, fov[0] + 5.0)
        x1 = min(length_mm, fov[1] - 5.0)
        if x1 - x0 < 35.0:
            return

        px_per_mm = 2.0
        out_w = int(round((x1 - x0) * px_per_mm))
        out_h = max(16, int(round(width_mm * px_per_mm)))

        M_rect_to_mm = np.array(
            [[1.0 / px_per_mm, 0.0, x0], [0.0, 1.0 / px_per_mm, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        M_rect_to_video = self.H_ladder_to_px @ M_rect_to_mm
        rect = cv2.warpPerspective(gray, M_rect_to_video, (out_w, out_h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)

        grad_x = np.abs(cv2.Sobel(rect, cv2.CV_64F, 1, 0, ksize=3))
        profile = grad_x.mean(axis=0)
        if np.std(profile) < 1e-3:
            return
        profile = (profile - np.mean(profile)) / (np.std(profile) + 1e-6)

        # Evaluate cross-correlation across small shifts dx in [-10 mm, +10 mm]
        xs_base = np.linspace(x0, x1, out_w)
        best_corr = -1.0
        best_dx = 0.0
        for dx in np.linspace(-10.0, 10.0, 41):
            t_vals = np.interp(xs_base + dx, self._rung_template_x, self._rung_template, left=0.0, right=0.0)
            std_t = float(np.std(t_vals))
            if std_t < 1e-5:
                continue
            t_norm = (t_vals - np.mean(t_vals)) / std_t
            corr = float(np.dot(profile, t_norm) / len(profile))
            if corr > best_corr:
                best_corr = corr
                best_dx = float(dx)

        if best_corr > 0.35 and 0.4 <= abs(best_dx) <= 9.0:
            # Apply damped horizontal shift correction in ladder mm space
            shift_mm = 0.55 * best_dx
            T_corr = np.array([[1.0, 0.0, shift_mm], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            H_new = self.H_ladder_to_px @ T_corr
            if abs(np.linalg.det(H_new)) > 1e-8:
                self.H_ladder_to_px = H_new
                self.H_px_to_ladder = np.linalg.inv(H_new)


def run_tracking_pipeline(
    video_path: Path,
    ladder: dict[str, Any],
    config: dict[str, Any],
    progress_cb: ProgressCB = None,
    detector: Optional[BaseMouseDetector] = None,
) -> dict[str, Any]:
    """Run full video tracking, homography registration, speed estimation, and slip detection."""
    mode = str(config.get("camera_mode") or "static")
    if mode not in {"static", "moving_aruco", "moving_markerless"}:
        raise ValueError(f"Ismeretlen kameramód: {mode}")

    calib_pts = config.get("calibration_points") or []
    if len(calib_pts) < 4:
        raise ValueError("Legalább 4 kalibrációs pont szükséges a videó-létramodell illesztéshez.")

    px_pts = [p["pixel"] for p in calib_pts]
    mm_pts = [p["ladder_mm"] for p in calib_pts]
    H0_ladder_to_px = build_homography(mm_pts, px_pts)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Nem sikerült megnyitni a videót elemzésre: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

    if progress_cb:
        progress_cb(3.0, "Háttér és detektor előkészítése...")

    active_detector = detector or OpenCVMouseDetector()
    active_detector.prepare(video_path, ladder, mode)

    cam_tracker = CameraTracker(
        mode=mode,
        ladder=ladder,
        H0_ladder_to_px=H0_ladder_to_px,
        aruco_dictionary=str(config.get("aruco_dictionary") or "AUTO"),
        aruco_mm_map=config.get("aruco_mm_map"),
    )

    frames_out: list[dict[str, Any]] = []
    all_gap_evidence: list[dict[str, Any]] = []
    last_mask: Optional[np.ndarray] = None

    frame_idx = 0
    while True:
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            break

        H_l2p, H_p2l = cam_tracker.update(frame_bgr, frame_idx, last_mask)
        det = active_detector.detect(frame_bgr, H_l2p, H_p2l, ladder, frame_idx)
        last_mask = det.mask_px
        if det.gap_evidence:
            all_gap_evidence.extend(det.gap_evidence)

        fov_mm = compute_camera_fov_mm(H_p2l, width, height, ladder)
        frames_out.append(
            {
                "frame": frame_idx,
                "t": round(frame_idx / fps, 4),
                "mouse_x_mm": det.mouse_x_mm,
                "mouse_y_mm": det.mouse_y_mm,
                "nose_x_mm": det.nose_x_mm,
                "nose_y_mm": det.nose_y_mm,
                "speed_cm_s": 0.0,
                "paws": det.paws,
                "camera_fov_mm": fov_mm,
                "homography": [[round(float(v), 6) for v in row] for row in H_l2p.tolist()],
            }
        )

        frame_idx += 1
        if progress_cb and total_frames > 0 and (frame_idx % 5 == 0 or frame_idx == total_frames):
            pct = min(88.0, 5.0 + (frame_idx / total_frames) * 83.0)
            progress_cb(pct, f"Képkockák elemzése ({frame_idx}/{total_frames})...")

    cap.release()

    if not frames_out:
        raise RuntimeError("A videóból egyetlen képkocka sem olvasható ki.")

    # Interpolate brief single-frame dropouts and smooth trajectory to compute clean velocity
    _fill_and_compute_speeds(frames_out, fps)

    if progress_cb:
        progress_cb(92.0, "Létrafok-alapú félrelépés-detektálás futtatása...")

    slip_detector = ModelBasedSlipDetector(
        min_frames=int(config.get("slip_min_frames") or 3),
        sensitivity=float(config.get("slip_sensitivity") or 0.55),
    )
    slips = slip_detector.detect_slips(
        frames_out,
        ladder,
        gap_evidence=all_gap_evidence,
        use_paw_keypoints=active_detector.detector_name != "opencv_contour",
    )
    # Rung-walking faults are scored during the crossings only: a mouse waiting / grooming at the start
    # or sitting at the goal end produced long "slips" (belly at rung height, box edge, shadows).
    runs = detect_runs(frames_out, ladder, fps)
    if runs:
        pad = int(round(0.3 * fps))
        slips = [
            sl for sl in slips
            if any(r["start_frame"] <= int(sl["frame"]) <= r["end_frame"] + pad for r in runs)
        ]
        for idx, sl in enumerate(slips):
            sl["id"] = f"s{idx + 1}"

    tracking_data: dict[str, Any] = {
        "video_info": {
            "fps": round(fps, 4),
            "total_frames": len(frames_out),
            "width": width,
            "height": height,
        },
        "camera_mode": mode,
        "detector_type": active_detector.detector_name,
        "metrics": {},
        "frames": frames_out,
        "slips": slips,
    }
    tracking_data = recompute_metrics(tracking_data, ladder, preserve_explicit_gates=False)

    if progress_cb:
        progress_cb(100.0, "Elemzés elkészült!")
    return to_native(tracking_data)


def _fill_and_compute_speeds(frames: list[dict[str, Any]], fps: float) -> None:
    n = len(frames)
    if n < 2:
        return
    xs = np.array([float(f["mouse_x_mm"]) if f["mouse_x_mm"] is not None else np.nan for f in frames], dtype=np.float64)
    ys = np.array([float(f["mouse_y_mm"]) if f["mouse_y_mm"] is not None else np.nan for f in frames], dtype=np.float64)

    valid_idx = np.where(np.isfinite(xs))[0]
    if len(valid_idx) >= 2:
        all_idx = np.arange(n)
        # Only interpolate interior gaps up to 6 frames
        xs_interp = np.interp(all_idx, valid_idx, xs[valid_idx])
        ys_interp = np.interp(all_idx, valid_idx, ys[valid_idx])
        for i in range(n):
            if np.isnan(xs[i]):
                nearest = int(valid_idx[np.argmin(np.abs(valid_idx - i))])
                if abs(nearest - i) <= 5:
                    xs[i] = xs_interp[i]
                    ys[i] = ys_interp[i]
                    frames[i]["mouse_x_mm"] = round(float(xs[i]), 3)
                    frames[i]["mouse_y_mm"] = round(float(ys[i]), 3)

    # Smooth for derivative stability
    xs_clean = np.interp(np.arange(n), valid_idx, xs[valid_idx]) if len(valid_idx) >= 2 else np.zeros(n)
    ys_clean = np.interp(np.arange(n), valid_idx, ys[valid_idx]) if len(valid_idx) >= 2 else np.zeros(n)

    win = min(11, n if n % 2 == 1 else n - 1)
    if win >= 5:
        xs_s = savgol_filter(xs_clean, window_length=win, polyorder=2)
        ys_s = savgol_filter(ys_clean, window_length=win, polyorder=2)
    else:
        xs_s, ys_s = xs_clean, ys_clean

    vx = np.gradient(xs_s, 1.0 / fps)
    vy = np.gradient(ys_s, 1.0 / fps)
    speed_cm_s = np.hypot(vx, vy) / 10.0

    for i, f in enumerate(frames):
        if f["mouse_x_mm"] is None:
            f["speed_cm_s"] = 0.0
        else:
            f["speed_cm_s"] = round(float(max(0.0, speed_cm_s[i])), 2)


def generate_demo_session(ladder: dict[str, Any], output_video_path: Path) -> dict[str, Any]:
    """Generate a realistic 4-second panning-camera synthetic mouse-ladder video + tracking_data."""
    meta = ladder.get("metadata") or {}
    length_mm = float(meta.get("length_mm", 530.0))
    width_mm = float(meta.get("width_mm", 50.0))
    rungs = ladder.get("rungs") or []
    gaps = ladder.get("gaps") or []

    w, h = 960, 540
    fps = 30.0
    n_frames = 120

    # Pick 3 realistic gaps across the ladder for injected slips
    slip_specs = [
        {"frame_center": 36, "half_dur": 3, "gap_idx": min(len(gaps) - 1, 7), "limb": "fr_paw"},
        {"frame_center": 66, "half_dur": 4, "gap_idx": min(len(gaps) - 1, 15), "limb": "hl_paw"},
        {"frame_center": 94, "half_dur": 3, "gap_idx": min(len(gaps) - 1, 23), "limb": "fl_paw"},
    ]

    frames_out: list[dict[str, Any]] = []
    px_per_mm = 3.2
    fov_span_mm = w / px_per_mm  # ~300 mm visible at once

    with FFmpegVideoWriter(output_video_path, w, h, fps=fps, crf=20) as writer:
        for f_idx in range(n_frames):
            t = f_idx / fps
            prog = f_idx / max(1, n_frames - 1)
            # Mouse traverses from -15 mm to length_mm + 10 mm with subtle gait speed modulation
            mouse_x = -10.0 + (length_mm + 20.0) * prog + 6.0 * math.sin(prog * math.pi * 4.0)
            mouse_y = width_mm * 0.5 + 2.5 * math.sin(f_idx * 0.35)
            nose_x = mouse_x + 24.0
            nose_y = mouse_y - 2.0

            # Smooth camera panning keeping the mouse near center
            cam_x0 = max(-25.0, min(length_mm - fov_span_mm + 25.0, mouse_x - fov_span_mm * 0.45))
            cam_x1 = cam_x0 + fov_span_mm

            # Homography: ladder (x_mm, y_mm) -> video pixel (u, v)
            # Note: side/oblique top view where ladder sits around v = 250..410 px
            H_l2p = np.array(
                [
                    [px_per_mm, 0.0, -cam_x0 * px_per_mm],
                    [0.0, 2.6, 210.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )

            # Compute 4 paws in mm
            phase = f_idx * 0.45
            paws: dict[str, list[float]] = {
                "fl_paw": [round(mouse_x + 12.0 + 7.0 * math.sin(phase), 2), round(width_mm * 0.28, 2)],
                "fr_paw": [round(mouse_x + 12.0 - 7.0 * math.sin(phase), 2), round(width_mm * 0.72, 2)],
                "hl_paw": [round(mouse_x - 14.0 - 7.0 * math.sin(phase), 2), round(width_mm * 0.30, 2)],
                "hr_paw": [round(mouse_x - 14.0 + 7.0 * math.sin(phase), 2), round(width_mm * 0.70, 2)],
            }

            active_slip_limb = None
            for sp in slip_specs:
                if abs(f_idx - sp["frame_center"]) <= sp["half_dur"] and gaps:
                    g = gaps[sp["gap_idx"]]
                    depth = 1.0 - abs(f_idx - sp["frame_center"]) / (sp["half_dur"] + 1.0)
                    paws[sp["limb"]] = [round(float(g["center_mm"]), 2), round(width_mm + 16.0 * depth + 7.0, 2)]
                    active_slip_limb = sp["limb"]

            # Render synthetic video frame
            canvas = np.full((h, w, 3), (24, 30, 40), dtype=np.uint8)
            # Subtle background grid/wall markers so visual motion is clear
            for bg_mm in range(-40, int(length_mm) + 60, 20):
                bx = int(round((bg_mm - cam_x0) * px_per_mm))
                if 0 <= bx < w:
                    cv2.line(canvas, (bx, 60), (bx, 480), (34, 42, 56), 1)

            # Ladder rails
            y_top_px = int(round(H_l2p[1, 1] * 0.0 + H_l2p[1, 2]))
            y_bot_px = int(round(H_l2p[1, 1] * width_mm + H_l2p[1, 2]))
            cv2.rectangle(canvas, (0, y_top_px - 6), (w, y_top_px), (90, 110, 130), -1)
            cv2.rectangle(canvas, (0, y_bot_px), (w, y_bot_px + 6), (90, 110, 130), -1)

            # Start & End gate posts
            for gx, col in ((float(meta.get("start_gate_x_mm", 0.0)), (80, 200, 120)), (float(meta.get("end_gate_x_mm", length_mm)), (80, 90, 235))):
                gpx = int(round(H_l2p[0, 0] * gx + H_l2p[0, 2]))
                if 0 <= gpx < w:
                    cv2.line(canvas, (gpx, y_top_px - 80), (gpx, y_bot_px + 40), col, 3)

            # Rungs
            for r in rungs:
                rx_px = int(round(H_l2p[0, 0] * float(r["x_mm"]) + H_l2p[0, 2]))
                if -10 <= rx_px <= w + 10:
                    cv2.line(canvas, (rx_px, y_top_px), (rx_px, y_bot_px), (205, 215, 225), 3)

            # Draw mouse silhouette & limbs
            mx_px, my_px = project_points(H_l2p, np.array([[mouse_x, mouse_y]]))[0]
            nx_px, ny_px = project_points(H_l2p, np.array([[nose_x, nose_y]]))[0]
            # Tail
            tail_pts = np.array(
                [
                    [int(mx_px - 42), int(my_px - 6)],
                    [int(mx_px - 85), int(my_px + 8 * math.sin(phase))],
                    [int(mx_px - 125), int(my_px - 5 * math.cos(phase))],
                ],
                dtype=np.int32,
            )
            cv2.polylines(canvas, [tail_pts], False, (190, 175, 170), 3, cv2.LINE_AA)
            # Paws
            for k, pt_mm in paws.items():
                ppx = project_points(H_l2p, np.array([pt_mm]))[0]
                is_slip = k == active_slip_limb
                col = (70, 90, 255) if is_slip else (210, 195, 185)
                cv2.line(canvas, (int(mx_px), int(my_px)), (int(ppx[0]), int(ppx[1])), col, 4, cv2.LINE_AA)
                cv2.circle(canvas, (int(ppx[0]), int(ppx[1])), 6 if is_slip else 4, col, -1, cv2.LINE_AA)
            # Torso + head
            cv2.ellipse(canvas, (int(mx_px), int(my_px)), (42, 22), 0, 0, 360, (220, 225, 232), -1, cv2.LINE_AA)
            cv2.ellipse(canvas, (int(nx_px - 14), int(ny_px)), (18, 12), 0, 0, 360, (232, 236, 240), -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(nx_px), int(ny_px)), 4, (130, 140, 245), -1, cv2.LINE_AA)

            writer.write(canvas)

            frames_out.append(
                {
                    "frame": f_idx,
                    "t": round(t, 4),
                    "mouse_x_mm": round(mouse_x, 3),
                    "mouse_y_mm": round(mouse_y, 3),
                    "nose_x_mm": round(nose_x, 3),
                    "nose_y_mm": round(nose_y, 3),
                    "speed_cm_s": 0.0,
                    "paws": paws,
                    "camera_fov_mm": [round(cam_x0, 2), round(cam_x1, 2)],
                    "homography": [[round(float(v), 6) for v in row] for row in H_l2p.tolist()],
                }
            )

    _fill_and_compute_speeds(frames_out, fps)
    slip_detector = ModelBasedSlipDetector(min_frames=3, sensitivity=0.6)
    slips = slip_detector.detect_slips(frames_out, ladder)

    # Ensure at least the 3 known demo slips are present
    if not slips:
        for idx, sp in enumerate(slip_specs):
            g = gaps[sp["gap_idx"]]
            slips.append(
                {
                    "id": f"s{idx + 1}",
                    "frame": sp["frame_center"],
                    "t": round(sp["frame_center"] / fps, 4),
                    "time_s": round(sp["frame_center"] / fps, 4),
                    "x_mm": round(float(g["center_mm"]), 2),
                    "gap_index": int(g["index"]),
                    "rung_gap_index": int(g["index"]),
                    "limb": sp["limb"],
                    "confidence": 0.94,
                    "status": "auto",
                }
            )

    tracking_data: dict[str, Any] = {
        "video_info": {"fps": fps, "total_frames": n_frames, "width": w, "height": h},
        "camera_mode": "moving_markerless",
        "detector_type": "demo_synthetic",
        "metrics": {},
        "frames": frames_out,
        "slips": slips,
    }
    return recompute_metrics(tracking_data, ladder, preserve_explicit_gates=False)
