"""Model-based slip detection evaluated against calibrated rung gaps in ladder_model.json.

Instead of relying on a single fixed screen-space line, every slip candidate is
evaluated in physical ladder coordinates relative to adjacent rungs
(rung[i].x_mm .. rung[i+1].x_mm) for at least `min_frames` consecutive frames.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from models import PAW_KEYS, find_gap_for_x


class ModelBasedSlipDetector:
    """Detect mouse limb slips in rung gaps using pose keypoints and/or rectified gap protrusion."""

    def __init__(
        self,
        min_frames: int = 3,
        sensitivity: float = 0.55,
        cooldown_frames: int = 10,
        gap_margin_mm: float = 1.4,
    ) -> None:
        self.min_frames = max(2, int(min_frames))
        self.sensitivity = float(np.clip(sensitivity, 0.1, 1.0))
        self.cooldown_frames = max(3, int(cooldown_frames))
        self.gap_margin_mm = float(max(0.0, gap_margin_mm))

    def detect_slips(
        self,
        frames: list[dict[str, Any]],
        ladder: dict[str, Any],
        gap_evidence: Optional[list[dict[str, Any]]] = None,
        use_paw_keypoints: bool = True,
    ) -> list[dict[str, Any]]:
        """Run slip detection using paw keypoints when present, supplemented by gap protrusion evidence.

        `use_paw_keypoints=False` for the built-in contour detector: its "paws" are only the extreme
        points of the silhouette (tail tip, the back of a rearing mouse) and are not used for slips.
        """
        if not frames:
            return []

        has_paws = use_paw_keypoints and any(
            isinstance(f.get("paws"), dict)
            and any(f["paws"].get(k) is not None for k in PAW_KEYS)
            for f in frames
        )

        pose_slips: list[dict[str, Any]] = []
        if has_paws:
            pose_slips = self._detect_from_pose(frames, ladder)

        evidence_slips: list[dict[str, Any]] = []
        if gap_evidence:
            evidence_slips = self._detect_from_gap_evidence(frames, ladder, gap_evidence)

        merged = self._merge_slips(pose_slips, evidence_slips)
        for idx, sl in enumerate(merged):
            sl["id"] = f"s{idx + 1}"
            sl["status"] = "auto"
        return merged

    def _detect_from_pose(
        self,
        frames: list[dict[str, Any]],
        ladder: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Detect slips from 4-paw keypoint trajectories inside calibrated rung gaps."""
        width_mm = float((ladder.get("metadata") or {}).get("width_mm", 50.0))
        gaps = ladder.get("gaps") or []
        if not gaps:
            return []

        # Sensitivity maps to excursion threshold in mm outside the ladder corridor / baseline
        excursion_thresh_mm = float(4.0 + (1.0 - self.sensitivity) * 8.0)

        candidates: list[dict[str, Any]] = []
        n = len(frames)

        for limb in PAW_KEYS:
            xs = np.full(n, np.nan, dtype=np.float64)
            ys = np.full(n, np.nan, dtype=np.float64)
            body_ys = np.full(n, np.nan, dtype=np.float64)

            for i, fr in enumerate(frames):
                paws = fr.get("paws") or {}
                pt = paws.get(limb)
                if isinstance(pt, (list, tuple)) and len(pt) >= 2 and pt[0] is not None and pt[1] is not None:
                    xs[i] = float(pt[0])
                    ys[i] = float(pt[1])
                if fr.get("mouse_y_mm") is not None:
                    body_ys[i] = float(fr["mouse_y_mm"])

            valid_ys = ys[np.isfinite(ys)]
            if len(valid_ys) < self.min_frames + 2:
                continue

            # Robust baseline y inside the ladder band [0, width_mm]
            in_band = valid_ys[(valid_ys >= -5.0) & (valid_ys <= width_mm + 5.0)]
            baseline_y = float(np.median(in_band)) if len(in_band) >= 3 else 0.5 * width_mm
            spread_y = float(np.percentile(in_band, 85) - np.percentile(in_band, 15)) if len(in_band) >= 5 else 12.0
            adaptive_thresh = max(excursion_thresh_mm, 0.45 * spread_y + 3.5)

            active_mask = np.zeros(n, dtype=bool)
            scores = np.zeros(n, dtype=np.float64)
            gap_indices = np.full(n, -1, dtype=np.int32)

            for i in range(n):
                if not np.isfinite(xs[i]) or not np.isfinite(ys[i]):
                    continue
                x_val = float(xs[i])
                y_val = float(ys[i])

                gap_idx, gx0, gx1 = find_gap_for_x(ladder, x_val)
                # Ensure paw is inside the gap between two adjacent rungs (not resting directly on a rung)
                if (gx1 - gx0) > 2.5 * self.gap_margin_mm:
                    if not (gx0 + self.gap_margin_mm <= x_val <= gx1 - self.gap_margin_mm):
                        continue

                # Excursion *below* the rung line (Y > width_mm) or below the paw's own baseline. Upward
                # movement is a normal step (or rearing), not a slip.
                rail_exc = max(0.0, y_val - width_mm)
                rel_exc = max(0.0, y_val - baseline_y)
                if np.isfinite(body_ys[i]):
                    rel_exc = max(rel_exc, (y_val - body_ys[i]) - 0.35 * width_mm)

                exc = max(rail_exc * 1.4, rel_exc)
                if exc >= adaptive_thresh:
                    active_mask[i] = True
                    scores[i] = exc / max(adaptive_thresh, 1e-3)
                    gap_indices[i] = gap_idx

            # Group contiguous active runs of length >= min_frames
            candidates.extend(self._extract_runs(frames, active_mask, scores, gap_indices, xs, limb))

        return self._deduplicate_candidates(candidates)

    def _detect_from_gap_evidence(
        self,
        frames: list[dict[str, Any]],
        ladder: dict[str, Any],
        gap_evidence: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Detect slips from per-frame rectified rung-gap protrusion scores computed by tracker."""
        if not gap_evidence:
            return []

        # Map frame index -> dict of {gap_idx: {"score": float, "area_mm2": float, "depth_mm": float}}
        by_frame: dict[int, dict[int, dict[str, float]]] = {}
        all_scores: list[float] = []
        for item in gap_evidence:
            fr_idx = int(item["frame"])
            g_idx = int(item["gap_index"])
            score = float(item.get("score", 0.0))
            by_frame.setdefault(fr_idx, {})[g_idx] = {
                "score": score,
                "area_mm2": float(item.get("area_mm2", 0.0)),
                "depth_mm": float(item.get("depth_mm", 0.0)),
            }
            if score > 0:
                all_scores.append(score)

        if not all_scores:
            return []

        # Absolute criterion in ladder millimetres: how far the silhouette drops below the rung line.
        # (A threshold relative to the score distribution follows whatever dominates the evidence,
        # e.g. a tail or the goal box, and flagged most of a 4-minute recording.)
        depth_thresh = 3.0 + (1.0 - self.sensitivity) * 5.0
        area_thresh = 3.0 + (1.0 - self.sensitivity) * 6.0
        score_thresh = 1.0

        gaps = ladder.get("gaps") or []
        candidates: list[dict[str, Any]] = []
        n = len(frames)

        for g in gaps:
            g_idx = int(g["index"])
            g_center = float(g["center_mm"])
            active_mask = np.zeros(n, dtype=bool)
            scores = np.zeros(n, dtype=np.float64)
            gap_indices = np.full(n, g_idx, dtype=np.int32)
            xs = np.full(n, g_center, dtype=np.float64)

            for i, fr in enumerate(frames):
                f_idx = int(fr["frame"])
                ev = by_frame.get(f_idx, {}).get(g_idx)
                if not ev:
                    continue
                if ev["depth_mm"] >= depth_thresh and ev["area_mm2"] >= area_thresh:
                    active_mask[i] = True
                    scores[i] = max(ev["score"], ev["depth_mm"] / depth_thresh) / max(score_thresh, 1e-3)

            runs = self._extract_runs(frames, active_mask, scores, gap_indices, xs, limb="auto")
            for r in runs:
                # Infer front vs hind limb relative to mouse body & nose
                fr_match = next((f for f in frames if int(f["frame"]) == r["frame"]), None)
                if fr_match and fr_match.get("mouse_x_mm") is not None:
                    mx = float(fr_match["mouse_x_mm"])
                    nx = fr_match.get("nose_x_mm")
                    facing_right = (float(nx) >= mx) if nx is not None else True
                    if facing_right:
                        r["limb"] = "front_paw" if r["x_mm"] >= mx else "hind_paw"
                    else:
                        r["limb"] = "front_paw" if r["x_mm"] <= mx else "hind_paw"
                else:
                    r["limb"] = "paw"
            candidates.extend(runs)

        return self._deduplicate_candidates(candidates)

    def _extract_runs(
        self,
        frames: list[dict[str, Any]],
        active_mask: np.ndarray,
        scores: np.ndarray,
        gap_indices: np.ndarray,
        xs: np.ndarray,
        limb: str,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        n = len(frames)
        i = 0
        while i < n:
            if not active_mask[i]:
                i += 1
                continue
            j = i
            while j < n and active_mask[j]:
                j += 1
            run_len = j - i
            if run_len >= self.min_frames:
                best_k = i + int(np.argmax(scores[i:j]))
                fr_obj = frames[best_k]
                conf = float(np.clip(0.55 + 0.18 * (scores[best_k] - 1.0) + 0.04 * run_len, 0.45, 0.99))
                results.append(
                    {
                        "frame": int(fr_obj["frame"]),
                        "t": round(float(fr_obj["t"]), 4),
                        "time_s": round(float(fr_obj["t"]), 4),
                        "x_mm": round(float(xs[best_k]), 2),
                        "gap_index": int(gap_indices[best_k]),
                        "rung_gap_index": int(gap_indices[best_k]),
                        "limb": limb,
                        "confidence": round(conf, 3),
                        "duration_frames": int(run_len),
                        "status": "auto",
                    }
                )
            i = j
        return results

    def _deduplicate_candidates(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not candidates:
            return []
        candidates.sort(key=lambda c: (-float(c["confidence"]), int(c["frame"])))
        kept: list[dict[str, Any]] = []
        for cand in candidates:
            clash = False
            for existing in kept:
                same_gap = abs(int(cand["gap_index"]) - int(existing["gap_index"])) <= 1
                close_in_time = abs(int(cand["frame"]) - int(existing["frame"])) <= self.cooldown_frames
                if same_gap and close_in_time:
                    clash = True
                    break
            if not clash:
                kept.append(cand)
        kept.sort(key=lambda c: (int(c["frame"]), float(c["x_mm"])))
        return kept

    def _merge_slips(
        self,
        pose_slips: list[dict[str, Any]],
        evidence_slips: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not pose_slips:
            return evidence_slips
        if not evidence_slips:
            return pose_slips
        combined = list(pose_slips)
        for ev in evidence_slips:
            near = any(
                abs(int(ev["frame"]) - int(p["frame"])) <= self.cooldown_frames
                and abs(int(ev["gap_index"]) - int(p["gap_index"])) <= 1
                for p in combined
            )
            if not near:
                combined.append(ev)
        combined.sort(key=lambda c: (int(c["frame"]), float(c["x_mm"])))
        return combined
