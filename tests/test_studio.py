"""Comprehensive test suite for Ladder Telemetry & Replay Studio."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

STUDIO_DIR = Path(__file__).resolve().parents[1]
if str(STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(STUDIO_DIR))

from app import app
import launcher
from models import export_results_csv, export_results_json, normalize_ladder_model, normalize_tracking_data
from renderer import render_telemetry_mp4
from slip_detector import ModelBasedSlipDetector
from tracker import generate_demo_session, run_tracking_pipeline
from version import APP_VERSION
from video_utils import FFmpegVideoWriter, ensure_browser_mp4, probe_video


LADDER_PATH = STUDIO_DIR / "assets" / "default_ladder_model.json"


class StudioTestSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="ladder_studio_test_"))
        raw_ladder = json.loads(LADDER_PATH.read_text(encoding="utf-8"))
        self.ladder = normalize_ladder_model(raw_ladder)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_01_ladder_model_normalization(self) -> None:
        self.assertEqual(self.ladder["metadata"]["rung_count"], 30)
        self.assertAlmostEqual(self.ladder["metadata"]["length_mm"], 530.0, places=2)
        self.assertEqual(len(self.ladder["gaps"]), 29)

    def test_02_external_pose_json_and_csv_export(self) -> None:
        raw_ext = {
            "video_info": {"fps": 50.0, "width": 1280, "height": 720},
            "frames": [
                {
                    "frame": i,
                    "keypoints": {
                        "torso": [i * 10.0, 25.0],
                        "snout": [i * 10.0 + 18.0, 24.0],
                        "front_left_paw": [i * 10.0 + 10.0, 12.0],
                        "front_right_paw": [i * 10.0 + 10.0, 66.0 if 15 <= i <= 19 else 38.0],
                        "back_left_paw": [i * 10.0 - 10.0, 14.0],
                        "back_right_paw": [i * 10.0 - 10.0, 36.0],
                    },
                }
                for i in range(60)
            ],
        }
        td = normalize_tracking_data(raw_ext, ladder=self.ladder)
        self.assertEqual(len(td["frames"]), 60)
        self.assertGreater(td["metrics"]["avg_speed_cm_s"], 0.0)

        slips = ModelBasedSlipDetector(min_frames=3, sensitivity=0.6).detect_slips(td["frames"], self.ladder)
        self.assertGreaterEqual(len(slips), 1)
        self.assertEqual(slips[0]["limb"], "fr_paw")
        self.assertTrue(14 <= slips[0]["frame"] <= 20)

        td["slips"] = slips
        csv_bytes = export_results_csv(td, self.ladder)
        csv_text = csv_bytes.decode("utf-8-sig")
        self.assertIn("Traversal_Time_s", csv_text)
        self.assertIn("fr_paw", csv_text)
        json_bytes = export_results_json(td, self.ladder)
        self.assertIn("ladder_metadata", json.loads(json_bytes.decode("utf-8")))

    def test_03_static_camera_pipeline_and_slip(self) -> None:
        vid_path = self.tmp / "static_test.mp4"
        w, h, fps, n = 960, 420, 30.0, 60
        px_per_mm = 1.6
        ox, oy = 56.0, 120.0

        with FFmpegVideoWriter(vid_path, w, h, fps=fps) as writer:
            for f in range(n):
                img = np.full((h, w, 3), 235, dtype=np.uint8)
                # Draw rungs
                for r in self.ladder["rungs"]:
                    rx = int(round(ox + r["x_mm"] * px_per_mm))
                    cv2.line(img, (rx, int(oy)), (rx, int(oy + 50.0 * px_per_mm)), (120, 120, 120), 2)
                # Moving dark mouse body
                mx_mm = 20.0 + f * 7.8
                my_mm = 25.0
                mx_px = int(round(ox + mx_mm * px_per_mm))
                my_px = int(round(oy + my_mm * px_per_mm))
                cv2.ellipse(img, (mx_px, my_px), (28, 16), 0, 0, 360, (35, 35, 35), -1)
                # Inject clear downward paw slip between frame 24..30
                if 24 <= f <= 30:
                    cv2.line(img, (mx_px, my_px), (mx_px, int(oy + 76.0 * px_per_mm)), (30, 30, 30), 6)
                writer.write(img)

        calib = [
            {"pixel": [ox, oy], "ladder_mm": [0.0, 0.0]},
            {"pixel": [ox + 530.0 * px_per_mm, oy], "ladder_mm": [530.0, 0.0]},
            {"pixel": [ox + 530.0 * px_per_mm, oy + 50.0 * px_per_mm], "ladder_mm": [530.0, 50.0]},
            {"pixel": [ox, oy + 50.0 * px_per_mm], "ladder_mm": [0.0, 50.0]},
        ]
        res = run_tracking_pipeline(
            vid_path,
            self.ladder,
            {"camera_mode": "static", "calibration_points": calib, "slip_min_frames": 3, "slip_sensitivity": 0.65},
        )
        self.assertEqual(len(res["frames"]), n)
        mid_x = res["frames"][30]["mouse_x_mm"]
        self.assertIsNotNone(mid_x)
        self.assertLess(abs(mid_x - (20.0 + 30 * 7.8)), 15.0)
        self.assertGreaterEqual(len(res["slips"]), 1)

    def test_04_moving_markerless_and_aruco_pipelines(self) -> None:
        # Markerless panning test
        vid_ml = self.tmp / "moving_ml.mp4"
        w, h, fps, n = 800, 440, 30.0, 45
        px_per_mm = 2.5
        with FFmpegVideoWriter(vid_ml, w, h, fps=fps) as writer:
            for f in range(n):
                cam_x0 = f * 4.5
                img = np.full((h, w, 3), 230, dtype=np.uint8)
                # Fixed background vertical markers for LK optical flow
                for gx in range(0, 600, 25):
                    px = int(round((gx - cam_x0) * px_per_mm))
                    if 0 <= px < w:
                        cv2.circle(img, (px, 60), 5, (70, 90, 120), -1)
                        cv2.circle(img, (px, 380), 5, (70, 90, 120), -1)
                for r in self.ladder["rungs"]:
                    rx = int(round((r["x_mm"] - cam_x0) * px_per_mm))
                    if -10 <= rx <= w + 10:
                        cv2.line(img, (rx, 160), (rx, 285), (120, 120, 120), 3)
                mx_mm = 40.0 + f * 6.0
                mx_px = int(round((mx_mm - cam_x0) * px_per_mm))
                cv2.ellipse(img, (mx_px, 222), (34, 18), 0, 0, 360, (30, 30, 30), -1)
                writer.write(img)

        calib_ml = [
            {"pixel": [0.0, 160.0], "ladder_mm": [0.0, 0.0]},
            {"pixel": [200.0 * px_per_mm, 160.0], "ladder_mm": [200.0, 0.0]},
            {"pixel": [200.0 * px_per_mm, 285.0], "ladder_mm": [200.0, 50.0]},
            {"pixel": [0.0, 285.0], "ladder_mm": [0.0, 50.0]},
        ]
        res_ml = run_tracking_pipeline(
            vid_ml,
            self.ladder,
            {"camera_mode": "moving_markerless", "calibration_points": calib_ml},
        )
        fov0 = res_ml["frames"][0]["camera_fov_mm"][0]
        fov_last = res_ml["frames"][-1]["camera_fov_mm"][0]
        self.assertGreater(fov_last, fov0 + 100.0)

        # ArUco moving camera test
        vid_ar = self.tmp / "moving_aruco.mp4"
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        marker0 = cv2.aruco.generateImageMarker(aruco_dict, 0, 70)
        marker1 = cv2.aruco.generateImageMarker(aruco_dict, 1, 70)
        with FFmpegVideoWriter(vid_ar, w, h, fps=fps) as writer:
            for f in range(30):
                cam_x0 = f * 3.0
                img = np.full((h, w, 3), 240, dtype=np.uint8)
                for m_img, m_x_mm in ((marker0, 35.0), (marker1, 180.0)):
                    mx = int(round((m_x_mm - cam_x0) * px_per_mm))
                    if 5 <= mx < w - 75:
                        img[40:110, mx : mx + 70] = cv2.cvtColor(m_img, cv2.COLOR_GRAY2BGR)
                mx_px = int(round((50.0 + f * 5.0 - cam_x0) * px_per_mm))
                cv2.ellipse(img, (mx_px, 222), (30, 16), 0, 0, 360, (25, 25, 25), -1)
                writer.write(img)

        res_ar = run_tracking_pipeline(
            vid_ar,
            self.ladder,
            {"camera_mode": "moving_aruco", "calibration_points": calib_ml, "aruco_dictionary": "DICT_4X4_50"},
        )
        self.assertGreater(res_ar["frames"][-1]["camera_fov_mm"][0], res_ar["frames"][0]["camera_fov_mm"][0] + 40.0)

    def test_05_demo_and_mp4_rendering(self) -> None:
        demo_vid = self.tmp / "demo.mp4"
        td = generate_demo_session(self.ladder, demo_vid)
        self.assertTrue(demo_vid.exists())
        info = probe_video(demo_vid)
        self.assertEqual(info["total_frames"], 120)
        self.assertGreaterEqual(len(td["slips"]), 3)

        out_split = self.tmp / "out_split.mp4"
        res_split = render_telemetry_mp4(demo_vid, self.ladder, td, out_split, layout="split", speed=1.0)
        self.assertTrue(out_split.exists() and out_split.stat().st_size > 10_000)
        split_info = probe_video(out_split)
        self.assertEqual((split_info["width"], split_info["height"]), (1600, 960))
        self.assertEqual(res_split["frames_rendered"], 120)

        out_twin = self.tmp / "out_twin.mp4"
        res_twin = render_telemetry_mp4(demo_vid, self.ladder, td, out_twin, layout="digital_twin", speed=0.5)
        self.assertTrue(out_twin.exists() and out_twin.stat().st_size > 10_000)
        twin_info = probe_video(out_twin)
        self.assertEqual((twin_info["width"], twin_info["height"]), (1600, 660))
        self.assertEqual(res_twin["frames_rendered"], 240)

    def test_06_transcode_avi_to_h264_mp4(self) -> None:
        avi_path = self.tmp / "sample.avi"
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        vw = cv2.VideoWriter(str(avi_path), fourcc, 25.0, (321, 241))
        for _ in range(10):
            vw.write(np.zeros((241, 321, 3), dtype=np.uint8))
        vw.release()

        out_mp4 = self.tmp / "preview.mp4"
        info = ensure_browser_mp4(avi_path, out_mp4)
        self.assertTrue(out_mp4.exists())
        # Odd dimensions rounded to even for yuv420p H.264 compatibility
        self.assertEqual(info["width"] % 2, 0)
        self.assertEqual(info["height"] % 2, 0)

    def test_07_fastapi_endpoints_lifecycle(self) -> None:
        self.assertEqual(APP_VERSION, "0.0.2")
        self.assertTrue(callable(launcher.main))
        with TestClient(app) as client:
            h = client.get("/api/health")
            self.assertEqual(h.status_code, 200)
            self.assertEqual(h.json()["version"], "0.0.2")
            self.assertTrue(h.json()["has_default_ladder"])

            s = client.post("/api/session/create")
            self.assertEqual(s.status_code, 200)
            sid = s.json()["session_id"]

            demo = client.post(f"/api/session/{sid}/demo")
            self.assertEqual(demo.status_code, 200)
            td = demo.json()["tracking_data"]
            self.assertGreaterEqual(len(td["slips"]), 3)

            # Modify slips & gate frame via PUT
            td["slips"][0]["status"] = "confirmed"
            td["metrics"]["start_frame"] = 2
            put_res = client.put(f"/api/session/{sid}/tracking", json={"tracking_data": td})
            self.assertEqual(put_res.status_code, 200)
            self.assertEqual(put_res.json()["tracking_data"]["metrics"]["confirmed_slips"], 1)

            csv_res = client.post(f"/api/session/{sid}/export/csv", json={"tracking_data": td})
            self.assertEqual(csv_res.status_code, 200)
            self.assertIn("Traversal_Time_s", csv_res.content.decode("utf-8-sig"))

            json_res = client.post(f"/api/session/{sid}/export/json", json={"tracking_data": td})
            self.assertEqual(json_res.status_code, 200)

            exp_mp4 = client.post(
                f"/api/session/{sid}/export/mp4",
                json={"tracking_data": td, "layout": "digital_twin", "speed": 1.0, "show_video_overlay": True},
            )
            self.assertEqual(exp_mp4.status_code, 200)
            job_id = exp_mp4.json()["job_id"]
            job_status = client.get(f"/api/jobs/{job_id}").json()
            self.assertEqual(job_status["status"], "done")
            dl = client.get(job_status["result"]["download_url"])
            self.assertEqual(dl.status_code, 200)
            self.assertGreater(len(dl.content), 10_000)

    def test_08_runs_are_split_and_goal_clipped_to_view(self) -> None:
        from models import detect_runs, recompute_metrics

        fps = 30.0
        xs: list = []
        for _ in range(3):  # three crossings separated by the mouse being carried back (no track)
            xs += [-40.0] * 20 + list(np.linspace(-35.0, 285.0, 60)) + [288.0] * 15 + [None] * 40
        xs[100] = 280.0  # one-frame jump of the track onto a shadow at the far end: not a crossing
        frames = [
            {"frame": i, "t": i / fps, "mouse_x_mm": x, "mouse_y_mm": 25.0 if x is not None else None,
             "nose_x_mm": (x + 20.0) if x is not None else None, "camera_fov_mm": [-60.0, 291.0],
             "speed_cm_s": 0.0, "paws": {}}
            for i, x in enumerate(xs)
        ]
        runs = detect_runs(frames, self.ladder, fps)
        self.assertEqual(len(runs), 3)
        self.assertFalse(runs[0]["goal_gate_visible"])
        self.assertAlmostEqual(runs[0]["goal_line_mm"], 276.0, delta=0.5)
        td = recompute_metrics({"video_info": {"fps": fps}, "frames": frames, "slips": []}, self.ladder,
                               preserve_explicit_gates=False)
        m = td["metrics"]
        self.assertEqual(m["run_count"], 3)
        self.assertEqual(m["active_run"], 1)
        self.assertEqual(m["start_frame"], runs[0]["start_frame"])
        self.assertGreater(m["avg_speed_cm_s"], 5.0)  # ~27.6 cm in ~1.8 s, not 0.1 cm/s over the whole video
        csv_text = export_results_csv(td, self.ladder).decode("utf-8-sig")
        self.assertIn("# Futasok (Runs)", csv_text)

    def test_09_only_downward_paw_excursion_is_a_slip(self) -> None:
        def frames_with(paw_y):
            return [
                {"frame": i, "t": i / 30.0, "mouse_x_mm": 100.0 + i, "mouse_y_mm": 25.0,
                 "paws": {"fl_paw": [100.0 + i + 10.0, paw_y(i)], "fr_paw": None, "hl_paw": None, "hr_paw": None}}
                for i in range(40)
            ]
        det = ModelBasedSlipDetector(min_frames=3, sensitivity=0.6)
        up = det.detect_slips(frames_with(lambda i: -25.0 if 15 <= i <= 20 else 30.0), self.ladder)
        self.assertEqual(up, [])  # rearing / lifted paw
        down = det.detect_slips(frames_with(lambda i: 75.0 if 15 <= i <= 20 else 30.0), self.ladder)
        self.assertEqual(len(down), 1)
        off = det.detect_slips(frames_with(lambda i: 75.0 if 15 <= i <= 20 else 30.0), self.ladder,
                               use_paw_keypoints=False)
        self.assertEqual(off, [])

    def test_10_gap_evidence_ignores_tail_and_start_box(self) -> None:
        from tracker import OpenCVMouseDetector

        px = 4.0  # px per mm, ladder Y 0..50 -> image rows 100..300 (rung line at row 300)
        H = np.array([[px, 0.0, 40.0], [0.0, px, 100.0], [0.0, 0.0, 1.0]])
        det = OpenCVMouseDetector()

        def evidence(body_x_mm, leg_dx=None, tail=False):
            mask = np.zeros((600, 2400), np.uint8)
            cx = int(40 + body_x_mm * px)
            cv2.ellipse(mask, (cx, 240), (int(40 * px), int(13 * px)), 0, 0, 360, 255, -1)
            if tail:  # thin tail hanging behind the rump, down below the rungs
                cv2.line(mask, (cx - int(38 * px), 250), (cx - int(55 * px), 420), 255, 8)
            if leg_dx is not None:  # leg through a gap under the body
                lx = cx + int(leg_dx * px)
                cv2.line(mask, (lx, 260), (lx, 380), 255, 14)
            return det._extract_gap_evidence(mask, H, self.ladder, body_x_mm, 0, [-20.0, 560.0])

        tail_ev = evidence(200.0, tail=True)
        self.assertTrue(all(e["depth_mm"] < 3.0 for e in tail_ev))  # below any slip threshold
        ev = evidence(200.0, leg_dx=8.0)
        self.assertTrue(ev and max(e["depth_mm"] for e in ev) > 15.0)
        self.assertTrue(all(e["depth_mm"] < 3.0 for e in evidence(25.0, leg_dx=0.0)))  # body still overlapping the start box

    def test_11_session_restored_after_restart(self) -> None:
        import app as app_mod

        with TestClient(app) as client:
            sid = client.post("/api/session/create").json()["session_id"]
            client.post(f"/api/session/{sid}/demo")
            with app_mod.STATE_LOCK:
                app_mod.SESSIONS.pop(sid)  # simulate a server restart (sessions live in memory)
            res = client.post(f"/api/session/{sid}/export/csv", json={})
            self.assertEqual(res.status_code, 200)
            self.assertIn("Traversal_Time_s", res.content.decode("utf-8-sig"))


if __name__ == "__main__":
    unittest.main()
