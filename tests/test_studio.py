"""Comprehensive test suite for Ladder Telemetry & Replay Studio."""

from __future__ import annotations

import json
import math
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
from tracker import ExternalPoseDetector, detect_aruco_in_frame, generate_demo_session, run_tracking_pipeline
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
        self.assertEqual(APP_VERSION, "0.0.1")
        self.assertTrue(callable(launcher.main))
        with TestClient(app) as client:
            h = client.get("/api/health")
            self.assertEqual(h.status_code, 200)
            self.assertEqual(h.json()["version"], "0.0.1")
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


if __name__ == "__main__":
    unittest.main()
