"""Frame-by-frame telemetry MP4 renderer (OpenCV + Pillow + FFmpeg H.264)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import PAW_KEYS
from tracker import project_points
from video_utils import FFmpegVideoWriter


ProgressCB = Optional[Callable[[float, str], None]]

# Dark engineering palette (RGB for Pillow)
BG_RGB = (11, 17, 27)
PANEL_RGB = (18, 27, 41)
PANEL_SOFT_RGB = (23, 35, 54)
BORDER_RGB = (36, 52, 77)
TEXT_RGB = (226, 232, 240)
MUTED_RGB = (148, 163, 184)
CYAN_RGB = (56, 189, 248)
EMERALD_RGB = (16, 185, 129)
ROSE_RGB = (244, 63, 94)
AMBER_RGB = (245, 158, 11)
INDIGO_RGB = (129, 140, 248)


def _load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load TrueType fonts supporting Hungarian diacritics (ő, ű)."""
    if mono:
        candidates = [
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/SFNSMono.ttf",
            "C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
    else:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _draw_video_panel(
    canvas_rgb: np.ndarray,
    video_frame_bgr: Optional[np.ndarray],
    fr_data: dict[str, Any],
    ladder: dict[str, Any],
    active_slips: list[dict[str, Any]],
    rect: tuple[int, int, int, int],
    show_overlay: bool,
    fonts: dict[str, Any],
) -> None:
    """Draw the top Reality panel (original video + optional projected ladder/mouse/slip overlay)."""
    x0, y0, pw, ph = rect
    if video_frame_bgr is None:
        cv2.rectangle(canvas_rgb, (x0, y0), (x0 + pw, y0 + ph), PANEL_RGB, -1)
        pil = Image.fromarray(canvas_rgb)
        d = ImageDraw.Draw(pil)
        d.text((x0 + 40, y0 + ph // 2 - 12), "Eredeti videó nem érhető el", fill=MUTED_RGB, font=fonts["body"])
        canvas_rgb[:] = np.asarray(pil)
        return

    vh, vw = video_frame_bgr.shape[:2]
    scale = min((pw - 16) / max(1, vw), (ph - 16) / max(1, vh))
    disp_w = max(2, int(round(vw * scale)))
    disp_h = max(2, int(round(vh * scale)))
    dx = x0 + (pw - disp_w) // 2
    dy = y0 + (ph - disp_h) // 2

    vid_rgb = cv2.cvtColor(video_frame_bgr, cv2.COLOR_BGR2RGB)
    if show_overlay:
        vid_rgb = _overlay_on_video_rgb(vid_rgb, fr_data, ladder, active_slips)

    resized = cv2.resize(vid_rgb, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    canvas_rgb[dy : dy + disp_h, dx : dx + disp_w] = resized
    cv2.rectangle(canvas_rgb, (dx, dy), (dx + disp_w, dy + disp_h), BORDER_RGB, 1)


def _overlay_on_video_rgb(
    vid_rgb: np.ndarray,
    fr_data: dict[str, Any],
    ladder: dict[str, Any],
    active_slips: list[dict[str, Any]],
) -> np.ndarray:
    out = vid_rgb.copy()
    H_raw = fr_data.get("homography")
    if not H_raw:
        return out
    H = np.asarray(H_raw, dtype=np.float64)
    if H.shape != (3, 3):
        return out

    meta = ladder.get("metadata") or {}
    width_mm = float(meta.get("width_mm", 50.0))
    length_mm = float(meta.get("length_mm", 530.0))

    # Rails
    rails = project_points(H, np.array([[0.0, 0.0], [length_mm, 0.0], [0.0, width_mm], [length_mm, width_mm]]))
    cv2.line(out, tuple(np.round(rails[0]).astype(int)), tuple(np.round(rails[1]).astype(int)), (56, 189, 248), 2, cv2.LINE_AA)
    cv2.line(out, tuple(np.round(rails[2]).astype(int)), tuple(np.round(rails[3]).astype(int)), (56, 189, 248), 2, cv2.LINE_AA)

    # Rungs
    for r in ladder.get("rungs") or []:
        rx = float(r["x_mm"])
        pts = project_points(H, np.array([[rx, 0.0], [rx, width_mm]]))
        p0 = tuple(np.round(pts[0]).astype(int))
        p1 = tuple(np.round(pts[1]).astype(int))
        cv2.line(out, p0, p1, (148, 163, 184), 1, cv2.LINE_AA)

    # Start & End gates
    for gx, col in ((float(meta.get("start_gate_x_mm", 0.0)), EMERALD_RGB), (float(meta.get("end_gate_x_mm", length_mm)), ROSE_RGB)):
        pts = project_points(H, np.array([[gx, -12.0], [gx, width_mm + 12.0]]))
        cv2.line(out, tuple(np.round(pts[0]).astype(int)), tuple(np.round(pts[1]).astype(int)), col, 3, cv2.LINE_AA)

    # Active slip highlight
    gaps = ladder.get("gaps") or []
    for sl in active_slips:
        g_idx = int(sl.get("gap_index", -1))
        if 0 <= g_idx < len(gaps):
            g = gaps[g_idx]
            poly_mm = np.array(
                [
                    [g["x_start_mm"], -6.0],
                    [g["x_end_mm"], -6.0],
                    [g["x_end_mm"], width_mm + 16.0],
                    [g["x_start_mm"], width_mm + 16.0],
                ],
                dtype=np.float64,
            )
            poly_px = np.round(project_points(H, poly_mm)).astype(np.int32)
            overlay = out.copy()
            cv2.fillPoly(overlay, [poly_px], ROSE_RGB)
            cv2.addWeighted(overlay, 0.38, out, 0.62, 0.0, out)
            cv2.polylines(out, [poly_px], True, ROSE_RGB, 2, cv2.LINE_AA)

    # Mouse + paws
    mx, my = fr_data.get("mouse_x_mm"), fr_data.get("mouse_y_mm")
    if mx is not None and my is not None:
        m_px = project_points(H, np.array([[float(mx), float(my)]]))[0]
        paws = fr_data.get("paws") or {}
        for k in PAW_KEYS:
            pt = paws.get(k)
            if isinstance(pt, (list, tuple)) and len(pt) >= 2 and pt[0] is not None and pt[1] is not None:
                p_px = project_points(H, np.array([[float(pt[0]), float(pt[1])]]))[0]
                cv2.line(out, (int(m_px[0]), int(m_px[1])), (int(p_px[0]), int(p_px[1])), AMBER_RGB, 2, cv2.LINE_AA)
                cv2.circle(out, (int(p_px[0]), int(p_px[1])), 5, AMBER_RGB, -1, cv2.LINE_AA)
        cv2.circle(out, (int(m_px[0]), int(m_px[1])), 7, CYAN_RGB, -1, cv2.LINE_AA)
        cv2.circle(out, (int(m_px[0]), int(m_px[1])), 10, (255, 255, 255), 2, cv2.LINE_AA)

    return out


def _draw_digital_twin(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    ladder: dict[str, Any],
    frames: list[dict[str, Any]],
    frame_idx: int,
    slips: list[dict[str, Any]],
    fonts: dict[str, Any],
) -> None:
    """Draw the distortion-free 2D digital twin ladder, FOV highlight, mouse, trail, and slip heatmap."""
    x0, y0, pw, ph = rect
    draw.rounded_rectangle([x0, y0, x0 + pw, y0 + ph], radius=12, fill=PANEL_RGB, outline=BORDER_RGB, width=1)
    draw.text((x0 + 18, y0 + 12), "DIGITÁLIS IKER — TORZÍTÁSMENTES 2D LÉTRAMODELL", fill=CYAN_RGB, font=fonts["label"])

    meta = ladder.get("metadata") or {}
    length_mm = float(meta.get("length_mm", 530.0))
    width_mm = float(meta.get("width_mm", 50.0))
    start_x = float(meta.get("start_gate_x_mm", 0.0))
    end_x = float(meta.get("end_gate_x_mm", length_mm))

    pad_l, pad_r = 52, 40
    lad_x0 = x0 + pad_l
    lad_w = max(100, pw - pad_l - pad_r)
    lad_h = int(ph * 0.42)
    lad_y0 = y0 + int((ph - lad_h) * 0.52)
    lad_y1 = lad_y0 + lad_h

    def x_to_px(xmm: float) -> float:
        return lad_x0 + (xmm / max(1.0, length_mm)) * lad_w

    def y_to_px(ymm: float) -> float:
        return lad_y0 + (ymm / max(1.0, width_mm)) * lad_h

    fr = frames[min(frame_idx, len(frames) - 1)]

    # Camera FOV highlight band
    fov = fr.get("camera_fov_mm") or [0.0, length_mm]
    fx0 = max(lad_x0 - 8, x_to_px(float(fov[0])))
    fx1 = min(lad_x0 + lad_w + 8, x_to_px(float(fov[1])))
    if fx1 > fx0:
        draw.rectangle([fx0, lad_y0 - 22, fx1, lad_y1 + 22], fill=(22, 46, 72), outline=(45, 105, 148), width=1)
        draw.text((fx0 + 6, lad_y0 - 20), f"KAMERA FOV ({fov[0]:.0f}–{fov[1]:.0f} mm)", fill=(125, 211, 252), font=fonts["tiny"])

    # Ladder rails
    draw.rectangle([lad_x0, lad_y0, lad_x0 + lad_w, lad_y1], outline=(71, 85, 105), width=2)
    draw.line([lad_x0, lad_y0, lad_x0 + lad_w, lad_y0], fill=(100, 116, 139), width=3)
    draw.line([lad_x0, lad_y1, lad_x0 + lad_w, lad_y1], fill=(100, 116, 139), width=3)

    # Persistent & active slip gap highlights (builds cumulative error heatmap)
    gaps = ladder.get("gaps") or []
    past_slips = [s for s in slips if int(s["frame"]) <= frame_idx]
    active_slips = [s for s in slips if abs(int(s["frame"]) - frame_idx) <= 4]
    active_gap_ids = {int(s["gap_index"]) for s in active_slips}

    for s in past_slips:
        g_idx = int(s["gap_index"])
        if 0 <= g_idx < len(gaps):
            g = gaps[g_idx]
            gx0 = x_to_px(float(g["x_start_mm"]))
            gx1 = x_to_px(float(g["x_end_mm"]))
            is_act = g_idx in active_gap_ids
            fill_col = (185, 28, 58) if is_act else (85, 22, 38)
            draw.rectangle([gx0 + 1, lad_y0 + 2, gx1 - 1, lad_y1 - 2], fill=fill_col)

    # Rungs + ruler ticks
    for r in ladder.get("rungs") or []:
        rx = x_to_px(float(r["x_mm"]))
        draw.line([rx, lad_y0, rx, lad_y1], fill=(203, 213, 225), width=2)

    for mm_tick in range(0, int(length_mm) + 1, 50):
        tx = x_to_px(float(mm_tick))
        draw.line([tx, lad_y1 + 2, tx, lad_y1 + 8], fill=MUTED_RGB, width=1)
        draw.text((tx - 10, lad_y1 + 10), f"{mm_tick}", fill=MUTED_RGB, font=fonts["tiny"])

    # Start & End gates
    sx_px = x_to_px(start_x)
    ex_px = x_to_px(end_x)
    draw.line([sx_px, lad_y0 - 18, sx_px, lad_y1 + 18], fill=EMERALD_RGB, width=3)
    draw.text((sx_px - 18, lad_y0 - 34), "START", fill=EMERALD_RGB, font=fonts["tiny_bold"])
    draw.line([ex_px, lad_y0 - 18, ex_px, lad_y1 + 18], fill=ROSE_RGB, width=3)
    draw.text((ex_px - 12, lad_y0 - 34), "CÉL", fill=ROSE_RGB, font=fonts["tiny_bold"])

    # Persistent slip pins above ladder
    for _idx, s in enumerate(past_slips):
        px = x_to_px(float(s["x_mm"]))
        is_act = abs(int(s["frame"]) - frame_idx) <= 4
        pin_y = lad_y0 - 10
        draw.line([px, lad_y0, px, pin_y - 4], fill=ROSE_RGB, width=2)
        r_pin = 8 if is_act else 6
        draw.ellipse([px - r_pin, pin_y - 4 - r_pin, px + r_pin, pin_y - 4 + r_pin], fill=ROSE_RGB, outline=(255, 255, 255), width=1)

    # Fading motion trail
    trail_start = max(0, frame_idx - 25)
    trail_pts: list[tuple[float, float]] = []
    for k in range(trail_start, frame_idx + 1):
        fk = frames[k]
        if fk.get("mouse_x_mm") is not None and fk.get("mouse_y_mm") is not None:
            trail_pts.append((x_to_px(float(fk["mouse_x_mm"])), y_to_px(float(fk["mouse_y_mm"]))))
    if len(trail_pts) >= 2:
        for i in range(1, len(trail_pts)):
            frac = i / len(trail_pts)
            col = (int(30 + 26 * frac), int(90 + 99 * frac), int(150 + 98 * frac))
            draw.line([trail_pts[i - 1], trail_pts[i]], fill=col, width=max(1, int(round(3 * frac))))

    # Animated mouse body + nose + 4 paws
    mx, my = fr.get("mouse_x_mm"), fr.get("mouse_y_mm")
    if mx is not None and my is not None:
        mpx = x_to_px(float(mx))
        mpy = y_to_px(float(my))
        paws = fr.get("paws") or {}
        for k in PAW_KEYS:
            pt = paws.get(k)
            if isinstance(pt, (list, tuple)) and len(pt) >= 2 and pt[0] is not None and pt[1] is not None:
                ppx = x_to_px(float(pt[0]))
                ppy = y_to_px(float(pt[1]))
                draw.line([mpx, mpy, ppx, ppy], fill=AMBER_RGB, width=2)
                draw.ellipse([ppx - 4, ppy - 4, ppx + 4, ppy + 4], fill=AMBER_RGB, outline=(255, 255, 255), width=1)

        # Body oval
        draw.ellipse([mpx - 18, mpy - 11, mpx + 18, mpy + 11], fill=CYAN_RGB, outline=(255, 255, 255), width=2)
        nx, ny = fr.get("nose_x_mm"), fr.get("nose_y_mm")
        if nx is not None and ny is not None:
            npx = x_to_px(float(nx))
            npy = y_to_px(float(ny))
            draw.line([mpx, mpy, npx, npy], fill=(226, 232, 240), width=2)
            draw.ellipse([npx - 4, npy - 4, npx + 4, npy + 4], fill=ROSE_RGB, outline=(255, 255, 255), width=1)


def _draw_hud_and_chart(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    tracking_data: dict[str, Any],
    frame_idx: int,
    fonts: dict[str, Any],
) -> None:
    """Draw the bottom Telemetry HUD cards + live-drawing speed chart."""
    x0, y0, pw, ph = rect
    draw.rounded_rectangle([x0, y0, x0 + pw, y0 + ph], radius=12, fill=PANEL_RGB, outline=BORDER_RGB, width=1)

    frames = tracking_data.get("frames") or []
    slips = tracking_data.get("slips") or []
    metrics = tracking_data.get("metrics") or {}
    v_info = tracking_data.get("video_info") or {}
    fps = float(v_info.get("fps") or 30.0) or 30.0

    start_frame = int(metrics.get("start_frame") or 0)
    end_frame = int(metrics.get("end_frame") or max(0, len(frames) - 1))

    fr = frames[min(frame_idx, len(frames) - 1)]
    cur_speed = float(fr.get("speed_cm_s") or 0.0)
    avg_speed = float(metrics.get("avg_speed_cm_s") or 0.0)
    max_speed = float(metrics.get("max_speed_cm_s") or 0.0)
    slips_so_far = sum(1 for s in slips if int(s["frame"]) <= frame_idx)
    total_slips = len(slips)

    # Digital stopwatch (0.000 s at start_frame, stops at end_frame)
    if frame_idx < start_frame:
        stopwatch_s = 0.0
    elif frame_idx <= end_frame:
        stopwatch_s = (frame_idx - start_frame) / fps
    else:
        stopwatch_s = (end_frame - start_frame) / fps

    # Left HUD metrics cards
    hud_w = 430
    cards = [
        ("STOPPER (START → CÉL)", f"{stopwatch_s:.3f} s", EMERALD_RGB),
        ("SEBESSÉG (AKT / ÁTL)", f"{cur_speed:.1f} / {avg_speed:.1f} cm/s", CYAN_RGB),
        ("FÉLRELÉPÉSEK", f"{slips_so_far} / {total_slips}", ROSE_RGB),
        ("KÉPKOCKA / POZÍCIÓ", f"#{frame_idx}  •  {fr.get('mouse_x_mm') or 0:.1f} mm", TEXT_RGB),
    ]
    cw = (hud_w - 36) // 2
    ch = (ph - 42) // 2
    for idx, (title, val, col) in enumerate(cards):
        col_i = idx % 2
        row_i = idx // 2
        cx = x0 + 16 + col_i * (cw + 10)
        cy = y0 + 16 + row_i * (ch + 10)
        draw.rounded_rectangle([cx, cy, cx + cw, cy + ch], radius=8, fill=PANEL_SOFT_RGB, outline=BORDER_RGB, width=1)
        draw.text((cx + 12, cy + 10), title, fill=MUTED_RGB, font=fonts["tiny"])
        draw.text((cx + 12, cy + 34), val, fill=col, font=fonts["hud_val"])

    # Right Speed Chart
    gx0 = x0 + hud_w + 18
    gy0 = y0 + 34
    gw = max(200, pw - hud_w - 42)
    gh = max(80, ph - 64)
    draw.text((gx0, y0 + 12), f"SEBESSÉGPROFIL (cm/s) — MAX: {max_speed:.1f} cm/s", fill=CYAN_RGB, font=fonts["label"])
    draw.rounded_rectangle([gx0, gy0, gx0 + gw, gy0 + gh], radius=8, fill=(12, 18, 30), outline=BORDER_RGB, width=1)

    n = len(frames)
    if n < 2:
        return

    speeds = [float(f.get("speed_cm_s") or 0.0) for f in frames]
    y_max = max(10.0, max(speeds) * 1.15)

    def fx(idx_val: int) -> float:
        return gx0 + (idx_val / max(1, n - 1)) * gw

    def fy(spd: float) -> float:
        return gy0 + gh - (spd / y_max) * (gh - 14) - 4

    # Grid lines
    for frac in (0.25, 0.5, 0.75):
        gy = gy0 + gh - frac * (gh - 14) - 4
        draw.line([gx0, gy, gx0 + gw, gy], fill=(24, 34, 52), width=1)

    # Start / End gate vertical lines
    draw.line([fx(start_frame), gy0, fx(start_frame), gy0 + gh], fill=EMERALD_RGB, width=2)
    draw.line([fx(end_frame), gy0, fx(end_frame), gy0 + gh], fill=ROSE_RGB, width=2)

    # Full faint speed reference curve
    full_pts = [(fx(i), fy(speeds[i])) for i in range(n)]
    draw.line(full_pts, fill=(38, 65, 92), width=2)

    # Live-drawn bright curve up to current frame
    if frame_idx >= 1:
        live_pts = full_pts[: frame_idx + 1]
        draw.line(live_pts, fill=CYAN_RGB, width=3)

    # Slip markers on speed graph
    for s in slips:
        sf = int(s["frame"])
        sx = fx(min(sf, n - 1))
        col = ROSE_RGB if sf <= frame_idx else (120, 40, 58)
        draw.line([sx, gy0 + 4, sx, gy0 + gh - 4], fill=col, width=2)

    # Playhead cursor
    px = fx(frame_idx)
    draw.line([px, gy0, px, gy0 + gh], fill=(255, 255, 255), width=2)


def render_telemetry_mp4(
    video_path: Optional[Path],
    ladder: dict[str, Any],
    tracking_data: dict[str, Any],
    output_path: Path,
    layout: str = "split",
    speed: float = 1.0,
    show_video_overlay: bool = True,
    progress_cb: ProgressCB = None,
) -> dict[str, Any]:
    """Render synchronized telemetry studio video into a browser/device-safe H.264 MP4."""
    frames = tracking_data.get("frames") or []
    slips = tracking_data.get("slips") or []
    v_info = tracking_data.get("video_info") or {}
    fps = float(v_info.get("fps") or 30.0) or 30.0
    n_frames = len(frames)
    if n_frames == 0:
        raise ValueError("Nincs renderelhető képkocka a tracking_data.json-ban.")

    if layout not in {"split", "digital_twin"}:
        layout = "split"

    out_w = 1600
    out_h = 960 if layout == "split" else 660

    speed_val = 0.5 if float(speed) <= 0.75 else 1.0
    if speed_val < 1.0:
        if fps * speed_val >= 20.0:
            out_fps = fps * speed_val
            repeat_factor = 1
        else:
            out_fps = fps
            repeat_factor = 2
    else:
        out_fps = fps
        repeat_factor = 1

    fonts = {
        "label": _load_font(15, bold=True),
        "body": _load_font(16, bold=False),
        "hud_val": _load_font(22, bold=True, mono=True),
        "tiny": _load_font(12, bold=False),
        "tiny_bold": _load_font(12, bold=True),
    }

    cap = cv2.VideoCapture(str(video_path)) if (layout == "split" and video_path and video_path.exists()) else None

    try:
        with FFmpegVideoWriter(output_path, out_w, out_h, fps=out_fps, crf=20) as writer:
            for idx in range(n_frames):
                video_bgr = None
                if cap is not None and cap.isOpened():
                    ok, fr_bgr = cap.read()
                    if ok and fr_bgr is not None:
                        video_bgr = fr_bgr

                canvas_rgb = np.full((out_h, out_w, 3), BG_RGB, dtype=np.uint8)
                active_slips = [s for s in slips if abs(int(s["frame"]) - idx) <= 4]

                if layout == "split":
                    _draw_video_panel(
                        canvas_rgb,
                        video_bgr,
                        frames[idx],
                        ladder,
                        active_slips,
                        rect=(16, 14, out_w - 32, 430),
                        show_overlay=show_video_overlay,
                        fonts=fonts,
                    )
                    pil_img = Image.fromarray(canvas_rgb)
                    draw = ImageDraw.Draw(pil_img)
                    _draw_digital_twin(
                        draw,
                        rect=(16, 456, out_w - 32, 244),
                        ladder=ladder,
                        frames=frames,
                        frame_idx=idx,
                        slips=slips,
                        fonts=fonts,
                    )
                    _draw_hud_and_chart(
                        draw,
                        rect=(16, 712, out_w - 32, 234),
                        tracking_data=tracking_data,
                        frame_idx=idx,
                        fonts=fonts,
                    )
                else:
                    pil_img = Image.fromarray(canvas_rgb)
                    draw = ImageDraw.Draw(pil_img)
                    _draw_digital_twin(
                        draw,
                        rect=(16, 16, out_w - 32, 350),
                        ladder=ladder,
                        frames=frames,
                        frame_idx=idx,
                        slips=slips,
                        fonts=fonts,
                    )
                    _draw_hud_and_chart(
                        draw,
                        rect=(16, 380, out_w - 32, 264),
                        tracking_data=tracking_data,
                        frame_idx=idx,
                        fonts=fonts,
                    )

                frame_bgr_out = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
                for _ in range(repeat_factor):
                    writer.write(frame_bgr_out)

                if progress_cb and (idx % 5 == 0 or idx == n_frames - 1):
                    pct = min(99.0, ((idx + 1) / n_frames) * 99.0)
                    progress_cb(pct, f"MP4 renderelés ({idx + 1}/{n_frames} képkocka)...")
    finally:
        if cap is not None:
            cap.release()

    if progress_cb:
        progress_cb(100.0, "MP4 export elkészült!")

    return {
        "output_path": str(output_path),
        "filename": output_path.name,
        "width": out_w,
        "height": out_h,
        "fps": round(out_fps, 2),
        "frames_rendered": n_frames * repeat_factor,
    }
