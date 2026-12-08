(() => {
  "use strict";

  const PAW_KEYS = ["fl_paw", "fr_paw", "hl_paw", "hr_paw"];

  const state = {
    sessionId: null,
    ladder: null,
    videoInfo: null,
    trackingData: null,
    currentFrame: 0,
    playbackRate: 1.0,
    isPlaying: false,
    rafId: null,
    syncTimer: null,
    undoStack: [],
    calibImage: null,
    calibPoints: [], // [{pixel: [x,y], ladder_mm: [xmm, ymm]}]
    calibDraggingIdx: -1,
    arucoMarkers: [],
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);
  const videoEl = $("videoPlayer");
  const overlayCanvas = $("videoOverlayCanvas");
  const twinCanvas = $("digitalTwinCanvas");
  const chartCanvas = $("speedChartCanvas");
  const calibCanvas = $("calibCanvas");
  const scrubber = $("frameScrubber");

  function setStatusBadge(el, text, ok) {
    el.textContent = text;
    el.classList.toggle("ok", Boolean(ok));
  }

  function resizeCanvasToDisplay(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(2, Math.round(rect.width * dpr));
    const h = Math.max(2, Math.round(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, width: rect.width, height: rect.height };
  }

  async function apiJson(url, options = {}) {
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.detail || `HTTP ${resp.status}`);
    }
    return data;
  }

  async function pollJob(jobId, progressBarEl, progressTextEl) {
    while (true) {
      const job = await apiJson(`/api/jobs/${jobId}`);
      const pct = Math.max(0, Math.min(100, Number(job.progress || 0)));
      if (progressBarEl) progressBarEl.style.width = `${pct.toFixed(1)}%`;
      if (progressTextEl) progressTextEl.textContent = `${Math.round(pct)}% — ${job.message || ""}`;
      if (job.status === "done") return job.result || {};
      if (job.status === "error") throw new Error(job.error || job.message || "Háttérhiba");
      await new Promise((r) => setTimeout(r, 350));
    }
  }

  // Homography projection helper: H is 3x3 row-major array
  function applyHomography(H, x, y) {
    const w = H[2][0] * x + H[2][1] * y + H[2][2];
    if (Math.abs(w) < 1e-8) return null;
    return [
      (H[0][0] * x + H[0][1] * y + H[0][2]) / w,
      (H[1][0] * x + H[1][1] * y + H[1][2]) / w,
    ];
  }

  function getTotalFrames() {
    if (state.trackingData && state.trackingData.frames && state.trackingData.frames.length) {
      return state.trackingData.frames.length;
    }
    if (state.videoInfo && state.videoInfo.total_frames) {
      return Number(state.videoInfo.total_frames);
    }
    return 1;
  }

  function getFps() {
    if (state.trackingData && state.trackingData.video_info && state.trackingData.video_info.fps) {
      return Number(state.trackingData.video_info.fps);
    }
    if (state.videoInfo && state.videoInfo.fps) {
      return Number(state.videoInfo.fps);
    }
    return 30.0;
  }

  function getFrameData(idx) {
    if (!state.trackingData || !state.trackingData.frames || !state.trackingData.frames.length) {
      return null;
    }
    const clamped = Math.max(0, Math.min(idx, state.trackingData.frames.length - 1));
    return state.trackingData.frames[clamped];
  }

  function getRenderedVideoBox() {
    const stageRect = $("videoStage").getBoundingClientRect();
    const vw = videoEl.videoWidth || (state.videoInfo ? state.videoInfo.width : 16);
    const vh = videoEl.videoHeight || (state.videoInfo ? state.videoInfo.height : 9);
    const scale = Math.min(stageRect.width / Math.max(1, vw), stageRect.height / Math.max(1, vh));
    const dispW = vw * scale;
    const dispH = vh * scale;
    return {
      offsetX: (stageRect.width - dispW) * 0.5,
      offsetY: (stageRect.height - dispH) * 0.5,
      dispW,
      dispH,
      vidW: vw,
      vidH: vh,
      scale,
    };
  }

  // ---------------- Session & Setup ----------------

  async function initSession() {
    const created = await apiJson("/api/session/create", { method: "POST" });
    state.sessionId = created.session_id;

    // Auto-load workspace default ladder_model.json if available
    try {
      const health = await apiJson("/api/health");
      if (health.has_default_ladder) {
        const res = await apiJson(`/api/session/${state.sessionId}/ladder?use_default=true`, { method: "POST" });
        onLadderLoaded(res.ladder, res.filename);
      }
    } catch (_) {
      // Optional
    }
  }

  function onLadderLoaded(ladder, filename) {
    state.ladder = ladder;
    const meta = ladder.metadata || {};
    setStatusBadge($("badgeLadder"), `Létra: ${meta.name || filename} (${meta.rung_count} fok)`, true);
    $("setupLadderStatus").textContent = `Betöltve: ${filename} (${meta.length_mm} × ${meta.width_mm} mm, ${meta.rung_count} fok)`;
    if (state.calibPoints.length === 0) {
      applyCalibPreset("full");
    } else {
      renderCalibTable();
    }
    updateButtonsState();
    renderAll();
  }

  function onTrackingLoaded(trackingData) {
    state.trackingData = trackingData;
    state.undoStack = [];
    const total = getTotalFrames();
    scrubber.max = String(Math.max(0, total - 1));
    state.currentFrame = 0;
    scrubber.value = "0";
    setStatusBadge(
      $("badgeTracking"),
      `Elemzés: ${trackingData.slips.length} félrelépés • ${(trackingData.metrics?.traversal_time_s ?? 0).toFixed(2)} s`,
      true
    );
    updateButtonsState();
    renderGateLabels();
    renderSlipList();
    seekToFrame(0);
  }

  function updateButtonsState() {
    const hasLadder = Boolean(state.ladder);
    const hasVideo = Boolean(state.videoInfo || (videoEl.src && videoEl.src.length > 0));
    const hasTracking = Boolean(state.trackingData);

    $("btnRunAnalysis").disabled = !(hasLadder && hasVideo && state.calibPoints.length >= 4);
    $("btnOpenExportMp4").disabled = !(hasLadder && hasTracking);
    $("btnExportCsv").disabled = !(hasLadder && hasTracking);
    $("btnExportJson").disabled = !(hasLadder && hasTracking);
    $("btnAddManualSlip").disabled = !(hasLadder && hasTracking);
    $("btnUndoSlip").disabled = state.undoStack.length === 0;
  }

  async function loadFrame0ForCalibration() {
    if (!state.sessionId) return;
    const img = new Image();
    img.onload = () => {
      state.calibImage = img;
      drawCalibCanvas();
    };
    img.src = `/api/session/${state.sessionId}/video/frame/0?t=${Date.now()}`;
  }

  // ---------------- Calibration Canvas & Presets ----------------

  function applyCalibPreset(kind) {
    if (!state.ladder) return;
    const meta = state.ladder.metadata || {};
    const width = Number(meta.width_mm || 50);
    const length = Number(meta.length_mm || 530);
    const rungs = state.ladder.rungs || [];

    let xLeft = Number(meta.start_gate_x_mm || 0);
    let xRight = Number(meta.end_gate_x_mm || length);
    if (kind === "span" && rungs.length >= 10) {
      xLeft = Number(rungs[0].x_mm);
      const idx = Math.min(rungs.length - 1, 14);
      xRight = Number(rungs[idx].x_mm);
    }

    const defaultsMm = [
      [xLeft, 0],
      [xRight, 0],
      [xRight, width],
      [xLeft, width],
    ];

    if (state.calibPoints.length === 4) {
      state.calibPoints.forEach((p, i) => {
        p.ladder_mm = defaultsMm[i];
      });
    } else if (state.calibImage) {
      const w = state.calibImage.naturalWidth || 960;
      const h = state.calibImage.naturalHeight || 540;
      state.calibPoints = [
        { pixel: [Math.round(w * 0.1), Math.round(h * 0.35)], ladder_mm: defaultsMm[0] },
        { pixel: [Math.round(w * 0.9), Math.round(h * 0.35)], ladder_mm: defaultsMm[1] },
        { pixel: [Math.round(w * 0.9), Math.round(h * 0.65)], ladder_mm: defaultsMm[2] },
        { pixel: [Math.round(w * 0.1), Math.round(h * 0.65)], ladder_mm: defaultsMm[3] },
      ];
    }
    drawCalibCanvas();
    renderCalibTable();
    updateButtonsState();
  }

  function getCalibTransform() {
    const rect = calibCanvas.getBoundingClientRect();
    if (!state.calibImage) {
      return { offsetX: 0, offsetY: 0, scale: 1, dispW: rect.width, dispH: rect.height };
    }
    const iw = state.calibImage.naturalWidth || 960;
    const ih = state.calibImage.naturalHeight || 540;
    const scale = Math.min(rect.width / iw, rect.height / ih);
    const dispW = iw * scale;
    const dispH = ih * scale;
    return {
      offsetX: (rect.width - dispW) * 0.5,
      offsetY: (rect.height - dispH) * 0.5,
      scale,
      dispW,
      dispH,
    };
  }

  function drawCalibCanvas() {
    const { ctx, width, height } = resizeCanvasToDisplay(calibCanvas);
    ctx.fillStyle = "#060a12";
    ctx.fillRect(0, 0, width, height);

    if (!state.calibImage) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "13px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Tölts fel egy videót az első képkocka megjelenítéséhez.", width / 2, height / 2);
      return;
    }

    const tr = getCalibTransform();
    ctx.drawImage(state.calibImage, tr.offsetX, tr.offsetY, tr.dispW, tr.dispH);

    // Draw ArUco markers if tested
    for (const m of state.arucoMarkers) {
      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = 2;
      ctx.beginPath();
      m.corners.forEach(([px, py], i) => {
        const cx = tr.offsetX + px * tr.scale;
        const cy = tr.offsetY + py * tr.scale;
        if (i === 0) ctx.moveTo(cx, cy);
        else ctx.lineTo(cx, cy);
      });
      ctx.closePath();
      ctx.stroke();
      ctx.fillStyle = "#10b981";
      ctx.font = "bold 11px monospace";
      ctx.fillText(`ID:${m.id}`, tr.offsetX + m.center[0] * tr.scale + 6, tr.offsetY + m.center[1] * tr.scale);
    }

    // Draw calibration quad
    if (state.calibPoints.length >= 2) {
      ctx.strokeStyle = "rgba(56, 189, 248, 0.85)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      state.calibPoints.forEach((pt, idx) => {
        const cx = tr.offsetX + pt.pixel[0] * tr.scale;
        const cy = tr.offsetY + pt.pixel[1] * tr.scale;
        if (idx === 0) ctx.moveTo(cx, cy);
        else ctx.lineTo(cx, cy);
      });
      if (state.calibPoints.length === 4) ctx.closePath();
      ctx.stroke();
    }

    // Draw handles
    const labels = ["P1", "P2", "P3", "P4"];
    state.calibPoints.forEach((pt, idx) => {
      const cx = tr.offsetX + pt.pixel[0] * tr.scale;
      const cy = tr.offsetY + pt.pixel[1] * tr.scale;
      ctx.fillStyle = "#38bdf8";
      ctx.beginPath();
      ctx.arc(cx, cy, 6.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.fillStyle = "#f8fafc";
      ctx.font = "bold 11px monospace";
      ctx.fillText(labels[idx] || `P${idx + 1}`, cx + 9, cy - 6);
    });
  }

  function renderCalibTable() {
    const container = $("calibPointsTable");
    container.replaceChildren();
    state.calibPoints.forEach((pt, idx) => {
      const row = document.createElement("div");
      row.className = "calib-pt-row";

      const tag = document.createElement("strong");
      tag.className = "mono text-cyan";
      tag.textContent = `P${idx + 1}`;

      const inpX = document.createElement("input");
      inpX.type = "number";
      inpX.step = "0.5";
      inpX.value = String(pt.ladder_mm[0]);
      inpX.title = "Létra X (mm)";
      inpX.addEventListener("change", () => {
        pt.ladder_mm[0] = Number(inpX.value || 0);
      });

      const inpY = document.createElement("input");
      inpY.type = "number";
      inpY.step = "0.5";
      inpY.value = String(pt.ladder_mm[1]);
      inpY.title = "Létra Y (mm)";
      inpY.addEventListener("change", () => {
        pt.ladder_mm[1] = Number(inpY.value || 0);
      });

      row.append(tag, inpX, inpY);
      container.appendChild(row);
    });
  }

  function initCalibInteractions() {
    const getEventImgCoords = (evt) => {
      const rect = calibCanvas.getBoundingClientRect();
      const tr = getCalibTransform();
      const px = (evt.clientX - rect.left - tr.offsetX) / tr.scale;
      const py = (evt.clientY - rect.top - tr.offsetY) / tr.scale;
      return [px, py, tr.scale];
    };

    calibCanvas.addEventListener("mousedown", (evt) => {
      if (!state.calibImage) return;
      const [px, py, scale] = getEventImgCoords(evt);
      // Check if grabbing existing point
      const hitIdx = state.calibPoints.findIndex((pt) => Math.hypot(pt.pixel[0] - px, pt.pixel[1] - py) * scale <= 14);
      if (hitIdx >= 0) {
        state.calibDraggingIdx = hitIdx;
        return;
      }
      if (state.calibPoints.length < 4) {
        const meta = (state.ladder && state.ladder.metadata) || {};
        const length = Number(meta.length_mm || 530);
        const width = Number(meta.width_mm || 50);
        const defaults = [
          [0, 0],
          [length, 0],
          [length, width],
          [0, width],
        ];
        const idx = state.calibPoints.length;
        state.calibPoints.push({
          pixel: [Math.round(px), Math.round(py)],
          ladder_mm: defaults[idx],
        });
        drawCalibCanvas();
        renderCalibTable();
        updateButtonsState();
      }
    });

    window.addEventListener("mousemove", (evt) => {
      if (state.calibDraggingIdx < 0 || !state.calibImage) return;
      const [px, py] = getEventImgCoords(evt);
      const iw = state.calibImage.naturalWidth || 960;
      const ih = state.calibImage.naturalHeight || 540;
      state.calibPoints[state.calibDraggingIdx].pixel = [
        Math.max(0, Math.min(iw, Math.round(px))),
        Math.max(0, Math.min(ih, Math.round(py))),
      ];
      drawCalibCanvas();
    });

    window.addEventListener("mouseup", () => {
      state.calibDraggingIdx = -1;
    });
  }

  // ---------------- Telemetry Rendering (3 Bands) ----------------

  function renderRealityOverlay(frameIdx) {
    const { ctx, width, height } = resizeCanvasToDisplay(overlayCanvas);
    ctx.clearRect(0, 0, width, height);

    const fr = getFrameData(frameIdx);
    if (!fr || !state.ladder || !fr.homography) return;

    const showLadder = $("chkOverlayLadder").checked;
    const showMouse = $("chkOverlayMouse").checked;
    const showSlips = $("chkOverlaySlips").checked;
    if (!showLadder && !showMouse && !showSlips) return;

    const box = getRenderedVideoBox();
    const H = fr.homography;
    const toScreen = (xmm, ymm) => {
      const p = applyHomography(H, xmm, ymm);
      if (!p) return null;
      return [box.offsetX + p[0] * box.scale, box.offsetY + p[1] * box.scale];
    };

    const meta = state.ladder.metadata || {};
    const lengthMm = Number(meta.length_mm || 530);
    const widthMm = Number(meta.width_mm || 50);

    if (showLadder) {
      ctx.strokeStyle = "rgba(56, 189, 248, 0.7)";
      ctx.lineWidth = 1.6;
      const rTop0 = toScreen(0, 0);
      const rTop1 = toScreen(lengthMm, 0);
      const rBot0 = toScreen(0, widthMm);
      const rBot1 = toScreen(lengthMm, widthMm);
      if (rTop0 && rTop1) {
        ctx.beginPath();
        ctx.moveTo(rTop0[0], rTop0[1]);
        ctx.lineTo(rTop1[0], rTop1[1]);
        ctx.stroke();
      }
      if (rBot0 && rBot1) {
        ctx.beginPath();
        ctx.moveTo(rBot0[0], rBot0[1]);
        ctx.lineTo(rBot1[0], rBot1[1]);
        ctx.stroke();
      }

      ctx.strokeStyle = "rgba(148, 163, 184, 0.55)";
      ctx.lineWidth = 1.2;
      for (const r of state.ladder.rungs || []) {
        const p0 = toScreen(r.x_mm, 0);
        const p1 = toScreen(r.x_mm, widthMm);
        if (!p0 || !p1) continue;
        ctx.beginPath();
        ctx.moveTo(p0[0], p0[1]);
        ctx.lineTo(p1[0], p1[1]);
        ctx.stroke();
      }

      // Gates
      for (const [gx, col] of [
        [Number(meta.start_gate_x_mm || 0), "#10b981"],
        [Number(meta.end_gate_x_mm || lengthMm), "#f43f5e"],
      ]) {
        const g0 = toScreen(gx, -10);
        const g1 = toScreen(gx, widthMm + 10);
        if (g0 && g1) {
          ctx.strokeStyle = col;
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.moveTo(g0[0], g0[1]);
          ctx.lineTo(g1[0], g1[1]);
          ctx.stroke();
        }
      }
    }

    if (showSlips && state.trackingData.slips) {
      const gaps = state.ladder.gaps || [];
      const active = state.trackingData.slips.filter((s) => Math.abs(Number(s.frame) - frameIdx) <= 4);
      for (const sl of active) {
        const g = gaps[sl.gap_index];
        if (!g) continue;
        const poly = [
          toScreen(g.x_start_mm, -6),
          toScreen(g.x_end_mm, -6),
          toScreen(g.x_end_mm, widthMm + 18),
          toScreen(g.x_start_mm, widthMm + 18),
        ];
        if (poly.every(Boolean)) {
          ctx.fillStyle = "rgba(244, 63, 94, 0.35)";
          ctx.strokeStyle = "#f43f5e";
          ctx.lineWidth = 2;
          ctx.beginPath();
          poly.forEach((pt, idx) => (idx === 0 ? ctx.moveTo(pt[0], pt[1]) : ctx.lineTo(pt[0], pt[1])));
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
        }
      }
    }

    if (showMouse && fr.mouse_x_mm != null && fr.mouse_y_mm != null) {
      const mp = toScreen(fr.mouse_x_mm, fr.mouse_y_mm);
      if (mp) {
        const paws = fr.paws || {};
        ctx.strokeStyle = "#f59e0b";
        ctx.lineWidth = 2;
        for (const k of PAW_KEYS) {
          const p = paws[k];
          if (Array.isArray(p) && p[0] != null && p[1] != null) {
            const pp = toScreen(p[0], p[1]);
            if (pp) {
              ctx.beginPath();
              ctx.moveTo(mp[0], mp[1]);
              ctx.lineTo(pp[0], pp[1]);
              ctx.stroke();
              ctx.fillStyle = "#f59e0b";
              ctx.beginPath();
              ctx.arc(pp[0], pp[1], 4.5, 0, Math.PI * 2);
              ctx.fill();
            }
          }
        }
        ctx.fillStyle = "#38bdf8";
        ctx.beginPath();
        ctx.arc(mp[0], mp[1], 6, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2;
        ctx.stroke();
      }
    }
  }

  function renderDigitalTwin(frameIdx) {
    const { ctx, width, height } = resizeCanvasToDisplay(twinCanvas);
    ctx.fillStyle = "#080e19";
    ctx.fillRect(0, 0, width, height);

    if (!state.ladder) {
      ctx.fillStyle = "#64748b";
      ctx.font = "13px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Digitális Iker megjelenítéséhez tölts be egy ladder_model.json fájlt.", width / 2, height / 2);
      return;
    }

    const meta = state.ladder.metadata || {};
    const lengthMm = Number(meta.length_mm || 530);
    const widthMm = Number(meta.width_mm || 50);
    const startX = Number(meta.start_gate_x_mm || 0);
    const endX = Number(meta.end_gate_x_mm || lengthMm);

    const padL = 38;
    const padR = 32;
    const ladW = Math.max(100, width - padL - padR);
    const ladH = Math.max(54, height * 0.44);
    const ladY0 = (height - ladH) * 0.54;
    const ladY1 = ladY0 + ladH;

    const xPx = (xmm) => padL + (xmm / Math.max(1, lengthMm)) * ladW;
    const yPx = (ymm) => ladY0 + (ymm / Math.max(1, widthMm)) * ladH;

    const fr = getFrameData(frameIdx);
    const slips = (state.trackingData && state.trackingData.slips) || [];

    // Camera FOV highlight
    if (fr && Array.isArray(fr.camera_fov_mm)) {
      const fx0 = Math.max(padL - 6, xPx(fr.camera_fov_mm[0]));
      const fx1 = Math.min(padL + ladW + 6, xPx(fr.camera_fov_mm[1]));
      if (fx1 > fx0) {
        ctx.fillStyle = "rgba(56, 189, 248, 0.12)";
        ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
        ctx.lineWidth = 1;
        ctx.fillRect(fx0, ladY0 - 16, fx1 - fx0, ladH + 32);
        ctx.strokeRect(fx0, ladY0 - 16, fx1 - fx0, ladH + 32);
      }
    }

    // Slip gap error heatmap (past & active slips)
    const gaps = state.ladder.gaps || [];
    const pastSlips = slips.filter((s) => Number(s.frame) <= frameIdx);
    const activeSlips = slips.filter((s) => Math.abs(Number(s.frame) - frameIdx) <= 4);
    const activeGapIds = new Set(activeSlips.map((s) => Number(s.gap_index)));

    for (const sl of pastSlips) {
      const g = gaps[sl.gap_index];
      if (!g) continue;
      const gx0 = xPx(g.x_start_mm);
      const gx1 = xPx(g.x_end_mm);
      const isAct = activeGapIds.has(Number(sl.gap_index));
      ctx.fillStyle = isAct ? "rgba(244, 63, 94, 0.72)" : "rgba(244, 63, 94, 0.28)";
      ctx.fillRect(gx0, ladY0, Math.max(2, gx1 - gx0), ladH);
    }

    // Ladder rails
    ctx.strokeStyle = "#64748b";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(padL, ladY0);
    ctx.lineTo(padL + ladW, ladY0);
    ctx.moveTo(padL, ladY1);
    ctx.lineTo(padL + ladW, ladY1);
    ctx.stroke();

    // Rungs
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1.8;
    for (const r of state.ladder.rungs || []) {
      const rx = xPx(r.x_mm);
      ctx.beginPath();
      ctx.moveTo(rx, ladY0);
      ctx.lineTo(rx, ladY1);
      ctx.stroke();
    }

    // Ruler ticks
    ctx.fillStyle = "#94a3b8";
    ctx.font = "10.5px monospace";
    ctx.textAlign = "center";
    for (let mm = 0; mm <= lengthMm; mm += 50) {
      const tx = xPx(mm);
      ctx.strokeStyle = "#334155";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(tx, ladY1 + 2);
      ctx.lineTo(tx, ladY1 + 7);
      ctx.stroke();
      ctx.fillText(`${mm}`, tx, ladY1 + 19);
    }

    // Start & End gates
    const sx = xPx(startX);
    const ex = xPx(endX);
    ctx.strokeStyle = "#10b981";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(sx, ladY0 - 16);
    ctx.lineTo(sx, ladY1 + 14);
    ctx.stroke();
    ctx.fillStyle = "#10b981";
    ctx.font = "bold 10.5px sans-serif";
    ctx.fillText("START", sx, ladY0 - 21);

    ctx.strokeStyle = "#f43f5e";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(ex, ladY0 - 16);
    ctx.lineTo(ex, ladY1 + 14);
    ctx.stroke();
    ctx.fillStyle = "#f43f5e";
    ctx.fillText("CÉL", ex, ladY0 - 21);

    // Persistent pins for all slips on the error map
    state._twinPins = [];
    for (const sl of slips) {
      const px = xPx(sl.x_mm);
      const isPast = Number(sl.frame) <= frameIdx;
      const isAct = Math.abs(Number(sl.frame) - frameIdx) <= 4;
      const pinY = ladY0 - 10;
      ctx.strokeStyle = isPast ? "#f43f5e" : "rgba(244, 63, 94, 0.35)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(px, ladY0);
      ctx.lineTo(px, pinY);
      ctx.stroke();

      const rad = isAct ? 7.5 : 5;
      ctx.fillStyle = isPast ? "#f43f5e" : "rgba(244, 63, 94, 0.35)";
      ctx.beginPath();
      ctx.arc(px, pinY - 3, rad, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1;
      ctx.stroke();
      state._twinPins.push({ x: px, y: pinY - 3, r: 11, frame: Number(sl.frame) });
    }

    if (!state.trackingData || !state.trackingData.frames.length) return;

    // Fading trail
    const trailStart = Math.max(0, frameIdx - 28);
    for (let k = trailStart + 1; k <= frameIdx; k += 1) {
      const f0 = state.trackingData.frames[k - 1];
      const f1 = state.trackingData.frames[k];
      if (!f0 || !f1 || f0.mouse_x_mm == null || f1.mouse_x_mm == null) continue;
      const frac = (k - trailStart) / Math.max(1, frameIdx - trailStart);
      ctx.strokeStyle = `rgba(56, 189, 248, ${(0.12 + 0.68 * frac).toFixed(2)})`;
      ctx.lineWidth = 1 + 2.5 * frac;
      ctx.beginPath();
      ctx.moveTo(xPx(f0.mouse_x_mm), yPx(f0.mouse_y_mm));
      ctx.lineTo(xPx(f1.mouse_x_mm), yPx(f1.mouse_y_mm));
      ctx.stroke();
    }

    // Animated mouse + paws + nose
    if (fr && fr.mouse_x_mm != null && fr.mouse_y_mm != null) {
      const mpx = xPx(fr.mouse_x_mm);
      const mpy = yPx(fr.mouse_y_mm);
      const paws = fr.paws || {};

      for (const k of PAW_KEYS) {
        const pt = paws[k];
        if (Array.isArray(pt) && pt[0] != null && pt[1] != null) {
          const ppx = xPx(pt[0]);
          const ppy = yPx(pt[1]);
          ctx.strokeStyle = "#f59e0b";
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.moveTo(mpx, mpy);
          ctx.lineTo(ppx, ppy);
          ctx.stroke();
          ctx.fillStyle = "#f59e0b";
          ctx.beginPath();
          ctx.arc(ppx, ppy, 3.8, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      ctx.fillStyle = "#38bdf8";
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.ellipse(mpx, mpy, 15, 9, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      if (fr.nose_x_mm != null && fr.nose_y_mm != null) {
        const npx = xPx(fr.nose_x_mm);
        const npy = yPx(fr.nose_y_mm);
        ctx.strokeStyle = "#e2e8f0";
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.moveTo(mpx, mpy);
        ctx.lineTo(npx, npy);
        ctx.stroke();
        ctx.fillStyle = "#f43f5e";
        ctx.beginPath();
        ctx.arc(npx, npy, 3.8, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  function renderHudAndChart(frameIdx) {
    const td = state.trackingData;
    const fps = getFps();

    if (!td || !td.frames.length) {
      $("hudStopwatch").textContent = "0.000 s";
      $("hudSpeed").textContent = "0.0 / 0.0 cm/s";
      $("hudMaxSpeed").textContent = "0.0 cm/s";
      $("hudSlips").textContent = "0";
      $("hudFramePos").textContent = `#${frameIdx} • 0.0 mm`;
      const { ctx, width, height } = resizeCanvasToDisplay(chartCanvas);
      ctx.fillStyle = "#080e19";
      ctx.fillRect(0, 0, width, height);
      return;
    }

    const fr = getFrameData(frameIdx);
    const metrics = td.metrics || {};
    const startF = Number(metrics.start_frame || 0);
    const endF = Number(metrics.end_frame || td.frames.length - 1);

    let stopwatch = 0;
    if (frameIdx >= startF && frameIdx <= endF) stopwatch = (frameIdx - startF) / fps;
    else if (frameIdx > endF) stopwatch = (endF - startF) / fps;

    const curSpeed = Number(fr?.speed_cm_s || 0);
    const avgSpeed = Number(metrics.avg_speed_cm_s || 0);
    const maxSpeed = Number(metrics.max_speed_cm_s || 0);
    const slipsSoFar = td.slips.filter((s) => Number(s.frame) <= frameIdx).length;

    $("hudStopwatch").textContent = `${stopwatch.toFixed(3)} s`;
    $("hudSpeed").textContent = `${curSpeed.toFixed(1)} / ${avgSpeed.toFixed(1)} cm/s`;
    $("hudMaxSpeed").textContent = `${maxSpeed.toFixed(1)} cm/s`;
    $("hudSlips").textContent = `${slipsSoFar} / ${td.slips.length}`;
    $("hudFramePos").textContent = `#${frameIdx} • ${(fr?.mouse_x_mm ?? 0).toFixed(1)} mm`;
    $("chartTimeReadout").textContent = `t = ${(fr?.t ?? frameIdx / fps).toFixed(3)} s`;

    // Speed chart
    const { ctx, width, height } = resizeCanvasToDisplay(chartCanvas);
    ctx.fillStyle = "#080e19";
    ctx.fillRect(0, 0, width, height);

    const n = td.frames.length;
    if (n < 2) return;
    const speeds = td.frames.map((f) => Number(f.speed_cm_s || 0));
    const yMax = Math.max(10, ...speeds) * 1.15;

    const fx = (i) => (i / Math.max(1, n - 1)) * width;
    const fy = (s) => height - 8 - (s / yMax) * (height - 16);

    // Grid
    ctx.strokeStyle = "rgba(51, 65, 85, 0.45)";
    ctx.lineWidth = 1;
    for (const frac of [0.25, 0.5, 0.75]) {
      const y = height - 8 - frac * (height - 16);
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }

    // Start & End gates
    ctx.strokeStyle = "#10b981";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(fx(startF), 0);
    ctx.lineTo(fx(startF), height);
    ctx.stroke();

    ctx.strokeStyle = "#f43f5e";
    ctx.beginPath();
    ctx.moveTo(fx(endF), 0);
    ctx.lineTo(fx(endF), height);
    ctx.stroke();

    // Full background curve
    ctx.strokeStyle = "rgba(56, 189, 248, 0.22)";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    speeds.forEach((s, i) => (i === 0 ? ctx.moveTo(fx(i), fy(s)) : ctx.lineTo(fx(i), fy(s))));
    ctx.stroke();

    // Live foreground curve
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    for (let i = 0; i <= Math.min(frameIdx, n - 1); i += 1) {
      if (i === 0) ctx.moveTo(fx(i), fy(speeds[i]));
      else ctx.lineTo(fx(i), fy(speeds[i]));
    }
    ctx.stroke();

    // Slip lines
    for (const sl of td.slips) {
      const sx = fx(Math.min(Number(sl.frame), n - 1));
      ctx.strokeStyle = Number(sl.frame) <= frameIdx ? "#f43f5e" : "rgba(244, 63, 94, 0.42)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(sx, 2);
      ctx.lineTo(sx, height - 2);
      ctx.stroke();
    }

    // Playhead
    const px = fx(frameIdx);
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, height);
    ctx.stroke();
  }

  function renderAll() {
    renderRealityOverlay(state.currentFrame);
    renderDigitalTwin(state.currentFrame);
    renderHudAndChart(state.currentFrame);
  }

  // ---------------- Playback & Seeking ----------------

  function seekToFrame(frameIdx) {
    const maxF = Math.max(0, getTotalFrames() - 1);
    const target = Math.max(0, Math.min(Math.round(frameIdx), maxF));
    state.currentFrame = target;
    scrubber.value = String(target);

    if (videoEl.src && videoEl.readyState >= 1) {
      const fps = getFps();
      // +0.15 frame offset prevents H.264 PTS rounding from sticking to the prior frame
      const targetTime = (target + 0.15) / fps;
      if (Math.abs(videoEl.currentTime - targetTime) > 0.004) {
        videoEl.currentTime = Math.min(videoEl.duration || targetTime, Math.max(0, targetTime));
      }
    }
    renderAll();
    highlightActiveSlipRow();
  }

  function stepFrame(delta) {
    if (state.isPlaying) togglePlay(false);
    seekToFrame(state.currentFrame + delta);
  }

  function playbackLoop() {
    if (!state.isPlaying) return;
    const fps = getFps();
    const total = getTotalFrames();
    const frameFromVideo = Math.min(total - 1, Math.max(0, Math.floor(videoEl.currentTime * fps)));
    state.currentFrame = frameFromVideo;
    scrubber.value = String(frameFromVideo);
    renderAll();
    highlightActiveSlipRow();

    if (videoEl.ended || frameFromVideo >= total - 1) {
      togglePlay(false);
      return;
    }
    state.rafId = requestAnimationFrame(playbackLoop);
  }

  function togglePlay(forceState) {
    const next = typeof forceState === "boolean" ? forceState : !state.isPlaying;
    if (next && (!videoEl.src || getTotalFrames() <= 1)) return;
    state.isPlaying = next;
    $("btnPlayPause").textContent = next ? "❚❚ Szünet" : "▶ Lejátszás";
    if (next) {
      if (state.currentFrame >= getTotalFrames() - 1) {
        seekToFrame(0);
      }
      videoEl.playbackRate = state.playbackRate;
      videoEl.play().catch(() => {});
      state.rafId = requestAnimationFrame(playbackLoop);
    } else {
      videoEl.pause();
      if (state.rafId) cancelAnimationFrame(state.rafId);
      state.rafId = null;
      renderAll();
    }
  }

  // ---------------- Gate Tuning & Slip Editor ----------------

  function renderGateLabels() {
    const metrics = (state.trackingData && state.trackingData.metrics) || {};
    $("lblStartGateFrame").textContent = `Frame #${metrics.start_frame ?? 0}`;
    $("lblEndGateFrame").textContent = `Frame #${metrics.end_frame ?? 0}`;
    renderRunSelector();
  }

  // A recording usually holds several ladder crossings; the backend lists them in metrics.runs.
  // Picking one sets the Start / Cél gates to that run (they stay editable afterwards).
  function renderRunSelector() {
    const sel = $("selRun");
    const info = $("lblRunInfo");
    if (!sel || !info) return;
    const metrics = (state.trackingData && state.trackingData.metrics) || {};
    const runs = Array.isArray(metrics.runs) ? metrics.runs : [];
    const fps = getFps();
    const active = runs.find((r) => r.start_frame === metrics.start_frame && r.end_frame === metrics.end_frame);
    sel.innerHTML = "";
    if (!runs.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "Nincs felismert futás";
      sel.appendChild(opt);
      sel.disabled = true;
      info.textContent = "—";
      return;
    }
    const custom = document.createElement("option");
    custom.value = "";
    custom.textContent = active ? "Kézi kapuk…" : "Kézi kapuk (aktív)";
    sel.appendChild(custom);
    runs.forEach((r) => {
      const opt = document.createElement("option");
      opt.value = String(r.index);
      const t0 = (r.start_frame / fps).toFixed(1);
      opt.textContent = `#${r.index} • ${t0} s • ${Number(r.time_s).toFixed(2)} s • ${r.slip_count ?? 0} hiba`;
      sel.appendChild(opt);
    });
    sel.value = active ? String(active.index) : "";
    sel.disabled = false;
    const goalNote = metrics.goal_gate_visible === false ? " • cél a képen kívül: a látható szakasz végéig" : "";
    info.textContent = `${runs.length} futás${goalNote}`;
  }

  function selectRun(index) {
    if (!state.trackingData) return;
    const runs = (state.trackingData.metrics && state.trackingData.metrics.runs) || [];
    const r = runs.find((x) => String(x.index) === String(index));
    if (!r) return;
    const m = state.trackingData.metrics;
    m.start_frame = r.start_frame;
    m.end_frame = r.end_frame;
    recomputeLocalMetrics();
    seekToFrame(r.start_frame);
  }

  function scheduleServerSync() {
    if (!state.sessionId || !state.trackingData) return;
    if (state.syncTimer) clearTimeout(state.syncTimer);
    state.syncTimer = setTimeout(async () => {
      try {
        const res = await apiJson(`/api/session/${state.sessionId}/tracking`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ tracking_data: state.trackingData }),
        });
        state.trackingData = res.tracking_data;
        setStatusBadge(
          $("badgeTracking"),
          `Elemzés: ${state.trackingData.slips.length} félrelépés • ${(state.trackingData.metrics?.traversal_time_s ?? 0).toFixed(2)} s`,
          true
        );
        renderGateLabels();
        renderSlipList();
        renderAll();
      } catch (err) {
        console.error("Tracking sync error:", err);
      }
    }, 180);
  }

  function recomputeLocalMetrics() {
    if (!state.trackingData) return;
    const td = state.trackingData;
    const fps = getFps();
    const m = td.metrics;
    m.traversal_time_s = Math.max(0, (m.end_frame - m.start_frame) / fps);
    m.slip_count = td.slips.length;
    renderGateLabels();
    renderAll();
    scheduleServerSync();
  }

  function adjustGate(which, newFrame) {
    if (!state.trackingData) return;
    const maxF = Math.max(0, getTotalFrames() - 1);
    const clamped = Math.max(0, Math.min(Math.round(newFrame), maxF));
    const m = state.trackingData.metrics;
    if (which === "start") {
      m.start_frame = Math.min(clamped, m.end_frame);
    } else {
      m.end_frame = Math.max(clamped, m.start_frame);
    }
    recomputeLocalMetrics();
  }

  function snapshotSlipsForUndo() {
    if (!state.trackingData) return;
    state.undoStack.push(JSON.parse(JSON.stringify(state.trackingData.slips)));
    if (state.undoStack.length > 20) state.undoStack.shift();
    $("btnUndoSlip").disabled = false;
  }

  function addManualSlipAtCurrentFrame() {
    if (!state.trackingData || !state.ladder) return;
    snapshotSlipsForUndo();
    const fIdx = state.currentFrame;
    const fr = getFrameData(fIdx);
    const fps = getFps();
    const xMm = fr && fr.mouse_x_mm != null ? Number(fr.mouse_x_mm) : 0;
    const gaps = state.ladder.gaps || [];
    let bestGap = 0;
    let bestDist = 1e9;
    for (const g of gaps) {
      if (xMm >= g.x_start_mm && xMm <= g.x_end_mm) {
        bestGap = g.index;
        break;
      }
      const d = Math.abs(g.center_mm - xMm);
      if (d < bestDist) {
        bestDist = d;
        bestGap = g.index;
      }
    }

    const slip = {
      id: `m_${Date.now().toString(36)}`,
      frame: fIdx,
      t: Number((fIdx / fps).toFixed(4)),
      time_s: Number((fIdx / fps).toFixed(4)),
      x_mm: Number(xMm.toFixed(2)),
      gap_index: bestGap,
      rung_gap_index: bestGap,
      limb: $("selSlipLimb").value || "paw",
      confidence: 1.0,
      status: "manual",
    };

    state.trackingData.slips.push(slip);
    state.trackingData.slips.sort((a, b) => a.frame - b.frame || a.x_mm - b.x_mm);
    recomputeLocalMetrics();
    renderSlipList();
  }

  function renderSlipList() {
    const listEl = $("slipList");
    listEl.replaceChildren();
    const slips = (state.trackingData && state.trackingData.slips) || [];
    $("slipSummaryCount").textContent = `${slips.length} db`;

    if (slips.length === 0) {
      const empty = document.createElement("div");
      empty.className = "empty-list";
      empty.textContent = "Nincs detektált vagy rögzített félrelépés.";
      listEl.appendChild(empty);
      return;
    }

    slips.forEach((sl, idx) => {
      const card = document.createElement("div");
      card.className = `slip-item ${sl.status || "auto"}`;
      card.dataset.frame = String(sl.frame);

      const top = document.createElement("div");
      top.className = "slip-item-top";

      const title = document.createElement("strong");
      title.className = "mono";
      title.textContent = `#${idx + 1} • F${sl.frame} (${Number(sl.t || 0).toFixed(2)}s)`;

      const badge = document.createElement("span");
      badge.className = "slip-tag";
      badge.textContent =
        sl.status === "confirmed" ? "Jóváhagyva" : sl.status === "manual" ? "Kézi" : "Auto";

      top.append(title, badge);

      const meta = document.createElement("div");
      meta.className = "slip-item-meta mono";
      meta.textContent = `${Number(sl.x_mm).toFixed(1)} mm (Köz #${Number(sl.gap_index) + 1}) • ${sl.limb || "paw"}`;

      const btns = document.createElement("div");
      btns.className = "slip-item-btns";

      if (sl.status !== "confirmed") {
        const btnConfirm = document.createElement("button");
        btnConfirm.type = "button";
        btnConfirm.className = "btn btn-xs";
        btnConfirm.textContent = "✓ Jóváhagy";
        btnConfirm.addEventListener("click", (e) => {
          e.stopPropagation();
          snapshotSlipsForUndo();
          sl.status = "confirmed";
          renderSlipList();
          scheduleServerSync();
        });
        btns.appendChild(btnConfirm);
      }

      const btnDel = document.createElement("button");
      btnDel.type = "button";
      btnDel.className = "btn btn-xs btn-rose";
      btnDel.textContent = "✕ Törlés";
      btnDel.addEventListener("click", (e) => {
        e.stopPropagation();
        snapshotSlipsForUndo();
        state.trackingData.slips.splice(idx, 1);
        recomputeLocalMetrics();
        renderSlipList();
      });
      btns.appendChild(btnDel);

      card.append(top, meta, btns);
      card.addEventListener("click", () => {
        if (state.isPlaying) togglePlay(false);
        seekToFrame(Number(sl.frame));
      });
      listEl.appendChild(card);
    });

    highlightActiveSlipRow();
  }

  function highlightActiveSlipRow() {
    const rows = $("slipList").querySelectorAll(".slip-item");
    rows.forEach((row) => {
      const f = Number(row.dataset.frame || -999);
      row.classList.toggle("active", Math.abs(f - state.currentFrame) <= 3);
    });
  }

  // ---------------- Event Bindings ----------------

  function bindEvents() {
    // Open / close setup modal
    $("btnOpenSetup").addEventListener("click", () => {
      $("setupDialog").showModal();
      drawCalibCanvas();
    });
    $("btnCloseSetup").addEventListener("click", () => $("setupDialog").close());

    // Open / close export MP4 modal
    $("btnOpenExportMp4").addEventListener("click", () => {
      $("exportResultBox").classList.add("hidden");
      $("exportProgressBox").classList.add("hidden");
      $("exportDialog").showModal();
    });
    $("btnCloseExport").addEventListener("click", () => $("exportDialog").close());

    // Ladder upload / default
    $("btnUseDefaultLadder").addEventListener("click", async () => {
      const res = await apiJson(`/api/session/${state.sessionId}/ladder?use_default=true`, { method: "POST" });
      onLadderLoaded(res.ladder, res.filename);
    });

    $("inputLadderFile").addEventListener("change", async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const fd = new FormData();
      fd.append("file", file);
      const res = await apiJson(`/api/session/${state.sessionId}/ladder`, { method: "POST", body: fd });
      onLadderLoaded(res.ladder, res.filename);
    });

    // Video upload + background H.264 transcode
    $("inputVideoFile").addEventListener("change", async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      $("transcodeProgressBox").classList.remove("hidden");
      $("setupVideoStatus").textContent = "Feltöltés és feldolgozás...";
      const fd = new FormData();
      fd.append("file", file);
      try {
        const up = await apiJson(`/api/session/${state.sessionId}/video`, { method: "POST", body: fd });
        const result = await pollJob(up.job_id, $("transcodeProgressBar"), $("transcodeProgressText"));
        state.videoInfo = result.video_info;
        videoEl.src = result.video_url;
        $("videoEmptyState").classList.add("hidden");
        setStatusBadge(
          $("badgeVideo"),
          `Videó: ${file.name} (${result.video_info.width}×${result.video_info.height}, ${result.video_info.fps} fps)`,
          true
        );
        $("setupVideoStatus").textContent = `Kész: ${file.name} (${result.video_info.total_frames} képkocka)`;
        scrubber.max = String(Math.max(0, result.video_info.total_frames - 1));
        await loadFrame0ForCalibration();
        if (state.ladder && state.calibPoints.length === 0) applyCalibPreset("full");
        updateButtonsState();
      } catch (err) {
        $("setupVideoStatus").textContent = `Hiba: ${err.message}`;
      }
    });

    // Optional tracking_data.json upload
    $("inputTrackingFile").addEventListener("change", async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const fd = new FormData();
      fd.append("file", file);
      try {
        const res = await apiJson(`/api/session/${state.sessionId}/tracking/upload`, { method: "POST", body: fd });
        onTrackingLoaded(res.tracking_data);
        $("setupDialog").close();
      } catch (err) {
        alert(`Tracking JSON betöltési hiba: ${err.message}`);
      }
    });

    // Camera mode & ArUco test
    $("selCameraMode").addEventListener("change", () => {
      $("arucoControls").classList.toggle("hidden", $("selCameraMode").value !== "moving_aruco");
    });

    $("btnTestAruco").addEventListener("click", async () => {
      try {
        const res = await apiJson(`/api/session/${state.sessionId}/detect-aruco`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ frame_idx: 0, dictionary: $("selArucoDict").value }),
        });
        state.arucoMarkers = res.markers || [];
        drawCalibCanvas();
        alert(`Detektált ArUco markerek száma: ${res.count} (${res.dictionary})`);
      } catch (err) {
        alert(`ArUco teszt hiba: ${err.message}`);
      }
    });

    // Presets & clear calibration
    $("btnPresetFullLadder").addEventListener("click", () => applyCalibPreset("full"));
    $("btnPresetFirstSpan").addEventListener("click", () => applyCalibPreset("span"));
    $("btnClearCalibPts").addEventListener("click", () => {
      state.calibPoints = [];
      drawCalibCanvas();
      renderCalibTable();
      updateButtonsState();
    });

    // Run tracking pipeline
    $("btnRunAnalysis").addEventListener("click", async () => {
      $("analyzeProgressBox").classList.remove("hidden");
      $("btnRunAnalysis").disabled = true;
      try {
        const res = await apiJson(`/api/session/${state.sessionId}/analyze`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            camera_mode: $("selCameraMode").value,
            calibration_points: state.calibPoints,
            aruco_dictionary: $("selArucoDict").value,
            slip_min_frames: Number($("inpSlipMinFrames").value || 3),
            slip_sensitivity: Number($("inpSlipSensitivity").value || 0.55),
          }),
        });
        const jobRes = await pollJob(res.job_id, $("analyzeProgressBar"), $("analyzeProgressText"));
        onTrackingLoaded(jobRes.tracking_data);
        $("setupDialog").close();
      } catch (err) {
        alert(`Elemzési hiba: ${err.message}`);
      } finally {
        updateButtonsState();
      }
    });

    // One-click Demo
    $("btnLoadDemo").addEventListener("click", async () => {
      $("btnLoadDemo").disabled = true;
      try {
        const res = await apiJson(`/api/session/${state.sessionId}/demo`, { method: "POST" });
        onLadderLoaded(res.ladder, "ladder_model.json");
        state.videoInfo = res.tracking_data.video_info;
        videoEl.src = res.video_url;
        $("videoEmptyState").classList.add("hidden");
        setStatusBadge(
          $("badgeVideo"),
          `Videó: Demo (${state.videoInfo.width}×${state.videoInfo.height}, ${state.videoInfo.fps} fps)`,
          true
        );
        onTrackingLoaded(res.tracking_data);
      } catch (err) {
        alert(`Demo betöltési hiba: ${err.message}`);
      } finally {
        $("btnLoadDemo").disabled = false;
      }
    });

    // Overlay checkboxes
    ["chkOverlayLadder", "chkOverlayMouse", "chkOverlaySlips"].forEach((id) => {
      $(id).addEventListener("change", renderAll);
    });

    // Transport controls
    $("btnPlayPause").addEventListener("click", () => togglePlay());
    $("btnPrevFrame").addEventListener("click", () => stepFrame(-1));
    $("btnNextFrame").addEventListener("click", () => stepFrame(1));

    scrubber.addEventListener("input", () => {
      if (state.isPlaying) togglePlay(false);
      seekToFrame(Number(scrubber.value));
    });

    document.querySelectorAll(".speed-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".speed-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.playbackRate = Number(btn.dataset.speed || 1);
        videoEl.playbackRate = state.playbackRate;
      });
    });

    // Speed chart click/scrub
    let scrubbingChart = false;
    const seekFromChart = (evt) => {
      if (!state.trackingData) return;
      const rect = chartCanvas.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (evt.clientX - rect.left) / Math.max(1, rect.width)));
      const target = Math.round(frac * (getTotalFrames() - 1));
      if (state.isPlaying) togglePlay(false);
      seekToFrame(target);
    };
    chartCanvas.addEventListener("mousedown", (e) => {
      scrubbingChart = true;
      seekFromChart(e);
    });
    window.addEventListener("mousemove", (e) => {
      if (scrubbingChart) seekFromChart(e);
    });
    window.addEventListener("mouseup", () => {
      scrubbingChart = false;
    });

    // Digital twin pin click -> seek
    twinCanvas.addEventListener("click", (evt) => {
      if (!state._twinPins || !state._twinPins.length) return;
      const rect = twinCanvas.getBoundingClientRect();
      const x = evt.clientX - rect.left;
      const y = evt.clientY - rect.top;
      const hit = state._twinPins.find((p) => Math.hypot(p.x - x, p.y - y) <= p.r);
      if (hit) {
        if (state.isPlaying) togglePlay(false);
        seekToFrame(hit.frame);
      }
    });

    // Gate tuning buttons
    $("selRun").addEventListener("change", (evt) => {
      if (evt.target.value) selectRun(evt.target.value);
    });
    $("btnStartMinus").addEventListener("click", () => adjustGate("start", state.trackingData.metrics.start_frame - 1));
    $("btnStartPlus").addEventListener("click", () => adjustGate("start", state.trackingData.metrics.start_frame + 1));
    $("btnStartSetCur").addEventListener("click", () => adjustGate("start", state.currentFrame));
    $("btnStartJump").addEventListener("click", () => state.trackingData && seekToFrame(state.trackingData.metrics.start_frame));

    $("btnEndMinus").addEventListener("click", () => adjustGate("end", state.trackingData.metrics.end_frame - 1));
    $("btnEndPlus").addEventListener("click", () => adjustGate("end", state.trackingData.metrics.end_frame + 1));
    $("btnEndSetCur").addEventListener("click", () => adjustGate("end", state.currentFrame));
    $("btnEndJump").addEventListener("click", () => state.trackingData && seekToFrame(state.trackingData.metrics.end_frame));

    // Manual slip & undo
    $("btnAddManualSlip").addEventListener("click", addManualSlipAtCurrentFrame);
    $("btnUndoSlip").addEventListener("click", () => {
      if (!state.trackingData || !state.undoStack.length) return;
      state.trackingData.slips = state.undoStack.pop();
      $("btnUndoSlip").disabled = state.undoStack.length === 0;
      recomputeLocalMetrics();
      renderSlipList();
    });

    // Export MP4
    $("btnStartMp4Export").addEventListener("click", async () => {
      $("exportProgressBox").classList.remove("hidden");
      $("exportResultBox").classList.add("hidden");
      $("btnStartMp4Export").disabled = true;
      try {
        const res = await apiJson(`/api/session/${state.sessionId}/export/mp4`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            tracking_data: state.trackingData,
            layout: $("selExportLayout").value,
            speed: Number($("selExportSpeed").value || 1.0),
            show_video_overlay: $("chkExportOverlay").checked,
          }),
        });
        const jobRes = await pollJob(res.job_id, $("exportProgressBar"), $("exportProgressText"));
        const link = $("exportDownloadLink");
        link.href = jobRes.download_url;
        link.download = jobRes.filename || "ladder_telemetry.mp4";
        $("exportResultBox").classList.remove("hidden");
        link.click();
      } catch (err) {
        alert(`MP4 export hiba: ${err.message}`);
      } finally {
        $("btnStartMp4Export").disabled = false;
      }
    });

    // Export CSV / JSON
    const downloadBlobPost = async (fmt, fallbackName) => {
      const resp = await fetch(`/api/session/${state.sessionId}/export/${fmt}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tracking_data: state.trackingData }),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${resp.status}`);
      }
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = fallbackName;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    };

    $("btnExportCsv").addEventListener("click", () =>
      downloadBlobPost("csv", "ladder_telemetry_results.csv").catch((e) => alert(e.message))
    );
    $("btnExportJson").addEventListener("click", () =>
      downloadBlobPost("json", "tracking_data_validated.json").catch((e) => alert(e.message))
    );

    // Video metadata & resize listeners
    videoEl.addEventListener("loadedmetadata", () => renderAll());
    videoEl.addEventListener("seeked", () => {
      if (!state.isPlaying) renderAll();
    });
    window.addEventListener("resize", () => {
      renderAll();
      if ($("setupDialog").open) drawCalibCanvas();
    });

    // Keyboard shortcuts (ignored while typing in inputs/selects)
    window.addEventListener("keydown", (evt) => {
      const tag = (evt.target && evt.target.tagName ? evt.target.tagName.toLowerCase() : "");
      if (tag === "input" || tag === "textarea" || tag === "select") return;
      if ($("setupDialog").open || $("exportDialog").open) return;

      if (evt.code === "Space") {
        evt.preventDefault();
        togglePlay();
      } else if (evt.code === "ArrowLeft") {
        evt.preventDefault();
        stepFrame(evt.shiftKey ? -5 : -1);
      } else if (evt.code === "ArrowRight") {
        evt.preventDefault();
        stepFrame(evt.shiftKey ? 5 : 1);
      } else if (evt.key === "s" || evt.key === "S") {
        evt.preventDefault();
        addManualSlipAtCurrentFrame();
      }
    });
  }

  // Boot
  window.addEventListener("DOMContentLoaded", async () => {
    initCalibInteractions();
    bindEvents();
    await initSession();
    renderAll();
  });
})();
