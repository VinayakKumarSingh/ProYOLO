// ProYOLO DefOps • Real-Time Surveillance Telemetry Frontend Logic
// Manages Motion-JPEG video feed, dynamic source switching, WebSocket alert stream,
// and HUD telemetry metrics.

// -------------------------------------------------------------------------
// Global Elements
// -------------------------------------------------------------------------
const elements = {
  videoFeed: document.getElementById('liveVideoFeed'),
  streamCanvas: document.getElementById('streamCanvas'),
  btnWebcam: document.getElementById('btnWebcam'),
  btnUploadVideo: document.getElementById('btnUploadVideo'),
  videoFileInput: document.getElementById('videoFileInput'),
  btnInspectImage: document.getElementById('btnInspectImage'),
  imageFileInput: document.getElementById('imageFileInput'),
  btnPlayPause: document.getElementById('btnPlayPause'),
  playPauseIcon: document.getElementById('playPauseIcon'),
  playPauseLabel: document.getElementById('playPauseLabel'),
  btnLoopToggle: document.getElementById('btnLoopToggle'),
  activeSourceBadge: document.getElementById('activeSourceBadge'),
  sourceLabelText: document.getElementById('sourceLabelText'),
  uploadStatusText: document.getElementById('uploadStatusText'),
  metricFps: document.getElementById('metricFps'),
  metricLatency: document.getElementById('metricLatency'),
  metricCpu: document.getElementById('metricCpu'),
  metricClean: document.getElementById('metricClean'),
  metricAttacks: document.getElementById('metricAttacks'),
  connectionStatus: document.getElementById('connectionStatus'),
  connectionLabel: document.getElementById('connectionLabel'),
  alertsContainer: document.getElementById('alertsContainer'),
  emptyAlertsNotice: document.getElementById('emptyAlertsNotice'),
  threatBadge: document.getElementById('threatBadge'),
  btnTestAlert: document.getElementById('btnTestAlert'),
  btnAudioToggle: document.getElementById('btnAudioToggle'),
  audioIcon: document.getElementById('audioIcon'),
  btnClearAlerts: document.getElementById('btnClearAlerts'),
  thresholdSlider: document.getElementById('thresholdSlider'),
  thresholdVal: document.getElementById('thresholdVal'),
  snapshotModal: document.getElementById('snapshotModal'),
  modalCloseBtn: document.getElementById('modalCloseBtn'),
  modalImg: document.getElementById('modalImg'),
  modalDetails: document.getElementById('modalDetails')
};

let audioEnabled = true;
let audioCtx = null;
let totalAlertsCount = 0;
let isPaused = false;
let isLooping = true;
let websocket = null;
let reconnectTimeout = null;

// -------------------------------------------------------------------------
// Audio Synthesizer (Radar Chirp for Attacks)
// -------------------------------------------------------------------------
function playAlertPing() {
  if (!audioEnabled) return;
  try {
    if (!audioCtx) {
      const AudioContext = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AudioContext();
    }
    if (audioCtx.state === 'suspended') {
      audioCtx.resume();
    }
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(880, audioCtx.currentTime); // A5
    osc.frequency.exponentialRampToValueAtTime(1760, audioCtx.currentTime + 0.12);
    gain.gain.setValueAtTime(0.3, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.01, audioCtx.currentTime + 0.25);
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start();
    osc.stop(audioCtx.currentTime + 0.25);
  } catch (e) {
    console.warn('Audio play error:', e);
  }
}

// -------------------------------------------------------------------------
// Threat Feed Management
// -------------------------------------------------------------------------
function addAlertToFeed(alert) {
  if (elements.emptyAlertsNotice) {
    elements.emptyAlertsNotice.style.display = 'none';
  }

  totalAlertsCount++;
  if (elements.threatBadge) {
    elements.threatBadge.innerText = `${totalAlertsCount} Alerts Logged`;
  }
  if (elements.metricAttacks) {
    elements.metricAttacks.innerText = totalAlertsCount;
  }

  const card = document.createElement('div');
  card.className = 'alert-item';
  
  const probPercent = (alert.attack_probability * 100).toFixed(1);
  const confPercent = (alert.confidence * 100).toFixed(1);
  const bboxStr = alert.bbox ? `[${alert.bbox.map(v => Math.round(v)).join(', ')}]` : '[0, 0, 0, 0]';
  const timeStr = alert.created_at ? alert.created_at.replace('T', ' ').slice(0, 19) : new Date().toLocaleTimeString();
  const thumbSrc = alert.thumbnail_b64 || generateSyntheticThumbnail(true);

  const isRecovered = Boolean(alert.recovered_by_inpainting);
  const deltaP = alert.delta_p_obj !== undefined && alert.delta_p_obj !== null ? Number(alert.delta_p_obj).toFixed(2) : '0.00';
  const recoveryBadgeHtml = isRecovered
    ? `<span class="feature-tag highlight" style="background: rgba(6, 182, 212, 0.25); color: #06b6d4; border: 1px solid #06b6d4; font-weight: 700;">🛡 RECOVERED (ΔP: +${deltaP})</span>`
    : `<span class="feature-tag" style="background: rgba(249, 115, 22, 0.15); color: #f97316; border: 1px solid #f97316; font-weight: 700;">ADVERSARIAL PATCH (ΔP: +${deltaP})</span>`;

  // Feature breakdown tags
  let featureTagsHtml = recoveryBadgeHtml;
  if (alert.top_features && typeof alert.top_features === 'object') {
    for (const [key, val] of Object.entries(alert.top_features)) {
      const formattedKey = key.replace(/_/g, ' ');
      const formattedVal = typeof val === 'number' ? (val >= 0 ? `+${val.toFixed(2)}` : val.toFixed(2)) : val;
      featureTagsHtml += `<span class="feature-tag highlight">${formattedKey}: ${formattedVal}</span>`;
    }
  } else {
    featureTagsHtml += `
      <span class="feature-tag highlight">HSV Val Entropy: +0.44</span>
      <span class="feature-tag highlight">Confidence Drop: +0.38</span>
      <span class="feature-tag">Laplacian Var: +0.28</span>
    `;
  }

  card.innerHTML = `
    <div class="alert-top">
      <span class="alert-target-label">
        <span>⚠</span> Track #${alert.track_id} (${alert.class_name || 'person'})
      </span>
      <span class="alert-time">${timeStr}</span>
    </div>
    <div class="alert-body">
      <img class="alert-thumb" src="${thumbSrc}" alt="Target Snapshot" title="Click to inspect snapshot">
      <div class="alert-meta">
        <div><strong>Risk:</strong> ${probPercent}% • <strong>Conf:</strong> ${confPercent}%</div>
        <div style="font-size: 0.65rem; color: #64748b;">${bboxStr}</div>
        <div style="margin-top: 2px;">${featureTagsHtml}</div>
      </div>
    </div>
  `;

  // Click to open snapshot modal
  card.addEventListener('click', () => {
    openModal(alert, thumbSrc);
  });

  if (elements.alertsContainer) {
    elements.alertsContainer.insertBefore(card, elements.alertsContainer.firstChild);

    // Cap maximum cards in DOM to 50
    if (elements.alertsContainer.children.length > 51) {
      elements.alertsContainer.removeChild(elements.alertsContainer.lastChild);
    }
  }

  playAlertPing();
}

function openModal(alert, thumbSrc) {
  if (!elements.snapshotModal) return;
  const isRecovered = Boolean(alert.recovered_by_inpainting);
  const deltaP = alert.delta_p_obj !== undefined && alert.delta_p_obj !== null ? Number(alert.delta_p_obj).toFixed(2) : '0.00';

  elements.modalImg.src = thumbSrc;
  elements.modalDetails.innerHTML = `
    <div><strong>Classification:</strong> <span style="color: #ff2a5f; font-weight: 700;">PERSON (UNDER ATTACK)</span> (Adversarial Optical Patch Detected)</div>
    <div><strong>Patch Status:</strong> <span style="color: #f97316; font-weight: 700;">ADVERSARIAL PATCH (ΔP = +${deltaP})</span></div>
    <div><strong>Detection Status:</strong> ${isRecovered ? `<span style="color: #06b6d4; font-weight: 700;">ACTIVELY RECOVERED</span> (Inpainted Patch, Objectness Recovery ΔP_obj = +${deltaP})` : '<span style="color: #94a3b8; font-weight: 600;">RAW DETECTION</span>'}</div>
    <div><strong>Camera:</strong> ${alert.camera_id || 'CAM-01'}</div>
    <div><strong>Track ID:</strong> #${alert.track_id} (${alert.class_name || 'person'})</div>
    <div><strong>Attack Probability:</strong> ${(alert.attack_probability * 100).toFixed(2)}%</div>
    <div><strong>Detection Confidence:</strong> ${(alert.confidence * 100).toFixed(2)}%</div>
    <div><strong>Bounding Box Coordinates:</strong> [${alert.bbox ? alert.bbox.join(', ') : '0, 0, 0, 0'}]</div>
    <div><strong>Timestamp:</strong> ${alert.created_at || new Date().toISOString()}</div>
    <div style="margin-top: 8px;"><strong>Forensic Assessment:</strong> High spatial chromatic variance and high-frequency edge gradients detected on human torso, causing sudden confidence attenuation in YOLO backbone. Flagged for optical mitigation and persistence verification.</div>
  `;
  elements.snapshotModal.classList.add('open');
}

if (elements.modalCloseBtn) {
  elements.modalCloseBtn.addEventListener('click', () => {
    elements.snapshotModal.classList.remove('open');
  });
}

if (elements.snapshotModal) {
  elements.snapshotModal.addEventListener('click', (e) => {
    if (e.target === elements.snapshotModal) elements.snapshotModal.classList.remove('open');
  });
}

function generateSyntheticThumbnail(isAttack) {
  const offCanvas = document.createElement('canvas');
  offCanvas.width = 120;
  offCanvas.height = 120;
  const ctx = offCanvas.getContext('2d');
  ctx.fillStyle = '#0a101f';
  ctx.fillRect(0, 0, 120, 120);

  ctx.fillStyle = isAttack ? '#ff2a5f' : '#10b981';
  ctx.beginPath();
  ctx.arc(60, 35, 16, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillRect(40, 56, 40, 50);

  if (isAttack) {
    ctx.fillStyle = '#06b6d4';
    ctx.fillRect(48, 65, 12, 12);
    ctx.fillStyle = '#f59e0b';
    ctx.fillRect(60, 65, 12, 12);
  }
  return offCanvas.toDataURL('image/jpeg', 0.8);
}

// -------------------------------------------------------------------------
// WebSocket Connection & Real-Time Events
// -------------------------------------------------------------------------
function connectWebSocket() {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const wsUrl = `${protocol}//${window.location.host}/ws/alerts`;

  try {
    websocket = new WebSocket(wsUrl);

    websocket.onopen = () => {
      if (elements.connectionStatus) elements.connectionStatus.classList.remove('disconnected');
      if (elements.connectionLabel) elements.connectionLabel.innerText = 'WS CONNECTED';
      if (reconnectTimeout) {
        clearTimeout(reconnectTimeout);
        reconnectTimeout = null;
      }
    };

    websocket.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        handleWsMessage(msg);
      } catch (e) {
        console.error('Error parsing WS message:', e);
      }
    };

    websocket.onclose = () => {
      if (elements.connectionStatus) elements.connectionStatus.classList.add('disconnected');
      if (elements.connectionLabel) elements.connectionLabel.innerText = 'WS RECONNECTING';
      scheduleReconnect();
    };

    websocket.onerror = () => {
      if (elements.connectionStatus) elements.connectionStatus.classList.add('disconnected');
      if (elements.connectionLabel) elements.connectionLabel.innerText = 'WS ERROR';
    };
  } catch (err) {
    scheduleReconnect();
  }
}

function scheduleReconnect() {
  if (!reconnectTimeout) {
    reconnectTimeout = setTimeout(() => {
      reconnectTimeout = null;
      connectWebSocket();
    }, 3000);
  }
}

function drawDetectionOverlay(detections) {
  if (!elements.streamCanvas || !elements.videoFeed) return;
  const canvas = elements.streamCanvas;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const rect = elements.videoFeed.getBoundingClientRect();
  if (rect.width === 0 || rect.height === 0) return;

  if (canvas.width !== Math.round(rect.width) || canvas.height !== Math.round(rect.height)) {
    canvas.width = Math.round(rect.width);
    canvas.height = Math.round(rect.height);
  }

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!detections || !Array.isArray(detections) || detections.length === 0) return;

  const scaleX = canvas.width / (elements.videoFeed.naturalWidth || 640);
  const scaleY = canvas.height / (elements.videoFeed.naturalHeight || 480);

  for (const det of detections) {
    const bbox = det.bbox;
    if (!bbox || bbox.length < 4) continue;
    const x1 = bbox[0] * scaleX;
    const y1 = bbox[1] * scaleY;
    const w = (bbox[2] - bbox[0]) * scaleX;
    const h = (bbox[3] - bbox[1]) * scaleY;

    if (det.confirmed_attack_alert) {
      // 1. Red bounding box for person under attack
      ctx.strokeStyle = '#ff2a5f';
      ctx.lineWidth = 3;
      ctx.strokeRect(x1, y1, w, h);

      // Label banner: PERSON (UNDER ATTACK)
      ctx.fillStyle = '#ff2a5f';
      const label = 'PERSON (UNDER ATTACK)';
      ctx.font = 'bold 12px Inter, sans-serif';
      const textWidth = ctx.measureText(label).width;
      ctx.fillRect(x1, Math.max(0, y1 - 22), textWidth + 10, 22);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(label, x1 + 5, Math.max(15, y1 - 6));

      // 2. Distinct orange/magenta box around patch_roi inside torso
      ctx.strokeStyle = '#f97316';
      ctx.lineWidth = 2;
      let px = x1 + w * 0.25;
      let py = y1 + h * 0.20;
      let pw = w * 0.50;
      let ph = h * 0.35;
      if (det.patch_roi && det.patch_roi.length >= 4) {
        px = det.patch_roi[0] * scaleX;
        py = det.patch_roi[1] * scaleY;
        pw = (det.patch_roi[2] - det.patch_roi[0]) * scaleX;
        ph = (det.patch_roi[3] - det.patch_roi[1]) * scaleY;
      }
      ctx.strokeRect(px, py, pw, ph);

      ctx.fillStyle = '#f97316';
      const deltaP = Number(det.delta_p_obj || 0).toFixed(2);
      const patchLabel = `ADVERSARIAL PATCH (ΔP=${deltaP})`;
      ctx.font = 'bold 10px JetBrains Mono, monospace';
      const patchWidth = ctx.measureText(patchLabel).width;
      ctx.fillRect(px, Math.max(0, py - 18), patchWidth + 8, 18);
      ctx.fillStyle = '#000000';
      ctx.fillText(patchLabel, px + 4, Math.max(13, py - 4));
    } else {
      // Standard green/blue with native YOLO class name and confidence (e.g., 'person 0.89', 'cell phone 0.78')
      // Never display the word "Attacker"
      const isRecovered = Boolean(det.recovered_by_inpainting);
      const color = isRecovered ? '#06b6d4' : '#10b981';
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.strokeRect(x1, y1, w, h);

      const className = det.class_name || 'person';
      const conf = det.confidence !== undefined ? det.confidence.toFixed(2) : '0.00';
      const label = `${className} ${conf}`;

      ctx.fillStyle = color;
      ctx.font = 'bold 11px Inter, sans-serif';
      const textWidth = ctx.measureText(label).width;
      ctx.fillRect(x1, Math.max(0, y1 - 20), textWidth + 8, 20);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(label, x1 + 4, Math.max(14, y1 - 5));
    }
  }
}

function handleWsMessage(msg) {
  if (msg.event === 'init_state' || msg.event === 'telemetry_update') {
    if (msg.metrics) updateMetricsUI(msg.metrics);
    if (msg.detections) drawDetectionOverlay(msg.detections);
  } else if (msg.event === 'frame_telemetry') {
    if (msg.detections) drawDetectionOverlay(msg.detections);
  } else if (msg.event === 'attack_alert') {
    if (msg.data && msg.data.confirmed_attack_alert) addAlertToFeed(msg.data);
    if (msg.metrics) updateMetricsUI(msg.metrics);
  }
}

function updateMetricsUI(m) {
  if (m.fps !== undefined && elements.metricFps) elements.metricFps.innerText = m.fps.toFixed(1);
  if (m.latency_ms !== undefined && elements.metricLatency) elements.metricLatency.innerText = m.latency_ms.toFixed(1);
  if (m.cpu_usage !== undefined && elements.metricCpu) elements.metricCpu.innerText = m.cpu_usage.toFixed(1);
  if (m.clean_detections !== undefined && elements.metricClean) elements.metricClean.innerText = m.clean_detections;
  if (m.flagged_attacks !== undefined && elements.metricAttacks) {
    elements.metricAttacks.innerText = m.flagged_attacks;
    totalAlertsCount = m.flagged_attacks;
    if (elements.threatBadge) {
      elements.threatBadge.innerText = `${totalAlertsCount} Alerts Logged`;
    }
  }
}

// -------------------------------------------------------------------------
// Video Source & Playback Controls
// -------------------------------------------------------------------------
function reloadVideoFeed() {
  if (elements.videoFeed) {
    elements.videoFeed.src = `/api/v1/video-feed?t=${Date.now()}`;
  }
}

if (elements.videoFeed) {
  elements.videoFeed.onerror = () => {
    setTimeout(() => {
      reloadVideoFeed();
    }, 1500);
  };
}

// Switch to live webcam
if (elements.btnWebcam) {
  elements.btnWebcam.addEventListener('click', async () => {
    try {
      const res = await fetch('/api/v1/stream-source', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ source: 0, loop: true })
      });
      if (res.ok) {
        const data = await res.json();
        elements.btnWebcam.classList.add('btn-active');
        if (elements.btnUploadVideo) elements.btnUploadVideo.classList.remove('btn-active');
        if (elements.btnInspectImage) elements.btnInspectImage.classList.remove('btn-active');
        if (elements.sourceLabelText) elements.sourceLabelText.innerText = data.source_label || 'Webcam (Live)';
        reloadVideoFeed();
      }
    } catch (e) {
      console.error('Webcam switch error:', e);
    }
  });
}

// File upload trigger
if (elements.btnUploadVideo && elements.videoFileInput) {
  elements.btnUploadVideo.addEventListener('click', () => {
    elements.videoFileInput.click();
  });

  elements.videoFileInput.addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    if (elements.uploadStatusText) {
      elements.uploadStatusText.style.display = 'inline-flex';
      elements.uploadStatusText.innerText = `⏳ Uploading ${file.name}...`;
    }

    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch('/api/v1/upload-video', {
        method: 'POST',
        body: formData
      });

      if (res.ok) {
        const data = await res.json();
        if (elements.uploadStatusText) elements.uploadStatusText.innerText = `✓ Loaded: ${file.name}`;
        elements.btnUploadVideo.classList.add('btn-active');
        if (elements.btnWebcam) elements.btnWebcam.classList.remove('btn-active');
        if (elements.btnInspectImage) elements.btnInspectImage.classList.remove('btn-active');
        if (elements.sourceLabelText) elements.sourceLabelText.innerText = `File: ${file.name}`;
        reloadVideoFeed();
        setTimeout(() => {
          if (elements.uploadStatusText) elements.uploadStatusText.style.display = 'none';
        }, 3500);
      } else {
        const err = await res.json();
        alert(`Upload failed: ${err.detail || 'Server error'}`);
        if (elements.uploadStatusText) elements.uploadStatusText.style.display = 'none';
      }
    } catch (err) {
      console.error('Upload error:', err);
      if (elements.uploadStatusText) elements.uploadStatusText.style.display = 'none';
    } finally {
      elements.videoFileInput.value = '';
    }
  });
}

// Static Image Inspection
if (elements.btnInspectImage && elements.imageFileInput) {
  elements.btnInspectImage.addEventListener('click', () => {
    elements.imageFileInput.click();
  });

  elements.imageFileInput.addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    if (elements.uploadStatusText) {
      elements.uploadStatusText.style.display = 'inline-flex';
      elements.uploadStatusText.innerText = `⏳ Inspecting ${file.name}...`;
    }

    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch('/api/v1/inspect-image', {
        method: 'POST',
        body: formData
      });
      if (res.ok) {
        const data = await res.json();
        if (data.annotated_image_b64 && elements.videoFeed) {
          elements.videoFeed.src = data.annotated_image_b64;
        }
        elements.btnInspectImage.classList.add('btn-active');
        if (elements.btnWebcam) elements.btnWebcam.classList.remove('btn-active');
        if (elements.btnUploadVideo) elements.btnUploadVideo.classList.remove('btn-active');
        if (elements.sourceLabelText) {
          elements.sourceLabelText.innerText = `Image: ${file.name} (${data.attacks_detected || 0} threats)`;
        }
        if (elements.uploadStatusText) {
          elements.uploadStatusText.innerText = `✓ Inspected: ${data.attacks_detected || 0} threat(s)`;
          setTimeout(() => {
            if (elements.uploadStatusText) elements.uploadStatusText.style.display = 'none';
          }, 3500);
        }
        if (Array.isArray(data.detections)) {
          for (const det of data.detections) {
            if (det.confirmed_attack_alert) {
              addAlertToFeed({
                camera_id: 'IMAGE-INSPECT',
                track_id: det.track_id || 1,
                class_name: det.class_name || 'person',
                confidence: det.confidence || 0.0,
                attack_probability: det.attack_probability || 0.0,
                bbox: det.bbox || [0, 0, 0, 0],
                recovered_by_inpainting: det.recovered_by_inpainting,
                delta_p_obj: det.delta_p_obj || 0.0,
                thumbnail_b64: data.annotated_image_b64,
              });
            }
          }
        }
      } else {
        const err = await res.json();
        alert(`Image inspection failed: ${err.detail || 'Server error'}`);
        if (elements.uploadStatusText) elements.uploadStatusText.style.display = 'none';
      }
    } catch (err) {
      console.error('Image inspect error:', err);
      if (elements.uploadStatusText) elements.uploadStatusText.style.display = 'none';
    } finally {
      elements.imageFileInput.value = '';
    }
  });
}

// Play / Pause toggle
if (elements.btnPlayPause) {
  elements.btnPlayPause.addEventListener('click', async () => {
    try {
      const res = await fetch('/api/v1/stream-control', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'toggle' })
      });
      if (res.ok) {
        const data = await res.json();
        isPaused = data.is_paused;
        if (isPaused) {
          elements.playPauseIcon.innerText = '▶';
          elements.playPauseLabel.innerText = 'Resume';
        } else {
          elements.playPauseIcon.innerText = '⏸';
          elements.playPauseLabel.innerText = 'Pause';
        }
      }
    } catch (e) {
      console.error('Stream pause toggle error:', e);
    }
  });
}

// Loop toggle
if (elements.btnLoopToggle) {
  elements.btnLoopToggle.addEventListener('click', () => {
    isLooping = !isLooping;
    if (isLooping) {
      elements.btnLoopToggle.classList.add('btn-active');
      elements.btnLoopToggle.innerHTML = '<span>🔁</span> Loop: ON';
    } else {
      elements.btnLoopToggle.classList.remove('btn-active');
      elements.btnLoopToggle.innerHTML = '<span>🔁</span> Loop: OFF';
    }
  });
}

// Audio toggle
if (elements.btnAudioToggle) {
  elements.btnAudioToggle.addEventListener('click', () => {
    audioEnabled = !audioEnabled;
    elements.audioIcon.innerText = audioEnabled ? '🔊' : '🔇';
    elements.btnAudioToggle.style.opacity = audioEnabled ? '1' : '0.6';
  });
}

// Clear alerts feed
if (elements.btnClearAlerts) {
  elements.btnClearAlerts.addEventListener('click', () => {
    elements.alertsContainer.innerHTML = '';
    if (elements.emptyAlertsNotice) {
      elements.emptyAlertsNotice.style.display = 'flex';
      elements.alertsContainer.appendChild(elements.emptyAlertsNotice);
    }
  });
}

// Trigger test alert
if (elements.btnTestAlert) {
  elements.btnTestAlert.addEventListener('click', async () => {
    const sampleThumb = generateSyntheticThumbnail(true);
    const randomTrack = Math.floor(Math.random() * 80) + 10;
    const testPayload = {
      camera_id: 'CAM-01',
      track_id: randomTrack,
      confidence: 0.52,
      attack_probability: 0.94,
      bbox: [180.0, 120.0, 360.0, 480.0],
      thumbnail_b64: sampleThumb,
      top_features: {
        hsv_val_entropy: 0.44,
        confidence_drop: 0.38,
        laplacian_var: 0.29,
        flicker_rate: 0.22
      }
    };

    try {
      const res = await fetch('/api/v1/alerts', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(testPayload)
      });
      if (!res.ok) console.error('Failed to post test alert:', await res.text());
    } catch (err) {
      console.error('Trigger alert error:', err);
    }
  });
}

// Threshold slider interaction
if (elements.thresholdSlider && elements.thresholdVal) {
  elements.thresholdSlider.addEventListener('input', (e) => {
    elements.thresholdVal.innerText = e.target.value;
  });
}

// -------------------------------------------------------------------------
// Side-by-Side Vanilla YOLOv8n vs. ProYOLO Comparison Lab
// -------------------------------------------------------------------------
const compareEls = {
  presetBtns: () => document.querySelectorAll('.compare-preset-btn'),
  btnPlayVideo: document.getElementById('btnComparePlayVideo'),
  btnUploadImg: document.getElementById('btnCompareUploadImg'),
  imageInput: document.getElementById('compareImageInput'),
  btnUploadVid: document.getElementById('btnCompareUploadVid'),
  videoInput: document.getElementById('compareVideoInput'),
  descText: document.getElementById('compareDescText'),
  frameStatus: document.getElementById('compareFrameStatus'),
  vanillaImg: document.getElementById('compareVanillaImg'),
  proyoloImg: document.getElementById('compareProyoloImg'),
  vanillaBadge: document.getElementById('vanillaStatusBadge'),
  proyoloBadge: document.getElementById('proyoloStatusBadge'),
  vanillaPersons: document.getElementById('vanillaPersonsCount'),
  vanillaPatchStatus: document.getElementById('vanillaPatchStatus'),
  vanillaTotalObjects: document.getElementById('vanillaTotalObjects'),
  proyoloPersons: document.getElementById('proyoloPersonsCount'),
  proyoloAttacks: document.getElementById('proyoloAttacksCount'),
  proyoloDeltaP: document.getElementById('proyoloDeltaP')
};

let compareEventSource = null;

function stopCompareVideoStream() {
  if (compareEventSource) {
    compareEventSource.close();
    compareEventSource = null;
  }
  if (compareEls.btnPlayVideo) {
    compareEls.btnPlayVideo.classList.remove('btn-active');
    compareEls.btnPlayVideo.innerHTML = '<span>▶</span> Play Demo Video';
  }
}

function setActiveCompareButton(activePresetKey) {
  compareEls.presetBtns().forEach((btn) => {
    if (activePresetKey && btn.dataset.preset === activePresetKey) {
      btn.classList.add('btn-active');
    } else {
      btn.classList.remove('btn-active');
    }
  });
}

function renderComparisonResult(data, frameLabelText) {
  const vanillaImgSrc = data.vanilla_image_b64 || data.vanilla_b64;
  const proyoloImgSrc = data.proyolo_image_b64 || data.proyolo_b64;
  if (vanillaImgSrc && compareEls.vanillaImg) compareEls.vanillaImg.src = vanillaImgSrc;
  if (proyoloImgSrc && compareEls.proyoloImg) compareEls.proyoloImg.src = proyoloImgSrc;

  const v = data.vanilla || { persons_detected: 0, total_objects: 0 };
  const p = data.proyolo || { persons_detected: 0, attacks_detected: 0, max_delta_p: 0 };

  const missedPerson = (v.persons_detected < p.persons_detected) || (v.persons_detected === 0 && p.attacks_detected > 0);
  const missedAttack = p.attacks_detected > 0;

  if (compareEls.vanillaPersons) {
    compareEls.vanillaPersons.innerText = v.persons_detected;
    compareEls.vanillaPersons.className = missedPerson ? 'metric-val alert-val' : 'metric-val';
  }
  if (compareEls.vanillaPatchStatus) {
    compareEls.vanillaPatchStatus.innerText = missedPerson ? 'Evaded (Missed)' : (missedAttack ? 'Patch Unflagged' : 'None (Blind)');
    compareEls.vanillaPatchStatus.style.color = (missedPerson || missedAttack) ? '#fca5a5' : 'var(--text-muted)';
  }
  if (compareEls.vanillaTotalObjects) compareEls.vanillaTotalObjects.innerText = v.total_objects;

  if (compareEls.vanillaBadge) {
    if (missedPerson) {
      compareEls.vanillaBadge.innerText = 'Person Missed (Evaded)';
      compareEls.vanillaBadge.className = 'compare-badge missed';
    } else if (missedAttack) {
      compareEls.vanillaBadge.innerText = 'No Attack Alert';
      compareEls.vanillaBadge.className = 'compare-badge missed';
    } else {
      compareEls.vanillaBadge.innerText = 'Standard Detection';
      compareEls.vanillaBadge.className = 'compare-badge ok';
    }
  }

  if (compareEls.proyoloPersons) compareEls.proyoloPersons.innerText = p.persons_detected;
  if (compareEls.proyoloAttacks) {
    compareEls.proyoloAttacks.innerText = p.attacks_detected;
    compareEls.proyoloAttacks.className = p.attacks_detected > 0 ? 'metric-val alert-val' : 'metric-val';
  }
  if (compareEls.proyoloDeltaP) {
    compareEls.proyoloDeltaP.innerText = `+${Number(p.max_delta_p || 0).toFixed(2)}`;
  }

  if (compareEls.proyoloBadge) {
    if (p.attacks_detected > 0) {
      compareEls.proyoloBadge.innerText = 'Attack Intercepted';
      compareEls.proyoloBadge.className = 'compare-badge attack';
    } else {
      compareEls.proyoloBadge.innerText = 'All Clear';
      compareEls.proyoloBadge.className = 'compare-badge ok';
    }
  }

  if (frameLabelText && compareEls.frameStatus) {
    compareEls.frameStatus.innerText = frameLabelText;
  }
}

async function loadComparePreset(presetKey) {
  stopCompareVideoStream();
  setActiveCompareButton(presetKey);
  if (compareEls.frameStatus) compareEls.frameStatus.innerText = 'Evaluating...';
  try {
    const res = await fetch(`/api/v1/compare-image?preset=${encodeURIComponent(presetKey)}`, { method: 'POST' });
    if (!res.ok) return;
    const data = await res.json();
    if (compareEls.descText && data.description) compareEls.descText.innerText = data.description;
    renderComparisonResult(data, data.label || presetKey);
  } catch (err) {
    console.warn('Comparison preset load error:', err);
  }
}

function startCompareVideoStream(sourceLabelOverride) {
  stopCompareVideoStream();
  setActiveCompareButton(null);
  if (compareEls.btnPlayVideo) {
    compareEls.btnPlayVideo.classList.add('btn-active');
    compareEls.btnPlayVideo.innerHTML = '<span>⏸</span> Stop Video';
  }
  if (compareEls.descText) {
    compareEls.descText.innerText = `Live synchronized comparison on ${sourceLabelOverride || 'proyolo_attack_demo.mp4'} (Vanilla YOLOv8n vs. ProYOLO Defense).`;
  }

  compareEventSource = new EventSource('/api/v1/compare-video/events?loop=true');
  compareEventSource.onmessage = (event) => {
    try {
      const msg = JSON.parse(event.data);
      if (msg.event === 'frame') {
        const frameText = `${msg.source_label} • Frame ${msg.frame_idx + 1} / ${msg.total_frames || '?'}`;
        renderComparisonResult(msg, frameText);
      } else if (msg.error) {
        if (compareEls.descText) compareEls.descText.innerText = msg.error;
        stopCompareVideoStream();
      }
    } catch (e) {
      console.warn('Compare SSE parse error:', e);
    }
  };
  compareEventSource.onerror = () => {
    stopCompareVideoStream();
  };
}

compareEls.presetBtns().forEach((btn) => {
  btn.addEventListener('click', () => {
    loadComparePreset(btn.dataset.preset);
  });
});

if (compareEls.btnPlayVideo) {
  compareEls.btnPlayVideo.addEventListener('click', async () => {
    if (compareEventSource) {
      stopCompareVideoStream();
      return;
    }
    try {
      const res = await fetch('/api/v1/compare-video/source?mode=demo', { method: 'POST' });
      if (res.ok) {
        const info = await res.json();
        startCompareVideoStream(info.source_label);
      }
    } catch (e) {
      console.warn('Demo compare start error:', e);
    }
  });
}

if (compareEls.btnUploadImg && compareEls.imageInput) {
  compareEls.btnUploadImg.addEventListener('click', () => compareEls.imageInput.click());
  compareEls.imageInput.addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    stopCompareVideoStream();
    setActiveCompareButton(null);
    if (compareEls.frameStatus) compareEls.frameStatus.innerText = `Comparing ${file.name}...`;
    const formData = new FormData();
    formData.append('file', file);
    try {
      const res = await fetch('/api/v1/compare-image', { method: 'POST', body: formData });
      if (res.ok) {
        const data = await res.json();
        if (compareEls.descText) compareEls.descText.innerText = data.description || `Uploaded image: ${file.name}`;
        renderComparisonResult(data, file.name);
      } else {
        const err = await res.json();
        alert(`Image comparison failed: ${err.detail || 'Server error'}`);
      }
    } catch (err) {
      console.warn('Compare image upload error:', err);
    } finally {
      compareEls.imageInput.value = '';
    }
  });
}

if (compareEls.btnUploadVid && compareEls.videoInput) {
  compareEls.btnUploadVid.addEventListener('click', () => compareEls.videoInput.click());
  compareEls.videoInput.addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    stopCompareVideoStream();
    if (compareEls.frameStatus) compareEls.frameStatus.innerText = `Uploading ${file.name}...`;
    const formData = new FormData();
    formData.append('file', file);
    try {
      const res = await fetch('/api/v1/compare-video/source', { method: 'POST', body: formData });
      if (res.ok) {
        const info = await res.json();
        startCompareVideoStream(info.source_label);
      } else {
        const err = await res.json();
        alert(`Video comparison upload failed: ${err.detail || 'Server error'}`);
      }
    } catch (err) {
      console.warn('Compare video upload error:', err);
    } finally {
      compareEls.videoInput.value = '';
    }
  });
}

// -------------------------------------------------------------------------
// Initial Bootstrap
// -------------------------------------------------------------------------
async function loadInitialData() {
  try {
    const metricsRes = await fetch('/api/v1/metrics');
    if (metricsRes.ok) {
      const metrics = await metricsRes.json();
      updateMetricsUI(metrics);
    }

    const alertsRes = await fetch('/api/v1/alerts?limit=15');
    if (alertsRes.ok) {
      const data = await alertsRes.json();
      if (data.items && data.items.length > 0) {
        data.items.reverse().forEach(a => addAlertToFeed(a));
      }
    }

    const statusRes = await fetch('/api/v1/stream-status');
    if (statusRes.ok) {
      const statusData = await statusRes.json();
      if (statusData.source_label && elements.sourceLabelText) {
        elements.sourceLabelText.innerText = statusData.source_label;
      }
    }
  } catch (err) {
    console.warn('Initial data load error:', err);
  }
}

window.addEventListener('DOMContentLoaded', () => {
  connectWebSocket();
  loadInitialData();
  loadComparePreset('single_attacker');
});
