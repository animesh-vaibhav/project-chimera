let currentMode = "live";

function renderPayload(data) {
  if (!data || !data.telemetry) return;
  const t = data.telemetry;
  document.getElementById("fsm-badge").textContent = data.fsm_mode || "NORMAL";

  const arena = document.getElementById("arena-box");
  const freeze = t.flybrain && t.flybrain.bio_freeze;
  arena.className = freeze ? "arena-box freeze" : "arena-box";
  arena.textContent = freeze ? "BIO-FREEZE LOCKOUT ENGAGED (Kp=400, Kd=20)" : `Command: ${t.router.routed_cmd}`;

  document.getElementById("fly-status").textContent =
    `Command: ${t.router.routed_cmd} | Bio-Freeze: ${freeze} | Abstain: ${t.router.abstain}`;
  document.getElementById("audio-status").textContent =
    `Event: ${t.audio.event_type} | Key: ${t.audio.key_token || "—"} | TDOA Lag: ${t.audio.tdoa_lag_samples ?? "—"}`;
  document.getElementById("vision-status").textContent =
    `Face: ${t.vision.face_present} | Gaze: ${t.vision.gaze_zone} | Lip Cmd: ${t.vision.lip_viseme_cmd || "—"} | Blink Live: ${t.vision.blink_liveness}`;
  document.getElementById("bio-status").textContent =
    `User: ${t.biometric.user_id} | Cosine Dist: ${t.biometric.cosine_distance ?? "—"} | Auth: ${t.router.auth_status}`;
  document.getElementById("router-status").textContent =
    `Channel: ${t.router.winning_channel} | Domain: ${t.router.text_domain} | Conf: ${(t.router.answer_confidence || 0).toFixed(2)}`;
  document.getElementById("snn-status").textContent =
    `Profile: ${t.flybrain.runtime_profile} | P9: ${(t.flybrain.p9_firing || 0).toFixed(2)} | DNa02: ${(t.flybrain.dna02_firing || 0).toFixed(2)} | MDN: ${(t.flybrain.mdn_firing || 0).toFixed(2)}`;
  document.getElementById("xai-box").textContent = JSON.stringify(data.xai || {}, null, 2);

  if (data.layout && data.layout.visible_panels) {
    const vis = new Set(data.layout.visible_panels);
    document.querySelectorAll(".panel").forEach(el => {
      const pid = el.id.replace("panel-", "");
      el.style.display = vis.has(pid) ? "block" : "none";
    });
  }
}

async function runStoryboard(name) {
  const res = await fetch(`/api/storyboard/${name}`, { method: "POST" });
  renderPayload(await res.json());
}

async function pushSwitches() {
  const noisePct = Number(document.getElementById("noise-slider").value);
  document.getElementById("noise-val").textContent = `${noisePct}%`;
  const body = {
    internal_mic_on: document.getElementById("sw-mic").checked,
    webcam_on: document.getElementById("sw-cam").checked,
    degraded_transducer_on: document.getElementById("sw-deg").checked,
    keyboard_input_on: document.getElementById("sw-kbd").checked,
    synthetic_noise_level: noisePct / 100.0
  };
  const res = await fetch("/api/kill_switches", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });
  renderPayload(await res.json());
}

document.getElementById("preset-select").addEventListener("change", async (e) => {
  const res = await fetch("/api/layout", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ preset: e.target.value })
  });
  renderPayload(await res.json());
});

document.getElementById("mode-btn").addEventListener("click", async () => {
  currentMode = currentMode === "live" ? "replay" : "live";
  document.getElementById("mode-btn").textContent = `Mode: ${currentMode.toUpperCase()}`;
  const res = await fetch("/api/mode", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode: currentMode })
  });
  renderPayload(await res.json());
});

document.getElementById("enroll-btn").addEventListener("click", async () => {
  const res = await fetch("/api/enroll_typist", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user_id: "user_01", n_samples: 50, eer_threshold: 0.34 })
  });
  alert("Enrolled typist profile: " + JSON.stringify(await res.json()));
});

document.getElementById("export-btn").addEventListener("click", async () => {
  const res = await fetch("/api/export_report", { method: "POST" });
  alert("Exported session report: " + JSON.stringify(await res.json()));
});

const ws = new WebSocket(`ws://${window.location.host}/ws/telemetry`);
ws.onmessage = (ev) => renderPayload(JSON.parse(ev.data));
