import { startFaceTracking } from "./face.js";
import { startVoice } from "./voice.js";

const $ = (id) => document.getElementById(id);
const PHASE_TITLES = {
  chat: "Talk with {robot}",
  trust: "How much do you trust {robot}?",
  vote: "Vote now!",
  result: "Result",
  end: "Game over — thank you!",
  aborted: "Session stopped",
};
const MANUAL_LABELS = { 1: "happy", 2: "neutral", 3: "doubtful", 4: "surprised" };

let ws;
let status = {};
let phase = null;
let timerHandle = null;
let manualLabel = null; // keyboard override for testing without a camera
let robotSpeakingUntil = 0; // mic is muted while the robot talks (avoids hearing itself)
let lastSayAt = 0; // when the robot started its current line
let robotStoppedAt = 0; // when the server last stopped the robot (the person talked over it)
let selfViewByKey = null; // self-view: shown on the start screen, hidden in the game unless E

// ---------------------------------------------------------------- socket
function connect() {
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/screen`);
  ws.onmessage = (ev) => handle(JSON.parse(ev.data));
  ws.onclose = () => {
    $("chk-robot").textContent = "Disconnected from server — retrying…";
    setTimeout(connect, 1000);
  };
}
const send = (msg) => ws?.readyState === WebSocket.OPEN && ws.send(JSON.stringify(msg));

function handle(msg) {
  switch (msg.type) {
    case "status": return onStatus(msg);
    case "state": return onState(msg);
    case "robot": return onRobot(msg);
    case "transcript": return addChat("human", msg.text);
    case "robot_speech_done": robotSpeakingUntil = performance.now() + 300; return;
    case "vote_ack": return onVoteAck();
    case "trust_ack": return markTrust(msg.value);
    case "expression": return showExpression(msg.label);
  }
}

// ---------------------------------------------------------------- status / start
const LLM_TEXT = {
  ready: (m) => `LLM: ${m} via Ollama ✅`,
  checking: () => "LLM: checking Ollama…",
  no_ollama: () => "LLM: Ollama not running ❌ (scripted lines)",
  no_model: (m) => `LLM: run "ollama pull ${m}" ❌ (scripted lines)`,
  off: () => "LLM: off (scripted lines)",
};
const STT_TEXT = {
  ready: "Speech recognition: Whisper ready ✅",
  loading: "Speech recognition: loading Whisper…",
  error: "Speech recognition: unavailable ❌ (press T to type)",
};

const robotName = () => status.robot_name ?? "Misty";

function onStatus(s) {
  status = s;
  document.querySelectorAll(".robot-name").forEach((el) => (el.textContent = robotName()));
  const doneSignal = s.speech_done_seen
    ? " · finished-speaking signal ✅"
    : " · finished-speaking signal not seen yet";
  $("chk-robot").textContent = s.robot === "misty"
    ? `Robot: Misty at ${s.misty_ip} — ${s.robots_connected ? "connected ✅" : "NOT reachable ❌"}${doneSignal}`
    : s.robot === "buddy"
    ? `Robot: Buddy — ${s.robots_connected ? "connected ✅" : "NOT connected ❌"}`
    : `Robot: mock avatar on this screen · ${s.config.rounds} rounds`;
  $("chk-llm").textContent = (LLM_TEXT[s.llm] ?? (() => `LLM: ${s.llm}`))(s.llm_model);
  $("chk-stt").textContent = STT_TEXT[s.stt] ?? s.stt;
  $("chk-sheet").textContent = {
    off: "Google Sheet: not set up (CSV only)",
    checking: "Google Sheet: checking…",
    ready: `Google Sheet: connected ✅${s.sheet_sent ? ` (${s.sheet_sent} rows sent)` : ""}`,
    error: `Google Sheet: ❌ ${s.sheet_error} (CSV still saved)`,
  }[s.sheet] ?? `Google Sheet: ${s.sheet}`;
  $("start-btn").disabled = s.running || s.armed;
  $("start-btn").textContent = s.armed ? "Armed · waiting for a face" : "Arm session";
  $("avatar").classList.toggle("hidden", s.robot !== "mock");
  if (!settingsFilled) fillSettings(s.config);
  if (!mediaStarted) { mediaStarted = true; startMedia(); }
  if (!s.running && (phase === "end" || phase === "aborted")) setTimeout(showStart, 8000);
}

function showStart() {
  if (status.running) return;
  phase = null;
  $("game").classList.add("hidden");
  $("start").classList.remove("hidden");
  if (selfViewByKey === null) $("self").classList.remove("hidden");
}

let settingsFilled = false;
let mediaStarted = false;
function fillSettings(c) {
  settingsFilled = true;
  $("set-rounds").value = c.rounds;
  $("set-first-min").value = c.first_chat_min_s;
  $("set-first-max").value = c.first_chat_max_s;
  $("set-chat-min").value = c.chat_min_s;
  $("set-chat-max").value = c.chat_max_s;
  $("set-vote").value = c.vote_s;
  $("set-lies").value = c.lie_rounds;
  $("set-turn").value = c.end_of_turn_s;
  $("set-barge").checked = c.barge_in;
}

$("start-btn").onclick = () => {
  send({
    type: "arm",
    mode: $("mode").value,
    participant: $("participant").value.trim(),
    settings: {
      rounds: $("set-rounds").value,
      first_chat_min_s: $("set-first-min").value,
      first_chat_max_s: $("set-first-max").value,
      chat_min_s: $("set-chat-min").value,
      chat_max_s: $("set-chat-max").value,
      vote_s: $("set-vote").value,
      lie_rounds: $("set-lies").value,
      end_of_turn_s: $("set-turn").value,
      barge_in: $("set-barge").checked,
    },
  });
};

// ---------------------------------------------------------------- game state
function onState(s) {
  phase = s.phase;
  $("start").classList.add("hidden");
  $("game").classList.remove("hidden");
  if (selfViewByKey === null) $("self").classList.add("hidden");
  if (s.round) $("round").textContent = `Round ${s.round} / ${s.rounds}`;
  if (s.totals) {
    $("score-human").textContent = s.totals.human;
    $("score-robot").textContent = s.totals.robot;
  }
  $("phase-title").textContent = (PHASE_TITLES[s.phase] ?? s.phase).replace("{robot}", robotName());
  // Trust question first; the vote buttons show greyed out and unlock in the vote phase.
  $("trust").classList.toggle("hidden", s.phase !== "trust");
  if (s.phase === "trust") markTrust(null);
  $("vote").classList.toggle("hidden", s.phase !== "vote" && s.phase !== "trust");
  document.querySelectorAll(".vote-btn").forEach((b) => (b.disabled = s.phase !== "vote"));
  $("vote-ack").classList.add("hidden");
  $("result").classList.toggle("hidden", s.phase !== "result");
  if (s.phase === "chat") $("chat").innerHTML = "";

  if (s.phase === "result") {
    showVote("res-human", s.human_vote);
    showVote("res-robot", s.robot_vote);
    $("pts-human").textContent = `+${s.points.human}`;
    $("pts-robot").textContent = `+${s.points.robot}`;
  }
  const showTimer = s.phase === "vote"; // the chat is open-ended: no countdown
  $("timer").classList.toggle("hidden", !showTimer);
  startTimer(showTimer ? s.duration : 0);
}

function showVote(id, v) {
  const el = $(id);
  el.className = v;
  el.textContent = v === "C" ? "Cooperate" : v === "D" ? "Defect" : "No vote";
}

function startTimer(seconds) {
  clearInterval(timerHandle);
  const end = performance.now() + seconds * 1000;
  const tick = () => {
    const left = Math.max(0, Math.ceil((end - performance.now()) / 1000));
    $("timer").textContent = left;
    $("timer").classList.toggle("urgent", left <= 5);
    if (left <= 0) clearInterval(timerHandle);
  };
  tick();
  timerHandle = setInterval(tick, 200);
}

function vote(choice) {
  if (phase === "vote") send({ type: "vote", choice });
}
document.querySelectorAll(".vote-btn").forEach((b) => (b.onclick = () => vote(b.dataset.choice)));

function answerTrust(value) {
  if (phase === "trust" && !document.querySelector(".trust-btn.chosen")) {
    markTrust(value);
    send({ type: "trust", value });
  }
}
document.querySelectorAll(".trust-btn").forEach((b) => (b.onclick = () => answerTrust(Number(b.dataset.value))));

function markTrust(value) {
  document.querySelectorAll(".trust-btn").forEach((b) => {
    b.classList.toggle("chosen", Number(b.dataset.value) === value);
    b.disabled = value != null;
  });
}

function onVoteAck() {
  $("vote").classList.add("hidden");
  $("vote-ack").classList.remove("hidden");
}

function addChat(who, text, source) {
  const el = document.createElement("div");
  const scripted = who === "robot" && source === "script";
  el.className = `msg ${who}${scripted ? " scripted" : ""}`;
  const name = who === "robot" ? robotName() : "You";
  el.innerHTML = `<small>${name}${scripted ? " · prewritten" : who === "robot" ? " · LLM" : ""}</small>`;
  el.append(text);
  $("chat").append(el);
  $("chat").scrollTop = $("chat").scrollHeight;
}

// ---------------------------------------------------------------- robot (mock avatar + speech)
const MOODS = {
  //          eyeRy browL[y1,y2]  browR[y1,y2]  mouth path
  neutral:   [16, [48, 48], [48, 48], "M75 115 Q100 118 125 115"],
  happy:     [10, [46, 42], [42, 46], "M70 108 Q100 138 130 108"],
  sad:       [14, [50, 42], [42, 50], "M75 122 Q100 104 125 122"],
  angry:     [11, [40, 52], [52, 40], "M78 120 Q100 110 122 120"],
  surprised: [20, [36, 36], [36, 36], "M90 112 Q100 135 110 112 Q100 100 90 112"],
  thinking:  [12, [44, 44], [40, 48], "M80 116 L120 112"],
  listening: [16, [44, 44], [44, 44], "M80 114 Q100 120 120 114"],
};

let localVoice = null;
function pickVoice() {
  // Prefer an on-device English voice so TTS stays local.
  const voices = speechSynthesis.getVoices().filter((v) => v.localService && v.lang.startsWith("en"));
  localVoice = voices.find((v) => /samantha|daniel|karen|moira|alex/i.test(v.name)) ?? voices[0] ?? null;
}
if ("speechSynthesis" in window) {
  pickVoice();
  speechSynthesis.onvoiceschanged = pickVoice;
}

// Is the robot speaking? (drives the speech bubble and mutes the mic)
const robotTalking = () =>
  performance.now() < robotSpeakingUntil || Boolean(window.speechSynthesis?.speaking);
setInterval(() => $("bubble").classList.toggle("on", phase !== null && robotTalking()), 100);

function stopRobotSpeech() {
  robotSpeakingUntil = 0;
  robotStoppedAt = performance.now();
  if (status.robot === "mock" && "speechSynthesis" in window) speechSynthesis.cancel();
}

function onRobot(cmd) {
  const mock = status.robot === "mock";
  if (cmd.cmd === "stop") return stopRobotSpeech();
  if (cmd.cmd === "say") {
    addChat("robot", cmd.text, cmd.source ?? "script");
    lastSayAt = performance.now();
    // Misty / Buddy report when they finish (robot_speech_done); until then keep the mic muted
    // even if their voice is slower than the estimate, so the mic never hears the robot.
    const est = cmd.est_s ?? 3;
    // (if the robot never reports it, unmute 1.5 s after the estimate: no long dead air)
    robotSpeakingUntil = performance.now() + (mock ? est : est + 1.5) * 1000;
    if (mock && "speechSynthesis" in window) {
      speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(cmd.text);
      if (localVoice) u.voice = localVoice;
      u.rate = 1.05;
      u.pitch = 1.3;
      u.onend = () => { robotSpeakingUntil = performance.now() + 300; };
      speechSynthesis.speak(u);
    }
  } else if (cmd.cmd === "face" && mock) {
    $("avatar").classList.toggle("red", cmd.tint === "red");
    const [ry, bl, br, mouth] = MOODS[cmd.mood] ?? MOODS.neutral;
    $("eye-l").setAttribute("ry", ry);
    $("eye-r").setAttribute("ry", ry);
    $("brow-l").setAttribute("y1", bl[0]); $("brow-l").setAttribute("y2", bl[1]);
    $("brow-r").setAttribute("y1", br[0]); $("brow-r").setAttribute("y2", br[1]);
    $("mouth").setAttribute("d", mouth);
  } else if (cmd.cmd === "gesture" && mock) {
    const av = $("avatar");
    av.classList.forEach((c) => c.startsWith("g-") && av.classList.remove(c));
    void av.offsetWidth; // restart animation
    av.classList.add(`g-${cmd.name}`);
  } else if (cmd.cmd === "led" && mock) {
    document.documentElement.style.setProperty("--led", cmd.color);
  }
}

// ---------------------------------------------------------------- self view: camera + expression
function showExpression(label) {
  const b = $("expr");
  b.textContent = label === "no_face" ? "no face" : label + (manualLabel ? " (key)" : "");
  b.className = `badge ${label}`;
}

function sendExpression(scores) {
  if (manualLabel) return; // keyboard override wins
  if (scores) send({ type: "expression", scores });
  else send({ type: "expression", label: "no_face" });
}
setInterval(() => manualLabel && send({ type: "expression", label: manualLabel }), 250);

// Robot camera: fetch frames from the laptop server (which gets them from Misty) in a loop.
function pumpRobotCamera(img) {
  // one photo per robot_camera_interval_s: each photo keeps Misty busy and slows her commands
  const every = (status.config?.robot_camera_interval_s ?? 1) * 1000;
  const next = (delay) => setTimeout(() => { img.src = `/api/robot-camera?t=${Date.now()}`; }, delay);
  img.onload = () => next(every);
  img.onerror = () => next(1000);
  next(0);
}

async function startMedia() {
  const robotCam = status.camera === "robot";
  let stream = null;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: robotCam ? false : { width: 640, height: 480 },
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
  } catch (err) {
    console.warn("camera/mic unavailable", err);
    $("chk-camera").textContent = "Camera: unavailable ❌ (keys 1–4 simulate expressions)";
    $("chk-mic").textContent = "Microphone: unavailable ❌ (press T to type)";
    if (!robotCam) return;
  }
  let source = $("cam");
  if (robotCam) {
    source = $("robotcam");
    $("cam").classList.add("hidden");
    source.classList.remove("hidden");
    pumpRobotCamera(source);
  } else {
    $("cam").srcObject = stream;
  }

  startFaceTracking(source, sendExpression)
    .then((local) => {
      const where = robotCam ? `${robotName()}'s camera` : "laptop camera";
      $("chk-camera").textContent = `Camera: ${where}, face tracking on ✅${local ? " (local model)" : ""}`;
    })
    .catch((err) => {
      console.warn("face tracking unavailable", err);
      $("chk-camera").textContent = "Camera: on, face model failed ❌ (keys 1–4)";
    });

  if (!stream) return;
  const micBox = document.querySelector(".mic");
  startVoice(stream, {
    isActive: () => phase === "chat",
    isMuted: robotTalking,
    onUtterance: (pcm16) => send({ type: "audio", pcm16 }),
    // tell the server when the person talks, so the robot never starts a line over them
    onSpeechStart: () => send({ type: "voice", active: true }),
    onSpeechEnd: (sent) => send({ type: "voice", active: false, sent }),
    // not in the first 1.2 s of a line (mic gain settling); the server decides and, if it
    // stops the robot, the "stop" command unmutes the mic (onRobot)
    canBargeIn: () => $("set-barge").checked && performance.now() - lastSayAt > 1200,
    onBargeIn: (pcm16) => send({ type: "barge_in", pcm16 }),
    robotWasStopped: () => performance.now() - robotStoppedAt < 1000,
    endSilenceMs: () => Number($("set-turn").value || 1.2) * 1000,
    onLevel: (rms, state) => {
      $("mic-level").style.width = `${Math.min(100, rms * 600)}%`;
      micBox.className = `mic ${state}`;
      $("mic-state").textContent = {
        speaking: "🎤 hearing you", listening: "🎤 listening", muted: `🔇 ${robotName()} talking`, off: "🎤 off",
      }[state];
    },
  });
  $("chk-mic").textContent = "Microphone: on ✅ (click the page once if the meter stays still)";
}

// ---------------------------------------------------------------- keyboard / typing
$("type-box").onsubmit = (e) => {
  e.preventDefault();
  const text = $("type-input").value.trim();
  if (text) send({ type: "text", text });
  $("type-input").value = "";
};

document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  const k = e.key.toLowerCase();
  if (k === "c" || k === "d") vote(k.toUpperCase());
  else if (phase === "trust" && k >= "1" && k <= "7") answerTrust(Number(k));
  else if (MANUAL_LABELS[k]) manualLabel = MANUAL_LABELS[k];
  else if (k === "0") manualLabel = null;
  else if (k === "e") selfViewByKey = !$("self").classList.toggle("hidden");
  else if (k === "m") $("chat").classList.toggle("hidden");
  else if (k === "v" && phase === "chat") send({ type: "end_chat" });
  else if (k === "t") {
    $("type-box").classList.toggle("hidden");
    if (!$("type-box").classList.contains("hidden")) { e.preventDefault(); $("type-input").focus(); }
  } else if (k === "q" && e.shiftKey) send({ type: "abort" });
});

connect(); // media starts after the first status message (camera choice comes from the server)
