// Microphone capture with a simple energy-based voice activity detector.
// Each detected utterance is sent as 16 kHz mono 16-bit PCM (base64) to the laptop,
// where faster-whisper transcribes it locally. No audio leaves the machine.

const TARGET_RATE = 16000;
const FRAME = 2048;
const START_FRAMES = 2; // loud frames needed to start an utterance
const END_SILENCE_MS = 1200; // default quiet time that ends a turn (config: end_of_turn_s)
const MIN_UTTER_MS = 400;
const MAX_UTTER_MS = 15000;
const PREROLL_FRAMES = 4;

// Talking over the robot ("barge-in"). While the robot speaks the mic is muted (it would hear the
// robot), but we keep measuring: the robot's own voice in the mic sets a reference level, and
// the person counts as talking over it only with SUSTAINED sound clearly LOUDER than that.
// Raise BARGE_RATIO if the robot's voice or room noise stops it by mistake; lower it if
// people have to shout.
// The first ~1.2 s of each robot line never counts (the caller's canBargeIn): the mic's
// automatic gain is still high from the quiet before, so the robot's own voice comes in loud.
// Detection only ASKS the server, with the audio: the server runs speech recognition and
// stops the robot only for real words that are not the robot's own sentence. The mic stays
// muted (and records nothing) unless the robot really stops.
const BARGE_RATIO = 2.5; // this many times the robot's voice level (90th percentile)
const BARGE_FLOOR = 0.05; // and never quieter than this (RMS, 0..1)
const BARGE_NEED_MS = 600; // this long (short dips allowed): door slams and coughs don't count
const BARGE_LEARN_MS = 1000; // robot voice heard before barge-in can trigger
const ECHO_WINDOW_MS = 4000; // robot voice level: measured over the last 4 s of its speech
const BARGE_PREROLL_FRAMES = 48; // ~2 s kept: sent to be checked, and kept if it was them
const BARGE_CONFIRM_MS = 4000; // the robot must stop within this, or it was not a barge-in

function downsample(buf, fromRate) {
  const ratio = fromRate / TARGET_RATE;
  const out = new Float32Array(Math.floor(buf.length / ratio));
  for (let i = 0; i < out.length; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(buf.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    for (let j = start; j < end; j++) sum += buf[j];
    out[i] = sum / Math.max(1, end - start);
  }
  return out;
}

function toBase64Pcm16(chunks) {
  const len = chunks.reduce((n, c) => n + c.length, 0);
  const pcm = new Int16Array(len);
  let o = 0;
  for (const c of chunks) for (let i = 0; i < c.length; i++) {
    pcm[o++] = Math.max(-1, Math.min(1, c[i])) * 0x7fff;
  }
  const bytes = new Uint8Array(pcm.buffer);
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  }
  return btoa(bin);
}

function percentile(values, q) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))] ?? 0;
}

/**
 * @param {MediaStream} stream  stream with an audio track
 * @param {{onUtterance:(b64:string)=>void, onLevel:(rms:number, state:string)=>void,
 *          isMuted:()=>boolean, isActive:()=>boolean,
 *          onSpeechStart?:()=>void, onSpeechEnd?:(sent:boolean)=>void,
 *          canBargeIn?:()=>boolean, onBargeIn?:(b64:string)=>void, robotWasStopped?:()=>boolean,
 *          endSilenceMs?:()=>number}} cb
 *   onSpeechStart / onSpeechEnd: the person started / stopped talking (sent: the audio goes
 *   to speech recognition), so the robot never starts a line while they talk.
 *   onBargeIn: they talk over the robot; the caller stops the robot and unmutes the mic.
 */
export function startVoice(stream, cb) {
  const ctx = new AudioContext();
  const src = ctx.createMediaStreamSource(stream);
  const proc = ctx.createScriptProcessor(FRAME, 1, 1);
  const frameMs = (FRAME / ctx.sampleRate) * 1000;
  const endSilenceMs = () => cb.endSilenceMs?.() || END_SILENCE_MS;

  let noise = 0.01;
  let loud = 0;
  let speaking = false;
  let quietMs = 0;
  let chunks = [];
  let preroll = [];
  let echo = []; // robot voice levels while it speaks
  let bargeMs = 0;
  let bargeAskedAt = 0; // asked the server to stop the robot (waiting for it to stop)

  const start = (frames) => {
    speaking = true;
    chunks = frames;
    preroll = [];
    quietMs = 0;
    cb.onSpeechStart?.();
  };
  const finish = () => {
    const ms = chunks.length * frameMs;
    const sent = ms >= MIN_UTTER_MS;
    cb.onSpeechEnd?.(sent); // first, so the server knows text is coming
    if (sent) cb.onUtterance(toBase64Pcm16(chunks));
    speaking = false;
    chunks = [];
    quietMs = 0;
  };
  const drop = () => {
    if (speaking) cb.onSpeechEnd?.(false);
    speaking = false;
    chunks = [];
  };

  proc.onaudioprocess = (e) => {
    const input = e.inputBuffer.getChannelData(0);
    let sum = 0;
    for (let i = 0; i < input.length; i++) sum += input[i] * input[i];
    const rms = Math.sqrt(sum / input.length);
    const frame = downsample(input, ctx.sampleRate);

    if (!cb.isActive()) {
      drop();
      loud = bargeMs = 0;
      cb.onLevel(rms, "off");
      return;
    }
    if (cb.isMuted()) {
      drop(); // the robot is talking: don't record its voice
      loud = 0;
      preroll.push(frame);
      if (preroll.length > BARGE_PREROLL_FRAMES) preroll.shift();
      if (bargeAskedAt && performance.now() - bargeAskedAt > BARGE_CONFIRM_MS) {
        bargeAskedAt = 0; // the server did not stop the robot (e.g. intro): keep listening
      }
      if (!bargeAskedAt && cb.canBargeIn?.()) {
        const learned = echo.length * frameMs >= BARGE_LEARN_MS;
        const ref = percentile(echo, 0.9);
        const louder = learned && rms > Math.max(BARGE_FLOOR, ref * BARGE_RATIO, noise * 6);
        if (louder) bargeMs += frameMs;
        else {
          bargeMs = Math.max(0, bargeMs - frameMs / 2); // short dips between syllables are ok
          echo.push(rms); // only the robot's own voice sets the reference
          if (echo.length * frameMs > ECHO_WINDOW_MS) echo.shift();
        }
        if (bargeMs >= BARGE_NEED_MS) {
          bargeMs = 0;
          bargeAskedAt = performance.now();
          console.info(`[voice] barge-in? level ${rms.toFixed(3)} vs robot ${ref.toFixed(3)}`);
          cb.onBargeIn?.(toBase64Pcm16(preroll)); // asks; unmutes only if the robot stops
        }
      }
      cb.onLevel(rms, "muted");
      return;
    }
    bargeMs = 0;
    if (bargeAskedAt) {
      // Unmuted after we asked. Only if the robot was STOPPED (not: its line just ended) are
      // they talking over it: keep what we heard so no words are lost.
      if (cb.robotWasStopped?.() && !speaking) start(preroll.slice(-24)); // last ~1 s
      bargeAskedAt = 0;
    }

    const threshold = Math.max(0.015, noise * 3);
    if (!speaking) {
      noise = 0.95 * noise + 0.05 * Math.min(rms, 0.05); // track background level
      preroll.push(frame);
      if (preroll.length > PREROLL_FRAMES) preroll.shift();
      loud = rms > threshold ? loud + 1 : 0;
      if (loud >= START_FRAMES) start([...preroll]);
    } else {
      chunks.push(frame);
      quietMs = rms > threshold * 0.7 ? 0 : quietMs + frameMs;
      if (quietMs >= endSilenceMs() || chunks.length * frameMs >= MAX_UTTER_MS) finish();
    }
    cb.onLevel(rms, speaking ? "speaking" : "listening");
  };

  src.connect(proc);
  proc.connect(ctx.destination); // required for onaudioprocess to fire; output is silent
  const resume = () => ctx.state === "suspended" && ctx.resume();
  document.addEventListener("click", resume);
  document.addEventListener("keydown", resume);
  return ctx;
}
