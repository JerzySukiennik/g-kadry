// G-Kadry video call: lobby, turn-taking with the local model, speech in and out, and the video loops of Pani Grazyna.

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const params = new URLSearchParams(location.search);
const SILENCE_MS = 9000;
const STAMPS = { 'odmowa': 'Odmowa', 'przyjęcie': 'Przyjęcie', 'lista rezerwowa': 'Lista rezerwowa' };
const FATAL_SR = ['not-allowed', 'service-not-allowed', 'network', 'audio-capture', 'language-not-supported'];

const S = {
  skin: localStorage.gkSkin || 'a',
  form: localStorage.gkForm || 'Pan',
  limit: +(localStorage.gkLimit || 5),
  voicePref: localStorage.gkVoice || 'gemini', voice: 'zosia',
  info: null, id: null, gen: 0, answers: 0, t0: 0, phase: 'lobby',
  muted: false, typing: false, listening: false, sttMode: 'type',
  stream: null, rec: null, recErr: null, vad: null, silenceTimer: 0,
  position: '', herTalking: false, lastLoud: 0, idleTimer: 0,
};

let actx = null, master = null, herAnalyser = null, micAnalyser = null, herBuf = null, micBuf = null;
let voiceQueue = Promise.resolve(), currentSource = null, frame = 0, capTimers = [];
const face = { video: null, ctx: null, freq: null, shape: 0, prev: 0, switchedAt: 0, env: 0, peak: 0.05, dirty: true, settled: false, ready: false };

function setPhase(phase) {
  S.phase = phase;
  document.body.dataset.phase = phase;
}

function setSkin(skin) {
  S.skin = skin;
  localStorage.gkSkin = skin;
  document.body.dataset.skin = skin;
  markSeg('skinSeg', skin);
}

function markSeg(id, value) {
  for (const b of $(id).children) b.classList.toggle('sel', b.dataset.v === String(value));
}

function bindSeg(id, onPick) {
  $(id).addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (b) onPick(b.dataset.v);
  });
}

function caption(who, text) {
  $('capWho').textContent = who === 'her' ? 'Pani Grażyna' : who === 'me' ? 'Ty' : '';
  $('capText').textContent = text;
}

function clearCaptionTimers() {
  capTimers.forEach(clearTimeout);
  capTimers = [];
}

function sentences(text) {
  const out = text.match(/[^.!?…]+[.!?…]+["”']?\s*|[^.!?…]+$/g) || [text];
  return out.map((s) => s.trim()).filter(Boolean);
}

async function loadInfo() {
  try {
    const info = await (await fetch('/api/info')).json();
    S.info = info;
    const sel = $('position');
    if (!sel.options.length) {
      for (const p of info.positions) sel.add(new Option(p[0].toUpperCase() + p.slice(1), p));
      sel.value = localStorage.gkPosition && info.positions.includes(localStorage.gkPosition)
        ? localStorage.gkPosition : info.positions[Math.floor(Math.random() * info.positions.length)];
    }
    $('voiceField').hidden = !(info.voices.includes('gemini') && info.voices.includes('piper'));
    const join = $('join');
    if (info.ready) {
      join.disabled = false;
      join.textContent = 'Dołącz do rozmowy';
      $('status').textContent = '';
      return;
    }
    join.disabled = true;
    join.textContent = info.error ? 'Model niedostępny' : 'Ładuję model…';
    $('status').textContent = info.error || 'Pani Grażyna parzy herbatę, chwila.';
  } catch {
    $('status').textContent = 'Serwer nie odpowiada.';
  }
  setTimeout(loadInfo, 1500);
}

async function openCamera() {
  if (!navigator.mediaDevices || params.has('type')) return;
  const audio = { echoCancellation: true, noiseSuppression: true, autoGainControl: true };
  for (const constraints of [{ video: { width: 1280, height: 720 }, audio }, { audio }]) {
    try {
      S.stream = await navigator.mediaDevices.getUserMedia(constraints);
      break;
    } catch { S.stream = null; }
  }
  if (!S.stream) return;
  if (S.stream.getVideoTracks().length) {
    for (const [video, off] of [['lobbyCam', 'lobbyCamOff'], ['cam', 'camOff']]) {
      $(video).srcObject = S.stream;
      $(off).classList.add('hide');
    }
  }
}

function setupAudio() {
  if (!actx) {
    actx = new (window.AudioContext || window.webkitAudioContext)();
    master = actx.createGain();
    master.gain.value = params.has('mute') ? 0 : 1;
    master.connect(actx.destination);
    herAnalyser = actx.createAnalyser();
    herAnalyser.fftSize = 512;
    herAnalyser.connect(master);
    herBuf = new Uint8Array(herAnalyser.fftSize);
    face.freq = new Uint8Array(herAnalyser.frequencyBinCount);
  }
  actx.resume();
  if (S.stream && S.stream.getAudioTracks().length && !micAnalyser) {
    micAnalyser = actx.createAnalyser();
    micAnalyser.fftSize = 512;
    actx.createMediaStreamSource(S.stream).connect(micAnalyser);
    micBuf = new Uint8Array(micAnalyser.fftSize);
  }
}

function level(analyser, buf) {
  analyser.getByteTimeDomainData(buf);
  let sum = 0;
  for (let i = 0; i < buf.length; i++) {
    const v = (buf[i] - 128) / 128;
    sum += v * v;
  }
  return Math.sqrt(sum / buf.length);
}

function mouthShape(amp) {
  face.env = amp > face.env ? amp : face.env * 0.72 + amp * 0.28;
  face.peak = Math.max(face.peak * 0.9995, face.env, 0.05);
  if (face.env < 0.01) return 0;
  const r = face.env / face.peak;
  if (r < 0.14) return 0;
  if (r < 0.36) return 1;
  herAnalyser.getByteFrequencyData(face.freq);
  const hz = actx.sampleRate / herAnalyser.fftSize;
  let num = 0, den = 0;
  for (let i = 2; i * hz < 4200; i++) { num += face.freq[i] * i * hz; den += face.freq[i]; }
  const centroid = den ? num / den : 1200;
  if (centroid < 640) return 4;
  if (centroid > 2250) return 5;
  return r < 0.68 ? 2 : 3;
}

function drawFace(now, amp) {
  const v = face.video;
  if (!v || v.readyState < 2 || !v.videoWidth) return;
  const want = mouthShape(amp);
  if (want !== face.shape && now - face.switchedAt > 75) {
    face.prev = face.shape;
    face.shape = want;
    face.switchedAt = now;
    face.dirty = true;
  }
  const blend = Math.min(1, (now - face.switchedAt) / 60);
  if (!face.dirty && blend >= 1 && face.settled) return;
  const tw = v.videoWidth / 3, th = v.videoHeight / 2;
  const cv = face.ctx.canvas;
  if (cv.width !== tw || cv.height !== th) { cv.width = tw; cv.height = th; }
  const paint = (shape, alpha) => {
    face.ctx.globalAlpha = alpha;
    face.ctx.drawImage(v, (shape % 3) * tw, Math.floor(shape / 3) * th, tw, th, 0, 0, tw, th);
  };
  if (blend < 1) { paint(face.prev, 1); paint(face.shape, blend); } else paint(face.shape, 1);
  face.settled = blend >= 1;
  face.dirty = false;
  if (!face.ready) { face.ready = true; $('herVideo').classList.add('ready'); }
}

function watchFrames() {
  const v = face.video;
  if (v.requestVideoFrameCallback) {
    const onFrame = () => { face.dirty = true; v.requestVideoFrameCallback(onFrame); };
    v.requestVideoFrameCallback(onFrame);
  } else {
    setInterval(() => { face.dirty = true; }, 40);
  }
}

function tick() {
  if (S.phase === 'lobby') { frame = 0; return; }
  const now = performance.now();
  const amp = herAnalyser ? level(herAnalyser, herBuf) : 0;
  if (amp > 0.012) S.lastLoud = now;
  const talking = now - S.lastLoud < 240;
  if (talking !== S.herTalking) {
    S.herTalking = talking;
    $('tileHer').classList.toggle('speaking', talking);
  }
  drawFace(now, amp);
  if (S.listening && micAnalyser) {
    const l = Math.min(1, level(micAnalyser, micBuf) * 7);
    const bars = $('waves').children;
    for (let i = 0; i < bars.length; i++) bars[i].style.setProperty('--l', (l * (0.55 + 0.45 * Math.sin(now / 90 + i * 1.7))).toFixed(2));
    $('tileMe').classList.toggle('speaking', l > 0.18);
  }
  if (S.phase === 'call') {
    const s = Math.floor((Date.now() - S.t0) / 1000);
    $('timer').textContent = `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
  }
  frame = requestAnimationFrame(tick);
}

function play(buffer) {
  return new Promise((resolve) => {
    const src = actx.createBufferSource();
    src.buffer = buffer;
    src.connect(herAnalyser);
    src.onended = () => { if (currentSource === src) currentSource = null; resolve(); };
    currentSource = src;
    src.start();
  });
}

function say(text, gen) {
  const audio = fetch('/api/tts', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text, voice: S.voice }) })
    .then((r) => {
      if (!r.ok) throw new Error('tts');
      if (gen === S.gen) S.voice = r.headers.get('X-Voice') || S.voice;
      return r.arrayBuffer();
    })
    .then((b) => actx.decodeAudioData(b))
    .catch(() => null);
  voiceQueue = voiceQueue.then(async () => {
    const buffer = await audio;
    if (gen !== S.gen) return;
    const parts = sentences(text);
    const total = buffer ? buffer.duration * 1000 : text.length * 62;
    clearCaptionTimers();
    let at = 0;
    for (const part of parts) {
      capTimers.push(setTimeout(() => { if (gen === S.gen) caption('her', part); }, at));
      at += total * (part.length / text.length);
    }
    if (buffer) await play(buffer); else await sleep(total);
  });
  return voiceQueue;
}

function stopVoice() {
  clearCaptionTimers();
  if (currentSource) { try { currentSource.stop(); } catch { } currentSource = null; }
  voiceQueue = Promise.resolve();
}

async function converse(path, payload) {
  const gen = S.gen;
  const res = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error || `błąd ${res.status}`);
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let pend = '', text = '', first = '', end = null;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    pend += dec.decode(value, { stream: true });
    let nl;
    while ((nl = pend.indexOf('\n')) >= 0) {
      const line = pend.slice(0, nl).trim();
      pend = pend.slice(nl + 1);
      if (!line) continue;
      const ev = JSON.parse(line);
      if (gen !== S.gen) return null;
      if (ev.type === 'session') S.id = ev.id;
      else if (ev.type === 'end') end = ev;
      else if (ev.type === 'delta') {
        text += ev.text;
        if (!first && S.voice !== 'gemini') {
          const m = text.match(/^[\s\S]{12,}?[.!?…]+["”']?(?=\s)/);
          if (m) { first = m[0]; say(first.trim(), gen); }
        }
      }
    }
  }
  if (gen !== S.gen || !end) return null;
  const spoken = first.trim();
  const rest = end.text.startsWith(spoken) ? end.text.slice(spoken.length).trim() : (spoken ? '' : end.text);
  if (rest) say(rest, gen);
  await voiceQueue;
  return gen === S.gen ? end : null;
}

async function runTurn(path, payload) {
  const gen = S.gen;
  try {
    const end = await converse(path, payload);
    if (!end || gen !== S.gen) return;
    $('tileHer').classList.add('live');
    if (end.verdict) return finishVerdict(end, gen);
    if (end.hangup) return finishHangup(end, gen);
    listen();
  } catch (err) {
    if (gen !== S.gen) return;
    caption('', `Kadry mają problem techniczny: ${err.message}`);
  }
}

function listen() {
  if (S.phase !== 'call') return;
  S.listening = true;
  $('tileMe').classList.add('listening');
  const mode = S.muted ? 'type' : S.sttMode;
  if (mode === 'type') {
    setTyping(true);
    return;
  }
  clearTimeout(S.silenceTimer);
  if (mode === 'web') startWebSpeech();
  else startVad();
}

function stopListening() {
  S.listening = false;
  clearTimeout(S.silenceTimer);
  $('tileMe').classList.remove('listening', 'speaking');
  if (S.rec) { const rec = S.rec; S.rec = null; try { rec.abort(); } catch { } }
  if (S.vad) { S.vad.stop(); S.vad = null; }
}

function startWebSpeech() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  const rec = new SR();
  const began = performance.now();
  let finalText = '';
  S.rec = rec;
  S.recErr = null;
  rec.lang = 'pl-PL';
  rec.interimResults = true;
  rec.continuous = false;
  rec.onresult = (e) => {
    let t = '', fin = false;
    for (let i = 0; i < e.results.length; i++) {
      t += e.results[i][0].transcript;
      if (e.results[i].isFinal) fin = true;
    }
    caption('me', t);
    if (fin) finalText = t;
  };
  rec.onerror = (e) => { S.recErr = e.error; };
  rec.onend = () => {
    if (S.rec !== rec || !S.listening) return;
    if (finalText.trim()) return submit(finalText.trim());
    if (FATAL_SR.includes(S.recErr)) {
      S.rec = null;
      S.sttMode = micAnalyser && S.info && S.info.stt ? 'vad' : 'type';
      return listen();
    }
    if (performance.now() - began > SILENCE_MS) return submit('...');
    try { rec.start(); } catch { S.rec = null; S.sttMode = 'type'; listen(); }
  };
  try { rec.start(); } catch { S.rec = null; S.sttMode = 'type'; listen(); }
}

function startVad() {
  const src = actx.createMediaStreamSource(S.stream);
  const proc = actx.createScriptProcessor(4096, 1, 1);
  const sink = actx.createGain();
  sink.gain.value = 0;
  src.connect(proc);
  proc.connect(sink);
  sink.connect(actx.destination);
  const began = performance.now();
  let pre = [], chunks = [], voiced = false, quietSince = 0, voicedAt = 0, floor = 0.006, done = false;
  const stop = () => { done = true; proc.onaudioprocess = null; try { src.disconnect(); proc.disconnect(); sink.disconnect(); } catch { } };
  S.vad = { stop };
  proc.onaudioprocess = (e) => {
    if (done) return;
    const d = new Float32Array(e.inputBuffer.getChannelData(0));
    let sum = 0;
    for (let i = 0; i < d.length; i++) sum += d[i] * d[i];
    const rms = Math.sqrt(sum / d.length);
    const now = performance.now();
    const thr = Math.max(0.02, floor * 3.2);
    if (!voiced) {
      floor = floor * 0.94 + rms * 0.06;
      pre.push(d);
      if (pre.length > 3) pre.shift();
      if (rms > thr) { voiced = true; voicedAt = now; chunks = pre.slice(); caption('me', '…'); }
      else if (now - began > SILENCE_MS) { stop(); S.vad = null; submit('...'); }
      return;
    }
    chunks.push(d);
    if (rms > thr * 0.6) quietSince = 0;
    else if (!quietSince) quietSince = now;
    if ((quietSince && now - quietSince > 1100) || now - voicedAt > 15000) {
      stop();
      S.vad = null;
      transcribe(chunks);
    }
  };
}

function toWav(chunks, rate) {
  const total = chunks.reduce((n, c) => n + c.length, 0);
  const step = rate / 16000;
  const n = Math.floor(total / step);
  const flat = new Float32Array(total);
  let off = 0;
  for (const c of chunks) { flat.set(c, off); off += c.length; }
  const view = new DataView(new ArrayBuffer(44 + n * 2));
  const str = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };
  str(0, 'RIFF'); view.setUint32(4, 36 + n * 2, true); str(8, 'WAVEfmt '); view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); view.setUint16(22, 1, true); view.setUint32(24, 16000, true); view.setUint32(28, 32000, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true); str(36, 'data'); view.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) {
    const a = Math.floor(i * step), b = Math.min(total, Math.floor((i + 1) * step));
    let s = 0;
    for (let j = a; j < b; j++) s += flat[j];
    const v = Math.max(-1, Math.min(1, s / Math.max(1, b - a)));
    view.setInt16(44 + i * 2, v * 32767, true);
  }
  return view.buffer;
}

async function transcribe(chunks) {
  const gen = S.gen;
  let text = '';
  try {
    const res = await fetch('/api/stt', { method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body: toWav(chunks, actx.sampleRate) });
    text = ((await res.json()).text || '').trim();
  } catch { text = ''; }
  if (gen !== S.gen || !S.listening) return;
  submit(text || '...');
}

function submit(text) {
  if (S.phase !== 'call' || !S.listening) return;
  stopListening();
  setTyping(false);
  caption('me', text === '...' ? '(cisza)' : text);
  S.answers += 1;
  runTurn('/api/say', { id: S.id, text, verdict: S.answers >= S.limit });
}

function setTyping(on) {
  S.typing = on;
  document.body.classList.toggle('typing', on);
  $('btnType').classList.toggle('on', on);
  if (on) {
    document.body.classList.remove('idle');
    setTimeout(() => $('typed').focus(), 60);
  }
}

function elapsed() {
  const s = Math.floor((Date.now() - S.t0) / 1000);
  return `${Math.floor(s / 60)} min ${s % 60} s`;
}

function fillProtocol(stamp, score, reason) {
  $('pPosition').textContent = S.position;
  $('pTime').textContent = elapsed();
  $('pAnswers').textContent = String(S.answers);
  $('pScore').textContent = score;
  $('pScoreOf').textContent = score === '—' ? '' : 'na 10';
  $('pReason').textContent = reason;
  $('pStamp').textContent = stamp;
  $('pStamp').classList.remove('show');
}

async function finishVerdict(end, gen) {
  const v = end.verdict;
  const stamp = STAMPS[v.decision] || 'Bez decyzji';
  const score = v.score === null || v.score === undefined ? '?' : String(v.score);
  fillProtocol(stamp, score, v.reason || 'Uzasadnienie zaginęło w segregatorze.');
  await sleep(500);
  if (gen !== S.gen) return;
  setPhase('ended');
  caption('', '');
  await sleep(700);
  if (gen !== S.gen) return;
  $('pStamp').classList.add('show');
  const lines = [];
  if (v.decision) lines.push(`Decyzja: ${v.decision}.`);
  if (score !== '?') lines.push(`Ocena: ${score} na 10.`);
  if (v.reason) lines.push(`Uzasadnienie: ${v.reason}`);
  if (lines.length) await say(lines.join(' '), gen);
  if (gen !== S.gen) return;
  $('tileHer').classList.add('gone');
}

async function finishHangup(end, gen) {
  await sleep(350);
  if (gen !== S.gen) return;
  $('tileHer').classList.add('gone');
  caption('', '');
  const n = S.answers;
  const word = n === 1 ? 'odpowiedzi' : 'odpowiedziach';
  fillProtocol('Rozmowa przerwana', '—', `Pani Grażyna rozłączyła się po ${n} ${word} kandydata. Uwaga została wpisana do akt.`);
  await sleep(1500);
  if (gen !== S.gen) return;
  setPhase('ended');
  await sleep(700);
  if (gen === S.gen) $('pStamp').classList.add('show');
}

async function join() {
  S.gen += 1;
  S.id = null;
  S.answers = 0;
  S.t0 = Date.now();
  S.position = $('position').value;
  localStorage.gkPosition = S.position;
  setupAudio();
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  const mic = !!micAnalyser && !params.has('type');
  S.sttMode = mic && SR && !params.has('vad') ? 'web' : mic && S.info && S.info.stt ? 'vad' : 'type';
  const voices = (S.info && S.info.voices) || ['zosia'];
  S.voice = voices.includes(S.voicePref) ? S.voicePref : voices[0];
  $('tileHer').classList.remove('live', 'gone', 'speaking');
  $('callTitle').textContent = `Rozmowa kwalifikacyjna · ${S.position}`;
  caption('', '');
  setTyping(false);
  setPhase('call');
  face.video.play().catch(() => { });
  if (!frame) frame = requestAnimationFrame(tick);
  const gen = S.gen;
  await sleep(1300);
  if (gen !== S.gen) return;
  $('tileHer').classList.add('live');
  runTurn('/api/start', { position: S.position, form: S.form });
}

function leave() {
  S.gen += 1;
  stopListening();
  stopVoice();
  setTyping(false);
  caption('', '');
  setPhase('lobby');
  face.video.pause();
}

function wake() {
  document.body.classList.remove('idle');
  clearTimeout(S.idleTimer);
  S.idleTimer = setTimeout(() => { if (S.phase === 'call' && !S.typing) document.body.classList.add('idle'); }, 2600);
}

function init() {
  face.video = $('herSrc');
  face.ctx = $('herCanvas').getContext('2d');
  watchFrames();
  setSkin(S.skin);
  markSeg('formSeg', S.form);
  markSeg('limitSeg', S.limit);
  bindSeg('skinSeg', setSkin);
  bindSeg('formSeg', (v) => { S.form = v; localStorage.gkForm = v; markSeg('formSeg', v); });
  bindSeg('limitSeg', (v) => { S.limit = +v; localStorage.gkLimit = v; markSeg('limitSeg', v); });
  markSeg('voiceSeg', S.voicePref);
  bindSeg('voiceSeg', (v) => { S.voicePref = v; localStorage.gkVoice = v; markSeg('voiceSeg', v); });
  $('shuffle').addEventListener('click', () => {
    const sel = $('position');
    sel.selectedIndex = Math.floor(Math.random() * sel.options.length);
  });
  $('join').addEventListener('click', join);
  $('again').addEventListener('click', join);
  $('toLobby').addEventListener('click', leave);
  $('btnLeave').addEventListener('click', leave);
  $('btnMic').addEventListener('click', () => {
    S.muted = !S.muted;
    $('btnMic').classList.toggle('off', S.muted);
    if (S.listening) { stopListening(); listen(); }
  });
  $('btnType').addEventListener('click', () => setTyping(!S.typing));
  $('btnCap').classList.add('on');
  $('btnCap').addEventListener('click', () => {
    const off = document.body.classList.toggle('nocap');
    $('btnCap').classList.toggle('on', !off);
  });
  $('typebox').addEventListener('submit', (e) => {
    e.preventDefault();
    const text = $('typed').value.trim();
    if (!text || !S.listening) return;
    $('typed').value = '';
    submit(text);
  });
  document.addEventListener('keydown', (e) => {
    if (e.target.matches('input, select, textarea')) return;
    if (['1', '2', '3'].includes(e.key)) setSkin('abc'[+e.key - 1]);
  });
  document.addEventListener('mousemove', wake);
  document.addEventListener('keydown', wake);
  loadInfo();
  openCamera();
}

init();
