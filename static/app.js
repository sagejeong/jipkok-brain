// 집콕두뇌 화면 로직
// 흐름: 1 물건 준비 → 2 훈련 고르기 → 3 하는 중 → 4 결과(→ 다음 문제 … → 끝)
// 카메라는 브라우저에서 켜고 640px 사진을 서버(/api/frame)로 계속 보냄. 영상은 30fps, 박스는 부드럽게 따라감.
const CAP_W = 640;
const INFLIGHT = 2;        // 서버가 하나 처리하는 동안 다음 사진을 미리 보내 대기 시간 줄임
const FOLLOW_SEC = 0.09;   // 박스가 새 위치를 따라가는 속도
const RING = 364.4;        // 타이머 원 둘레 (r=58)
const $ = (id) => document.getElementById(id);
const app = $('app'), video = $('video'), overlay = $('overlay'), ctx = overlay.getContext('2d');

let cfg = { objects: [], active: [] }, last = null, screen = 'setup', mode = null, modeSeq = 0;
let mirror = true, sync = false, voice = true, devices = [], devIdx = -1, curStream = null;
let seqSent = 0, seqShown = 0, lastSpoken = '', lastResultKey = '';
// 일시정지(스페이스바): 화면을 멈춰서 캡처·설명할 수 있게. 멈춘 시간만큼 게임 시계도 멈춤
let paused = false, pausedAt = 0, pausedTotal = 0;
const gameTime = () => (performance.now() - pausedTotal) / 1000;
function setPause(on) {
  if (on === paused) return;
  paused = on;
  if (on) { pausedAt = performance.now(); video.pause(); if ('speechSynthesis' in window) speechSynthesis.pause(); }
  else { pausedTotal += performance.now() - pausedAt; video.play(); if ('speechSynthesis' in window) speechSynthesis.resume(); }
  $('paused').hidden = !on;
  post('/api/pause', { on });
}
document.addEventListener('keyup', (e) => { if (e.code === 'Space') e.preventDefault(); });
document.addEventListener('keydown', (e) => {
  if (e.code === 'Space' && !e.target.closest('input, textarea')) { e.preventDefault(); setPause(!paused); }
});
const tracks = new Map();
const snap = document.createElement('canvas'), sctx = snap.getContext('2d');
let snapOk = false;
const isPhone = /Android|iPhone|iPad/i.test(navigator.userAgent);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
// 탭마다 고유 번호 → 서버가 사용자별로 게임을 따로 관리 (여러 명·여러 탭이 섞이지 않게)
const SID = (() => {
  try {
    let v = sessionStorage.getItem('jk_sid');
    if (!v) { v = (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2) + Date.now()); sessionStorage.setItem('jk_sid', v); }
    return v;
  } catch (e) { return String(Math.random()).slice(2) + Date.now(); }
})();
const api = (url, opt = {}) => fetch(url, { ...opt, headers: { ...(opt.headers || {}), 'X-Sid': SID } });
const post = (url, body) => api(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
const ko = (en) => (cfg.objects.find((o) => o.en === en) || {}).ko || en;
const iyeyo = (w) => w + josa(w, '이에요', '예요');
function josa(w, a = '을', b = '를') {
  const c = (w || '').charCodeAt(w.length - 1);
  return c >= 0xAC00 && c <= 0xD7A3 && (c - 0xAC00) % 28 ? a : b;
}

// ---------- 소리 ----------
let actx = null;
function beep(ok) {
  try {
    actx = actx || new (window.AudioContext || window.webkitAudioContext)();
    (ok ? [660, 880] : [330, 247]).forEach((f, i) => {
      const o = actx.createOscillator(), g = actx.createGain();
      o.frequency.value = f; o.connect(g); g.connect(actx.destination);
      const t = actx.currentTime + i * 0.14;
      g.gain.setValueAtTime(0.16, t); g.gain.exponentialRampToValueAtTime(0.001, t + 0.13);
      o.start(t); o.stop(t + 0.14);
    });
  } catch (e) {}
}
function speak(text) {   // 소리 안내: 화면 문장을 읽어 줌 (어르신용)
  if (!voice || !text || text === lastSpoken || !('speechSynthesis' in window)) return;
  lastSpoken = text;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = 'ko-KR'; u.rate = 0.95;
  speechSynthesis.speak(u);
}
$('voiceBtn').onclick = () => {
  voice = !voice;
  $('voiceBtn').textContent = voice ? '소리 안내 켜짐' : '소리 안내 꺼짐';
  if (!voice && 'speechSynthesis' in window) speechSynthesis.cancel();
};

// ---------- 화면 전환 ----------
function show(s) {
  if (screen === s) return;
  screen = s;
  app.dataset.screen = s;
  $('crumb').textContent = s === 'play' || s === 'result' ? (mode === 'order' ? '순서 기억하기' : '빠르게 집기') : '';
  $('stopBtn').hidden = s !== 'play';
  $('dashLink').hidden = s === 'play';
  if (s === 'setup') { lastSpoken = ''; renderSetup(); }
  if (s === 'choose') speak('어떤 훈련을 할까요?');
}
async function startMode(m) {
  mode = m; modeSeq = seqSent; lastResultKey = '';
  await post('/api/start', { mode: m });
  show('play');
  beep(true);
}
async function stopMode(to = 'choose') {
  mode = null; modeSeq = seqSent;
  await post('/api/start', { mode: 'stop' });
  show(to);
}
$('nextBtn').onclick = () => show('choose');
$('backBtn').onclick = () => show('setup');
document.querySelectorAll('.option').forEach((b) => { b.onclick = () => startMode(b.dataset.mode); });
$('stopBtn').onclick = () => stopMode('choose');

// ---------- 물건 고르기 창 ----------
async function loadConfig() {
  cfg = await (await api('/api/config')).json();
  $('model').textContent = `AI: ${cfg.model}`;
  renderChips();
  renderSetup();
}
function renderChips() {
  const box = $('objlist');
  box.innerHTML = '';
  cfg.objects.forEach((o) => {
    const on = cfg.active.includes(o.en);
    const b = document.createElement('button');
    b.className = 'chip' + (on ? ' on' : '');
    b.textContent = o.ko;
    b.setAttribute('aria-pressed', on);
    b.onclick = async () => {
      const set = new Set(cfg.active);
      set.has(o.en) ? set.delete(o.en) : set.add(o.en);
      const order = cfg.objects.map((x) => x.en).filter((x) => set.has(x));
      cfg.active = (await (await post('/api/active', { active: order })).json()).active;
      tracks.clear();
      renderChips(); renderSetup();
    };
    box.appendChild(b);
  });
  $('objcount').textContent = `${cfg.active.length}개 골랐어요`;
}
$('objBtn').onclick = () => $('objDlg').showModal();
$('objDone').onclick = () => $('objDlg').close();

// ---------- 1 준비: 물건이 보이는지 ----------
function renderSetup() {
  if (screen !== 'setup') return;
  const seen = new Set(last ? last.dets.map((d) => d.name) : []);
  const ul = $('checks');
  ul.innerHTML = '';
  const missing = [];
  cfg.active.forEach((en) => {
    const ok = seen.has(en);
    if (!ok) missing.push(ko(en));
    const li = document.createElement('li');
    li.className = ok ? 'ok' : '';
    li.innerHTML = `<span class="ic"></span><span>${ko(en)}</span><span class="st">${ok ? '찾았어요' : '찾는 중'}</span>`;
    ul.appendChild(li);
  });
  const hint = $('hint');
  if (!last) { hint.textContent = ''; return; }
  if (missing.length) {
    const w = missing[0];
    hint.className = 'hint';
    hint.textContent = `${w}${josa(w, '이', '가')} 아직 안 보여요. 카메라 쪽으로 조금 옮겨 주세요.`;
  } else {
    hint.className = 'hint ok';
    hint.textContent = '모두 보여요. 다음을 눌러 주세요.';
  }
  speak(missing.length ? '책상 위에 물건을 올려 주세요' : '모두 보여요. 다음을 눌러 주세요');
}

// ---------- 카메라 ----------
async function startCamera(deviceId) {
  try {
    if (curStream) curStream.getTracks().forEach((t) => t.stop());
    const v = { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } };
    if (deviceId) v.deviceId = { exact: deviceId };
    else if (isPhone) v.facingMode = { ideal: 'environment' };
    curStream = await navigator.mediaDevices.getUserMedia({ video: v, audio: false });
    video.srcObject = curStream;
    await video.play();
    const st = curStream.getVideoTracks()[0].getSettings();
    setMirror(st.facingMode ? st.facingMode !== 'environment' : !isPhone);
    devices = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
    devIdx = Math.max(0, devices.findIndex((d) => d.deviceId === st.deviceId));
    $('camBtn').hidden = devices.length < 2;
    $('live').textContent = '카메라 켜짐';
    $('live').classList.add('on');
  } catch (e) {
    $('live').classList.remove('on');
    $('live').textContent = '카메라를 켤 수 없어요: ' + e.message +
      (location.protocol !== 'https:' && location.hostname !== 'localhost' ? ' (휴대폰은 https 주소가 필요해요)' : '');
  }
}
function setMirror(on) { mirror = on; video.style.transform = on ? 'scaleX(-1)' : 'none'; $('mirBtn').textContent = on ? '거울 모드 켜짐' : '거울 모드 꺼짐'; }
function setSync(on) { sync = on; $('syncBtn').textContent = on ? 'AI 화면 맞춤 켜짐' : 'AI 화면 맞춤 꺼짐'; }
$('mirBtn').onclick = () => setMirror(!mirror);
$('syncBtn').onclick = () => setSync(!sync);
$('camBtn').onclick = () => { if (devices.length > 1) startCamera(devices[(devIdx + 1) % devices.length].deviceId); };
$('gearBtn').onclick = () => { const p = $('pop'); p.hidden = !p.hidden; $('gearBtn').setAttribute('aria-expanded', String(!p.hidden)); };
document.addEventListener('click', (e) => {
  if (!$('pop').hidden && !e.target.closest('#pop') && !e.target.closest('#gearBtn')) { $('pop').hidden = true; $('gearBtn').setAttribute('aria-expanded', 'false'); }
});

// ---------- 서버로 사진 보내기 ----------
async function worker(id) {
  const cap = document.createElement('canvas'), cctx = cap.getContext('2d');
  await sleep(id * 60);
  while (true) {
    if (paused || video.readyState < 2 || !video.videoWidth) { await sleep(150); continue; }
    cap.width = CAP_W;
    cap.height = Math.round(video.videoHeight * CAP_W / video.videoWidth);
    cctx.drawImage(video, 0, 0, cap.width, cap.height);
    const blob = await new Promise((r) => cap.toBlob(r, 'image/jpeg', 0.8));
    const seq = ++seqSent;
    const fd = new FormData();
    fd.append('frame', blob, 'f.jpg');
    fd.append('t', gameTime().toFixed(3));
    fd.append('mirror', mirror ? '1' : '0');
    try {
      const res = await (await api('/api/frame', { method: 'POST', body: fd })).json();
      if (seq > seqShown && !paused) {
        seqShown = seq; res.seq = seq;
        if (sync) { snap.width = cap.width; snap.height = cap.height; sctx.drawImage(cap, 0, 0); snapOk = true; }
        apply(res);
      }
    } catch (e) {
      $('live').classList.remove('on');
      $('live').textContent = '서버 연결이 끊겼어요';
      await sleep(1000);
    }
  }
}

function apply(r) {
  last = r;
  const d = r.detail || {};   // 카메라 설정 안에 AI 처리 시간 (발표 자료용)
  $('speed').textContent = `AI 처리 평균 ${r.ms_avg} ms` + (d.dino != null ? ` (DINO ${d.dino} / SAM ${d.sam != null ? d.sam : '-'})` : '');
  const now = performance.now(), seen = new Set();
  r.dets.forEach((d) => {
    seen.add(d.name);
    let tr = tracks.get(d.name);
    if (!tr) { tr = { cur: d.box.slice() }; tracks.set(d.name, tr); }
    tr.tgt = d.box; tr.ko = d.ko; tr.seen = now;
    if (d.m && d.m !== tr.mSrc) {
      tr.mSrc = d.m;
      const im = new Image();
      im.onload = () => { tr.mask = im; };
      im.src = 'data:image/png;base64,' + d.m;
    }
  });
  tracks.forEach((tr, k) => { tr.gone = seen.has(k) ? 0 : (tr.gone || now); });
  const g = r.game || {};
  if (r.seq > modeSeq) {
    if (g.mode && (g.phase === 'result' || g.phase === 'done')) show('result');
    else if (g.mode) show('play');
  }
  if (screen === 'setup') renderSetup();
  if (screen === 'play') renderPlay(g);
  if (screen === 'result') renderResult(g);
}

// ---------- 그리기 ----------
let prevT = performance.now();
function rr(x, y, w, h, r) {
  ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}
function draw(now) {
  const dt = Math.min(0.1, (now - prevT) / 1000); prevT = now;
  const W = overlay.clientWidth, H = overlay.clientHeight, dpr = window.devicePixelRatio || 1;
  if (overlay.width !== Math.round(W * dpr) || overlay.height !== Math.round(H * dpr)) { overlay.width = Math.round(W * dpr); overlay.height = Math.round(H * dpr); }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  if (last && last.w && video.videoWidth && W > 10) {
    const vr = video.videoWidth / video.videoHeight, br = W / H;
    let dw = W, dh = H, ox = 0, oy = 0;
    if (vr > br) { dh = W / vr; oy = (H - dh) / 2; } else { dw = H * vr; ox = (W - dw) / 2; }
    const s = dw / last.w;
    const mx = (x) => (mirror ? ox + dw - x * s : ox + x * s);
    if (sync && snapOk) {
      ctx.save();
      if (mirror) { ctx.translate(ox + dw, oy); ctx.scale(-1, 1); ctx.drawImage(snap, 0, 0, dw, dh); } else ctx.drawImage(snap, ox, oy, dw, dh);
      ctx.restore();
    }
    const g = last.game || {};
    const targets = (g.targets || []).map((t) => t.en);
    const goTarget = g.mode === 'grab' && g.phase === 'go' ? targets[0] : null;
    const k = 1 - Math.exp(-dt / FOLLOW_SEC);
    const order = [];
    tracks.forEach((tr, name) => {
      const fade = tr.gone ? 1 - (now - tr.gone) / 250 : 1;
      if (fade <= 0) { tracks.delete(name); return; }
      for (let i = 0; i < 4; i++) tr.cur[i] += (tr.tgt[i] - tr.cur[i]) * (sync ? 1 : k);
      const [x1, y1, x2, y2] = tr.cur;
      const X = Math.min(mx(x1), mx(x2)), Y = oy + y1 * s, BW = (x2 - x1) * s, BH = (y2 - y1) * s;
      const hl = name === goTarget, col = hl ? '#FFD23F' : '#FFFFFF';
      ctx.globalAlpha = fade;
      if (tr.mask) {   // 마스크는 흰색(목표는 노랑)으로 은은하게
        ctx.save(); ctx.globalAlpha = (hl ? 0.45 : 0.22) * fade;
        if (hl) { ctx.filter = 'sepia(1) saturate(6) hue-rotate(5deg) brightness(1.1)'; }
        if (mirror) { ctx.translate(X + BW, Y); ctx.scale(-1, 1); ctx.drawImage(tr.mask, 0, 0, BW, BH); } else ctx.drawImage(tr.mask, X, Y, BW, BH);
        ctx.restore();
      }
      ctx.lineWidth = hl ? 5 : 2.5; ctx.strokeStyle = col;
      rr(X, Y, BW, BH, 14); ctx.stroke();
      ctx.font = '700 19px "Noto Sans KR", sans-serif';
      const tw = ctx.measureText(tr.ko).width + 28, ly = Math.max(oy + 6, Y - 42);
      ctx.fillStyle = col; rr(X, ly, tw, 34, 17); ctx.fill();
      ctx.fillStyle = '#151515'; ctx.fillText(tr.ko, X + 14, ly + 24);
      ctx.globalAlpha = 1;
      if (targets.includes(name)) order.push({ X: X + BW / 2, Y: Y + BH });
    });
    if (g.mode === 'order' && g.phase === 'place') {   // 놓는 중: 왼쪽부터 번호
      order.sort((a, b) => a.X - b.X).forEach((v, i) => {
        const y = Math.min(v.Y + 32, oy + dh - 24);
        ctx.beginPath(); ctx.arc(v.X, y, 20, 0, Math.PI * 2); ctx.fillStyle = '#151515'; ctx.fill();
        ctx.fillStyle = '#fff'; ctx.font = '900 22px "Noto Sans KR", sans-serif'; ctx.textAlign = 'center';
        ctx.fillText(String(i + 1), v.X, y + 8); ctx.textAlign = 'left';
      });
    }
  }
  requestAnimationFrame(draw);
}

// ---------- 3 하는 중 ----------
function dotsHTML(done, total, label) {
  let h = '';
  for (let i = 0; i < total; i++) h += `<i class="${i < done ? 'on' : ''}"></i>`;
  return h + `<span>${label}</span>`;
}
function setTimer(sec, frac, unit = '초', warn = false) {
  const t = $('timer');
  if (sec == null) { t.hidden = true; return; }
  t.hidden = false;
  $('tnum').textContent = sec;
  $('tunit').textContent = unit;
  const arc = $('arc');
  arc.style.strokeDashoffset = String(RING * (1 - Math.max(0, Math.min(1, frac))));
  arc.classList.toggle('warn', warn);
}
function renderPlay(g) {
  const names = (g.targets || []).map((t) => t.ko);
  const total = g.rounds || 5, cur = Math.min(total, (g.score ? g.score.round : 0) + 1);
  let tone = 'white', tag = '', say = '', small = false;
  if (g.mode === 'order') {
    if (g.phase === 'show') {
      tag = '잘 보고 외우세요'; say = names.join('   →   ');
      const rem = g.remain || 0; setTimer(Math.ceil(rem), rem / (g.show_total || 9));
    } else if (g.phase === 'place') {
      // 손을 떼고 물건이 멈춰 있으면 '확인 중', 아니면 천천히 놓으면 됨. 원은 남은 시간
      small = true;
      if (g.hold > 0.05) {
        // 다 놓고 멈춤 → 초록 띠 + 3, 2, 1 카운트다운 뒤에 채점 (갑자기 넘어가지 않게)
        const hs = cfg.hold || 3, rem = hs * (1 - g.hold);
        tone = 'ok'; tag = '확인할게요'; say = '좋아요, 손을 떼고 잠깐만 기다려 주세요';
        setTimer(Math.max(1, Math.ceil(rem)), 1 - g.hold, '확인');
      } else {
        tag = '천천히 놓아 주세요'; say = '기억한 순서대로 왼쪽부터 놓아 주세요';
        const left = g.place_left != null ? g.place_left : 60, tot = g.place_total || 60;
        setTimer(Math.ceil(left), left / tot, '초', left < 10);
      }
    } else { tag = '잠깐만요'; say = g.msg || '물건을 확인하고 있어요'; small = true; setTimer(null); }
  } else if (g.mode === 'grab') {
    const n = names[0] || '';
    if (g.phase === 'go') {
      tone = 'now'; tag = '지금!'; say = `${n}${josa(n)} 들어 올리세요`;
      const left = Math.max(0, g.limit - (g.elapsed || 0));
      setTimer(Math.ceil(left), left / g.limit, '초', left / g.limit < 0.3);
    } else { tag = '준비'; say = '물건에서 손을 떼 주세요'; small = true; setTimer(null); }
  }
  $('bar').dataset.tone = tone;
  $('tag').textContent = tag;
  const sayEl = $('say'); sayEl.textContent = say; sayEl.className = 'say' + (small ? ' small' : '');
  $('dots').innerHTML = dotsHTML(cur, total, `${cur}번째 / ${total}`);
  speak(tag === '잘 보고 외우세요' ? say.replace(/→/g, ',') : say);
}

// ---------- 4 결과 · 끝 ----------
function renderResult(g) {
  const r = g.result || {}, total = g.rounds || 5, done = g.score ? g.score.round : 0;
  const mark = $('mark'), big = $('rbig'), sub = $('rsub');
  let markCls, bigT, subT, mainT, subBtn;
  if (g.phase === 'done') {
    markCls = 'done'; bigT = '오늘 훈련 끝!'; subT = `${g.score.round}번 중 ${g.score.correct}번 맞았어요. 수고하셨어요.`;
    mainT = '한 번 더 하기'; subBtn = '처음으로';
  } else {
    markCls = r.correct ? 'ok' : 'no';
    if (r.correct) {
      bigT = '맞았어요';
      if (g.mode === 'grab') {
        subT = `${r.rt.toFixed(1)}초 걸렸어요`;
        if (r.prev_rt) { const d = r.prev_rt - r.rt; subT += Math.abs(d) < 0.05 ? ' · 지난번과 같아요' : d > 0 ? ` · 지난번보다 ${d.toFixed(1)}초 빨라요` : ''; }
      } else subT = '순서를 정확히 기억했어요';
    } else if (r.how === 'wrong') { bigT = '다른 물건이에요'; subT = `${r.picked}${josa(r.picked)} 집었어요. 정답은 ${iyeyo((g.targets[0] || {}).ko || '')}`; }
    else if (r.how === 'timeout' || r.timeout) { bigT = '시간이 다 됐어요'; subT = g.mode === 'order' ? '정답: ' + g.targets.map((t) => t.ko).join(' → ') : `정답은 ${iyeyo((g.targets[0] || {}).ko || '')}`; }
    else { bigT = '아쉬워요'; subT = '정답: ' + g.targets.map((t) => t.ko).join(' → '); }
    mainT = ''; subBtn = '';
  }
  // 문제 사이에는 버튼 없이 로딩 바만: 끝나면 저절로 다음 문제로
  const auto = g.phase !== 'done';
  $('auto').hidden = !auto; $('ractions').hidden = auto;
  if (auto) {
    const tot = g.total || 3.5, left = g.left != null ? g.left : tot;
    $('autoFill').style.width = `${Math.round((1 - left / tot) * 100)}%`;
    $('autoText').textContent = done >= total ? `잠시 후 오늘 결과를 보여 드려요` : `${Math.max(1, Math.ceil(left))}초 뒤 다음 문제로 넘어가요`;
  }
  if (!mark.classList.contains(markCls)) { mark.className = 'mark'; void mark.offsetWidth; mark.classList.add(markCls); }
  big.textContent = bigT; sub.textContent = subT;
  $('rdots').innerHTML = dotsHTML(done, total, g.phase === 'done' ? '' : `오늘 ${total}번 중 ${done}번째`);
  $('rMain').textContent = mainT; $('rSub').textContent = subBtn;
  const key = `${g.mode}-${done}-${g.phase}`;
  if (key !== lastResultKey) {
    lastResultKey = key;
    if (g.phase !== 'done') beep(!!r.correct);
    lastSpoken = ''; speak(`${bigT}. ${subT}`);
  }
}
$('rMain').onclick = async () => {
  const g = (last && last.game) || {};
  if (g.phase === 'done') { await startMode(mode || g.mode); return; }
  await post('/api/next');
};
$('rSub').onclick = () => stopMode('choose');
$('skipBtn').onclick = () => post('/api/next');
$('quitBtn').onclick = () => stopMode('choose');

(async () => {
  await post('/api/pause', { on: false });
  await post('/api/start', { mode: 'stop' });
  await loadConfig();
  await startCamera();
  requestAnimationFrame(draw);
  for (let i = 0; i < INFLIGHT; i++) worker(i);
})();
