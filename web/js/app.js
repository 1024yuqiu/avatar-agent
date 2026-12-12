// 演示台：形象区 / 问答区 / 成绩单 / 状态与日志区。
//
// 一问的编排（前端编排，后端影子状态机裁决每次切换）：
//   开麦说话（浏览器 VAD）或上传录音 / 预置语音 → user_speech_start（聆听）→ vad_end（思考）
//   → asr_transcribe（SenseVoice 本地 CPU）→ 转写上字幕 → kb_answer（流式，文档问答 / 数据库问答同一路由）
//   → 每到一句立刻送 tts_synthesize（云端流式，最多 2 句并行）→ 首句音频到齐后投递 tts_first_chunk，
//     按状态机给的生效时刻同时「切说话 + 起播」→ 逐句顺序播放 → 播完 playback_end（待机）。
//   拒答 → refusal（兜底）→ 播兜底话术；识别为空 → asr_empty（兜底「没听清」）；链路出错 → pipeline_error。
// 打断（按钮或 Esc）：停播、清空待播队列、中止在途请求，投递 interrupt 回聆听。
// 音画对齐打点写在 window.__voiceLog（scripts/voice_ui_probe.py 读取），阈值读状态机 alignment.max_av_offset_ms。

const FALLBACK_STATES = [
  ["idle", "待机"], ["listening", "聆听"], ["thinking", "思考"], ["speaking", "说话"], ["fallback", "兜底"],
].map(([state, label]) => ({ state, label, clips: [], degrade_image: null }));

const $ = (id) => document.getElementById(id);
const els = {
  stage: $("stage"), video: $("avatar-video"), img: $("avatar-img"), tag: $("state-tag"),
  note: $("media-note"), buttons: $("state-buttons"), stateNow: $("state-now"), log: $("log"),
  form: $("ask-form"), input: $("ask-input"), mic: $("mic-btn"), toast: $("toast"),
  answer: $("answer-text"), source: $("answer-source"), examples: $("examples"), dbExamples: $("db-examples"),
  answerTag: $("answer-tag"), sourceTag: $("source-tag"), timing: $("timing-note"),
  asrText: $("asr-text"), asrTag: $("asr-tag"), file: $("audio-file"), preset: $("preset-select"),
  presetBtn: $("preset-btn"), interrupt: $("interrupt-btn"), micNote: $("mic-note"), badge: $("engine-badge"),
  scoreList: $("score-list"), scoreMeta: $("score-meta"), scoreTag: $("score-tag"),
};

let states = FALLBACK_STATES;
let crossfadeMs = 200;
let current = null;
let lastSpeakingClip = null;
let voiceCfg = { vad: { speech_start_min_ms: 200, end_silence_ms: 700, min_speech_ms: 400 },
  alignment: { max_av_offset_ms: 150 }, fallback_say: {}, presets: [], engines: {} };

// 每一轮问答的运行时：序号变了就说明被打断或换了新问题，旧流程自行收场
let flowSeq = 0;
let flowTimers = [];
let flowAborts = [];
let flowSources = [];

window.__voiceLog = [];
function vlog(kind, data) { window.__voiceLog.push({ t: performance.now(), kind, ...data }); }

function log(text) {
  const li = document.createElement("li");
  const t = document.createElement("span");
  t.className = "t";
  t.textContent = new Date().toLocaleTimeString("zh-CN", { hour12: false });
  li.append(t, document.createTextNode(text));
  els.log.append(li);
  els.log.scrollTop = els.log.scrollHeight;
}

// ------------------------------------------------------------------ 形象播放

function placeholderSvg(label) {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">` +
    `<rect width="512" height="512" fill="#dfe6f3"/><circle cx="256" cy="200" r="90" fill="#aebbd6"/>` +
    `<path d="M96 480c0-100 70-160 160-160s160 60 160 160z" fill="#aebbd6"/>` +
    `<text x="256" y="500" text-anchor="middle" font-size="28" fill="#4b5675" font-family="sans-serif">${label} · 占位图</text></svg>`;
  return "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
}

function showImage(src, note) {
  els.video.pause();
  els.video.removeAttribute("src");
  els.video.hidden = true;
  els.img.onerror = () => { els.img.onerror = null; els.img.src = placeholderSvg(current ? current.label : "形象"); };
  els.img.src = src;
  els.img.hidden = false;
  els.img.classList.add("breathing");
  els.note.textContent = note;
}

function showImageFallback(st, reason) {
  const d = st.degrade_image;
  if (d && d.available) showImage(d.url, `${reason}，已用「${st.label}」降级静态图`);
  else showImage(placeholderSvg(st.label), `${reason}，降级图也未生成，已用统一占位图`);
}

function pickClip(st) {
  const ok = st.clips.filter((c) => c.available);
  if (!ok.length) return null;
  if (st.state === "speaking" && ok.length > 1) {
    const others = ok.filter((c) => c.clip_id !== lastSpeakingClip); // 相邻两问不重复
    const clip = others[Math.floor(Math.random() * others.length)];
    lastSpeakingClip = clip.clip_id;
    return clip;
  }
  return ok[0];
}

function renderAvatar(st) {
  const clip = pickClip(st);
  if (!clip) { showImageFallback(st, "状态视频未生成"); return; }
  els.img.hidden = true;
  els.img.classList.remove("breathing");
  els.video.hidden = false;
  els.video.onerror = () => { els.video.onerror = null; showImageFallback(st, "状态视频加载失败"); };
  els.video.src = clip.url;
  els.video.play().catch(() => {});
  els.note.textContent = `播放片段 ${clip.clip_id}`;
}

// 切状态：新片段立即换上并淡入（不等旧片段淡出），这样「切说话」与「起播」能放在同一时刻
function setState(name, source) {
  const st = states.find((s) => s.state === name);
  if (!st || (current && current.state === name)) return null;
  const from = current;
  current = st;
  els.stage.dataset.state = name;
  els.tag.textContent = st.label;
  els.stateNow.textContent = `${st.label}（${name}）`;
  els.stateNow.dataset.state = name;
  for (const b of els.buttons.children) b.classList.toggle("active", b.dataset.state === name);
  const media = [els.video, els.img];
  if (from) {
    media.forEach((m) => { m.style.transition = "none"; m.classList.add("fading"); });
    void els.stage.offsetWidth; // 强制回流，让下一帧的淡入生效
    media.forEach((m) => { m.style.transition = ""; });
  }
  renderAvatar(st);
  requestAnimationFrame(() => media.forEach((m) => m.classList.remove("fading")));
  const at = performance.now();
  vlog("state", { from: from ? from.state : null, to: name, source });
  log(`状态切换：${from ? from.label : "—"} → ${st.label}（${source}）`);
  return at;
}

// ------------------------------------------------------------------ 后端调用

function clearFlow() {
  flowTimers.forEach(clearTimeout);
  flowTimers = [];
  flowAborts.forEach((c) => { try { c.abort(); } catch (_) { /* 已结束 */ } });
  flowAborts = [];
  flowSources.forEach((s) => { try { s.onended = null; s.stop(); } catch (_) { /* 未开始或已结束 */ } });
  flowSources = [];
  flowMedia.forEach((a) => { try { a.pause(); a.removeAttribute("src"); a.load(); } catch (_) { /* 已释放 */ } });
  flowMedia = [];
  flowSeq += 1;
}

const sleep = (ms) => new Promise((r) => { flowTimers.push(setTimeout(r, Math.max(0, ms))); });

async function postJson(name, body, withAbort = true) {
  const ctrl = new AbortController();
  if (withAbort) flowAborts.push(ctrl);
  return fetch(`/api/${name}`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: ctrl.signal,
  });
}

// 链路事件交给后端影子状态机裁决；deferred 时按生效时刻顺延切换。返回 {delayMs, outcome, switchAt}
async function dispatch(event, target, { applyNow = true } = {}) {
  const resp = await postJson("avatar_set_state", { target_state: target, reason_event: event }, false);
  const env = await resp.json();
  if (!env.ok) { log(`状态机拒收 ${event}：${env.error.message}`); return { delayMs: 0, outcome: "error" }; }
  const d = env.data;
  let delayMs = 0;
  if (d.outcome === "deferred") {
    delayMs = Math.max(0, d.effective_at_ms - d.server_time_ms);
    if (applyNow) {
      const seq = flowSeq;
      flowTimers.push(setTimeout(() => { if (seq === flowSeq) setState(target, `${event}（顺延 ${delayMs}ms）`); }, delayMs));
    }
  } else if (applyNow && d.current_state !== (current && current.state)) {
    setState(d.current_state, `${event} → ${d.outcome}`);
  }
  log(`事件 ${event}：${d.outcome}${d.transition_id ? " " + d.transition_id : ""}`);
  return { delayMs, outcome: d.outcome, state: d.current_state, effects: d.effects };
}

async function* ndjson(resp) {
  const reader = resp.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, i).trim();
      buf = buf.slice(i + 1);
      if (line) yield JSON.parse(line);
    }
  }
  if (buf.trim()) yield JSON.parse(buf);
}

function setTag(el, text, cls) {
  el.textContent = text;
  el.className = "tag-placeholder" + (cls ? " " + cls : "");
}

function renderSources(sources, dataSource) {
  els.source.replaceChildren();
  if (dataSource && dataSource.kind === "database") {
    setTag(els.sourceTag, "示例库 · 虚构数据", "db");
    for (const s of sources) {
      const div = document.createElement("div");
      div.className = "source-db";
      const flag = document.createElement("span");
      flag.className = "demo-flag";
      flag.textContent = "示例库";
      div.append(flag, document.createTextNode(`${s.doc_title} · 来源表 ${s.chunk_id.split(":").pop()}`
        + ` · ${dataSource.engine_label} 只读查询 · 模板 ${dataSource.template_id} · 数据均为虚构`));
      els.source.append(div);
    }
    return;
  }
  const stub = sources.some((s) => String(s.doc_name).startsWith("（占位）"));
  setTag(els.sourceTag, stub ? "文档问答占位" : "合成文档 · 虚构", stub ? "" : "db");
  for (const s of sources.slice(0, 3)) {
    const det = document.createElement("details");
    const sum = document.createElement("summary");
    sum.textContent = `${s.doc_name} · ${s.section || ""} · 相似度 ${Number(s.score).toFixed(2)}`;
    const pre = document.createElement("div");
    pre.className = "muted-text";
    pre.textContent = s.snippet;
    det.append(sum, pre);
    els.source.append(det);
  }
  if (!sources.length) els.source.textContent = "出处：—";
}

// ------------------------------------------------------------------ 音频：解码与播放

let audioCtx = null;
function ensureAudio() {
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
  return audioCtx;
}

function b64ToBytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

// 合成一句：返回 {buffer, firstChunkMs, readyMs, chars, provider}；所有分片到齐后整体解码
async function synthSentence(text, index, seq) {
  const t = performance.now();
  const resp = await postJson("tts_synthesize", { text, sentence_index: index }, seq !== null);
  if (!resp.ok) throw new Error(`TTS HTTP ${resp.status}`);
  const parts = [];
  let firstChunkMs = null;
  let done = null;
  for await (const ev of ndjson(resp)) {
    if (seq !== null && seq !== flowSeq) throw new Error("aborted");
    if (ev.type === "audio") {
      if (firstChunkMs === null) firstChunkMs = performance.now() - t;
      parts.push(b64ToBytes(ev.audio_b64));
    } else if (ev.type === "done") done = ev;
    else if (ev.type === "error") throw new Error(ev.error.message);
  }
  if (!parts.length) throw new Error("TTS 没有返回音频");
  const total = parts.reduce((n, p) => n + p.length, 0);
  const bytes = new Uint8Array(total);
  let off = 0;
  for (const p of parts) { bytes.set(p, off); off += p.length; }
  let buffer;
  try {
    buffer = await ensureAudio().decodeAudioData(bytes.buffer);
  } catch (err) {
    throw new Error(`音频解码失败：${err.message || err}`);
  }
  return { buffer, firstChunkMs, readyMs: performance.now() - t, chars: text.length, provider: done && done.provider,
    stub: !!(done && done.is_stub) };
}

function playBuffer(buffer, seq) {
  return new Promise((resolve) => {
    if (seq !== flowSeq) { resolve(false); return; }
    const ctx = ensureAudio();
    const src = ctx.createBufferSource();
    src.buffer = buffer;
    src.connect(ctx.destination);
    src.onended = () => { flowSources = flowSources.filter((s) => s !== src); resolve(true); };
    flowSources.push(src);
    src.start();
  });
}

// ------------------------------------------------------------------ 流式播放（MSE）：首个 MP3 分片到手就能起播

const MSE_OK = typeof MediaSource !== "undefined" && MediaSource.isTypeSupported("audio/mpeg");
let flowMedia = [];

// 一句的流式合成：分片边到边记进 job.chunks，播放端按顺序取
function streamSentence(text, index, seq, job) {
  const wake = () => wakeAll(job);
  const t = performance.now();
  (async () => {
    const resp = await postJson("tts_synthesize", { text, sentence_index: index });
    if (!resp.ok) throw new Error(`TTS HTTP ${resp.status}`);
    for await (const ev of ndjson(resp)) {
      if (seq !== flowSeq) throw new Error("aborted");
      if (ev.type === "audio") {
        if (job.firstChunkMs === null) job.firstChunkMs = performance.now() - t;
        const b = b64ToBytes(ev.audio_b64);
        job.chunks.push(b);
        job.bytes += b.length;
        wake();
      } else if (ev.type === "error") throw new Error(ev.error.message);
    }
    if (!job.chunks.length) throw new Error("TTS 没有返回音频");
  })().then(() => { job.done = true; wake(); }, (e) => { job.error = e; job.done = true; wake(); });
  return job;
}

// 简单的「等通知」：多个等待方各自登记，通知时全部唤醒；带超时兜底轮询
function waitWake(obj, ms) {
  return new Promise((r) => { (obj.waiters ||= []).push(r); setTimeout(r, ms); });
}
function wakeAll(obj) {
  const ws = obj.waiters || [];
  obj.waiters = [];
  ws.forEach((r) => r());
}

async function playAnswerStream(turn, seq, t0, target) {
  const audio = new Audio();
  const ms = new MediaSource();
  audio.src = URL.createObjectURL(ms);
  flowMedia.push(audio);
  await new Promise((r) => ms.addEventListener("sourceopen", r, { once: true }));
  if (seq !== flowSeq) return false;
  const sb = ms.addSourceBuffer("audio/mpeg");
  sb.mode = "sequence";
  const queue = [];
  let ending = false;
  const pump = () => {
    if (sb.updating || ms.readyState !== "open") return;
    if (queue.length) { sb.appendBuffer(queue.shift()); return; }
    if (ending) { try { ms.endOfStream(); } catch (_) { /* 已结束 */ } }
  };
  sb.addEventListener("updateend", pump);
  const bounds = [];
  let started = false;
  let playingSeen = false;
  let gate = null;
  let switchAt = null;
  // ended 也在出错时结束（resolve false），避免 MSE 解码出错时一直卡在说话、麦克风一直闭麦（审查发现）
  let mediaError = null;
  const ended = new Promise((r) => {
    audio.addEventListener("ended", () => r(true), { once: true });
    audio.addEventListener("error", () => { mediaError = audio.error ? `媒体错误 ${audio.error.code}` : "媒体错误"; r(false); },
      { once: true });
  });
  audio.addEventListener("playing", () => {
    if (seq !== flowSeq) return;
    if (!playingSeen) {
      playingSeen = true;
      const audioAt = performance.now();
      turn.firstResponseMs = audioAt - t0;
      turn.avOffsetMs = switchAt == null ? null : audioAt - switchAt;
      vlog("av", { event: "tts_first_chunk", target, switch_at: switchAt, audio_at: audioAt, offset_ms: turn.avOffsetMs,
        first_response_ms: turn.firstResponseMs, limit_ms: voiceCfg.alignment.max_av_offset_ms, player: "mse" });
    }
    dispatch("audio_resume", target, { applyNow: false }); // 真正出声（含首句、卡顿后恢复）
  });
  audio.addEventListener("waiting", () => {
    if (playingSeen && seq === flowSeq && !audio.ended) dispatch("audio_idle", target, { applyNow: false });
  });
  audio.addEventListener("timeupdate", () => {
    const now = audio.currentTime * 1000;
    const idx = bounds.findIndex((b) => now < b);
    els.answer.querySelectorAll(".subtitle-line").forEach((l, j) => l.classList.toggle("now", j === (idx < 0 ? -1 : idx)));
  });

  const canPlay = new Promise((r) => {
    if (audio.readyState >= 3) r(true);
    else audio.addEventListener("canplay", () => r(true), { once: true });
    flowTimers.push(setTimeout(() => r(false), 5000)); // 5 s 还不能播：按链路出错收尾
  });
  const startGate = async () => {
    // 起播门控：首批分片进缓冲且浏览器报 canplay（解码器已就绪，play() 后马上出声）→ 投递 tts_first_chunk
    // → 生效时刻同时切说话与 play()。不等 canplay 的话，Chrome 要多攒几百毫秒数据才真正出声，会先动嘴后出声（踩坑流水有记）
    const can = await Promise.race([canPlay, ended.then(() => false)]);
    if (seq !== flowSeq) return false;
    if (!can) { log(`首句音频 5 s 内不能播放${mediaError ? `（${mediaError}）` : ""}`); return false; }
    turn.canPlayMs = performance.now() - t0;
    if (turn.thinkingAt) await sleep(turn.thinkingAt - performance.now() + 5); // 首包只在思考里有效
    if (seq !== flowSeq) return false;
    const r = await dispatch("tts_first_chunk", target, { applyNow: false });
    if (seq !== flowSeq) return false;
    if (!["applied", "deferred"].includes(r.outcome)) { log(`起播被状态机拒绝（tts_first_chunk → ${r.outcome}），不出声`); return false; }
    await sleep(r.delayMs);
    if (seq !== flowSeq) return false;
    switchAt = setState(target, `tts_first_chunk${r.delayMs ? `（顺延 ${r.delayMs}ms）` : ""}`) ?? performance.now();
    audio.play().catch((e) => { mediaError = `play() 被拒：${e.message}`; log(`播放失败：${e.message}`); });
    return true;
  };

  let acc = 0;
  let failed = null;
  for (let i = 0; ; i++) {
    while (i >= turn.ttsJobs.length && !turn.streamDone) {
      await waitWake(turn, 50);
      if (seq !== flowSeq) return false;
    }
    if (i >= turn.ttsJobs.length) break;
    const job = turn.ttsJobs[i];
    let k = 0;
    for (;;) {
      while (k < job.chunks.length) {
        queue.push(job.chunks[k++]);
        pump();
        if (!started) {
          started = true;
          turn.ttsFirstChunkMs = job.firstChunkMs;
          turn.firstChunkAtMs = performance.now() - t0;
          gate = startGate();
        }
        if (turn.canPlayMs == null) turn.bytesBeforeCanPlay = (turn.bytesBeforeCanPlay || 0) + job.chunks[k - 1].length;
      }
      if (job.done) break;
      await waitWake(job, 100);
      if (seq !== flowSeq) return false;
    }
    if (job.error) { failed = job.error; break; }
    acc += (job.bytes * 8) / 48;
    bounds.push(acc);
  }
  ending = true;
  pump();
  if (failed) log(`TTS 出错：${failed.message}`);
  if (!started) {
    await dispatch("pipeline_error", errorTarget());
    return false;
  }
  if (!(await gate)) {
    // 起播没成：思考里还没切说话 → 进兜底致歉；已切说话 → 按链路出错回待机
    if (seq === flowSeq) {
      if (current && current.state === "thinking") await speakFallback(turn, seq, t0, sayFor("system_error"), "pipeline_error");
      else await dispatch("pipeline_error", errorTarget());
    }
    return false;
  }
  // 起播看门狗：play() 之后 3 s 还没真正出声（playing），按链路出错收尾
  const watchdog = new Promise((r) => flowTimers.push(setTimeout(() => r(playingSeen ? "ok" : "stalled"), 3000)));
  if ((await Promise.race([watchdog, ended.then(() => "ended")])) === "stalled" && seq === flowSeq) {
    log(`起播后 3 s 未出声${mediaError ? `（${mediaError}）` : ""}，按链路出错收尾`);
    audio.pause();
    await dispatch("pipeline_error", errorTarget());
    return false;
  }
  if (failed) { // 播到一半 TTS 出错：已缓冲的部分播完后按链路出错收尾（T15，字幕注明截断）
    await ended;
    if (seq === flowSeq) { await dispatch("pipeline_error", "idle"); els.toast.textContent = "回答已中断（TTS 出错）"; }
    return false;
  }
  const okEnd = await ended;
  if (seq !== flowSeq) return false;
  if (!okEnd) { log(`播放出错（${mediaError}）`); await dispatch("pipeline_error", errorTarget()); return false; }
  els.answer.querySelectorAll(".subtitle-line").forEach((l) => l.classList.remove("now"));
  turn.endMs = performance.now() - t0;
  await dispatch("playback_end", "idle");
  return true;
}

// ------------------------------------------------------------------ 兜底：话术预合成缓存，切兜底与起播同一时刻

const fallbackCache = new Map();
async function fallbackBuffer(say, seq) {
  if (fallbackCache.has(say)) return fallbackCache.get(say);
  const job = await synthSentence(say, 0, seq);
  if (fallbackCache.size < 32) fallbackCache.set(say, job.buffer);
  return job.buffer;
}

async function precacheFallback() {
  const all = Object.values(voiceCfg.fallback_say || {}).flat();
  for (const say of all) {
    try { await fallbackBuffer(say, null); } catch (_) { break; } // 预合成失败不挡演示，届时按需合成
  }
  if (all.length) log(`兜底话术已预合成 ${fallbackCache.size}/${all.length} 条`);
}

// event：refusal / asr_empty / pipeline_error。话术音频先备好（缓存命中则无等待），再切兜底并同时起播
async function speakFallback(turn, seq, t0, say, event) {
  els.answer.dataset.fresh = "1";
  addSubtitle(say);
  let buffer = null;
  try { buffer = await fallbackBuffer(say, seq); } catch (err) { log(`兜底话术合成失败：${err.message}`); }
  if (seq !== flowSeq) return;
  // 进兜底的事件只在思考里有效：判停还在顺延（聆听驻留未满）时先等思考生效
  if (turn.thinkingAt) await sleep(turn.thinkingAt - performance.now() + 5);
  if (seq !== flowSeq) return;
  const r = await dispatch(event, current && current.state === "thinking" ? "fallback" : "idle", { applyNow: false });
  if (seq !== flowSeq) return;
  await sleep(r.delayMs);
  if (seq !== flowSeq) return;
  if (r.state !== "fallback" && r.outcome !== "deferred") { setState(r.state, event); return; }
  const switchAt = setState("fallback", `${event}${r.delayMs ? `（顺延 ${r.delayMs}ms）` : ""}`) ?? performance.now();
  if (!buffer) return; // 没有音频：兜底无声超时 2 s 后状态机自行回落
  const ctx = ensureAudio();
  const p = playBuffer(buffer, seq);
  const audioAt = performance.now() + ((ctx.baseLatency || 0) + (ctx.outputLatency || 0)) * 1000;
  turn.firstResponseMs = audioAt - t0;
  turn.avOffsetMs = audioAt - switchAt;
  vlog("av", { event, target: "fallback", switch_at: switchAt, audio_at: audioAt, offset_ms: turn.avOffsetMs,
    first_response_ms: turn.firstResponseMs, limit_ms: voiceCfg.alignment.max_av_offset_ms, player: "webaudio",
    cached: fallbackCache.has(say) });
  await dispatch("audio_resume", "fallback", { applyNow: false });
  await p;
  if (seq !== flowSeq) return;
  turn.endMs = performance.now() - t0;
  await dispatch("playback_end", "idle");
}

// ------------------------------------------------------------------ 逐句播放（WebAudio，桩 TTS 的 WAV 用这条）

// 首句起播：投递 tts_first_chunk，按生效时刻「切状态 + 起播」同时做，记录对齐误差
async function startSpeaking(buffer, seq, startEvent, target, t0, turn) {
  const r = await dispatch(startEvent, target, { applyNow: false });
  if (seq !== flowSeq) return null;
  if (!["applied", "deferred", "handled"].includes(r.outcome)) {
    log(`起播被状态机拒绝（${startEvent} → ${r.outcome}），不出声`);
    return null;
  }
  await sleep(r.delayMs);
  if (seq !== flowSeq) return null;
  const ctx = ensureAudio();
  const switchAt = setState(target, `${startEvent}${r.delayMs ? `（顺延 ${r.delayMs}ms）` : ""}`) ?? performance.now();
  const p = playBuffer(buffer, seq);
  const audioAt = performance.now() + ((ctx.baseLatency || 0) + (ctx.outputLatency || 0)) * 1000;
  const offset = audioAt - switchAt;
  turn.firstResponseMs = audioAt - t0;
  turn.avOffsetMs = offset;
  vlog("av", { event: startEvent, target, switch_at: switchAt, audio_at: audioAt, offset_ms: offset,
    first_response_ms: turn.firstResponseMs, limit_ms: voiceCfg.alignment.max_av_offset_ms });
  if (startEvent !== "audio_resume") await dispatch("audio_resume", target, { applyNow: false });
  return p;
}

// 等第 i 句的合成结束（或回答流结束、确定没有第 i 句）
async function waitJob(turn, i, seq) {
  while (!turn.ttsJobs[i] && !turn.streamDone && seq === flowSeq) {
    await new Promise((r) => setTimeout(r, 40));
  }
  if (turn.ttsJobs[i]) await turn.ttsJobs[i].catch(() => {});
}

// 逐句播放：ttsJobs[i] 是第 i 句的合成 promise；stream 结束前 jobs 还会继续增加
async function playAnswer(turn, seq, t0, target, startEvent) {
  let i = 0;
  let pending = null;
  for (;;) {
    while (i >= turn.ttsJobs.length) {
      if (turn.streamDone) break;
      await new Promise((r) => { turn.wake = r; flowTimers.push(setTimeout(r, 50)); });
      if (seq !== flowSeq) return false;
    }
    if (i >= turn.ttsJobs.length) break;
    let job;
    try {
      job = await turn.ttsJobs[i];
    } catch (err) {
      if (seq !== flowSeq) return false;
      log(`TTS 出错：${err.message}`);
      await dispatch("pipeline_error", current && current.state === "thinking" ? "fallback" : "idle");
      return false;
    }
    if (seq !== flowSeq) return false;
    if (i === 0) {
      turn.ttsFirstChunkMs = job.firstChunkMs;
      pending = await startSpeaking(job.buffer, seq, startEvent, target, t0, turn);
      if (pending === null) return false;
    } else {
      const ok = await pending; // 等上一句播完
      if (!ok || seq !== flowSeq) return false;
      pending = playBuffer(job.buffer, seq);
      await dispatch("audio_resume", target, { applyNow: false });
    }
    const subs = els.answer.querySelectorAll(".subtitle-line");
    subs.forEach((l, j) => l.classList.toggle("now", j === i));
    i += 1;
    // 下一句在这一句播完前没合成好：一播完就报播放队列空（audio_idle），状态机起算无声超时
    if (i < turn.ttsJobs.length || !turn.streamDone) {
      const ended = pending.then(() => "ended");
      const ready = waitJob(turn, i, seq).then(() => "ready");
      const first = await Promise.race([ended, ready]);
      if (first === "ended" && seq === flowSeq && (i < turn.ttsJobs.length || !turn.streamDone)) {
        await dispatch("audio_idle", target, { applyNow: false });
      }
    }
  }
  if (pending) await pending;
  if (seq !== flowSeq) return false;
  els.answer.querySelectorAll(".subtitle-line").forEach((l) => l.classList.remove("now"));
  turn.endMs = performance.now() - t0;
  await dispatch("playback_end", "idle");
  return true;
}

function addSubtitle(text) {
  if (els.answer.dataset.fresh === "1") { els.answer.replaceChildren(); els.answer.dataset.fresh = "0"; }
  const span = document.createElement("span");
  span.className = "subtitle-line";
  span.textContent = text;
  els.answer.append(span);
}

const TTS_PARALLEL = 2;
function queueTts(turn, text, index, seq) {
  // 最多 2 句同时合成（后端热连接池也是 2 条）；第 i 句等第 i-2 句合成完再发
  if (turn.stream) {
    const prev = index >= TTS_PARALLEL ? turn.ttsJobs[index - TTS_PARALLEL] : null;
    const job = { text, chunks: [], bytes: 0, done: false, error: null, firstChunkMs: null, waiters: [] };
    turn.ttsJobs.push(job);
    const begin = () => streamSentence(text, index, seq, job);
    if (!prev) begin();
    else (async () => { while (!prev.done && seq === flowSeq) await waitWake(prev, 100); if (seq === flowSeq) begin(); })();
  } else {
    const gate = index >= TTS_PARALLEL ? turn.ttsJobs[index - TTS_PARALLEL].catch(() => {}) : Promise.resolve();
    const job = gate.then(() => synthSentence(text, index, seq));
    job.catch(() => {});
    turn.ttsJobs.push(job);
  }
  wakeAll(turn);
  if (turn.wake) turn.wake();
}

function fmt(ms) { return ms == null ? "—" : `${Math.round(ms)} ms`; }

function showTimings(turn, extra) {
  const t = turn.timings || {};
  const parts = [];
  if (turn.asrMs != null) parts.push(`ASR ${fmt(turn.asrMs)}`);
  if (t.retrieval_ms != null) parts.push(`检索 ${fmt(t.retrieval_ms)}`);
  if (t.llm_first_token_ms != null) parts.push(`LLM 首字 ${fmt(t.llm_first_token_ms)}`);
  if (t.first_sentence_ms != null) parts.push(`首句 ${fmt(t.first_sentence_ms)}`);
  if (t.db_query_ms != null) parts.push(`示例库查询 ${fmt(t.db_query_ms)}`);
  if (turn.ttsFirstChunkMs != null) parts.push(`TTS 首包 ${fmt(turn.ttsFirstChunkMs)}`);
  if (turn.firstResponseMs != null) parts.push(`首响 ${fmt(turn.firstResponseMs)}`);
  if (turn.endMs != null) parts.push(`总时长 ${fmt(turn.endMs)}`);
  if (turn.avOffsetMs != null) parts.push(`音画差 ${Math.round(turn.avOffsetMs)} ms`);
  els.timing.textContent = (parts.length ? "分段耗时：" + parts.join(" · ") : "") + (extra ? ` ${extra}` : "");
}

function sayFor(kind, fallbackText) {
  const list = voiceCfg.fallback_say[kind] || [];
  if (fallbackText) return fallbackText;
  return list.length ? list[Math.floor(Math.random() * list.length)] : "抱歉，这个问题我暂时回答不了。";
}

// ------------------------------------------------------------------ 一问

// input：{text} 文字提问；{wav} 录音 / 上传（base64 WAV）；{audioPath} 预置语音（data/eval/ 下）
async function runTurn(input, via) {
  ensureAudio();
  els.toast.textContent = "";
  clearFlow();
  const seq = flowSeq;
  // 云端 TTS 是 MP3 且浏览器支持 MSE 时走流式播放（首个分片到手即可起播）；桩 TTS 的 WAV 走 WebAudio 逐句播放
  const turn = { ttsJobs: [], streamDone: false, timings: {}, via, stream: MSE_OK && voiceCfg.engines.tts === "edge" };
  els.answer.textContent = "…";
  els.answer.dataset.fresh = "1";
  els.source.textContent = "出处：—";
  els.timing.textContent = "";
  setTag(els.answerTag, "思考中", "");
  setTag(els.sourceTag, "—", "");
  try {
    // 开口 → 判停：麦克风路径里 VAD 已发过 user_speech_start；文本、上传、预置在这里补发
    const busy = current && ["thinking", "speaking", "fallback"].includes(current.state);
    let r = busy ? await dispatch("interrupt", "listening")
      : (current && current.state === "listening") ? { delayMs: 0 } : await dispatch("user_speech_start", "listening");
    await sleep(r.delayMs);
    if (seq !== flowSeq) return;
    r = await dispatch("vad_end", "thinking");
    const t0 = performance.now(); // 提问结束（判停）时刻：首响从这里算
    turn.t0 = t0;
    turn.thinkingAt = t0 + (r.delayMs || 0); // 判停顺延时，思考在这一刻才生效
    // 不等聆听驻留：驻留只管画面（顺延的切换由 dispatch 按生效时刻排好），ASR 与问答请求立刻发出
    if (seq !== flowSeq) return;
    let question = input.text;
    if (!question) {
      setTag(els.asrTag, "识别中…", "");
      els.asrText.textContent = "…";
      const body = input.audioPath ? { audio_path: input.audioPath } : { audio_b64: input.wav };
      const resp = await postJson("asr_transcribe", body);
      const env = await resp.json();
      if (!env.ok) throw new Error(`ASR：${env.error.message}`);
      const a = env.data;
      turn.asrMs = a.elapsed_ms;
      question = a.text;
      setTag(els.asrTag, a.is_stub ? "ASR 桩" : `SenseVoice · ${a.device} · ${Math.round(a.elapsed_ms)} ms · 音频 ${a.audio_ms} ms`,
        a.is_stub ? "" : "db");
      els.asrText.textContent = question || "（没有识别出内容）";
      vlog("asr", { text: question, elapsed_ms: a.elapsed_ms, audio_ms: a.audio_ms });
      if (!question) {
        setTag(els.answerTag, "没听清", "refused");
        await speakFallback(turn, seq, t0, sayFor("not_heard"), "asr_empty");
        showTimings(turn);
        return;
      }
    } else {
      setTag(els.asrTag, "文字提问", "");
      els.asrText.textContent = question;
    }
    log(`提问（${via}）：${question}`);
    const resp = await postJson("kb_answer", { question });
    if (!resp.ok) {
      const env = await resp.json();
      throw new Error(env.error ? env.error.message : `HTTP ${resp.status}`);
    }
    let terminal = null;
    let dataSource = null;
    let playing = null;
    for await (const ev of ndjson(resp)) {
      if (seq !== flowSeq) return;
      if (ev.type === "meta" && ev.name_corrections && ev.name_corrections.length) {
        const fix = ev.name_corrections.map((c) => `${c.heard}→${c.name}`).join("、");
        els.asrText.textContent = `${question}（人名按设定集同音纠正：${fix}）`;
        log(`人名同音纠正：${fix}`);
      }
      if (ev.type === "sources") { dataSource = ev.data_source || null; renderSources(ev.sources, dataSource); }
      else if (ev.type === "sentence") {
        addSubtitle(ev.text);
        queueTts(turn, ev.text, ev.index, seq); // 首句不等全文：一到就送 TTS
        if (!playing) playing = turn.stream ? playAnswerStream(turn, seq, t0, "speaking")
          : playAnswer(turn, seq, t0, "speaking", "tts_first_chunk");
      } else if (["done", "refusal", "error"].includes(ev.type)) terminal = ev;
    }
    turn.streamDone = true;
    wakeAll(turn);
    if (turn.wake) turn.wake();
    if (!terminal) throw new Error("回答流没有终止事件");
    turn.timings = terminal.timings || {};
    if (terminal.type === "done") {
      const db = terminal.route === "database";
      setTag(els.answerTag, db ? `示例库查询 · ${terminal.data_source.engine_label} · 虚构数据`
        : terminal.is_stub ? "文档问答占位" : "文档问答 · LLM 生成", db || !terminal.is_stub ? "db" : "");
      showTimings(turn);
      if (playing) await playing;
      showTimings(turn);
    } else if (terminal.type === "refusal") {
      setTag(els.answerTag, terminal.reason === "db_rejected" ? `示例库拒答（${terminal.db_rule}）` : `拒答（${terminal.reason}）`, "refused");
      els.source.textContent = "出处：—（拒答不出出处）";
      if (playing) { await playing; return; } // 罕见：已开始播答句后才判拒答，按已播内容收尾
      await speakFallback(turn, seq, t0, sayFor("out_of_scope", terminal.say), "refusal");
      showTimings(turn);
    } else {
      setTag(els.answerTag, "链路出错", "refused");
      log(`回答流出错：${terminal.error.message}`);
      if (playing) await playing;
      if (seq === flowSeq && current && current.state === "thinking") {
        await speakFallback(turn, seq, t0, sayFor("system_error"), "pipeline_error");
      }
    }
    vlog("turn", { via, question, first_response_ms: turn.firstResponseMs, av_offset_ms: turn.avOffsetMs,
      can_play_ms: turn.canPlayMs, first_chunk_at_ms: turn.firstChunkAtMs, bytes_before_can_play: turn.bytesBeforeCanPlay,
      end_ms: turn.endMs, tts_first_chunk_ms: turn.ttsFirstChunkMs, asr_ms: turn.asrMs, timings: turn.timings,
      outcome: terminal.type });
  } catch (err) {
    if (seq !== flowSeq || err.name === "AbortError") return;
    log(`问答失败：${err.message}`);
    els.toast.textContent = `问答失败：${err.message}`;
    try {
      if (current && current.state === "thinking") {
        await speakFallback(turn, seq, turn.t0 || performance.now(), sayFor("system_error"), "pipeline_error");
      } else await dispatch("pipeline_error", errorTarget());
    } catch (e2) { log(`状态回落失败：${e2.message}`); }
  }
}

function errorTarget() {
  return current && current.state === "thinking" ? "fallback" : "idle";
}

async function interrupt(source) {
  const st = current && current.state;
  clearFlow();
  if (!["thinking", "speaking", "fallback"].includes(st)) { log(`打断（${source}）：当前不在思考/说话/兜底，忽略`); return; }
  vlog("interrupt", { from: st, source });
  await dispatch("interrupt", "listening");
}

// ------------------------------------------------------------------ 麦克风：录音 + 能量 VAD

const mic = { on: false, stream: null, node: null, src: null, inSpeech: false, speechMs: 0, silenceMs: 0,
  aboveMs: 0, chunks: [], preroll: [], noise: 0.004, rate: 48000 };
const ICON_MIC = '<svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="3" width="6" height="11" rx="3"/>'
  + '<path d="M5 11a7 7 0 0 0 14 0M12 18v3"/></svg>';

function encodeWav16k(float32, rate) {
  // 线性插值重采样到 16 kHz，PCM16 单声道 WAV（后端不转码）
  const ratio = rate / 16000;
  const n = Math.floor(float32.length / ratio);
  const pcm = new Int16Array(n);
  for (let i = 0; i < n; i++) {
    const x = i * ratio;
    const i0 = Math.floor(x);
    const i1 = Math.min(i0 + 1, float32.length - 1);
    const v = float32[i0] + (float32[i1] - float32[i0]) * (x - i0);
    pcm[i] = Math.max(-1, Math.min(1, v)) * 0x7fff;
  }
  const buf = new ArrayBuffer(44 + pcm.length * 2);
  const dv = new DataView(buf);
  const w = (o, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(o + i, s.charCodeAt(i)); };
  w(0, "RIFF"); dv.setUint32(4, 36 + pcm.length * 2, true); w(8, "WAVE"); w(12, "fmt ");
  dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 1, true); dv.setUint32(24, 16000, true);
  dv.setUint32(28, 32000, true); dv.setUint16(32, 2, true); dv.setUint16(34, 16, true); w(36, "data");
  dv.setUint32(40, pcm.length * 2, true);
  new Int16Array(buf, 44).set(pcm);
  let bin = "";
  const bytes = new Uint8Array(buf);
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(bin);
}

function concatFloat(chunks) {
  const n = chunks.reduce((a, c) => a + c.length, 0);
  const out = new Float32Array(n);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}

function micGated() {
  const st = current && current.state;
  return st === "thinking" || st === "speaking" || st === "fallback";
}

function onMicFrame(data) {
  const vad = voiceCfg.vad;
  const frameMs = (data.length / mic.rate) * 1000;
  let sum = 0;
  for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
  const rms = Math.sqrt(sum / data.length);
  const threshold = Math.max(0.012, mic.noise * 3);
  const copy = new Float32Array(data);
  if (micGated() && !mic.inSpeech) { mic.aboveMs = 0; mic.preroll = []; return; } // 闭麦：数字人说话时不收音
  if (!mic.inSpeech) {
    mic.noise = mic.noise * 0.95 + Math.min(rms, 0.05) * 0.05;
    mic.preroll.push(copy);
    while (mic.preroll.length * frameMs > 400) mic.preroll.shift();
    if (rms > threshold) {
      mic.aboveMs += frameMs;
      if (mic.aboveMs >= vad.speech_start_min_ms) {
        mic.inSpeech = true;
        mic.chunks = [...mic.preroll];
        mic.speechMs = mic.aboveMs;
        mic.silenceMs = 0;
        vlog("vad", { phase: "speech_start" });
        dispatch("user_speech_start", "listening");
      }
    } else mic.aboveMs = 0;
    return;
  }
  mic.chunks.push(copy);
  if (rms > threshold) { mic.speechMs += frameMs; mic.silenceMs = 0; } else mic.silenceMs += frameMs;
  if (mic.silenceMs >= vad.end_silence_ms) {
    mic.inSpeech = false;
    mic.aboveMs = 0;
    const speechMs = mic.speechMs;
    const audio = concatFloat(mic.chunks);
    mic.chunks = [];
    mic.preroll = [];
    if (speechMs < vad.min_speech_ms) {
      vlog("vad", { phase: "discarded", speech_ms: speechMs });
      dispatch("speech_discarded", "idle");
      return;
    }
    vlog("vad", { phase: "end", speech_ms: speechMs });
    runTurn({ wav: encodeWav16k(audio, mic.rate) }, "麦克风");
  }
}

async function toggleMic() {
  if (mic.on) {
    mic.on = false;
    if (mic.node) mic.node.disconnect();
    if (mic.src) mic.src.disconnect();
    if (mic.stream) mic.stream.getTracks().forEach((t) => t.stop());
    els.mic.setAttribute("aria-pressed", "false");
    els.mic.innerHTML = `${ICON_MIC}开麦提问`;
    log("麦克风已关闭");
    return;
  }
  try {
    const ctx = ensureAudio();
    mic.stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true,
      channelCount: 1 } });
    mic.src = ctx.createMediaStreamSource(mic.stream);
    mic.node = ctx.createScriptProcessor(2048, 1, 1);
    mic.rate = ctx.sampleRate;
    mic.node.onaudioprocess = (e) => { if (mic.on) onMicFrame(e.inputBuffer.getChannelData(0)); };
    mic.src.connect(mic.node);
    mic.node.connect(ctx.destination); // ScriptProcessor 要接到输出才会跑；输出缓冲是静音
    mic.on = true;
    els.mic.setAttribute("aria-pressed", "true");
    els.mic.innerHTML = `${ICON_MIC}聆听中（点此关麦）`;
    log(`麦克风已打开（${Math.round(mic.rate)} Hz），VAD：开口 ≥ ${voiceCfg.vad.speech_start_min_ms} ms，静音 ≥ ${voiceCfg.vad.end_silence_ms} ms 判停`);
  } catch (err) {
    els.toast.textContent = `打不开麦克风：${err.message}（可改用「上传录音」或「播放预置」）`;
    log(`麦克风打开失败：${err.message}`);
  }
}

async function onUpload(file) {
  try {
    const ctx = ensureAudio();
    const decoded = await ctx.decodeAudioData(await file.arrayBuffer());
    const ch = decoded.numberOfChannels;
    const mono = new Float32Array(decoded.length);
    for (let c = 0; c < ch; c++) {
      const d = decoded.getChannelData(c);
      for (let i = 0; i < d.length; i++) mono[i] += d[i] / ch;
    }
    log(`上传录音：${file.name}（${decoded.duration.toFixed(1)} s）`);
    runTurn({ wav: encodeWav16k(mono, decoded.sampleRate) }, "上传录音");
  } catch (err) {
    els.toast.textContent = `录音文件解不开：${err.message}`;
  }
}

// ------------------------------------------------------------------ 控制台与初始化

function buildStateButtons() {
  els.buttons.replaceChildren(...states.map((st) => {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.state = st.state;
    const label = document.createElement("span");
    label.textContent = st.label;
    const code = document.createElement("small");
    code.textContent = st.state;
    b.append(label, code);
    b.setAttribute("aria-label", `${st.label}（${st.state}）`);
    b.addEventListener("click", () => { clearFlow(); forceState(st.state); });
    return b;
  }));
}

async function forceState(name) {
  try {
    const r = await dispatch("force_state", name);
    if (r.outcome === "error") log("手动切换被后端状态机拒收，前端保持原状态");
  } catch (err) {
    log(`手动切换未同步后端（${err.message}），仅前端切换`);
    setState(name, "手动切换");
  }
}

async function loadStates() {
  try {
    const resp = await fetch("/api/demo/states", { cache: "no-store" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = (await resp.json()).data;
    if (!Array.isArray(data.states) || data.states.length !== 5) throw new Error("状态清单格式不符");
    states = data.states;
    if (Number.isFinite(data.crossfade_ms)) crossfadeMs = data.crossfade_ms;
    // 预加载全部状态视频，切换时不等网络
    for (const st of states) for (const c of st.clips) if (c.available) { const v = document.createElement("video"); v.preload = "auto"; v.src = c.url; }
    return data.initial_state || states[0].state;
  } catch (err) {
    log(`状态清单读取失败（${err.message}），改用内置五态与占位图`);
    return FALLBACK_STATES[0].state;
  }
}

async function loadVoice() {
  try {
    const data = (await (await fetch("/api/demo/voice", { cache: "no-store" })).json()).data;
    voiceCfg = data;
    const e = data.engines;
    els.badge.textContent = `ASR ${e.asr === "sensevoice" ? "SenseVoice·本地 CPU" : "桩"} · 检索 ${e.retriever} · LLM ${e.llm === "stub" ? "桩" : e.llm_model}`
      + ` · TTS ${e.tts === "edge" ? "云端流式（Edge）" : e.tts}` + (e.db !== "off" ? ` · 示例库 ${e.db}` : "");
    for (const p of data.presets) {
      const o = document.createElement("option");
      o.value = p.audio_path;
      o.textContent = `${p.qid}${p.kind === "out_of_scope" ? "（文档外）" : ""} ${p.text}`;
      els.preset.append(o);
    }
  } catch (err) {
    els.badge.textContent = "语音链配置读取失败";
    log(`语音链配置读取失败：${err.message}`);
  }
}

async function loadScoreboard() {
  try {
    const data = (await (await fetch("/api/demo/scoreboard", { cache: "no-store" })).json()).data;
    if (!data.available) { setTag(els.scoreTag, "尚未评测", ""); els.scoreMeta.textContent = "运行 scripts/eval_run.py 后这里显示评测实跑结果。"; return; }
    setTag(els.scoreTag, "来自 results/eval-report.md 实跑", "db");
    els.scoreList.replaceChildren(...Object.entries(data.headline).map(([key, h]) => {
      const li = document.createElement("li");
      li.className = `k-${key}`;
      const b = document.createElement("b");
      b.textContent = h.label;
      // 只做排版：接口给的 value 原样显示，按第一个全角括号拆成「主数字」与「说明」两行，不改写、不计算
      const v = String(h.value);
      const cut = v.indexOf("（");
      const main = document.createElement("span");
      main.className = "score-value";
      main.textContent = cut > 0 ? v.slice(0, cut) : v;
      li.append(b, main);
      if (cut > 0) {
        const detail = document.createElement("span");
        detail.className = "score-detail";
        detail.textContent = v.slice(cut);
        li.append(detail);
      }
      return li;
    }));
    els.scoreMeta.textContent = `评测 ${data.run_id}（${data.started_at_ny}）· ${data.scale} · 运行硬件：${data.hardware}`;
  } catch (err) {
    setTag(els.scoreTag, "读取失败", "refused");
  }
}

els.mic.addEventListener("click", () => toggleMic());
els.file.addEventListener("change", () => { if (els.file.files[0]) onUpload(els.file.files[0]); els.file.value = ""; });
els.presetBtn.addEventListener("click", () => {
  if (!els.preset.value) { els.toast.textContent = "先在下拉框里选一条预置语音问题。"; return; }
  runTurn({ audioPath: els.preset.value }, `预置语音 ${els.preset.value.split("/").pop()}`);
});
els.interrupt.addEventListener("click", () => interrupt("按钮"));
document.addEventListener("keydown", (e) => { if (e.key === "Escape") interrupt("Esc"); });
els.form.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = els.input.value.trim();
  if (!q) { els.toast.textContent = "请先输入问题。"; return; }
  runTurn({ text: q }, "输入框");
  els.input.value = "";
});
for (const box of [els.examples, els.dbExamples]) {
  box.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-q]");
    if (btn) runTurn({ text: btn.dataset.q }, "示例问题");
  });
}

// 导航高亮：滚动到哪个分区就点亮哪一项（只管样式）
(function navSpy() {
  const links = [...document.querySelectorAll("#nav a[data-sec]")];
  const secs = links.map((a) => document.getElementById(a.dataset.sec)).filter(Boolean);
  if (!secs.length || !("IntersectionObserver" in window)) return;
  const seen = new Map();
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) seen.set(e.target.id, e.isIntersecting ? e.intersectionRatio : 0);
    let best = null;
    for (const s of secs) if ((seen.get(s.id) || 0) > 0 && (!best || seen.get(s.id) > seen.get(best))) best = s.id;
    if (best) links.forEach((a) => a.classList.toggle("on", a.dataset.sec === best));
  }, { threshold: [0, 0.15, 0.4, 0.7, 1] });
  secs.forEach((s) => io.observe(s));
})();

(async function main() {
  const [initial] = await Promise.all([loadStates(), loadVoice(), loadScoreboard()]);
  buildStateButtons();
  // 新打开（或刷新）页面＝新会话：后端影子状态机和会话一并重置，避免上一个页面留下的状态（比如关页时正在说话）串进来
  try {
    const r = await (await postJson("session_reset", {}, false)).json();
    if (r.ok) log(`页面加载：已重置会话（${r.data.session_id}），状态机回待机`);
  } catch (err) { log(`页面加载时重置会话失败：${err.message}`); }
  setState(initial, "初始化");
  window.__voiceReady = true;
  if (voiceCfg.engines.tts && voiceCfg.engines.tts !== "stub") precacheFallback();
})();
