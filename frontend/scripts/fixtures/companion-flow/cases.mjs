import { act } from "react";
import { check, host, providerHealth, report, state, withApp } from "./browser-fixture.jsx";
import { WavRecorder } from "../../../src/audio/WavRecorder.ts";
import { PcmPlayer } from "../../../src/audio/PcmPlayer.ts";

const select = selector => host.querySelector(selector);
const chat = () => select('[role="log"], .chat-log')?.innerText ?? "";
const subtitle = () => select('.subtitle-bar, .stage-wrap [aria-live]')?.textContent.trim() ?? "";
const input = () => select('form input:not([type=file]), form textarea');
const count = (text, phrase) => text.split(phrase).length - 1;
const visible = el => el?.checkVisibility({ visibilityProperty: true, opacityProperty: true }) && el.getClientRects().length > 0;
const label = el => [el.getAttribute("aria-label"), el.innerText, el.title].filter(Boolean).join(" ");
const controls = () => [...host.querySelectorAll("button, summary, [role=button]")].filter(visible);
const button = pattern => controls().find(el => pattern.test(label(el)));
const enabled = el => el && !el.matches(":disabled, [aria-disabled=true]");
const click = el => act(async () => { check(enabled(el), "Expected an enabled control"); el.click(); });
const debugName = /调试|诊断|状态条|状态透视|开发者|高级设置/;
const claimName = /接管|取回主控|重新配对|成为主控|认领主控/;
const demonstration = /演示[：:]|模拟室友|举杯凑近/;
const cutName = /模拟室友探头|切.*公开|进入公开|紧急避嫌|有人来了/;

async function findAction(pattern) {
  if (!button(pattern)) {
    const toggle = button(debugName);
    if (toggle && !toggle.closest("details[open]") && toggle.getAttribute("aria-expanded") !== "true" && !/收起|关闭/.test(label(toggle))) {
      await click(toggle);
    }
  }
  return button(pattern);
}

async function typeIntoForm(text) {
  const field = input();
  check(field, "Chat input is missing");
  await act(async () => {
    // Use the native setter and a bubbling DOM event, as opposed to editing React state.
    Object.getOwnPropertyDescriptor(Object.getPrototypeOf(field), "value").set.call(field, text);
    field.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

async function submit(text) {
  await typeIntoForm(text);
  await act(async () => input().form.requestSubmit());
}

const turn = { mode: "private", mode_epoch: 1, turn_id: 1 };
const frame = (type, fields = {}, scope = turn) => ({ type, ...scope, ...fields });
const sentence = (text, id = 1, scope = turn) => frame("segment.text", { segment_id: id, text }, scope);
const done = (segments = 1, scope = turn) => frame("turn.done", { segment_count: segments }, scope);
const ttsError = (message, scope = turn) => frame("turn.error", { source: "tts", message }, scope);
const spectator = online => state({ is_controller: false, controller_online: online });

async function ask(app, text = "请回答这道测试题") {
  await submit(text);
  check(app.ws.sent.some(m => m.type === "user.message" && m.text === text && m.mode_epoch === turn.mode_epoch), "Form did not send user.message");
  await app.receive(state({ turn_id: turn.turn_id }), frame("turn.stage", { stage: "synthesizing" }));
}

async function playSegment(app, text, segmentId = 1, scope = turn) {
  const tag = { ...scope, segment_id: segmentId };
  await app.receive(
    frame("segment.begin", { text, sample_rate: 24000 }, tag),
    frame("audio.chunk", { sample_rate: 24000, sample_offset: 0, pcm_b64: btoa("\0".repeat(480)) }, tag),
    frame("segment.end", { total_samples: 240 }, tag),
  );
}

function spoken(app, id = 1) {
  return app.ws.sent.filter(m => m.type === "playback.ack" && m.status === "spoken" &&
    m.mode_epoch === turn.mode_epoch && m.turn_id === turn.turn_id && m.segment_id === id);
}

function stageBox() {
  const stage = select(".stage-wrap");
  check(stage, "Missing stage");
  const { x, y, width, height } = stage.getBoundingClientRect();
  check(width > 0 && height > 0, "Stage has no layout");
  return { x, y, width, height };
}

async function stableStage(app) {
  const viewport = [innerWidth, innerHeight];
  const samples = {};
  function sample(label) {
    check(innerWidth === viewport[0] && innerHeight === viewport[1], "Viewport changed during flow");
    samples[label] = stageBox();
  }
  check(!select('[role="log"] .bubble, [role="log"] [data-message-id]'), "Unexpected message on fresh mount");
  sample("empty");
  const question = "测试舞台尺寸";
  await ask(app, question);
  check(chat().includes(question), "Submitted text missing from chat");
  sample("firstMessage");
  await click(await findAction(cutName));
  check(app.ws.sent.some(m => m.type === "privacy.cut" && m.mode_epoch === 1), "No cut from private mode");
  check(!chat().includes(question), "Private chat survived the mode change");
  sample("localCut");
  await app.receive(state({ mode: "public", mode_epoch: 2, turn_id: 1, last_cut_ms: 4, private_memory_count: null }));
  sample("public");
  await click(await findAction(/接着聊|恢复私聊|继续私聊/));
  check(app.ws.sent.some(m => m.type === "resume.private" && m.mode_epoch === 2), "Resume button did not request private mode");
  await app.receive(state({ mode_epoch: 3, turn_id: 1 }));
  sample("resumed");
  const next = "恢复后重新发送的消息";
  await submit(next);
  check(app.ws.sent.some(m => m.type === "user.message" && m.mode_epoch === 3 && m.text === next), "Resumed form did not send");
  check(chat().includes(next) && !chat().includes(question), "Unexpected resumed chat contents");
  sample("sentAgain");
  for (const [name, rect] of Object.entries(samples)) {
    for (const field of ["x", "y", "width", "height"]) {
      const delta = rect[field] - samples.empty[field];
      check(delta === 0, name + "." + field + " Δ=" + delta + " CSS px: " + JSON.stringify(samples));
    }
  }
  return JSON.stringify(samples.empty) + " · six states, Δx/Δy/Δwidth/Δheight = 0 CSS px";
}

async function separateSubtitleAndChat(app) {
  await ask(app);
  const text = "这是一句会在窄屏换行的字幕，用来检查舞台下方的文字会不会盖住聊天记录和发送框。";
  await app.receive(sentence(text));
  await playSegment(app, text);
  check(subtitle() === text && chat().includes(text), "The same reply must be visible in the subtitle and chat");
  const caption = select(".subtitle-bar, .stage-wrap [aria-live]");
  const log = select('[role="log"], .chat-log');
  const dock = input().closest("footer, .chat-dock");
  const rect = el => {
    check(visible(el), "An element has no visible rectangle");
    const result = el.getBoundingClientRect();
    check(result.width > 0 && result.height > 0, "Vacuous intersection with a zero-sized rectangle");
    return result;
  };
  const a = rect(caption);
  for (const el of [log, dock]) {
    const b = rect(el);
    const dx = Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left));
    const dy = Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));
    check(dx * dy === 0, "Subtitle intersects " + el.className + ": " + JSON.stringify({ caption: a, chat: b }));
  }
  return "subtitle height " + a.height + " px, dock gap " + (rect(dock).top - a.bottom) + " px, overlap 0 px²";
}

async function debugPanel() {
  const marker = "fixture-public-request";
  const exposed = controls().filter(el => demonstration.test(label(el))).map(label);
  check(!host.innerText.includes(marker), "Request payload visible on initial load");
  const toggle = button(debugName);
  check(toggle, "Cannot find the diagnostics toggle");
  await click(toggle);
  check(host.innerText.includes(marker), "Opening diagnostics did not reveal the request details");
  const drawer = select("#debug-drawer");
  check(getComputedStyle(drawer).colorScheme.includes("dark"), "Debug scrollbar does not follow the dark drawer");
  if (innerWidth <= 640) {
    const panel = drawer.getBoundingClientRect(), stage = select(".stage-wrap").getBoundingClientRect();
    const field = input(), dock = select(".chat-dock").getBoundingClientRect();
    check(panel.top >= stage.bottom - .5 && panel.bottom <= dock.top + .5, "Drawer covers the avatar or chat");
    check(stage.height > panel.height * 2 && panel.width <= innerWidth, "Stage has too little room with diagnostics open");
    const style = getComputedStyle(field), canvas = document.createElement("canvas").getContext("2d");
    canvas.font = style.font;
    const room = field.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    check(style.textOverflow === "ellipsis" && canvas.measureText(field.placeholder).width <= room,
      "Hint is clipped at this viewport");
  }
  await click(button(debugName));
  check(!host.innerText.includes(marker), "Closing diagnostics left the payload visible");
  check(exposed.length === 0, "Demo controls visible on initial load: " + exposed.join(", "));
}

async function cameraErrorLayout() {
  const media = navigator.mediaDevices, getStream = media.getUserMedia;
  media.getUserMedia = async () => { throw new DOMException("测试摄像头未授权", "NotAllowedError"); };
  try {
    await click(button(/打开摄像头/));
    const pip = select(".cam-pip"), badge = select(".stage-badge");
    check(visible(pip) && visible(badge), "Expected the camera error and stage badge together");
    const a = pip.getBoundingClientRect(), b = badge.getBoundingClientRect();
    check(a.width > 0 && a.height > 0 && b.width > 0 && b.height > 0, "Empty camera or stage rectangle");
    check(a.top >= b.bottom + 8 - .5, "Camera error must leave an 8 px gap below the stage badge");
    await click(button(/关闭摄像头错误提示/));
    check(!visible(pip) && visible(badge), "Dismissing the error should leave the stage badge visible");
    return "预览上沿与舞台标签下沿相距 " + (a.top - b.bottom) + " CSS px";
  } finally {
    media.getUserMedia = getStream;
  }
}

// Read status copy from the visible page. An opt-in replay button or an example
// in the diagnostics panel is not a declaration that the current session is replay.
function statusCopy() {
  const walker = document.createTreeWalker(host, NodeFilter.SHOW_TEXT);
  const parts = [];
  while (walker.nextNode()) {
    const el = walker.currentNode.parentElement;
    if (visible(el) && !el.closest("button,summary,option,label,form,aside,details,.stage-wrap,[role=log]")) {
      parts.push(walker.currentNode.textContent.trim());
    }
  }
  return parts.join(" ");
}

const replayLabel = /\breplay\b|回放|演示模式|离线演示/i;
const liveReadyLabel = /(?:真实(?:服务|链路|模型|对话)?|在线(?:服务|模型)|live)\s*[·：:]?\s*(?:已)?(?:就绪|可用|ready)/i;
async function providerReport(app) {
  const toggle = button(debugName);
  if (toggle && toggle.getAttribute("aria-expanded") !== "true" && !toggle.closest("details[open]")) await click(toggle);
  if (!app.requests.includes("/api/health/providers")) {
    const probe = await findAction(/探测|检测服务|检查服务|检查连接|刷新.*(?:健康|服务)|健康检查/);
    if (enabled(probe)) await click(probe);
  }
  check(app.requests.includes("/api/health/providers"), "The App never requested provider health");
  const panel = select('.provider-health, #debug-drawer [role=status], .inspect-panel [role=status]');
  check(visible(panel), "Provider health details are missing");
  return panel.innerText.replace(/\s+/g, " ").trim();
}

async function startWithoutReplay(app) {
  const startup = statusCopy();
  check(!replayLabel.test(startup), "Replay advertised before configuration: " + startup);
  await app.open();
  await app.receive(state());
  check(!replayLabel.test(statusCopy()), "Unprobed live connection fell back to replay");
  const copy = await providerReport(app);
  check(/无法|失败|不可用|未能|未知/.test(copy), "A failed health probe was reported as ready: " + copy);
}

async function explicitReplay(app) {
  const beforeDebug = statusCopy();
  check(replayLabel.test(beforeDebug) && /离线|固定台词|回放|offline/i.test(beforeDebug),
    "Missing explicit offline replay notice in the default view: " + beforeDebug);
  const copy = await providerReport(app);
  check(/离线|offline|回放/i.test(copy) && !liveReadyLabel.test(beforeDebug + " " + copy), "Offline provider health mislabeled: " + copy);
  return copy;
}

async function warmingHealth(app) {
  const copy = await providerReport(app);
  check(!replayLabel.test(statusCopy()) && !liveReadyLabel.test(statusCopy() + " " + copy), "Warming live provider mislabeled: " + copy);
  check(/(?:TTS|语音).*(?:未就绪|未准备|准备中|预热|warming|not ready)/i.test(copy),
    "TTS row did not report the warming engine: " + copy);
  return copy;
}

async function readyHealth(app) {
  const copy = await providerReport(app);
  check(!replayLabel.test(statusCopy()), "Live provider mislabeled as replay");
  for (const channel of ["Chat", "Vision", "TTS"]) {
    const tail = copy.split(new RegExp("\\b" + channel + "\\b", "i"))[1];
    const row = tail?.split(/\b(?:Chat|Vision|TTS)\b/i)[0] ?? "";
    check(/可连接|已连接|已就绪|可用|ready/i.test(row) && !/不可|未就绪|离线|预热/i.test(row), channel + " did not report ready: " + copy);
  }
  return copy;
}

async function reconnect(app) {
  const previous = app.ws;
  const token = "fixture-same-tab";
  await app.receive(state({ control_token: token }));
  await submit("断线前的私聊");
  check(chat().includes("断线前的私聊"), "Missing private text before disconnect");
  const closedAt = app.now;
  await act(async () => previous.close(1006));
  check(!host.textContent.includes("断线前的私聊"), "Disconnected page retained private text");
  check(!enabled(select('form [type="submit"]')), "Send enabled while disconnected");
  check(!enabled(button(claimName)), "Disconnected tab offered a takeover");
  if (app.ws === previous) await app.advance(30_000);
  check(app.ws !== previous, "No automatic replacement WebSocket after disconnect");
  await app.open();
  const auth = app.ws.sent.filter(m => m.type === "control.auth");
  check(auth.length === 1 && auth[0].control_token === token, "Replacement socket did not authenticate the same tab");
  check(!app.ws.url.includes(token) && !app.ws.sent.some(m => m.type === "control.reclaim"), "Reconnect exposed the token in the URL or auto-reclaimed");
  check(!enabled(select('form [type="submit"]')), "Socket open enabled private chat before the first mode.state");
  await app.receive(state());
  await submit("重连后的私聊");
  check(app.ws.sent.some(m => m.type === "user.message" && m.text === "重连后的私聊"), "Reauthenticated tab cannot send");
  return "Replacement WebSocket at " + (app.ws.createdAt - closedAt) + " ms; one in-band control.auth; private send after mode.state";
}

async function onlineOwner(app) {
  check(!enabled(await findAction(claimName)), "Takeover enabled while another controller is online");
  await submit("旁观者不能发送的私话");
  check(!app.ws.sent.some(m => ["control.reclaim", "user.message"].includes(m.type)), "Spectator sent a takeover or private message");
}

async function retryBackoff(app) {
  async function retry(delay) {
    const previous = app.ws;
    await act(async () => previous.close(1006));
    await app.advance(delay - 1);
    check(app.ws === previous, "Retried before the scheduled delay");
    await app.advance(1);
    check(app.ws !== previous, "Missed retry after " + delay + " ms");
  }
  for (const delay of [1000, 2000, 4000, 8000, 8000]) await retry(delay);
  await app.open();
  await app.receive(state());
  await retry(1000);
}

async function slowModel(app) {
  await submit("慢模型测试");
  await app.advance(3000);
  check(!/语音准备/.test(subtitle()), "Silent model was labelled as a speech delay");
  await app.advance(1500);
  check(subtitle().includes("模型思考中"), "No long model wait status");
  await app.receive({ type: "turn.stage", mode: "private", mode_epoch: 1, turn_id: 1, stage: "synthesizing" });
  check(subtitle().includes("本地语音准备中"), "Real synthesizing stage did not update the subtitle");
}

async function ownerUnknown(app) {
  check(!enabled(await findAction(claimName)), "An unknown controller_online was treated as offline");
  check(!app.ws.sent.some(m => m.type === "control.reclaim"), "Unconfirmed ownership triggered automatic takeover");
}

async function requestClaim(app) {
  await app.advance(8000);
  check(!app.ws.sent.some(m => m.type === "control.reclaim"), "Spectator reclaimed without user action");
  const claim = await findAction(claimName);
  check(enabled(claim), "Offline paired controller: no enabled explicit takeover action");
  await click(claim);
  if (!app.ws.sent.some(m => m.type === "control.reclaim")) {
    const confirm = button(/确认.*接管|确定.*接管|^确认$|^确定$/);
    if (enabled(confirm)) await click(confirm);
  }
  check(app.ws.sent.filter(m => m.type === "control.reclaim").length === 1, "Expected exactly one control.reclaim frame");
  check(!enabled(select('form [type="submit"]')), "Private input enabled before the server granted control");
}

async function reclaimGranted(app) {
  await requestClaim(app);
  await app.receive({ type: "control.granted", mode_epoch: 1, control_token: "fixture-new-owner" }, state());
  await submit("接管后可以发送");
  check(app.ws.sent.some(m => m.type === "user.message" && m.text === "接管后可以发送"), "Granted tab cannot send private messages");
  check(sessionStorage.getItem("presence_control_token") === "fixture-new-owner", "Granted token not saved for this tab");
  check(!localStorage.getItem("presence_control_token"), "Granted token leaked to shared storage");
}

async function reclaimDenied(app) {
  await requestClaim(app);
  await app.receive({ type: "control.denied", action: "control.reclaim", reason: "controller_online", controller_online: true, mode_epoch: 1 });
  await submit("接管被拒后的私话");
  check(!app.ws.sent.some(m => m.type === "user.message"), "Denied tab sent a private message");
  check(!enabled(button(claimName)), "Takeover still enabled after controller_online denial");
}

async function localOnlyClaim(app) {
  await requestClaim(app);
  await app.receive({ type: "control.denied", action: "control.reclaim", reason: "loopback_required", controller_online: false, mode_epoch: 1 });
  const alert = select('[role="alert"]');
  check(visible(alert) && /本机|这台电脑|本地/.test(alert.innerText), "Local-only denial did not explain where to reclaim");
  await submit("本机限制拒绝后的私话");
  check(!app.ws.sent.some(m => m.type === "user.message"), "Local-only denial unlocked private chat");
}

async function earlyText(app) {
  await ask(app);
  const text = "这句话在语音之前到达。";
  await app.receive(sentence(text));
  check(count(chat(), text) === 1, "Chat did not show segment.text before any audio frame");
  check(subtitle() === text, "Stage did not show segment.text before any audio frame");
  check(spoken(app).length === 0, "Receiving text falsely acknowledged speech");
  await app.receive(sentence(text), sentence(text, 2));
  check(count(chat(), text) === 2, "Same segment must deduplicate; different segment IDs may have identical text");
}

async function dedupAfterPlayback(app) {
  await ask(app);
  const text = "这句话只记一次。";
  await app.receive(sentence(text), sentence(text));
  await playSegment(app, text);
  await app.finishAudio();
  check(spoken(app).length === 1, "Missing spoken acknowledgement from real PCM playback");
  await app.receive(sentence(text), done());
  check(count(chat(), text) === 1, "Redelivered text, segment.begin or playback acknowledgement duplicated the reply");
}

async function subtitleDeadline(app, doneFirst) {
  await ask(app);
  const text = "本轮最后一句字幕。";
  await app.receive(sentence(text));
  await playSegment(app, text);
  check(subtitle() === text, "Subtitle did not show the sentence when playback began: " + subtitle());
  if (doneFirst) await app.receive(done());
  else await app.finishAudio();
  await app.advance(900);
  check(subtitle() === text, "A single completion signal prematurely cleared the subtitle");
  if (doneFirst) await app.finishAudio();
  else await app.receive(done());
  check(spoken(app).length === 1, "The PCM source did not finish");
  await app.advance(499);
  check(subtitle() === text, "Subtitle disappeared before 500 ms: " + subtitle());
  let elapsed = 499;
  while (elapsed < 800 && subtitle() === text) {
    await app.advance(1);
    elapsed++;
  }
  check(subtitle() === "", "Subtitle still present at 800 ms: " + subtitle());
  check(count(chat(), text) === 1, "Clearing the subtitle removed or duplicated chat history");
  return "Subtitle cleared at " + elapsed + " ms after both completion signals (controlled clock)";
}

async function oldTurn(app) {
  await ask(app);
  await app.receive(sentence("上一轮字幕"), done());
  await app.advance(499);
  await submit("开始下一轮");
  const next = { ...turn, turn_id: 2 };
  const text = "新一轮沿用段号一。";
  await app.receive(state({ turn_id: 2 }), sentence(text, 1, next), done(), sentence("过期回复", 2),
    sentence("已撤销的观察回复", 2, { ...next, obs_id: "not-active" }), ttsError("迟到的错误"));
  await app.advance(801);
  check(subtitle() === text && count(chat(), text) === 1, "An old deadline or frame erased the new turn");
  for (const old of ["过期回复", "已撤销的观察回复", "迟到的错误"]) check(!host.textContent.includes(old), "Stale frame surfaced: " + old);
}

async function ttsFailure(app) {
  await ask(app);
  const first = "第一句已经生成。", last = "余下的文字也要送达。", error = "语音合成暂时不可用。";
  await app.receive(sentence(first));
  check(chat().includes(first), "Missing model text before TTS failure");
  await app.receive(ttsError(error));
  check(count(chat(), first) === 1, "TTS failure erased the generated reply");
  check(host.innerText.includes(error) && !host.innerText.includes("undefined"), "turn.error.message was not displayed");
  await app.receive(sentence(last, 2), done(2));
  await app.advance(1000);
  check(count(chat(), first) === 1 && count(chat(), last) === 1, "TTS failure lost text before or after the error");
  check(!app.ws.sent.some(m => m.type === "playback.ack" && m.status === "spoken"), "Failed TTS was recorded as spoken");
}

async function privacyCut(app) {
  const question = "私聊问题标记", text = "私密字幕标记", draft = "尚未发出的草稿", late = "迟到的私密文字";
  await ask(app, question);
  await app.receive(sentence(text));
  await playSegment(app, text);
  check(chat().includes(text) && subtitle() === text, "Missing private chat or active subtitle before cut");
  await typeIntoForm(draft);
  const cut = await findAction(cutName);
  check(enabled(cut), "Cannot find the App's privacy cut action");
  await click(cut);
  check(app.ws.sent.some(m => m.type === "privacy.cut" && m.mode_epoch === 1), "No privacy.cut from the App");
  function assertPurged() {
    for (const secret of [question, text, draft, late]) {
      check(!host.textContent.includes(secret) && !input().value.includes(secret), "Private content survived: " + secret);
    }
  }
  assertPurged(); // before any server acknowledgement
  await app.receive(state({ mode: "public", mode_epoch: 2, turn_id: 1 }), sentence(late), ttsError(late), done(),
    sentence(late, 2, { ...turn, mode_epoch: 2 })); // current epoch but wrong mode
  await app.finishAudio();
  check(spoken(app).length === 0, "Completion of cut private audio was acknowledged as spoken");
  await app.advance(1000);
  assertPurged();
  await app.receive(state({ mode_epoch: 3, turn_id: 1 }));
  assertPurged(); // hiding the DOM until private mode returns would leak here
}

async function demotion(app) {
  const text = "权限变化时的私聊文字", error = "这一轮的语音错误详情";
  await ask(app);
  await app.receive(sentence(text), ttsError(error));
  check(chat().includes(text) && host.innerText.includes(error), "Private text and error must be present before demotion");
  await app.receive(spectator(true), sentence("失去主控后到达的私话", 2));
  check(![text, error, "失去主控后到达的私话"].some(secret => host.textContent.includes(secret)), "Demoted spectator retained private reply or error");
  await app.receive(state({ mode: "public", mode_epoch: 2, is_controller: false }));
  const publicTurn = { mode: "public", mode_epoch: 2, turn_id: 2 };
  await submit("公开提问");
  await app.receive(sentence("公开回复仍然可见", 1, publicTurn));
  check(chat().includes("公开回复仍然可见"), "Public replies also disappeared for the spectator");
}

async function interruptedSubtitle(app) {
  const secret = "私聊即将淡出的字幕";
  await ask(app);
  await app.receive(sentence(secret));
  await playSegment(app, secret);
  const original = select(".subtitle-bar");
  original.getAnimations().forEach(a => a.finish());
  check(+getComputedStyle(original).opacity === 1, "Line did not reach full opacity");
  await act(async () => window.dispatchEvent(new KeyboardEvent("keydown", {key:"Escape"})));
  check(app.ws.sent.some(m => m.type === "turn.interrupt" && m.turn_id === 1), "Esc did not retire the turn");
  check(original.isConnected && original.getAttribute("aria-hidden") === "true", "No detached, non-announced subtitle tail");
  const transition = original.getAnimations().find(a => a.transitionProperty === "opacity");
  check(transition && transition.effect.getTiming().duration === 170, "Missing 170 ms opacity transition");
  transition.pause();
  transition.currentTime = 85;
  const halfway = +getComputedStyle(original).opacity;
  check(halfway > .4 && halfway < .6, "No intermediate opacity: " + halfway);
  await click(await findAction(cutName));
  check(!original.isConnected && !host.textContent.includes(secret), "Privacy left the fading private line in the DOM");
  await app.advance(200);
  check(!host.textContent.includes(secret), "Old transition restored private content");
  return "85 ms opacity = " + halfway.toFixed(3) + "; privacy removed the node before acknowledgement";
}

async function memoryPrivacy(app) {
  const secret = "秘密的红茶预算";
  const key = "pref:budget:红茶";
  const reply = { type: "memory.items", mode: "private", mode_epoch: 1, items: [{ slot_key: key, content: secret }] };
  check(!app.ws.sent.some(f => f.type === "memory.list"), "Private facts fetched before opening");
  await click(button(/记忆管理/));
  check(app.ws.sent.some(f => f.type === "memory.list" && f.mode_epoch === 1), "Open did not request private facts");
  await app.receive(reply);
  check(host.innerText.includes(secret), "Active fact was not displayed");
  await click(button(/删除|忘掉/));
  check(app.ws.sent.some(f => f.type === "memory.delete" && f.slot_key === key && f.mode_epoch === 1), "Wrong delete scope");
  await app.receive({ ...reply, items: [] });
  check(!host.textContent.includes(secret), "Deleted fact remained");
  await app.receive(reply);
  await click(await findAction(cutName));
  check(!host.textContent.includes(secret), "Private memory survived local cut");
  await app.receive(reply, state({ mode: "public", mode_epoch: 2, is_controller: true }));
  check(!host.textContent.includes(secret) && !button(/记忆管理/), "Late private listing restored public UI");
  await app.receive(state({ mode_epoch: 3 }), { ...reply, mode_epoch: 3 });
  check(!host.textContent.includes(secret), "Unsolicited listing reopened a closed manager");
  await click(button(/记忆管理/));
  await app.receive({ ...reply, mode_epoch: 3 }, state({ mode_epoch: 3, is_controller: false }), { ...reply, mode_epoch: 3 });
  check(!host.textContent.includes(secret) && !button(/记忆管理/), "Demoted tab retained memory contents");
}

const cases = [
  ["私聊主控展开后可删记忆，切公开和降级后丢弃迟到列表", memoryPrivacy],
  ["空聊天、首条消息、切公开、恢复再发，舞台矩形精确相同", stableStage],
  ["非空字幕与可见聊天记录及整个输入区相交面积为零", separateSubtitleAndChat],
  ["调试默认收起，展开和收回会改变可见内容", debugPanel,
    { initial: state({ last_public_request_payload: { marker: "fixture-public-request" } }) }],
  ["等待连接或健康探测失败时不自动显示 replay", startWithoutReplay, { initial: null, health: null }],
  ["显式 replay 对用户可见，离线就绪不冒充 live_ready", explicitReplay,
    { initial: state({ provider_mode: "replay" }), health: providerHealth({ replay: true }) }],
  ["本地语音预热时 overall_ready 与 live_ready 分开显示", warmingHealth,
    { health: providerHealth({ warming: true }) }],
  ["实时服务就绪时展示三个通道的健康状态", readyHealth],
  ["摄像头错误与舞台标记不重叠，关闭提示保留舞台标记", cameraErrorLayout],
  ["断线清理私聊，同一标签页重连后带原凭证认证", reconnect],
  ["连续断线按 1、2、4、8 秒退避，服务恢复后重置", retryBackoff],
  ["静默模型只提示思考，真正进入合成才提示准备语音", slowModel],
  ["其他主控在线时旁观者不能接管或发送私聊", onlineOwner, { initial: spectator(true) }],
  ["主控在线状态尚未确认时没有接管入口", ownerUnknown, { initial: state({ is_controller: false, controller_online: undefined }) }],
  ["旧主控离线时手动接管，获准后才可发私聊", reclaimGranted, { initial: spectator(false) }],
  ["接管时原主控重新上线，被拒后保持旁观", reclaimDenied, { initial: spectator(false) }],
  ["服务端要求从本机接管时显示原因并保持旁观", localOnlyClaim, { initial: spectator(false) }],
  ["segment.text 先于语音显示，按段号去重", earlyText],
  ["文本重投、语音开始及播完确认只留一份回复", dedupAfterPlayback],
  ["turn.done 先于播完确认，字幕在 500–800 ms 内清空", app => subtitleDeadline(app, true)],
  ["播完确认先于 turn.done，字幕在 500–800 ms 内清空", app => subtitleDeadline(app, false)],
  ["下一轮复用段号，旧轮结束、错误及计时器不能清掉新字幕", oldTurn],
  ["TTS 失败显示 message，保留已到和后续的模型文字", ttsFailure],
  ["本地切公开立刻清空私聊、草稿和字幕，迟到帧不能恢复", privacyCut],
  ["Esc 字幕淡出到一半再避嫌，私密节点当场移除", interruptedSubtitle],
  ["失去主控时清空私聊与错误，仍能看公开回复", demotion],
];

const results = [];
// Sample the actual Web Audio graph. Suspend exactly on render-quantum boundaries
// so changes are scheduled at known sample indices, without a physical audio device.
async function nativeCutEnvelopes() {
  const rate = 24000, NativeContext = window.AudioContext;
  let ctx;
  window.AudioContext = class extends OfflineAudioContext {
    constructor() { super(1, 8192, rate); ctx = this; }
    get state() { return "running"; }
    get audioWorklet() { return undefined; } // Exercise the BufferSource fallback's gain envelopes.
  };
  const reports = [];
  try {
    for (const kind of ["stopActive", "stopTurn+new", "privacy", "privacy-during-two-turns"]) {
      const acks = [], player = new PcmPlayer(ack => acks.push(ack));
      const play = (epoch, turn, level) => {
        const data = new Int16Array(8192).fill(level * 32768);
        const pcm = btoa(String.fromCharCode(...new Uint8Array(data.buffer)));
        check(player.beginSegment(epoch, turn, 1) && player.enqueuePcmBase64(epoch, turn, 1, pcm), "PCM rejected");
        player.markSegmentEnd(epoch, turn, 1);
      };
      try {
        play(1, 1, .5);
        const cut = ctx.suspend(1536 / rate);
        const crossing = kind === "privacy-during-two-turns" ? ctx.suspend(3072 / rate) : null;
        const output = ctx.startRendering();
        await cut;
        const at = Math.round(ctx.currentTime * rate);
        if (kind === "privacy") player.instantPrivacyCutoff();
        else if (kind === "stopActive") player.stopActive();
        else player.stopTurn(1);
        check(!player.isPlaying && !player.beginSegment(1, 1, 2), "Retired turn still accepts audio");
        if (kind === "stopTurn+new" || crossing) play(1, 2, .125);
        await ctx.resume();
        if (crossing) {
          await crossing;
          player.instantPrivacyCutoff();
          play(2, 3, .0625);
          await ctx.resume();
        }
        const samples = (await output).getChannelData(0);
        const level = ms => samples[at + Math.round(ms * rate / 1000)];
        const near = (ms, expected) => check(Math.abs(level(ms) - expected) < .001,
          kind + " at " + ms + " ms: " + level(ms) + " expected " + expected);
        near(-2, .5);
        if (kind === "privacy") {
          near(10, .25); near(20, 0); near(95, 0);
        } else if (crossing) {
          near(24, .5 * (1 - 24/95));
          near(52, .5 * (1 - 52/95) + .125);
          near(74, .0625); near(96, 0); near(120, .0625);
        } else {
          const fresh = kind === "stopTurn+new" ? .125 : 0; // New turn is audible after its 45 ms prebuffer.
          near(5, .5 * (1 - 5/95)); near(47.5, .25 + fresh);
          near(94, .5 / 95 + fresh); near(95, fresh); near(150, fresh);
        }
        check(!acks.some(a => a.turn_id === 1 || (crossing && a.turn_id === 2)), "Retired PCM was acknowledged");
        reports.push(kind + " @10/47.5/95ms=" + [10,47.5,95].map(ms => level(ms).toFixed(4)).join("/"));
      } finally { player.dispose(); }
    }
    return reports.join(" · ");
  } finally { window.AudioContext = NativeContext; }
}
try { results.push({ name: "真实 Web Audio 样本验证普通 95 ms、隐私 20 ms、重叠淡出及新轮隔离", detail: await nativeCutEnvelopes() }); }
catch (error) { results.push({ name: "真实 Web Audio 样本验证普通 95 ms、隐私 20 ms、重叠淡出及新轮隔离", error: String(error?.message ?? error) }); }

async function nativePlaybackWorklet() {
  const rate = 48000, inputRate = 32000, NativeContext = window.AudioContext;
  const starts = [], acks = [];
  let ctx, loaded;
  window.AudioContext = class extends OfflineAudioContext {
    constructor() {
      super(1, 12000, rate);
      ctx = this;
      const add = this.audioWorklet.addModule.bind(this.audioWorklet);
      this.audioWorklet.addModule = (...args) => { loaded = add(...args); return loaded; };
    }
    get state() { return "running"; }
    createBufferSource() { throw Error("Playback unexpectedly used BufferSource"); }
  };
  const player = new PcmPlayer(ack => acks.push(ack), (...start) => starts.push(start));
  try {
    const wave = time => .55 * Math.cos(2 * Math.PI * 440 * time);
    const input = Int16Array.from({ length: 4097 }, (_, i) => Math.round(32768 * wave(i / inputRate)));
    check(player.beginSegment(1, 3, 1), "PcmPlayer rejected the segment");
    for (let start = 0; start < input.length; start += 683) {
      const part = input.subarray(start, start + 683);
      const encoded = btoa(String.fromCharCode(...new Uint8Array(part.buffer, part.byteOffset, part.byteLength)));
      check(player.enqueuePcmBase64(1, 3, 1, encoded, inputRate), "PcmPlayer rejected a PCM fragment");
    }
    player.markSegmentEnd(1, 3, 1);
    check(loaded, "Playback has not tried to load its AudioWorklet");
    await loaded;
    const audio = (await ctx.startRendering()).getChannelData(0);
    for (let n = 0; n < 40 && acks.length < 1; n++) await new Promise(r => setTimeout(r, 10));
    const onset = audio.findIndex(sample => sample !== 0);
    check(onset >= .04 * rate && onset <= .06 * rate, "AudioWorklet onset outside jitter window: " + onset);
    let maxError = 0;
    for (let i = 0; i <= Math.floor((input.length - 1) * rate / inputRate); i++) {
      maxError = Math.max(maxError, Math.abs(audio[onset + i] - wave(i / rate)));
    }
    check(maxError < .0006, "32 kHz fragment seam error: " + maxError);
    check(starts.length === 1 && starts[0][3] === onset / rate, "Segment starts at the render-frame boundary");
    check(acks.length === 1 && acks[0].status === "spoken" && acks[0].turn_id === 3,
      "Expected a single acknowledgment after the end marker and final PCM");
    return `32→48 kHz sample error ${maxError.toFixed(5)}, onset ${onset / rate * 1000} ms`;
  } finally {
    player.dispose();
    window.AudioContext = NativeContext;
  }
}
try { results.push({ name: "真实 AudioWorklet 连续播放重采样、45 ms 预缓冲、口型起点和段尾回执", detail: await nativePlaybackWorklet() }); }
catch (error) { results.push({ name: "真实 AudioWorklet 连续播放重采样、45 ms 预缓冲、口型起点和段尾回执", error: String(error?.message ?? error) }); }

// Exercise the shipping AudioWorklet in Edge's real audio rendering thread. The
// browser permissions policy blocks physical devices; only this buffer can enter.
async function nativeMicFrames() {
  const NativeContext = window.AudioContext;
  const media = navigator.mediaDevices;
  const previous = Object.getOwnPropertyDescriptor(media, "getUserMedia");
  const recorder = new WavRecorder();
  let rendering, stops = 0, samples = 0, error;
  const track = { stop() { stops++; } };
  const stream = { getTracks: () => [track], getAudioTracks: () => [track] };
  const received = [];
  try {
    Object.defineProperty(media, "getUserMedia", {configurable:true, value: async () => stream});
    window.AudioContext = class extends OfflineAudioContext {
      constructor() { super(1, 44100, 44100); rendering = this; }
      get state() { return "running"; }
      close() { return Promise.resolve(); }
      createScriptProcessor() { throw Error("worklet fallback"); }
      createMediaStreamSource(s) {
        check(s === stream, "Unexpected microphone source");
        const source = this.createBufferSource();
        source.buffer = this.createBuffer(1, 44100, 44100);
        source.buffer.getChannelData(0).fill(.25);
        source.start();
        return source;
      }
    };
    await recorder.start(() => {}, reason => { error = reason; }, pcm => {
      received.push(pcm); samples += pcm.length;
    });
    check(!error, "AudioWorklet did not load: " + error);
    const silentOutput = await rendering.startRendering();
    // The render thread can post the last block just after startRendering resolves.
    for (let n = 0; n < 40 && samples < 16000; n++) await new Promise(r => setTimeout(r, 10));
    check(samples === 16000 && received.length === 50, "Lost render-thread samples: " + samples);
    check(received.every(frame => frame.length === 320 && frame.every(x => Math.abs(x-.25)<1e-5)), "Corrupt resampling across render quanta");
    check(silentOutput.getChannelData(0).every(x => x === 0), "Microphone leaked to audio destination");
    recorder.cancel();
    check(stops === 1, "Microphone track did not close");
    return "44.1 kHz → 50 × 320 samples at 16 kHz; speaker output zero";
  } finally {
    recorder.cancel();
    window.AudioContext = NativeContext;
    if (previous) Object.defineProperty(media, "getUserMedia", previous);
    else delete media.getUserMedia;
  }
}
try { results.push({ name: "真实 AudioWorklet 连续采集、跨帧重采样且零监听外放", detail: await nativeMicFrames() }); }
catch (error) { results.push({ name: "真实 AudioWorklet 连续采集、跨帧重采样且零监听外放", error: String(error?.message ?? error) }); }
for (const [name, run, options] of cases) {
  try { results.push({ name, detail: await withApp(run, options) }); }
  catch (error) { results.push({ name, error: String(error?.message ?? error) }); }
}
await report("/results", { method: "POST", body: JSON.stringify({ results, viewport: { width: innerWidth, height: innerHeight } }) });
