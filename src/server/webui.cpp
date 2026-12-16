// The page `metal-g4 serve --web` serves at GET /: a minimal chat client for the server's own
// OpenAI-compatible API (streaming /v1/chat/completions). No build step, no external requests; the
// chat lives in the browser's localStorage. Stop = abort the fetch, which the server treats like any
// client disconnect (the computed prompt stays cached).
#include "server/webui.h"

namespace g4 {

const char* web_ui_html() {
  return R"HTML(<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>metal-g4</title>
<style>
:root { --bg:#161618; --panel:#1f1f23; --line:#333338; --ink:#ececec; --mute:#8a8a90; --acc:#338ced; --user:#1b2a3d; }
* { box-sizing:border-box; }
html, body { margin:0; height:100%; background:var(--bg); color:var(--ink); font:15px/1.55 -apple-system, Helvetica, Arial, sans-serif; }
body { display:flex; flex-direction:column; }
header { display:flex; gap:8px; align-items:center; padding:8px 14px; border-bottom:1px solid var(--line); }
header b { font-weight:600; } header .model { color:var(--mute); font-size:13px; flex:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
button { background:var(--panel); color:var(--ink); border:1px solid var(--line); border-radius:7px; padding:5px 11px; font:inherit; font-size:13px; cursor:pointer; }
button:hover { border-color:#55555c; } button.primary { background:var(--acc); border-color:var(--acc); color:#fff; }
#settings { display:none; padding:10px 14px; border-bottom:1px solid var(--line); background:var(--panel); gap:10px; flex-wrap:wrap; }
#settings.open { display:flex; }
#settings label { font-size:13px; color:var(--mute); display:flex; flex-direction:column; gap:3px; }
#settings textarea { width:min(640px, 90vw); height:90px; }
#settings input[type=number] { width:90px; }
input, textarea { background:var(--bg); color:var(--ink); border:1px solid var(--line); border-radius:7px; padding:6px 8px; font:inherit; }
#log { flex:1; overflow-y:auto; padding:16px 0; }
.msg { max-width:780px; margin:0 auto 14px; padding:0 16px; }
.msg .who { font-size:12px; color:var(--mute); margin-bottom:2px; display:flex; gap:10px; }
.msg .who a { color:var(--mute); cursor:pointer; text-decoration:none; } .msg .who a:hover { color:var(--ink); }
.msg .body { white-space:pre-wrap; word-wrap:break-word; }
.msg.user .body { background:var(--user); border-radius:10px; padding:8px 12px; }
.msg .body em { color:#b9b9c4; } .msg .body q { color:#f0d28a; quotes:none; }
.msg img { max-height:180px; max-width:100%; border-radius:8px; margin:4px 6px 4px 0; display:inline-block; }
.msg details { color:var(--mute); font-size:13px; margin-bottom:4px; white-space:pre-wrap; }
.msg .stats { font-size:12px; color:var(--mute); margin-top:3px; }
.msg .err { color:#eb6263; }
footer { border-top:1px solid var(--line); padding:10px 14px; }
#row { max-width:780px; margin:0 auto; display:flex; gap:8px; align-items:flex-end; }
#input { flex:1; resize:none; min-height:42px; max-height:40vh; }
#thumbs img { height:54px; border-radius:6px; margin:0 6px 6px 0; cursor:pointer; }
#thumbs { max-width:780px; margin:0 auto; }
</style></head><body>
<header><b>metal-g4</b><span class="model" id="model"></span>
<button id="new">New chat</button><button id="gear">Settings</button></header>
<div id="settings">
<label>System prompt<textarea id="system" placeholder="optional"></textarea></label>
<label>Temperature<input id="temp" type="number" step="0.05" min="0" placeholder="server"></label>
<label>Min-p<input id="minp" type="number" step="0.01" min="0" max="1" placeholder="server"></label>
<label>Max tokens<input id="maxtok" type="number" min="1" placeholder="server"></label>
<label>Thinking<select id="think"><option value="">server default</option><option value="1">on</option><option value="0">off</option></select></label>
</div>
<div id="log"></div>
<footer><div id="thumbs"></div><div id="row">
<button id="attach" title="Attach an image (needs serve --vision)">Image</button>
<input id="file" type="file" accept="image/*" multiple hidden>
<textarea id="input" rows="1" placeholder="Message (Enter sends, Shift+Enter: new line)"></textarea>
<button id="send" class="primary">Send</button></div></footer>
<script>
const $ = id => document.getElementById(id);
const KEY = "metal-g4-chat";
let st = { messages: [], system: "", temp: "", minp: "", maxtok: "", think: "" };
let pending = [], ctrl = null;
try { Object.assign(st, JSON.parse(localStorage.getItem(KEY) || "{}")); } catch (e) {}
for (const k of ["system", "temp", "minp", "maxtok", "think"]) { $(k).value = st[k]; $(k).onchange = () => { st[k] = $(k).value; save(); }; }

function save() {
  try { localStorage.setItem(KEY, JSON.stringify(st)); }
  catch (e) { console.warn("chat too large for localStorage", e); }
}
function esc(s) { return s.replace(/[&<>]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c])); }
function fmt(s) {  // minimal styling: *actions* and "dialogue"
  return esc(s).replace(/\*([^*\n]+)\*/g, "<em>*$1*</em>").replace(/("[^"\n]+")|(“[^”\n]+”)/g, "<q>$&</q>");
}
function render() {
  const log = $("log"), stick = log.scrollHeight - log.scrollTop - log.clientHeight < 60;
  log.innerHTML = "";
  st.messages.forEach((m, i) => {
    const d = document.createElement("div");
    d.className = "msg " + m.role;
    const last = i === st.messages.length - 1;
    let acts = `<a data-a="del" data-i="${i}">delete</a>`;
    if (m.role === "user") acts = `<a data-a="edit" data-i="${i}">edit</a>` + acts;
    if (m.role === "assistant" && last && !ctrl) acts = `<a data-a="regen">regenerate</a><a data-a="cont">continue</a>` + acts;
    d.innerHTML = `<div class="who"><span>${m.role === "user" ? "You" : "Model"}</span>${ctrl && last ? "" : acts}</div>` +
      (m.reasoning ? `<details${m.content ? "" : " open"}><summary>thinking</summary>${esc(m.reasoning)}</details>` : "") +
      (m.images || []).map(u => `<img src="${u}">`).join("") +
      `<div class="body">${fmt(m.content || "")}${m.error ? `<span class="err">${esc(m.error)}</span>` : ""}</div>` +
      (m.stats ? `<div class="stats">${esc(m.stats)}</div>` : "");
    log.appendChild(d);
  });
  if (stick) log.scrollTop = log.scrollHeight;
  $("send").textContent = ctrl ? "Stop" : "Send";
  $("thumbs").innerHTML = pending.map((u, i) => `<img src="${u}" data-i="${i}" title="remove">`).join("");
}
function apiMessages() {
  const out = [];
  if (st.system.trim()) out.push({ role: "system", content: st.system });
  for (const m of st.messages) {
    if (m.error && !m.content) continue;
    if (m.images && m.images.length)
      out.push({ role: m.role, content: [...m.images.map(u => ({ type: "image_url", image_url: { url: u } })),
                                         { type: "text", text: m.content }] });
    else out.push({ role: m.role, content: m.content });
  }
  return out;
}
// Streams into the last message (an assistant message; continuing appends to it).
async function generate() {
  const m = st.messages[st.messages.length - 1];
  delete m.error; delete m.stats;
  const body = { messages: apiMessages(), stream: true };
  if (st.temp !== "") body.temperature = +st.temp;
  if (st.minp !== "") body.min_p = +st.minp;
  if (st.maxtok !== "") body.max_tokens = +st.maxtok;
  if (st.think !== "") body.chat_template_kwargs = { enable_thinking: st.think === "1" };
  if (!m.content) body.messages.pop();  // an empty assistant message is a fresh reply, not a continuation
  ctrl = new AbortController();
  render();
  try {
    const r = await fetch("/v1/chat/completions", { method: "POST", body: JSON.stringify(body), signal: ctrl.signal,
                                                     headers: { "Content-Type": "application/json" } });
    if (!r.ok) { const j = await r.json().catch(() => ({})); throw new Error((j.error && j.error.message) || r.statusText); }
    const rd = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await rd.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let k;
      while ((k = buf.indexOf("\n\n")) >= 0) {
        const ev = buf.slice(0, k); buf = buf.slice(k + 2);
        if (!ev.startsWith("data: ") || ev === "data: [DONE]") continue;
        const j = JSON.parse(ev.slice(6));
        if (j.error) throw new Error(j.error.message || "server error");
        const d = j.choices && j.choices[0] && j.choices[0].delta;
        if (d && d.content) m.content = (m.content || "") + d.content;
        if (d && d.reasoning_content) m.reasoning = (m.reasoning || "") + d.reasoning_content;
        if (j.timings) {
          const t = j.timings;
          m.stats = `${t.predicted_n} tokens · ${t.predicted_per_second.toFixed(1)} tok/s · prompt: ${t.prompt_n} computed` +
                    ` in ${(t.prompt_ms / 1000).toFixed(2)} s, ${t.cache_n} cached`;
        }
        render();
      }
    }
  } catch (e) {
    if (e.name !== "AbortError") m.error = (m.content ? "\n" : "") + "Error: " + e.message;
  }
  ctrl = null;
  if (!m.content && !m.error) st.messages.pop();  // stopped before anything arrived
  save(); render();
}
function send() {
  if (ctrl) { ctrl.abort(); return; }
  const text = $("input").value;
  if (!text.trim() && !pending.length) {
    if (st.messages.length && st.messages[st.messages.length - 1].role === "user") { st.messages.push({ role: "assistant", content: "" }); generate(); }
    return;
  }
  st.messages.push({ role: "user", content: text, images: pending });
  pending = []; $("input").value = ""; resize();
  st.messages.push({ role: "assistant", content: "" });
  save(); generate();
}
function resize() { const t = $("input"); t.style.height = "auto"; t.style.height = t.scrollHeight + 2 + "px"; }

$("send").onclick = send;
$("input").oninput = resize;
$("input").onkeydown = e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } };
$("gear").onclick = () => $("settings").classList.toggle("open");
$("new").onclick = () => { if (ctrl) ctrl.abort(); if (!st.messages.length || confirm("Start a new chat? The current one is deleted.")) { st.messages = []; save(); render(); } };
$("attach").onclick = () => $("file").click();
$("file").onchange = async () => {
  for (const f of $("file").files)
    pending.push(await new Promise(ok => { const r = new FileReader(); r.onload = () => ok(r.result); r.readAsDataURL(f); }));
  $("file").value = ""; render();
};
$("thumbs").onclick = e => { if (e.target.dataset.i !== undefined) { pending.splice(+e.target.dataset.i, 1); render(); } };
$("log").onclick = e => {
  const a = e.target.dataset.a, i = +e.target.dataset.i;
  if (!a || ctrl) return;
  if (a === "del") st.messages.splice(i, 1);
  if (a === "regen") { st.messages[st.messages.length - 1] = { role: "assistant", content: "" }; generate(); return; }
  if (a === "cont") { generate(); return; }
  if (a === "edit") {
    const m = st.messages[i], t = prompt("Edit message", m.content);
    if (t === null) return;
    m.content = t; st.messages.length = i + 1;  // later replies were written for the old text
    st.messages.push({ role: "assistant", content: "" }); save(); generate(); return;
  }
  save(); render();
};
fetch("/v1/models").then(r => r.json()).then(j => {
  const m = j.data[0];
  $("model").textContent = m.id + (m.meta && m.meta.n_ctx ? ` · ${m.meta.n_ctx} context` : "") + (m.meta && m.meta.vision ? " · vision" : "");
  if (!(m.meta && m.meta.vision)) $("attach").style.display = "none";
}).catch(() => {});
render(); $("log").scrollTop = $("log").scrollHeight; $("input").focus();
</script></body></html>
)HTML";
}

}  // namespace g4
