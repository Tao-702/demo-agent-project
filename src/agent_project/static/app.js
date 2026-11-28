"use strict";

const $ = (id) => document.getElementById(id);
const states = new Map();
let sessions = [];
let sessionOffset = 0;
let activeId = null;
let creatingSession = false;
let documentBusy = false;
let documentRevision = 0;
let sourceRevision = 0;
let retrySource = null;
let accessKey = "";
const labels = {pending: "等待索引", ready: "索引完成", failed: "索引失败", deleting: "正在删除"};

class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.status = status;
  }
}

async function api(path, options = {}, timeout = 20000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  try {
    const headers = new Headers(options.headers);
    if (accessKey) headers.set("Authorization", `Bearer ${accessKey}`);
    const response = await fetch(path, {...options, headers, signal: controller.signal});
    if (response.status === 204) return null;
    let data;
    try {
      data = await response.json();
    } catch {
      throw new ApiError("服务返回了无法识别的响应。", response.status);
    }
    if (!response.ok) {
      const detail = Array.isArray(data.detail)
        ? data.detail.map((item) => item.msg).join("；")
        : data.detail;
      throw new ApiError(detail || "请求失败，请稍后重试。", response.status);
    }
    return data;
  } catch (error) {
    if (error.name === "AbortError") throw new ApiError("请求已超时。服务端可能仍在处理，请刷新状态后再操作。");
    if (error instanceof ApiError) throw error;
    throw new ApiError("连接失败，请检查服务是否正在运行。");
  } finally {
    clearTimeout(timer);
  }
}

function jsonRequest(body) {
  return {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)};
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function showError(target, message, action, actionLabel = "重试") {
  target.replaceChildren();
  target.hidden = !message;
  if (!message) return;
  target.append(document.createTextNode(message));
  if (action) {
    const button = element("button", "secondary", actionLabel);
    button.type = "button";
    button.addEventListener("click", action);
    target.append(button);
  }
}

function stateFor(id) {
  if (!states.has(id)) {
    states.set(id, {messages: [], loaded: false, loading: false, pending: false, error: null, draft: "", failed: null});
  }
  return states.get(id);
}

function rememberSession(id) {
  if (!accessKey) {
    try { localStorage.setItem("agent-session-id", id); } catch { /* Storage may be disabled. */ }
  }
}

function renderSessions() {
  $("sessions").replaceChildren();
  for (const session of [...sessions].sort((a, b) => b.created_at.localeCompare(a.created_at))) {
    const button = element("button", "session", session.title);
    button.type = "button";
    button.setAttribute("aria-current", String(session.id === activeId));
    button.append(element("small", "", new Date(session.created_at).toLocaleString("zh-CN", {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit"})));
    button.addEventListener("click", () => selectSession(session.id));
    $("sessions").append(button);
  }
  if (!sessions.length) $("sessions").append(element("p", "muted", "还没有会话"));
}

async function loadSessions(more = false) {
  $("refresh-sessions").disabled = true;
  $("more-sessions").disabled = true;
  showError($("session-error"), null);
  try {
    const offset = more ? sessionOffset : 0;
    const rows = await api(`/sessions?offset=${offset}&limit=50`);
    const previous = more ? sessions : [];
    sessions = [...new Map([...previous, ...rows].map((item) => [item.id, item])).values()];
    sessionOffset = offset + rows.length;
    $("more-sessions").hidden = rows.length < 50;
    renderSessions();
  } catch (error) {
    showError($("session-error"), error.message, () => loadSessions(more));
  } finally {
    $("refresh-sessions").disabled = false;
    $("more-sessions").disabled = false;
  }
}

async function createSession(title) {
  if (creatingSession) return null;
  creatingSession = true;
  $("new-session").disabled = true;
  $("send").disabled = true;
  try {
    const session = await api("/sessions", jsonRequest({title}));
    sessions.push(session);
    stateFor(session.id).loaded = true;
    await selectSession(session.id);
    return session.id;
  } catch (error) {
    showError($("session-error"), error.message, () => createSession(title));
    return null;
  } finally {
    creatingSession = false;
    $("new-session").disabled = false;
    updateComposer();
  }
}

async function allMessages(id) {
  const result = [];
  const deadline = Date.now() + 20000;
  for (let offset = 0; ; offset += 100) {
    const remaining = deadline - Date.now();
    if (remaining <= 0) throw new ApiError("历史记录加载超时，请重试。");
    const page = await api(`/sessions/${id}/messages?offset=${offset}&limit=100`, {}, remaining);
    result.push(...page);
    if (page.length < 100) return result;
    if (offset >= 9900) throw new ApiError("该会话记录过多，请新建会话。");
  }
}

async function selectSession(id) {
  if (activeId) stateFor(activeId).draft = $("message").value;
  activeId = id;
  rememberSession(id);
  renderSessions();
  const state = stateFor(id);
  $("message").value = state.draft;
  $("chat-title").textContent = sessions.find((item) => item.id === id)?.title || "历史会话";
  renderChat();
  if (!state.loaded && !state.loading) await refreshMessages(id);
}

async function refreshMessages(id) {
  const state = stateFor(id);
  state.loading = true;
  state.error = null;
  if (activeId === id) renderChat();
  try {
    const messages = await allMessages(id);
    state.messages = messages;
    state.loaded = true;
  } catch (error) {
    state.error = error.message;
  } finally {
    state.loading = false;
    if (activeId === id) renderChat();
  }
}

function appendAnswer(container, text, sources = []) {
  const sourceMap = new Map(sources.map((source) => [source.id, source]));
  const pattern = /【([0-9a-f-]{36})】/g;
  let offset = 0;
  for (const match of text.matchAll(pattern)) {
    container.append(document.createTextNode(text.slice(offset, match.index)));
    const source = sourceMap.get(match[1]);
    const button = element("button", "citation", source?.filename || "查看来源");
    button.type = "button";
    button.addEventListener("click", () => openSource(match[1]));
    container.append(button);
    offset = match.index + match[0].length;
  }
  container.append(document.createTextNode(text.slice(offset)));
}

function renderChat() {
  const state = activeId ? stateFor(activeId) : null;
  if (!state) return updateComposer();
  const messages = $("messages");
  messages.replaceChildren();
  messages.setAttribute("aria-busy", String(state.pending || state.loading));
  for (const message of state.messages) {
    const article = element("article", `message ${message.role === "user" ? "user" : "assistant"}`);
    article.append(element("p", "message-label", message.role === "user" ? "你" : "Agent"));
    const body = element("div", "message-body");
    if (message.role === "assistant") appendAnswer(body, message.content, message.sources);
    else body.textContent = message.content;
    article.append(body);
    messages.append(article);
  }
  if (state.pending) {
    messages.append(element("p", "muted", "Agent 正在处理消息…"));
  } else if (state.loading) {
    messages.append(element("p", "muted", "正在读取历史记录…"));
  } else if (!state.messages.length) {
    messages.append(element("p", "muted", "会话已准备好，发送第一条消息吧。"));
  }
  if (state.failed) {
    const failure = element("div", "error");
    failure.append(element("p", "", `待确认的消息：${state.failed.text}`));
    failure.append(element("p", "", state.failed.error.message));
    const check = element("button", "secondary", "刷新记录");
    check.disabled = state.loading;
    check.addEventListener("click", () => refreshMessages(activeId));
    failure.append(check);
    if (state.failed.error.status !== 404 && state.failed.error.status !== 422) {
      const retry = element("button", "secondary", "重试同一消息");
      retry.disabled = state.loading;
      retry.addEventListener("click", retryMessage);
      failure.append(retry);
    }
    const edit = element("button", "secondary", "重新编辑");
    edit.disabled = state.loading;
    edit.addEventListener("click", () => {
      $("message").value = state.failed.text;
      state.draft = state.failed.text;
      state.failed = null;
      renderChat();
      $("message").focus();
    });
    failure.append(edit);
    messages.append(failure);
  }
  showError($("chat-error"), state.error, state.error ? () => refreshMessages(activeId) : null, "刷新记录");
  updateComposer();
  messages.scrollTop = messages.scrollHeight;
}

function updateComposer() {
  const state = activeId ? stateFor(activeId) : null;
  const busy = creatingSession || state?.pending || state?.loading;
  $("send").disabled = Boolean(busy);
  $("send").textContent = state?.pending ? "处理中…" : "发送";
  $("chat-status").textContent = state?.pending
    ? "正在等待模型回复，最长等待 210 秒"
    : "Enter 发送 · Shift + Enter 换行";
}

async function sendMessage(text, id, retryKey) {
  const state = stateFor(id);
  if (state.pending || state.loading) return;
  const key = retryKey ?? crypto.randomUUID();
  state.failed = null;
  state.error = null;
  const count = state.messages.length;
  if (!retryKey) state.messages.push({role: "user", content: text});
  state.pending = true;
  state.draft = "";
  if (activeId === id) { $("message").value = ""; renderChat(); }
  try {
    const options = jsonRequest({session_id: id, message: text});
    options.headers["Idempotency-Key"] = key;
    const response = await api("/chat", options, 210000);
    if (retryKey) {
      await refreshMessages(id);
    } else {
      state.messages.push({role: "assistant", content: response.answer, sources: response.sources || []});
    }
  } catch (error) {
    state.messages = state.messages.slice(0, count);
    state.failed = {text, key, error};
  } finally {
    state.pending = false;
    if (activeId === id) renderChat();
  }
}

async function retryMessage() {
  const id = activeId;
  const failed = stateFor(id).failed;
  if (!failed) return;
  await sendMessage(failed.text, id, failed.key);
}

$("composer").addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = $("message").value.trim();
  if (!text || text.length > 4000) return;
  let id = activeId;
  if (!id) id = await createSession(text.slice(0, 40));
  if (!id) return;
  if (stateFor(id).failed) {
    showError($("chat-error"), "请先刷新记录确认上一条消息的状态，再发送新消息。", () => refreshMessages(id), "刷新记录");
    return;
  }
  await sendMessage(text, id);
});

$("message").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!$("send").disabled) $("composer").requestSubmit();
  }
});
$("message").addEventListener("input", () => { if (activeId) stateFor(activeId).draft = $("message").value; });
$("new-session").addEventListener("click", () => createSession(`新会话 · ${new Date().toLocaleString("zh-CN", {month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit"})}`));
$("refresh-sessions").addEventListener("click", () => loadSessions());
$("more-sessions").addEventListener("click", () => loadSessions(true));
document.querySelectorAll("[data-prompt]").forEach((button) => {
  button.addEventListener("click", () => { $("message").value = button.dataset.prompt; $("message").focus(); });
});

async function openSource(id) {
  const revision = ++sourceRevision;
  retrySource = () => openSource(id);
  $("source-title").textContent = "正在读取来源";
  $("source-location").textContent = "";
  $("source-content").textContent = "";
  $("retry-source").hidden = true;
  if (!$("source-dialog").open) $("source-dialog").showModal();
  try {
    const source = await api(`/sources/${id}`);
    if (revision !== sourceRevision) return;
    $("source-title").textContent = source.filename;
    $("source-location").textContent = source.page
      ? `PDF 第 ${source.page} 页 · 片段 ${source.position + 1}`
      : `片段 ${source.position + 1}`;
    $("source-content").textContent = source.content;
  } catch (error) {
    if (revision !== sourceRevision) return;
    $("source-title").textContent = "来源暂时不可用";
    $("source-content").textContent = error.message;
    $("retry-source").hidden = false;
  }
}
$("close-source").addEventListener("click", () => $("source-dialog").close());
$("retry-source").addEventListener("click", () => retrySource?.());
$("source-dialog").addEventListener("close", () => { sourceRevision++; });

async function loadDocuments() {
  const revision = ++documentRevision;
  $("refresh-documents").disabled = true;
  try {
    const documents = await api("/documents?limit=100");
    if (revision !== documentRevision) return;
    $("documents").replaceChildren();
    for (const document of documents) {
      const card = element("article", "document");
      card.append(element("p", "document-name", document.filename));
      card.append(element("p", "document-status", labels[document.status] || document.status));
      const actions = element("div", "document-actions");
      if (document.status !== "deleting") {
        const index = element("button", "secondary", document.status === "ready" ? "重新索引" : "重试索引");
        index.disabled = documentBusy;
        index.addEventListener("click", () => documentAction(document, "reindex"));
        actions.append(index);
      }
      const remove = element("button", "secondary", document.status === "deleting" ? "重试删除" : "删除");
      remove.disabled = documentBusy;
      remove.addEventListener("click", () => documentAction(document, "delete"));
      actions.append(remove);
      card.append(actions);
      $("documents").append(card);
    }
    if (!documents.length) $("documents").append(element("p", "muted", "上传资料后，可在聊天中引用它们。"));
  } catch (error) {
    if (revision === documentRevision) showError($("document-error"), error.message, loadDocuments);
  } finally {
    if (revision === documentRevision) $("refresh-documents").disabled = false;
  }
}

function setDocumentBusy(busy) {
  documentBusy = busy;
  $("upload").disabled = busy;
  $("document-file").disabled = busy;
  $("documents").querySelectorAll("button").forEach((button) => { button.disabled = busy; });
}

async function documentAction(document, action) {
  if (documentBusy) return;
  if (action === "delete" && !confirm(`删除“${document.filename}”及其索引？`)) return;
  setDocumentBusy(true);
  showError($("document-error"), null);
  $("upload-status").textContent = action === "delete" ? "正在删除…" : "正在重新索引…";
  try {
    await api(`/documents/${document.id}${action === "reindex" ? "/reindex" : ""}`,
      {method: action === "delete" ? "DELETE" : "POST"}, 120000);
    $("upload-status").textContent = action === "delete" ? "资料已删除。" : "索引已完成。";
  } catch (error) {
    $("upload-status").textContent = "";
    showError($("document-error"), error.message, loadDocuments, "刷新文档状态");
  } finally {
    setDocumentBusy(false);
    await loadDocuments();
  }
}

$("upload-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = $("document-file").files[0];
  if (!file || documentBusy) return;
  const extension = file.name.split(".").pop().toLowerCase();
  if (!["txt", "md", "pdf"].includes(extension) || file.size === 0 || file.size > 5 * 1024 * 1024) {
    showError($("document-error"), "请选择不超过 5 MiB 的非空 txt、md 或文本型 PDF。");
    return;
  }
  const types = {txt: "text/plain", md: "text/markdown", pdf: "application/pdf"};
  const form = new FormData();
  form.append("file", new Blob([file], {type: types[extension]}), file.name);
  setDocumentBusy(true);
  showError($("document-error"), null);
  $("upload-status").textContent = "正在上传并索引，可继续聊天…";
  const poll = setInterval(loadDocuments, 3000);
  try {
    await api("/documents", {method: "POST", body: form}, 120000);
    $("upload-status").textContent = "索引完成，可以询问这份资料了。";
    $("document-file").value = "";
  } catch (error) {
    $("upload-status").textContent = "";
    showError($("document-error"), error.message, loadDocuments, "刷新文档状态");
  } finally {
    clearInterval(poll);
    setDocumentBusy(false);
    await loadDocuments();
  }
});
$("refresh-documents").addEventListener("click", () => {
  showError($("document-error"), null);
  loadDocuments();
});

function toggleDocuments(show) {
  $("documents-panel").hidden = !show;
  document.body.classList.toggle("documents-hidden", !show);
  $("toggle-documents").setAttribute("aria-expanded", String(show));
}
$("toggle-documents").addEventListener("click", () => toggleDocuments($("documents-panel").hidden));
$("close-documents").addEventListener("click", () => toggleDocuments(false));
matchMedia("(max-width: 1100px)").addEventListener("change", (event) => toggleDocuments(!event.matches));
if (matchMedia("(max-width: 1100px)").matches) toggleDocuments(false);

async function start() {
  try {
    await api("/access");
  } catch (error) {
    if (error.status === 401) {
      $("access-dialog").showModal();
      return;
    }
    showError($("session-error"), error.message, start);
    return;
  }
  await loadWorkspace();
}

async function loadWorkspace() {
  await Promise.all([loadSessions(), loadDocuments()]);
  if (accessKey) return;
  let remembered;
  try { remembered = localStorage.getItem("agent-session-id"); } catch { /* Optional persistence. */ }
  if (remembered && /^[0-9a-f-]{36}$/.test(remembered)) await selectSession(remembered);
}

$("access-dialog").addEventListener("cancel", (event) => event.preventDefault());
$("access-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("sign-in").disabled = true;
  showError($("access-error"), null);
  accessKey = $("access-key").value.trim();
  try {
    await api("/access");
    $("access-key").value = "";
    $("access-dialog").close();
    $("sign-out").hidden = false;
    await loadWorkspace();
  } catch (error) {
    accessKey = "";
    showError($("access-error"), error.message);
  } finally {
    $("sign-in").disabled = false;
  }
});
$("sign-out").addEventListener("click", () => {
  accessKey = "";
  location.reload();
});
start();
