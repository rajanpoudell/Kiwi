(() => {
  "use strict";

  const state = {
    csrfToken: "",
    username: "",
    preferences: {},
    gpu: null,
    conversations: [],
    activeConversationId: null,
    activeConversation: null,
    messages: [],
    memories: [],
    streaming: false,
    abortController: null,
    heartbeatTimer: null,
    tabId: getOrCreateTabId(),
    toastTimer: null,
  };

  function getOrCreateTabId() {
    try {
      let id = sessionStorage.getItem("ua_tab_id");
      if (!id) {
        id = (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random().toString(36).slice(2));
        sessionStorage.setItem("ua_tab_id", id);
      }
      return id;
    } catch {
      return "tab-" + Math.random().toString(36).slice(2, 10);
    }
  }

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  function showToast(msg, ms = 2800) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => el.classList.add("hidden"), ms);
  }

  async function api(path, options = {}) {
    const headers = Object.assign({}, options.headers || {});
    if (options.body && typeof options.body === "object" && !(options.body instanceof FormData)) {
      headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(options.body);
    }
    if (state.csrfToken && ["POST", "PUT", "PATCH", "DELETE"].includes((options.method || "GET").toUpperCase())) {
      headers["X-CSRF-Token"] = state.csrfToken;
    }
    const resp = await fetch(path, Object.assign({ credentials: "same-origin" }, options, { headers }));
    if (resp.status === 401 && !path.startsWith("/api/auth/")) {
      showLoginView();
      throw new Error("Session expired. Please sign in again.");
    }
    if (!resp.ok) {
      let errMsg = `HTTP ${resp.status}`;
      try {
        const data = await resp.json();
        if (data && data.detail) errMsg = data.detail;
      } catch {}
      throw new Error(errMsg);
    }
    const ct = resp.headers.get("content-type") || "";
    if (ct.includes("application/json")) return resp.json();
    return resp.text();
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatInline(escapedText) {
    return escapedText
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>")
      .replace(
        /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
        '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
      );
  }

  function renderMarkdown(rawText) {
    const codeBlocks = [];
    let text = String(rawText || "").replace(/```([\w+-]*)\n([\s\S]*?)```/g, (_m, lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push({ lang: lang || "text", code: code.replace(/\n$/, "") });
      return `\u0000CODEBLOCK_${idx}\u0000`;
    });

    const lines = text.split("\n");
    const out = [];
    let inList = null;

    const closeList = () => {
      if (inList) {
        out.push(`</${inList}>`);
        inList = null;
      }
    };

    for (let rawLine of lines) {
      const trimmed = rawLine.trim();
      const cbMatch = trimmed.match(/^\u0000CODEBLOCK_(\d+)\u0000$/);
      if (cbMatch) {
        closeList();
        const block = codeBlocks[Number(cbMatch[1])];
        out.push(
          `<div class="code-block"><div class="code-header"><span>${escapeHtml(block.lang)}</span>` +
          `<button type="button" class="code-copy" data-copy="1">Copy</button></div>` +
          `<pre><code>${escapeHtml(block.code)}</code></pre></div>`
        );
        continue;
      }
      if (!trimmed) {
        closeList();
        continue;
      }
      const hMatch = trimmed.match(/^(#{1,3})\s+(.*)$/);
      if (hMatch) {
        closeList();
        const level = hMatch[1].length;
        out.push(`<h${level}>${formatInline(escapeHtml(hMatch[2]))}</h${level}>`);
        continue;
      }
      const bqMatch = trimmed.match(/^>\s?(.*)$/);
      if (bqMatch) {
        closeList();
        out.push(`<blockquote>${formatInline(escapeHtml(bqMatch[1]))}</blockquote>`);
        continue;
      }
      const ulMatch = trimmed.match(/^[-*]\s+(.*)$/);
      if (ulMatch) {
        if (inList !== "ul") {
          closeList();
          out.push("<ul>");
          inList = "ul";
        }
        out.push(`<li>${formatInline(escapeHtml(ulMatch[1]))}</li>`);
        continue;
      }
      const olMatch = trimmed.match(/^\d+\.\s+(.*)$/);
      if (olMatch) {
        if (inList !== "ol") {
          closeList();
          out.push("<ol>");
          inList = "ol";
        }
        out.push(`<li>${formatInline(escapeHtml(olMatch[1]))}</li>`);
        continue;
      }
      closeList();
      out.push(`<p>${formatInline(escapeHtml(rawLine))}</p>`);
    }
    closeList();
    return out.join("\n").replace(/\u0000CODEBLOCK_(\d+)\u0000/g, (_m, i) => {
      const block = codeBlocks[Number(i)];
      return (
        `<div class="code-block"><div class="code-header"><span>${escapeHtml(block.lang)}</span>` +
        `<button type="button" class="code-copy" data-copy="1">Copy</button></div>` +
        `<pre><code>${escapeHtml(block.code)}</code></pre></div>`
      );
    });
  }

  function splitThinking(content) {
    const match = String(content || "").match(/^\s*<think>([\s\S]*?)<\/think>\s*/i);
    if (match) {
      return {
        thinking: match[1].trim(),
        body: content.slice(match[0].length),
      };
    }
    // Partial streaming <think> tag not closed yet
    if (/^\s*<think>/i.test(content || "") && !/<\/think>/i.test(content || "")) {
      return {
        thinking: String(content).replace(/^\s*<think>/i, ""),
        body: "",
      };
    }
    return { thinking: "", body: content || "" };
  }

  function formatDuration(sec) {
    if (sec === null || sec === undefined) return "";
    const s = Math.max(0, Math.floor(sec));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const rem = s % 60;
    if (h > 0) return `${h}h ${m}m`;
    if (m > 0) return `${m}m ${rem}s`;
    return `${rem}s`;
  }

  // Views
  function showLoginView() {
    stopHeartbeat();
    $("app-view").classList.add("hidden");
    $("login-view").classList.remove("hidden");
  }

  function showAppView() {
    $("login-view").classList.add("hidden");
    $("app-view").classList.remove("hidden");
    startHeartbeat();
  }

  // GPU Status & Heartbeat
  function renderGpuStatus(gpu) {
    if (!gpu) return;
    state.gpu = gpu;
    const pill = $("gpu-pill");
    const pillText = $("gpu-pill-text");
    const timer = $("gpu-timer");
    const btn = $("gpu-action-btn");
    const banner = $("gpu-banner");
    const bTitle = $("gpu-banner-title");
    const bSub = $("gpu-banner-sub");
    const bRetry = $("gpu-banner-retry");

    pill.classList.remove("online", "busy", "offline", "error");
    banner.classList.remove("error");
    bRetry.classList.add("hidden");

    const st = gpu.status || "offline";
    const busyStates = new Set(["queued", "starting", "installing", "downloading", "loading", "stopping"]);

    if (st === "online") {
      pill.classList.add("online");
      pillText.textContent = "Online";
      timer.textContent = gpu.uptime_seconds != null ? formatDuration(gpu.uptime_seconds) : "";
      btn.textContent = "Stop GPU";
      btn.disabled = false;
      if (gpu.shutdown_in_seconds != null) {
        banner.classList.remove("hidden");
        bTitle.textContent = `Auto-shutdown scheduled in ${gpu.shutdown_in_seconds}s`;
        bSub.textContent = "Keeping this tab open cancels the shutdown timer automatically.";
      } else {
        banner.classList.add("hidden");
      }
    } else if (busyStates.has(st)) {
      pill.classList.add("busy");
      pillText.textContent = st.charAt(0).toUpperCase() + st.slice(1);
      timer.textContent = gpu.uptime_seconds != null ? formatDuration(gpu.uptime_seconds) : "";
      btn.textContent = "Stop GPU";
      btn.disabled = st === "stopping";
      banner.classList.remove("hidden");
      bTitle.textContent = gpu.phase || "Starting Kaggle T4 x2 worker...";
      bSub.textContent = "Cold start usually takes 3–5 min (pulling ~19 GB model into dual T4 VRAM). You can browse chats while waiting.";
    } else if (st === "error") {
      pill.classList.add("error");
      pillText.textContent = "Error";
      timer.textContent = "";
      btn.textContent = "Start GPU";
      btn.disabled = false;
      banner.classList.remove("hidden");
      banner.classList.add("error");
      bTitle.textContent = gpu.phase || "Kaggle worker error";
      bSub.textContent = gpu.error || "Check Kaggle notebook logs for details.";
      bRetry.classList.remove("hidden");
    } else {
      pill.classList.add("offline");
      pillText.textContent = "Offline";
      timer.textContent = "";
      btn.textContent = "Start GPU";
      btn.disabled = false;
      if (gpu.error) {
        banner.classList.remove("hidden");
        bTitle.textContent = "Manual GPU mode";
        bSub.textContent = gpu.error;
      } else {
        banner.classList.add("hidden");
      }
    }

    $("chat-model-label").textContent =
      (state.activeConversation && state.activeConversation.model) ||
      gpu.active_model ||
      state.preferences.default_model ||
      "kiwi_kiwi/Qwen3.8-abliterated-27b:q4k";
  }

  async function sendHeartbeat() {
    try {
      const gpu = await api("/api/gpu/heartbeat", {
        method: "POST",
        body: { tab_id: state.tabId },
      });
      renderGpuStatus(gpu);
    } catch {}
  }

  function startHeartbeat() {
    stopHeartbeat();
    sendHeartbeat();
    state.heartbeatTimer = setInterval(sendHeartbeat, 20000);
  }

  function stopHeartbeat() {
    if (state.heartbeatTimer) {
      clearInterval(state.heartbeatTimer);
      state.heartbeatTimer = null;
    }
  }

  function notifyTabClosing() {
    if (!state.username) return;
    try {
      const blob = new Blob([JSON.stringify({ tab_id: state.tabId })], {
        type: "application/json",
      });
      navigator.sendBeacon("/api/gpu/tab-closing", blob);
    } catch {}
  }

  window.addEventListener("pagehide", notifyTabClosing);
  window.addEventListener("beforeunload", notifyTabClosing);
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible" && state.username) {
      sendHeartbeat();
    }
  });

  // Conversations
  async function loadConversations(query = "") {
    const data = await api(`/api/conversations?q=${encodeURIComponent(query)}`);
    state.conversations = data.conversations || [];
    renderConversationList();
  }

  function renderConversationList() {
    const list = $("conversation-list");
    list.innerHTML = "";
    if (!state.conversations.length) {
      const empty = document.createElement("div");
      empty.style.padding = "14px";
      empty.style.fontSize = "12px";
      empty.style.color = "var(--text-dim)";
      empty.textContent = "No conversations yet.";
      list.appendChild(empty);
      return;
    }

    for (const c of state.conversations) {
      const item = document.createElement("div");
      item.className = "conv-item" + (c.id === state.activeConversationId ? " active" : "");

      const pin = document.createElement("span");
      pin.className = "conv-pin";
      pin.textContent = c.pinned ? "★" : "";

      const title = document.createElement("span");
      title.className = "conv-title";
      title.textContent = c.title || "New chat";

      const actions = document.createElement("span");
      actions.className = "conv-actions";

      const pinBtn = document.createElement("button");
      pinBtn.className = "conv-act-btn";
      pinBtn.title = c.pinned ? "Unpin" : "Pin";
      pinBtn.textContent = c.pinned ? "☆" : "★";
      pinBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        await api(`/api/conversations/${c.id}`, {
          method: "PATCH",
          body: { pinned: !c.pinned },
        });
        await loadConversations($("chat-search").value);
      });

      const renameBtn = document.createElement("button");
      renameBtn.className = "conv-act-btn";
      renameBtn.title = "Rename";
      renameBtn.textContent = "✎";
      renameBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const next = prompt("Rename conversation:", c.title);
        if (next && next.trim()) {
          await api(`/api/conversations/${c.id}`, {
            method: "PATCH",
            body: { title: next.trim() },
          });
          if (state.activeConversationId === c.id) {
            state.activeConversation.title = next.trim();
            $("chat-title").textContent = next.trim();
          }
          await loadConversations($("chat-search").value);
        }
      });

      const delBtn = document.createElement("button");
      delBtn.className = "conv-act-btn";
      delBtn.title = "Delete";
      delBtn.textContent = "×";
      delBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        if (!confirm(`Delete "${c.title}"?`)) return;
        await api(`/api/conversations/${c.id}`, { method: "DELETE" });
        if (state.activeConversationId === c.id) {
          state.activeConversationId = null;
          state.activeConversation = null;
          state.messages = [];
          renderMessages();
        }
        await loadConversations($("chat-search").value);
      });

      actions.append(pinBtn, renameBtn, delBtn);
      item.append(pin, title, actions);
      item.addEventListener("click", () => openConversation(c.id));
      list.appendChild(item);
    }
  }

  async function openConversation(id) {
    const data = await api(`/api/conversations/${id}`);
    state.activeConversationId = id;
    state.activeConversation = data.conversation;
    state.messages = data.messages || [];
    $("chat-title").textContent = state.activeConversation.title || "New chat";
    $("chat-model-label").textContent = state.activeConversation.model || state.preferences.default_model || "";
    updateMemoryToggleUI();
    renderConversationList();
    renderMessages();
    closeMobileSidebar();
  }

  async function createNewConversation() {
    const conv = await api("/api/conversations", {
      method: "POST",
      body: {
        title: "New chat",
        model: state.preferences.default_model,
        memory_enabled: state.preferences.memory_enabled !== false,
      },
    });
    state.activeConversationId = conv.id;
    state.activeConversation = conv;
    state.messages = [];
    $("chat-title").textContent = conv.title;
    $("chat-model-label").textContent = conv.model;
    updateMemoryToggleUI();
    await loadConversations($("chat-search").value);
    renderMessages();
    closeMobileSidebar();
    $("composer-input").focus();
    return conv;
  }

  function updateMemoryToggleUI() {
    const btn = $("chat-memory-toggle");
    const enabled = state.activeConversation
      ? state.activeConversation.memory_enabled !== false
      : state.preferences.memory_enabled !== false;
    btn.classList.toggle("active", enabled);
    btn.textContent = enabled ? "Memory: On" : "Memory: Off";
  }

  // Rendering messages
  function renderMessages() {
    const list = $("messages-list");
    const empty = $("empty-state");
    const hasMsgs = state.messages.length > 0;
    empty.classList.toggle("hidden", hasMsgs);
    $("regen-btn").classList.toggle("hidden", !hasMsgs || state.streaming);
    $("extract-mem-btn").classList.toggle("hidden", !hasMsgs);
    $("export-chat-btn").classList.toggle("hidden", !hasMsgs);

    list.innerHTML = "";
    for (const msg of state.messages) {
      list.appendChild(createMessageNode(msg));
    }
    scrollToBottom();
  }

  function createMessageNode(msg) {
    const row = document.createElement("div");
    row.className = `msg-row ${msg.role}`;

    if (msg.role === "assistant") {
      const avatar = document.createElement("div");
      avatar.className = "msg-avatar";
      avatar.textContent = "AI";
      row.appendChild(avatar);
    }

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";

    if (msg.role === "user") {
      bubble.textContent = msg.content;
    } else {
      const { thinking, body } = splitThinking(msg.content);
      if (thinking && state.preferences.show_thinking !== false) {
        const det = document.createElement("details");
        det.className = "think-box";
        const sum = document.createElement("summary");
        sum.textContent = "Thinking process";
        const pre = document.createElement("pre");
        pre.textContent = thinking;
        det.append(sum, pre);
        bubble.appendChild(det);
      }
      const md = document.createElement("div");
      md.className = "md";
      md.innerHTML = renderMarkdown(body);
      bubble.appendChild(md);
    }

    row.appendChild(bubble);
    return row;
  }

  function scrollToBottom() {
    const container = $("messages-container");
    container.scrollTop = container.scrollHeight;
  }

  // Copy button delegation inside messages
  $("messages-list").addEventListener("click", async (e) => {
    const btn = e.target.closest(".code-copy");
    if (!btn) return;
    const code = btn.closest(".code-block")?.querySelector("pre code")?.textContent || "";
    try {
      await navigator.clipboard.writeText(code);
      btn.textContent = "Copied!";
      setTimeout(() => (btn.textContent = "Copy"), 1500);
    } catch {
      showToast("Copy failed");
    }
  });

  // Streaming SSE helper
  async function runStream(endpoint, bodyPayload) {
    state.streaming = true;
    state.abortController = new AbortController();
    $("send-btn").disabled = true;
    $("stop-stream-btn").classList.remove("hidden");
    $("regen-btn").classList.add("hidden");
    $("stream-status").textContent = "Generating...";

    const assistantMsg = { id: "temp-assistant", role: "assistant", content: "" };
    state.messages.push(assistantMsg);
    renderMessages();
    const lastBubble = $("messages-list").lastElementChild?.querySelector(".msg-bubble");

    let thinkingBuf = "";
    let bodyBuf = "";

    const updateLiveBubble = () => {
      if (!lastBubble) return;
      lastBubble.innerHTML = "";
      if (thinkingBuf && state.preferences.show_thinking !== false) {
        const det = document.createElement("details");
        det.className = "think-box";
        det.open = !bodyBuf;
        const sum = document.createElement("summary");
        sum.textContent = bodyBuf ? "Thinking process" : "Thinking...";
        const pre = document.createElement("pre");
        pre.textContent = thinkingBuf;
        det.append(sum, pre);
        lastBubble.appendChild(det);
      }
      const md = document.createElement("div");
      md.className = "md";
      md.innerHTML = renderMarkdown(bodyBuf || (thinkingBuf ? "" : "…"));
      lastBubble.appendChild(md);
      scrollToBottom();
    };

    try {
      const resp = await fetch(endpoint, {
        method: "POST",
        credentials: "same-origin",
        signal: state.abortController.signal,
        headers: {
          "Content-Type": "application/json",
          "X-CSRF-Token": state.csrfToken,
        },
        body: JSON.stringify(bodyPayload),
      });

      if (!resp.ok) {
        let msg = `HTTP ${resp.status}`;
        try {
          const d = await resp.json();
          if (d.detail) msg = d.detail;
        } catch {}
        throw new Error(msg);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() || "";

        for (const chunk of events) {
          const lines = chunk.split("\n");
          let evName = "message";
          let dataRaw = "";
          for (const line of lines) {
            if (line.startsWith("event:")) evName = line.slice(6).trim();
            else if (line.startsWith("data:")) dataRaw += line.slice(5).trim();
          }
          if (!dataRaw) continue;
          let payload;
          try {
            payload = JSON.parse(dataRaw);
          } catch {
            continue;
          }

          if (evName === "meta") {
            if (payload.title && state.activeConversation) {
              state.activeConversation.title = payload.title;
              $("chat-title").textContent = payload.title;
            }
          } else if (evName === "thinking") {
            thinkingBuf += payload.delta || "";
            updateLiveBubble();
          } else if (evName === "token") {
            bodyBuf += payload.delta || "";
            updateLiveBubble();
          } else if (evName === "error") {
            throw new Error(payload.message || "Streaming error");
          } else if (evName === "done" && payload.message) {
            assistantMsg.id = payload.message.id;
            assistantMsg.content = payload.message.content;
            if (thinkingBuf || bodyBuf) {
              const parsed = splitThinking(assistantMsg.content);
              thinkingBuf = parsed.thinking;
              bodyBuf = parsed.body;
              updateLiveBubble();
            }
          }
        }
      }
    } catch (err) {
      if (err.name === "AbortError") {
        $("stream-status").textContent = "Stopped";
      } else {
        bodyBuf += (bodyBuf ? "\n\n" : "") + `**Error:** ${err.message}`;
        assistantMsg.content = bodyBuf;
        updateLiveBubble();
        showToast(err.message, 4000);
      }
    } finally {
      state.streaming = false;
      state.abortController = null;
      $("send-btn").disabled = false;
      $("stop-stream-btn").classList.add("hidden");
      $("regen-btn").classList.toggle("hidden", state.messages.length === 0);
      if ($("stream-status").textContent === "Generating...") {
        $("stream-status").textContent = "";
      }
      await loadConversations($("chat-search").value);
    }
  }

  async function sendMessage(text) {
    const clean = text.trim();
    if (!clean || state.streaming) return;

    if (state.gpu && state.gpu.status !== "online") {
      if (state.gpu.status === "offline") {
        showToast("Starting Kaggle GPU now — please wait for Online status.");
        api("/api/gpu/start", { method: "POST" }).then(renderGpuStatus).catch(() => {});
      } else {
        showToast(`GPU is ${state.gpu.status} — wait until Online to chat.`);
      }
      return;
    }

    if (!state.activeConversationId) {
      await createNewConversation();
    }

    state.messages.push({ id: "temp-user", role: "user", content: clean });
    $("composer-input").value = "";
    autoResizeTextarea();
    renderMessages();

    await runStream(`/api/conversations/${state.activeConversationId}/chat`, {
      message: clean,
    });
  }

  // Memories modal
  async function loadMemories(query = "") {
    const data = await api(`/api/memories?q=${encodeURIComponent(query)}`);
    state.memories = data.memories || [];
    $("memory-count-badge").textContent = String(state.memories.length);
    renderMemoriesList();
  }

  function renderMemoriesList() {
    const list = $("memories-list");
    list.innerHTML = "";
    if (!state.memories.length) {
      const div = document.createElement("div");
      div.style.color = "var(--text-dim)";
      div.style.fontSize = "12.5px";
      div.style.padding = "14px";
      div.textContent = "No memories saved yet. Chat naturally or add facts above.";
      list.appendChild(div);
      return;
    }

    for (const m of state.memories) {
      const item = document.createElement("div");
      item.className = "memory-item";

      const left = document.createElement("div");
      const content = document.createElement("div");
      content.className = "memory-content";
      content.textContent = m.content;
      const meta = document.createElement("div");
      meta.className = "memory-tags";
      meta.innerHTML = `<span class="memory-badge">${escapeHtml(m.category)}</span><span>★ ${m.importance}</span>`;
      left.append(content, meta);

      const del = document.createElement("button");
      del.className = "btn-danger small";
      del.textContent = "Delete";
      del.addEventListener("click", async () => {
        await api(`/api/memories/${m.id}`, { method: "DELETE" });
        await loadMemories($("memory-search").value);
        showToast("Memory deleted");
      });

      item.append(left, del);
      list.appendChild(item);
    }
  }

  async function extractMemoriesNow() {
    if (!state.activeConversationId) {
      showToast("Open a conversation first.");
      return;
    }
    try {
      showToast("Extracting memories...");
      const res = await api(`/api/conversations/${state.activeConversationId}/extract-memories`, {
        method: "POST",
      });
      await loadMemories($("memory-search").value);
      showToast(`Saved ${(res.saved || []).length} memor${(res.saved || []).length === 1 ? "y" : "ies"}.`);
    } catch (err) {
      showToast(err.message, 3500);
    }
  }

  // Settings modal
  function openSettings() {
    const p = state.preferences || {};
    $("pref-model").value = p.default_model || "kiwi_kiwi/Qwen3.8-abliterated-27b:q4k";
    $("pref-system-prompt").value = p.system_prompt || "";
    $("pref-temperature").value = p.temperature ?? 0.7;
    $("pref-top-p").value = p.top_p ?? 0.9;
    $("pref-num-ctx").value = p.num_ctx ?? 8192;
    $("pref-grace").value = p.tab_close_grace_seconds ?? 90;
    $("pref-auto-start").checked = p.auto_start_on_login !== false;
    $("pref-memory-enabled").checked = p.memory_enabled !== false;
    $("pref-auto-extract").checked = p.auto_extract_memories !== false;
    $("pref-show-thinking").checked = p.show_thinking !== false;
    $("settings-modal").classList.remove("hidden");
  }

  function autoResizeTextarea() {
    const el = $("composer-input");
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 190) + "px";
  }

  function closeMobileSidebar() {
    $("sidebar").classList.remove("open");
    $("sidebar-backdrop").classList.add("hidden");
  }

  // Wire UI Events
  $("login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const errEl = $("login-error");
    errEl.classList.add("hidden");
    $("login-submit").disabled = true;
    try {
      const res = await api("/api/auth/login", {
        method: "POST",
        body: {
          username: $("login-username").value.trim(),
          password: $("login-password").value,
        },
      });
      state.csrfToken = res.csrf_token;
      state.username = res.username;
      $("login-password").value = "";
      await bootstrapApp();
    } catch (err) {
      errEl.textContent = err.message;
      errEl.classList.remove("hidden");
    } finally {
      $("login-submit").disabled = false;
    }
  });

  $("logout-btn").addEventListener("click", async () => {
    try {
      await api("/api/auth/logout", { method: "POST" });
    } catch {}
    state.username = "";
    state.csrfToken = "";
    showLoginView();
  });

  $("new-chat-btn").addEventListener("click", () => createNewConversation());
  $("chat-search").addEventListener("input", (e) => loadConversations(e.target.value));

  $("sidebar-toggle").addEventListener("click", () => {
    $("sidebar").classList.toggle("open");
    $("sidebar-backdrop").classList.toggle("hidden", !$("sidebar").classList.contains("open"));
  });
  $("sidebar-backdrop").addEventListener("click", closeMobileSidebar);

  $("gpu-action-btn").addEventListener("click", async () => {
    const st = state.gpu?.status || "offline";
    try {
      if (st === "offline" || st === "error") {
        const gpu = await api("/api/gpu/start", { method: "POST" });
        renderGpuStatus(gpu);
        showToast("Starting Kaggle T4 x2 worker...");
      } else {
        const gpu = await api("/api/gpu/stop", { method: "POST" });
        renderGpuStatus(gpu);
        showToast("Stopping Kaggle worker...");
      }
    } catch (err) {
      showToast(err.message, 3500);
    }
  });

  $("gpu-banner-retry").addEventListener("click", async () => {
    try {
      const gpu = await api("/api/gpu/start?force=true", { method: "POST" });
      renderGpuStatus(gpu);
      showToast("Retrying Kaggle start...");
    } catch (err) {
      showToast(err.message, 3500);
    }
  });

  $("chat-memory-toggle").addEventListener("click", async () => {
    if (!state.activeConversation) return;
    const next = !(state.activeConversation.memory_enabled !== false);
    const updated = await api(`/api/conversations/${state.activeConversationId}`, {
      method: "PATCH",
      body: { memory_enabled: next },
    });
    state.activeConversation = updated;
    updateMemoryToggleUI();
    showToast(next ? "Memory enabled for this chat" : "Memory disabled for this chat");
  });

  $("composer-input").addEventListener("input", autoResizeTextarea);
  $("composer-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage($("composer-input").value);
    }
  });
  $("composer-form").addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage($("composer-input").value);
  });

  $("stop-stream-btn").addEventListener("click", () => {
    if (state.abortController) state.abortController.abort();
  });

  $("regen-btn").addEventListener("click", async () => {
    if (!state.activeConversationId || state.streaming) return;
    if (state.messages.length && state.messages[state.messages.length - 1].role === "assistant") {
      state.messages.pop();
      renderMessages();
    }
    await runStream(`/api/conversations/${state.activeConversationId}/regenerate`, {});
  });

  $("extract-mem-btn").addEventListener("click", extractMemoriesNow);
  $("modal-extract-btn").addEventListener("click", extractMemoriesNow);

  $("export-chat-btn").addEventListener("click", async () => {
    if (!state.activeConversationId) return;
    const md = await api(`/api/conversations/${state.activeConversationId}/export?format=md`);
    const blob = new Blob([md], { type: "text/markdown" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${(state.activeConversation?.title || "chat").replace(/[^\w\-]+/g, "_")}.md`;
    a.click();
    URL.revokeObjectURL(url);
  });

  document.querySelectorAll(".quick-prompt").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("composer-input").value = btn.dataset.prompt || "";
      autoResizeTextarea();
      $("composer-input").focus();
    });
  });

  // Modals
  $("open-memories-btn").addEventListener("click", async () => {
    $("memories-modal").classList.remove("hidden");
    await loadMemories($("memory-search").value);
  });
  $("memory-search").addEventListener("input", (e) => loadMemories(e.target.value));
  $("add-memory-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const content = $("new-memory-content").value.trim();
    if (!content) return;
    await api("/api/memories", {
      method: "POST",
      body: {
        content,
        category: $("new-memory-category").value,
        importance: Number($("new-memory-importance").value),
      },
    });
    $("new-memory-content").value = "";
    await loadMemories($("memory-search").value);
    showToast("Memory saved");
  });

  $("open-settings-btn").addEventListener("click", openSettings);
  $("settings-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const updated = await api("/api/preferences", {
      method: "PATCH",
      body: {
        default_model: $("pref-model").value.trim(),
        system_prompt: $("pref-system-prompt").value.trim(),
        temperature: Number($("pref-temperature").value),
        top_p: Number($("pref-top-p").value),
        num_ctx: Number($("pref-num-ctx").value),
        tab_close_grace_seconds: Number($("pref-grace").value),
        auto_start_on_login: $("pref-auto-start").checked,
        memory_enabled: $("pref-memory-enabled").checked,
        auto_extract_memories: $("pref-auto-extract").checked,
        show_thinking: $("pref-show-thinking").checked,
      },
    });
    state.preferences = updated;
    updateMemoryToggleUI();
    renderMessages();
    $("settings-modal").classList.add("hidden");
    showToast("Settings saved");
  });

  document.querySelectorAll(".modal-close").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.close;
      if (target) $(target).classList.add("hidden");
    });
  });

  document.querySelectorAll(".modal-backdrop").forEach((bd) => {
    bd.addEventListener("click", (e) => {
      if (e.target === bd) bd.classList.add("hidden");
    });
  });

  // Initial bootstrap
  async function bootstrapApp() {
    const me = await api("/api/auth/me");
    if (!me.authenticated) {
      showLoginView();
      return;
    }
    state.username = me.username;
    state.csrfToken = me.csrf_token;
    state.preferences = me.preferences || {};
    showAppView();
    if (me.gpu) renderGpuStatus(me.gpu);
    await Promise.all([loadConversations(), loadMemories()]);
    if (state.conversations.length > 0 && !state.activeConversationId) {
      await openConversation(state.conversations[0].id);
    } else {
      updateMemoryToggleUI();
      renderMessages();
    }
  }

  bootstrapApp().catch(() => showLoginView());
})();
