import { pipeline, env } from "@huggingface/transformers";

// Disable remote backends — use local WASM only (avoids CDN Worker CORS errors)
env.backends.onnx.wasm.proxy = false;
if (env.backends?.onnx?.wasm) {
  env.backends.onnx.wasm.numThreads = 1; // Avoid Worker threading issues
}

// ── GPU Detection ──
async function checkWebGPU() {
  const el = document.getElementById("gpu-status");
  if (!navigator.gpu) {
    el.innerHTML = `<span class="dot dot-yellow"></span> No WebGPU — using WASM (CPU)`;
    return "wasm";
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error("No adapter");
    const info = await adapter.requestAdapterInfo?.() || {};
    el.innerHTML = `<span class="dot dot-green"></span> WebGPU: ${info.description || info.device || "Active"}`;
    return "webgpu";
  } catch {
    el.innerHTML = `<span class="dot dot-yellow"></span> WebGPU limited — using WASM (CPU)`;
    return "wasm";
  }
}

let device;
try {
  device = await checkWebGPU();
} catch {
  device = "wasm";
  document.getElementById("gpu-status").innerHTML =
    `<span class="dot dot-yellow"></span> WASM (CPU)`;
}

// ── Chat Panel ──
let chatPipeline = null;
let chatMessages = [];
const chatMessagesEl = document.getElementById("chat-messages");
const chatInput = document.getElementById("chat-input");
const chatSend = document.getElementById("chat-send");
const chatProgress = document.getElementById("chat-progress");
const chatStats = document.getElementById("chat-stats");
const chatModelLabel = document.getElementById("chat-model-label");

// Model selection
document.querySelectorAll(".model-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".model-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    chatPipeline = null; // Reset so it reloads
    chatModelLabel.textContent = "not loaded";
    addChatMsg("system", "Model changed. Send a message to load & start.");
  });
});

function addChatMsg(role, text) {
  const div = document.createElement("div");
  div.className = `msg msg-${role === "user" ? "user" : role === "system" ? "system" : "ai"}`;
  div.textContent = text;
  chatMessagesEl.appendChild(div);
  chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
  return div;
}

async function loadChatModel() {
  const activeBtn = document.querySelector(".model-btn.active");
  const modelId = activeBtn.dataset.model;
  const quant = activeBtn.dataset.quant;

  addChatMsg("system", `Loading ${modelId} (${quant})...`);
  chatProgress.style.width = "30%";

  const t0 = performance.now();
  chatPipeline = await pipeline("text-generation", modelId, {
    dtype: quant,
    ...(device === "webgpu" ? { device: "webgpu" } : {}),
    progress_callback: (p) => {
      if (p.status === "progress" && p.total) {
        const pct = Math.round((p.loaded / p.total) * 100);
        chatProgress.style.width = `${pct}%`;
      }
    },
  });
  const loadTime = ((performance.now() - t0) / 1000).toFixed(1);
  chatProgress.style.width = "100%";
  chatModelLabel.textContent = modelId.split("/").pop();
  addChatMsg("system", `Model loaded in ${loadTime}s on ${device.toUpperCase()}. Ready!`);

  return chatPipeline;
}

async function handleChat() {
  const text = chatInput.value.trim();
  if (!text) return;

  chatInput.value = "";
  chatInput.disabled = true;
  chatSend.disabled = true;
  addChatMsg("user", text);

  if (!chatPipeline) {
    await loadChatModel();
  }

  chatMessages.push({ role: "user", content: text });

  const messages = [
    { role: "system", content: "You are a helpful, concise assistant. Keep responses under 3 sentences." },
    ...chatMessages.slice(-6), // Keep last 6 turns for context
  ];

  const aiDiv = addChatMsg("ai", "");
  let generated = "";
  const t0 = performance.now();
  let tokenCount = 0;

  try {
    const output = await chatPipeline(messages, {
      max_new_tokens: 256,
      do_sample: true,
      temperature: 0.7,
      top_p: 0.9,
      callback_function: (x) => {
        // Streaming callback — each token
        if (x?.[0]?.generated_text) {
          const fullText = x[0].generated_text;
          const lastMsg = fullText[fullText.length - 1];
          if (lastMsg?.role === "assistant") {
            generated = lastMsg.content;
            aiDiv.textContent = generated;
            chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
            tokenCount++;
          }
        }
      },
    });

    // Final output
    const lastMsg = output[0].generated_text[output[0].generated_text.length - 1];
    generated = lastMsg.content;
    aiDiv.textContent = generated;
    chatMessages.push({ role: "assistant", content: generated });
  } catch (err) {
    aiDiv.textContent = `Error: ${err.message}`;
  }

  const elapsed = (performance.now() - t0) / 1000;
  const tps = tokenCount > 0 ? (tokenCount / elapsed).toFixed(1) : "—";
  chatStats.innerHTML = `<span>⏱ <strong>${elapsed.toFixed(1)}s</strong></span> <span>🔤 <strong>${tokenCount}</strong> tokens</span> <span>⚡ <strong>${tps}</strong> tok/s</span> <span>📍 <strong>${device.toUpperCase()}</strong></span>`;

  chatInput.disabled = false;
  chatSend.disabled = false;
  chatInput.focus();
}

chatSend.addEventListener("click", handleChat);
chatInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") handleChat();
});

// Enable chat inputs
chatInput.disabled = false;
chatSend.disabled = false;

// ── Semantic Search Panel ──
let embedPipeline = null;
let corpusEmbeddings = null;
let corpusTexts = [];

const corpusEl = document.getElementById("corpus");
const embedBtn = document.getElementById("embed-btn");
const embedProgress = document.getElementById("embed-progress");
const searchInput = document.getElementById("search-input");
const searchBtn = document.getElementById("search-btn");
const searchResults = document.getElementById("search-results");
const embedStats = document.getElementById("embed-stats");
const embedLog = document.getElementById("embed-log");
const embedModelLabel = document.getElementById("embed-model-label");

function logEmbed(msg) {
  embedLog.textContent = msg;
}

function cosineSim(a, b) {
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

embedBtn.addEventListener("click", async () => {
  embedBtn.disabled = true;
  embedProgress.style.width = "20%";
  logEmbed("Loading embedding model...");

  const modelId = "mixedbread-ai/mxbai-embed-xsmall-v1";
  const t0 = performance.now();

  try {
    embedPipeline = await pipeline("feature-extraction", modelId, {
      ...(device === "webgpu" ? { device: "webgpu" } : {}),
      progress_callback: (p) => {
        if (p.status === "progress" && p.total) {
          embedProgress.style.width = `${Math.round((p.loaded / p.total) * 100)}%`;
        }
      },
    });

    embedModelLabel.textContent = modelId.split("/").pop();
    logEmbed("Indexing corpus...");
    embedProgress.style.width = "80%";

    // Index the corpus
    corpusTexts = corpusEl.value.split("\n").map((l) => l.trim()).filter(Boolean);
    const raw = await embedPipeline(corpusTexts, { pooling: "mean", normalize: true });
    corpusEmbeddings = raw.tolist();

    const loadTime = ((performance.now() - t0) / 1000).toFixed(1);
    embedProgress.style.width = "100%";
    logEmbed(`Ready — ${corpusTexts.length} items indexed in ${loadTime}s`);
    embedStats.innerHTML = `<span>📦 <strong>${corpusTexts.length}</strong> items</span> <span>⏱ <strong>${loadTime}s</strong> total</span> <span>📍 <strong>${device.toUpperCase()}</strong></span>`;

    searchInput.disabled = false;
    searchBtn.disabled = false;
    searchInput.focus();
    searchResults.innerHTML = '<div class="msg msg-system">Ready — type a query to search semantically.</div>';
  } catch (err) {
    logEmbed(`Error: ${err.message}`);
    embedBtn.disabled = false;
  }
});

async function handleSearch() {
  const query = searchInput.value.trim();
  if (!query || !embedPipeline) return;

  searchBtn.disabled = true;
  const t0 = performance.now();

  const qEmb = await embedPipeline([query], { pooling: "mean", normalize: true });
  const qVec = qEmb.tolist()[0];

  // Score all items
  const scored = corpusTexts.map((text, i) => ({
    text,
    score: cosineSim(qVec, corpusEmbeddings[i]),
  }));
  scored.sort((a, b) => b.score - a.score);

  const elapsed = ((performance.now() - t0)).toFixed(0);
  searchResults.innerHTML = "";

  scored.slice(0, 5).forEach((item) => {
    const div = document.createElement("div");
    div.className = "result-item";
    const scorePct = (item.score * 100).toFixed(1);
    div.innerHTML = `<span class="result-text">${item.text}</span><span class="result-score">${scorePct}%</span>`;
    // Color code
    if (item.score > 0.5) div.style.borderColor = "var(--success)";
    else if (item.score > 0.3) div.style.borderColor = "var(--warning)";
    searchResults.appendChild(div);
  });

  embedStats.innerHTML = `<span>🔍 <strong>${elapsed}ms</strong> search</span> <span>📦 <strong>${corpusTexts.length}</strong> items</span> <span>📍 <strong>${device.toUpperCase()}</strong></span>`;
  searchBtn.disabled = false;
}

searchBtn.addEventListener("click", handleSearch);
searchInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") handleSearch();
});
