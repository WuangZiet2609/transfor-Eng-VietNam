import { NMTApiClient } from "./api.js";
import { escapeHtml, parseCsvPreview, renderDiffHtml } from "./diff.js";
import {
  DECODING_PRESETS,
  QUICK_SAMPLES,
  addHistoryEntry,
  clearHistoryStorage,
  loadApiBaseUrl,
  loadHistory,
  loadTheme,
  saveApiBaseUrl,
  saveTheme,
} from "./state.js";

const api = new NMTApiClient(loadApiBaseUrl());
const RUN_LABELS = {
  baseline_eval: "Baseline evaluation",
  full: "Full fine-tuning",
  lora: "LoRA fine-tuning",
  eval: "Evaluation",
};

const appState = {
  models: [],
  defaultModelKey: "baseline",
  experiments: [],
  lastTranslation: "",
  lastCompare: null,
  selectedFile: null,
  lastBatchBlobUrl: null,
  history: loadHistory(),
};

const $ = (id) => document.getElementById(id);

/* ==================== Toast Notifications ==================== */
function showToast(message, variant = "default") {
  const container = $("toastContainer");
  const el = document.createElement("div");
  el.className = `toast ${variant === "error" ? "toast-error" : variant === "success" ? "toast-success" : ""}`;
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => {
    el.remove();
  }, 3400);
}

/* ==================== Theme Management ==================== */
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  const isDark = theme === "dark";
  $("themeIconSun").classList.toggle("hidden", !isDark);
  $("themeIconMoon").classList.toggle("hidden", isDark);
  saveTheme(theme);
}

function initTheme() {
  applyTheme(loadTheme());
  $("themeToggle").addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme");
    applyTheme(current === "dark" ? "light" : "dark");
  });
}

/* ==================== Navigation Tabs ==================== */
function initTabs() {
  const buttons = document.querySelectorAll(".nav-tab");
  const panels = document.querySelectorAll(".tab-panel");

  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      buttons.forEach((b) => {
        const active = b.dataset.tab === target;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      panels.forEach((p) => {
        p.classList.toggle("active", p.id === `tab-${target}`);
      });

      if (target === "experiments") {
        refreshExperiments();
      }
    });
  });
}

/* ==================== API Health & Model Loading ==================== */
function formatModelLabel(m) {
  const tags = [];
  if (m.loaded) tags.push("Loaded");
  const testBleu = m.test_metrics?.test?.bleu;
  if (typeof testBleu === "number") tags.push(`Test BLEU ${testBleu.toFixed(1)}`);
  const suffix = tags.length ? ` [${tags.join(" · ")}]` : "";
  return `${m.display_name || m.model_key}${suffix}`;
}

function modelLabel(modelKey) {
  return appState.models.find((model) => model.model_key === modelKey)?.display_name || modelKey;
}

function populateModelSelects() {
  const models = appState.models.length
    ? appState.models
    : [{ model_key: "baseline", display_name: "Pretrained baseline" }];

  const selectIds = [
    "translateModelSelect",
    "compareModelA",
    "compareModelB",
    "batchModelSelect",
  ];

  selectIds.forEach((id) => {
    const select = $(id);
    const prevValue = select.value;
    select.innerHTML = "";
    models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.model_key;
      opt.textContent = formatModelLabel(m);
      select.appendChild(opt);
    });

    if (prevValue && models.some((m) => m.model_key === prevValue)) {
      select.value = prevValue;
    } else if (id === "compareModelA") {
      select.value = models[0].model_key;
    } else if (id === "compareModelB") {
      select.value = (models[1] || models[0]).model_key;
    } else if (models.some((m) => m.model_key === appState.defaultModelKey)) {
      select.value = appState.defaultModelKey;
    }
  });
}

async function refreshBackendStatus() {
  const pill = $("statusPill");
  const statusText = $("statusText");
  pill.classList.remove("status-online", "status-offline");
  pill.classList.add("status-loading");
  statusText.textContent = "Connecting…";

  try {
    const [health, modelsResp] = await Promise.all([api.health(), api.listModels()]);
    pill.classList.remove("status-loading");
    pill.classList.add("status-online");
    statusText.textContent = `API Online (${health.device})`;

    appState.models = modelsResp.models || [];
    appState.defaultModelKey = modelsResp.default_model_key || "baseline";
    populateModelSelects();

    $("apiHealthDetails").textContent = JSON.stringify(
      {
        status: health.status,
        device: health.device,
        default_model: health.default_model_key,
        loaded_models: health.loaded_models,
      },
      null,
      2
    );
  } catch (err) {
    pill.classList.remove("status-loading");
    pill.classList.add("status-offline");
    statusText.textContent = "API Offline";
    populateModelSelects();
    $("apiHealthDetails").textContent = `Cannot connect to the API:\n${err.message}`;
  }
}

function initApiModal() {
  const modal = $("apiModal");
  const openModal = () => {
    $("apiBaseUrlInput").value = api.baseUrl;
    modal.classList.remove("hidden");
  };
  const closeModal = () => modal.classList.add("hidden");

  $("statusPill").addEventListener("click", openModal);
  $("closeApiModal").addEventListener("click", closeModal);
  modal.addEventListener("click", (e) => {
    if (e.target === modal) closeModal();
  });

  $("resetApiUrlBtn").addEventListener("click", async () => {
    $("apiBaseUrlInput").value = "";
    api.setBaseUrl("");
    saveApiBaseUrl("");
    await refreshBackendStatus();
    showToast("Default API URL restored.", "success");
  });

  $("saveApiUrlBtn").addEventListener("click", async () => {
    const val = $("apiBaseUrlInput").value.trim();
    api.setBaseUrl(val);
    saveApiBaseUrl(val);
    await refreshBackendStatus();
    showToast("API URL updated.", "success");
    closeModal();
  });
}

/* ==================== Tab 1: Single Translation ==================== */
function syncSlidersToPreset(presetName) {
  const preset = DECODING_PRESETS[presetName];
  if (!preset) return;
  $("beamSlider").value = String(preset.num_beams);
  $("beamValue").textContent = String(preset.num_beams);
  $("maxTokensSlider").value = String(preset.max_new_tokens);
  $("maxTokensValue").textContent = String(preset.max_new_tokens);
  $("lengthPenaltySlider").value = String(preset.length_penalty);
  $("lengthPenaltyValue").textContent = preset.length_penalty.toFixed(1);
  $("noRepeatSlider").value = String(preset.no_repeat_ngram_size);
  $("noRepeatValue").textContent = String(preset.no_repeat_ngram_size);
}

function getTranslateDecodingPayload() {
  const preset = $("translatePresetSelect").value;
  if (preset !== "custom" && DECODING_PRESETS[preset]) {
    return {
      preset,
      max_new_tokens: Number($("maxTokensSlider").value),
    };
  }
  return {
    preset: "custom",
    num_beams: Number($("beamSlider").value),
    max_new_tokens: Number($("maxTokensSlider").value),
    length_penalty: Number($("lengthPenaltySlider").value),
    no_repeat_ngram_size: Number($("noRepeatSlider").value),
  };
}

function updateSourceCounters() {
  const text = $("sourceInput").value;
  const chars = text.length;
  const words = text.trim() ? text.trim().split(/\s+/).length : 0;
  $("sourceCounters").textContent = `${chars.toLocaleString("en-US")} ${chars === 1 ? "character" : "characters"} · ${words.toLocaleString("en-US")} ${words === 1 ? "word" : "words"}`;
}

function renderHistory() {
  $("historyCount").textContent = String(appState.history.length);
  const container = $("historyList");
  if (!appState.history.length) {
    container.innerHTML = `<p class="muted-meta">No translation history yet.</p>`;
    return;
  }

  container.innerHTML = appState.history
    .map((item, idx) => {
      const timeStr = new Date(item.timestamp).toLocaleString("en-US");
      return `
        <div class="history-item" data-index="${idx}">
          <div class="history-item-top">
            <span><strong>${escapeHtml(modelLabel(item.modelKey))}</strong> · ${escapeHtml(item.latencyMs)} ms</span>
            <span>${escapeHtml(timeStr)}</span>
          </div>
          <div class="history-item-en">${escapeHtml(item.source)}</div>
          <div class="history-item-vi">${escapeHtml(item.translated)}</div>
        </div>
      `;
    })
    .join("");

  container.querySelectorAll(".history-item").forEach((el) => {
    el.addEventListener("click", () => {
      const entry = appState.history[Number(el.dataset.index)];
      if (!entry) return;
      $("sourceInput").value = entry.source;
      updateSourceCounters();
      setTranslationOutput(entry.translated);
      showToast("Translation restored from history.");
    });
  });
}

function setTranslationOutput(text) {
  appState.lastTranslation = text || "";
  const out = $("targetOutput");
  if (appState.lastTranslation) {
    out.textContent = appState.lastTranslation;
    out.classList.remove("placeholder");
    $("copyOutputBtn").disabled = false;
    $("downloadOutputBtn").disabled = false;
  } else {
    out.textContent = "Your Vietnamese translation will appear here.";
    out.classList.add("placeholder");
    $("copyOutputBtn").disabled = true;
    $("downloadOutputBtn").disabled = true;
  }
}

async function handleTranslate() {
  const text = $("sourceInput").value.trim();
  if (!text) {
    showToast("Enter English text to translate.", "error");
    return;
  }

  const btn = $("translateBtn");
  btn.disabled = true;
  $("translateSpinner").classList.remove("hidden");
  $("outputSkeleton").classList.remove("hidden");
  $("targetOutput").classList.add("hidden");

  try {
    const modelKey = $("translateModelSelect").value;
    const decoding = getTranslateDecodingPayload();
    const res = await api.translate({ text, modelKey, decoding });

    setTranslationOutput(res.translated_text);
    $("metricLatency").textContent = `${res.latency_ms.toFixed(1)} ms`;
    $("metricTokens").textContent = `${res.num_source_tokens} / ${res.num_target_tokens}`;
    $("metricChunks").textContent = String(res.num_chunks);

    appState.history = addHistoryEntry({
      source: text,
      translated: res.translated_text,
      modelKey: res.model_key,
      latencyMs: res.latency_ms.toFixed(1),
    });
    renderHistory();
  } catch (err) {
    showToast(`Translation failed: ${err.message}`, "error");
  } finally {
    btn.disabled = false;
    $("translateSpinner").classList.add("hidden");
    $("outputSkeleton").classList.add("hidden");
    $("targetOutput").classList.remove("hidden");
  }
}

function initTranslateTab() {
  // Quick sample chips
  const chipsContainer = $("sampleChips");
  QUICK_SAMPLES.forEach((sample) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip";
    chip.textContent = sample.label;
    chip.addEventListener("click", () => {
      $("sourceInput").value = sample.text;
      updateSourceCounters();
      $("sourceInput").focus();
    });
    chipsContainer.appendChild(chip);
  });

  // Decoding drawer & preset sync
  $("toggleDecodingBtn").addEventListener("click", () => {
    const drawer = $("decodingDrawer");
    const isHidden = drawer.classList.toggle("hidden");
    $("toggleDecodingBtn").setAttribute("aria-expanded", String(!isHidden));
  });

  $("translatePresetSelect").addEventListener("change", (e) => {
    syncSlidersToPreset(e.target.value);
  });

  const sliderBindings = [
    ["beamSlider", "beamValue", (v) => String(v)],
    ["maxTokensSlider", "maxTokensValue", (v) => String(v)],
    ["lengthPenaltySlider", "lengthPenaltyValue", (v) => Number(v).toFixed(1)],
    ["noRepeatSlider", "noRepeatValue", (v) => String(v)],
  ];
  sliderBindings.forEach(([sliderId, valId, fmt]) => {
    $(sliderId).addEventListener("input", (e) => {
      $(valId).textContent = fmt(e.target.value);
      if (sliderId !== "maxTokensSlider") {
        $("translatePresetSelect").value = "custom";
      }
    });
  });

  $("sourceInput").addEventListener("input", updateSourceCounters);
  $("sourceInput").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      handleTranslate();
    }
  });

  $("clearSourceBtn").addEventListener("click", () => {
    $("sourceInput").value = "";
    updateSourceCounters();
    setTranslationOutput("");
    $("metricLatency").textContent = "—";
    $("metricTokens").textContent = "—";
    $("metricChunks").textContent = "—";
  });

  $("translateBtn").addEventListener("click", handleTranslate);

  $("copyOutputBtn").addEventListener("click", async () => {
    if (!appState.lastTranslation) return;
    try {
      await navigator.clipboard.writeText(appState.lastTranslation);
      showToast("Vietnamese translation copied.", "success");
    } catch {
      showToast("Could not access the clipboard.", "error");
    }
  });

  $("downloadOutputBtn").addEventListener("click", () => {
    if (!appState.lastTranslation) return;
    const blob = new Blob([appState.lastTranslation + "\n"], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "translation_vi.txt";
    a.click();
    URL.revokeObjectURL(url);
  });

  // History controls
  $("toggleHistoryBtn").addEventListener("click", () => {
    $("historyPanel").classList.toggle("hidden");
  });

  $("exportHistoryBtn").addEventListener("click", () => {
    if (!appState.history.length) {
      showToast("No history to export.");
      return;
    }
    const blob = new Blob([JSON.stringify(appState.history, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "envi_translation_history.json";
    a.click();
    URL.revokeObjectURL(url);
  });

  $("clearHistoryBtn").addEventListener("click", () => {
    appState.history = clearHistoryStorage();
    renderHistory();
    showToast("Translation history cleared.");
  });

  renderHistory();
}

/* ==================== Tab 2: Compare Models ==================== */
function renderCompareOutputs() {
  const data = appState.lastCompare;
  if (!data) return;

  const outA = $("compareOutputA");
  const outB = $("compareOutputB");
  outA.classList.remove("placeholder");
  outB.classList.remove("placeholder");

  $("compareLabelA").textContent = modelLabel(data.model_a.model_key);
  $("compareLabelB").textContent = modelLabel(data.model_b.model_key);
  outA.textContent = data.model_a.translated_text;

  if ($("highlightDiffCheck").checked) {
    outB.innerHTML = renderDiffHtml(data.model_a.translated_text, data.model_b.translated_text);
  } else {
    outB.textContent = data.model_b.translated_text;
  }

  $("compareMetaA").textContent = `Latency: ${data.model_a.latency_ms.toFixed(1)} ms · Tokens: ${data.model_a.num_source_tokens}/${data.model_a.num_target_tokens}`;
  $("compareMetaB").textContent = `Latency: ${data.model_b.latency_ms.toFixed(1)} ms · Tokens: ${data.model_b.num_source_tokens}/${data.model_b.num_target_tokens}`;
  $("copyCompareA").disabled = false;
  $("copyCompareB").disabled = false;
}

function initCompareTab() {
  $("swapModelsBtn").addEventListener("click", () => {
    const a = $("compareModelA");
    const b = $("compareModelB");
    const tmp = a.value;
    a.value = b.value;
    b.value = tmp;
  });

  $("highlightDiffCheck").addEventListener("change", renderCompareOutputs);

  $("compareBtn").addEventListener("click", async () => {
    const text = $("compareInput").value.trim();
    if (!text) {
      showToast("Enter English text to compare.", "error");
      return;
    }

    const btn = $("compareBtn");
    btn.disabled = true;
    $("compareSpinner").classList.remove("hidden");

    try {
      const preset = $("comparePresetSelect").value;
      const res = await api.compare({
        text,
        modelA: $("compareModelA").value,
        modelB: $("compareModelB").value,
        decoding: { preset },
      });
      appState.lastCompare = res;
      renderCompareOutputs();
    } catch (err) {
      showToast(`Comparison failed: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      $("compareSpinner").classList.add("hidden");
    }
  });

  $("copyCompareA").addEventListener("click", async () => {
    if (!appState.lastCompare) return;
    await navigator.clipboard.writeText(appState.lastCompare.model_a.translated_text);
    showToast("Model A translation copied.", "success");
  });

  $("copyCompareB").addEventListener("click", async () => {
    if (!appState.lastCompare) return;
    await navigator.clipboard.writeText(appState.lastCompare.model_b.translated_text);
    showToast("Model B translation copied.", "success");
  });
}

/* ==================== Tab 3: Batch File Translation ==================== */
function setSelectedFile(file) {
  appState.selectedFile = file;
  const isCsv = file && file.name.toLowerCase().endsWith(".csv");
  $("csvFieldsGroup").classList.toggle("hidden", !isCsv);
  $("batchTranslateBtn").disabled = !file;

  if (file) {
    const sizeKb = (file.size / 1024).toFixed(1);
    $("dropzoneTitle").textContent = `Selected: ${file.name}`;
    $("dropzoneSub").textContent = `${sizeKb} KB · ${isCsv ? "CSV file" : "TXT file"}`;
    $("batchStatusText").textContent = `Ready to translate "${file.name}".`;
  }
}

function renderBatchPreview(filename, text) {
  const card = $("batchPreviewCard");
  const container = $("batchPreviewContent");
  card.classList.remove("hidden");

  if (filename.toLowerCase().endsWith(".csv")) {
    const { headers, rows } = parseCsvPreview(text, 25);
    $("batchPreviewMeta").textContent = `Showing the first ${rows.length} rows`;
    if (!headers.length) {
      container.innerHTML = `<p class="muted-meta">The CSV file is empty.</p>`;
      return;
    }
    const thead = headers.map((h) => `<th>${escapeHtml(h)}</th>`).join("");
    const tbody = rows
      .map((row) => `<tr>${headers.map((_, idx) => `<td>${escapeHtml(row[idx] ?? "")}</td>`).join("")}</tr>`)
      .join("");
    container.innerHTML = `<table class="data-table"><thead><tr>${thead}</tr></thead><tbody>${tbody}</tbody></table>`;
  } else {
    const lines = text.split(/\r?\n/).filter((l, idx, arr) => !(idx === arr.length - 1 && l === ""));
    const previewLines = lines.slice(0, 30);
    $("batchPreviewMeta").textContent = `Showing ${previewLines.length} of ${lines.length} lines`;
    container.innerHTML = `<pre class="preview-pre">${escapeHtml(previewLines.join("\n"))}</pre>`;
  }
}

function initBatchTab() {
  const dropzone = $("dropzone");
  const fileInput = $("batchFileInput");

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files?.[0]) setSelectedFile(fileInput.files[0]);
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    const file = e.dataTransfer?.files?.[0];
    if (file) setSelectedFile(file);
  });

  $("batchTranslateBtn").addEventListener("click", async () => {
    if (!appState.selectedFile) return;

    const btn = $("batchTranslateBtn");
    btn.disabled = true;
    $("batchSpinner").classList.remove("hidden");
    $("batchStatusText").textContent = `Translating "${appState.selectedFile.name}"...`;

    try {
      const { blob, filename, text } = await api.translateFile({
        file: appState.selectedFile,
        modelKey: $("batchModelSelect").value,
        srcColumn: $("csvSrcCol").value.trim() || "src_en",
        tgtColumn: $("csvTgtCol").value.trim() || "translated_vi",
        numBeams: Number($("batchBeams").value) || 4,
      });

      if (appState.lastBatchBlobUrl) {
        URL.revokeObjectURL(appState.lastBatchBlobUrl);
      }
      appState.lastBatchBlobUrl = URL.createObjectURL(blob);

      const dl = $("batchDownloadLink");
      dl.href = appState.lastBatchBlobUrl;
      dl.download = filename;
      dl.classList.remove("hidden");

      renderBatchPreview(filename, text);
      $("batchStatusText").textContent = `Done. "${filename}" is ready to download.`;
      showToast("File translation complete.", "success");
    } catch (err) {
      $("batchStatusText").textContent = `Error: ${err.message}`;
      showToast(`File translation failed: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      $("batchSpinner").classList.add("hidden");
    }
  });
}

/* ==================== Tab 4: Experiments Dashboard ==================== */
function fmtMetric(val, digits = 2) {
  return typeof val === "number" ? val.toFixed(digits) : "—";
}

function renderStatusBadge(status) {
  if (status === "completed") return `<span class="badge badge-ok">completed</span>`;
  if (status === "running") return `<span class="badge badge-run">running</span>`;
  if (status === "failed") return `<span class="badge badge-fail">failed</span>`;
  return `<span class="badge">${escapeHtml(status)}</span>`;
}

function renderExperimentsView(filterQuery = "") {
  const runs = appState.experiments;
  const q = filterQuery.trim().toLowerCase();
  const filtered = q
    ? runs.filter((r) =>
        [r.run_id, r.model_short_name, r.dataset_name, RUN_LABELS[r.mode] || r.mode, r.status]
          .join(" ")
          .toLowerCase()
          .includes(q)
      )
    : runs;

  // KPI cards
  $("kpiTotalRuns").textContent = String(runs.length);
  const prod = runs.find((r) => r.promoted);
  $("kpiProdRun").textContent = prod ? prod.run_id : "No promoted model";

  const testBleus = runs.map((r) => r.test_metrics?.test?.bleu).filter((v) => typeof v === "number");
  const testChrfs = runs.map((r) => r.test_metrics?.test?.chrf).filter((v) => typeof v === "number");
  $("kpiBestBleu").textContent = testBleus.length ? Math.max(...testBleus).toFixed(2) : "—";
  $("kpiBestChrf").textContent = testChrfs.length ? Math.max(...testChrfs).toFixed(2) : "—";

  // Horizontal BLEU Bar Chart
  const chartEl = $("bleuBarChart");
  const chartRuns = runs
    .filter((r) => typeof r.test_metrics?.test?.bleu === "number")
    .sort((a, b) => b.test_metrics.test.bleu - a.test_metrics.test.bleu)
    .slice(0, 10);

  if (!chartRuns.length) {
    chartEl.innerHTML = `<p class="muted-meta">No test BLEU scores are available yet.</p>`;
  } else {
    const maxBleu = Math.max(...chartRuns.map((r) => r.test_metrics.test.bleu), 1);
    chartEl.innerHTML = chartRuns
      .map((r) => {
        const score = r.test_metrics.test.bleu;
        const pct = Math.max(4, Math.min(100, (score / maxBleu) * 100));
        return `
          <div class="bar-row">
            <span class="bar-label" title="${escapeHtml(r.run_id)}">${escapeHtml(r.run_id)}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
            <span class="bar-val">${score.toFixed(2)}</span>
          </div>
        `;
      })
      .join("");
  }

  // Table
  const tbody = $("experimentsTableBody");
  if (!filtered.length) {
    tbody.innerHTML = `<tr><td colspan="10" class="empty-cell">No matching experiments.</td></tr>`;
    return;
  }

  tbody.innerHTML = filtered
    .map((r) => {
      const testRes = r.test_metrics?.test || r.test_metrics?.validation || {};
      const prodBadge = r.promoted ? `<span class="badge badge-prod">PROD</span>` : "";
      return `
        <tr>
          <td><code>${escapeHtml(r.run_id)}</code>${prodBadge}</td>
          <td>${escapeHtml(r.model_short_name)}</td>
          <td>${escapeHtml(RUN_LABELS[r.mode] || r.mode)}</td>
          <td>${escapeHtml(r.dataset_name)}</td>
          <td>${renderStatusBadge(r.status)}</td>
          <td class="num">${fmtMetric(r.val_metrics?.bleu)}</td>
          <td class="num"><strong>${fmtMetric(testRes.bleu)}</strong></td>
          <td class="num">${fmtMetric(testRes.chrf)}</td>
          <td class="num">${fmtMetric(testRes.ter)}</td>
          <td class="num">${fmtMetric(testRes.latency_p50_ms, 1)}</td>
        </tr>
      `;
    })
    .join("");
}

async function refreshExperiments() {
  try {
    const resp = await api.listExperiments();
    appState.experiments = resp.runs || [];
    renderExperimentsView($("experimentSearch").value);
  } catch (err) {
    $("experimentsTableBody").innerHTML = `<tr><td colspan="10" class="empty-cell">Could not load experiments: ${escapeHtml(err.message)}</td></tr>`;
  }
}

function initExperimentsTab() {
  $("refreshExperimentsBtn").addEventListener("click", refreshExperiments);
  $("experimentSearch").addEventListener("input", (e) => {
    renderExperimentsView(e.target.value);
  });
}

/* ==================== Bootstrap ==================== */
async function bootstrap() {
  initTheme();
  initTabs();
  initApiModal();
  initTranslateTab();
  initCompareTab();
  initBatchTab();
  initExperimentsTab();
  await refreshBackendStatus();
}

bootstrap();
