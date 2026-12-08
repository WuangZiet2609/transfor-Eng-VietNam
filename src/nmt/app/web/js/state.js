/**
 * Decoding presets, quick samples, and localStorage state persistence.
 */

export const DECODING_PRESETS = {
  balanced_beam: {
    num_beams: 4,
    max_new_tokens: 256,
    length_penalty: 1.0,
    no_repeat_ngram_size: 3,
  },
  fast_greedy: {
    num_beams: 1,
    max_new_tokens: 256,
    length_penalty: 1.0,
    no_repeat_ngram_size: 3,
  },
  high_quality_beam: {
    num_beams: 6,
    max_new_tokens: 320,
    length_penalty: 1.1,
    no_repeat_ngram_size: 3,
  },
};

export const QUICK_SAMPLES = [
  {
    label: "AI technology",
    text: "Neural machine translation uses encoder-decoder architectures with attention mechanisms to produce fluent translations across languages.",
  },
  {
    label: "Academic",
    text: "Clean parallel datasets and careful evaluation metrics such as SacreBLEU and chrF++ are essential for reproducible research.",
  },
  {
    label: "Multiple paragraphs",
    text: "Vietnam has a rapidly growing technology ecosystem with talented engineers.\n\nMany universities and research labs are investing heavily in natural language processing and artificial intelligence.",
  },
  {
    label: "Everyday conversation",
    text: "Good morning! Could you please recommend a quiet coffee shop near the university where we can review our project?",
  },
];

const STORAGE_KEYS = {
  theme: "envi_nmt_theme",
  apiUrl: "envi_nmt_api_url",
  history: "envi_nmt_history",
};

const MAX_HISTORY_ITEMS = 50;

export function loadTheme() {
  const saved = localStorage.getItem(STORAGE_KEYS.theme);
  if (saved === "dark" || saved === "light") return saved;
  return window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export function saveTheme(theme) {
  localStorage.setItem(STORAGE_KEYS.theme, theme);
}

export function loadApiBaseUrl() {
  return localStorage.getItem(STORAGE_KEYS.apiUrl) || "";
}

export function saveApiBaseUrl(url) {
  const cleaned = (url || "").trim();
  if (cleaned) {
    localStorage.setItem(STORAGE_KEYS.apiUrl, cleaned);
  } else {
    localStorage.removeItem(STORAGE_KEYS.apiUrl);
  }
}

export function loadHistory() {
  try {
    const raw = localStorage.getItem(STORAGE_KEYS.history);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function addHistoryEntry(entry) {
  const items = loadHistory();
  const next = [
    {
      id: `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      timestamp: new Date().toISOString(),
      ...entry,
    },
    ...items,
  ].slice(0, MAX_HISTORY_ITEMS);
  localStorage.setItem(STORAGE_KEYS.history, JSON.stringify(next));
  return next;
}

export function clearHistoryStorage() {
  localStorage.removeItem(STORAGE_KEYS.history);
  return [];
}
