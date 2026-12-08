/**
 * Fetch-based API client for the FastAPI English-Vietnamese NMT backend.
 */
export class NMTApiClient {
  constructor(baseUrl = "", timeoutMs = 120000) {
    this.baseUrl = (baseUrl || "").replace(/\/+$/, "");
    this.timeoutMs = timeoutMs;
  }

  setBaseUrl(url) {
    this.baseUrl = (url || "").trim().replace(/\/+$/, "");
  }

  _url(path) {
    return `${this.baseUrl}${path}`;
  }

  async _fetch(path, options = {}) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);

    try {
      const response = await fetch(this._url(path), {
        ...options,
        signal: controller.signal,
      });

      if (!response.ok) {
        let detail = `HTTP ${response.status}`;
        try {
          const errJson = await response.json();
          detail = errJson.detail || JSON.stringify(errJson);
        } catch {
          const text = await response.text();
          if (text) detail = text;
        }
        throw new Error(detail);
      }

      return response;
    } catch (err) {
      if (err.name === "AbortError") {
        throw new Error("Yêu cầu quá thời gian chờ (timeout).");
      }
      throw err;
    } finally {
      clearTimeout(timer);
    }
  }

  async health() {
    const res = await this._fetch("/health");
    return res.json();
  }

  async listModels() {
    const res = await this._fetch("/api/v1/models");
    return res.json();
  }

  async listExperiments() {
    const res = await this._fetch("/api/v1/experiments");
    return res.json();
  }

  async translate({ text, modelKey, decoding }) {
    const payload = { text };
    if (modelKey) payload.model_key = modelKey;
    if (decoding) payload.decoding = decoding;

    const res = await this._fetch("/api/v1/translate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return res.json();
  }

  async compare({ text, modelA, modelB, decoding }) {
    const payload = {
      text,
      model_a: modelA,
      model_b: modelB,
    };
    if (decoding) payload.decoding = decoding;

    const res = await this._fetch("/api/v1/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return res.json();
  }

  async translateFile({ file, modelKey, srcColumn, tgtColumn, numBeams }) {
    const form = new FormData();
    form.append("file", file);
    if (modelKey) form.append("model_key", modelKey);
    if (srcColumn) form.append("src_column", srcColumn);
    if (tgtColumn) form.append("tgt_column", tgtColumn);
    if (numBeams != null) form.append("num_beams", String(numBeams));

    const res = await this._fetch("/api/v1/translate/file", {
      method: "POST",
      body: form,
    });

    const blob = await res.blob();
    const contentDisposition = res.headers.get("content-disposition") || "";
    const match = contentDisposition.match(/filename="([^"]+)"/i);
    const filename = match ? match[1] : `translated_${file.name}`;
    return { blob, filename, text: await blob.text() };
  }
}
