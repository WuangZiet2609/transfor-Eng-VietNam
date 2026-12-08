/**
 * XSS-safe HTML escaping, LCS word-level diffing, and RFC-4180 CSV preview parser.
 */

export function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

/**
 * Compute token-level LCS diff between reference text A and candidate text B.
 * Returns an array of `{ type: "same" | "add" | "del", token: string }`.
 */
export function computeWordDiff(textA, textB) {
  const a = String(textA || "").trim().split(/\s+/).filter(Boolean);
  const b = String(textB || "").trim().split(/\s+/).filter(Boolean);

  const m = a.length;
  const n = b.length;
  if (m === 0 && n === 0) return [];

  // Fallback for very large passages to keep O(m*n) memory bounded
  if (m * n > 250000) {
    return b.map((token) => ({ type: "same", token }));
  }

  const dp = Array.from({ length: m + 1 }, () => new Uint16Array(n + 1));
  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      if (a[i] === b[j]) {
        dp[i][j] = dp[i + 1][j + 1] + 1;
      } else {
        dp[i][j] = dp[i + 1][j] >= dp[i][j + 1] ? dp[i + 1][j] : dp[i][j + 1];
      }
    }
  }

  const ops = [];
  let i = 0;
  let j = 0;
  while (i < m && j < n) {
    if (a[i] === b[j]) {
      ops.push({ type: "same", token: b[j] });
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      ops.push({ type: "del", token: a[i] });
      i++;
    } else {
      ops.push({ type: "add", token: b[j] });
      j++;
    }
  }
  while (i < m) {
    ops.push({ type: "del", token: a[i++] });
  }
  while (j < n) {
    ops.push({ type: "add", token: b[j++] });
  }
  return ops;
}

export function renderDiffHtml(textA, textB) {
  const ops = computeWordDiff(textA, textB);
  return ops
    .map((op) => {
      const safe = escapeHtml(op.token);
      if (op.type === "add") return `<span class="diff-add">${safe}</span>`;
      if (op.type === "del") return `<span class="diff-del">${safe}</span>`;
      return safe;
    })
    .join(" ");
}

/**
 * Lightweight RFC-4180 CSV parser returning `{ headers: string[], rows: string[][] }`.
 */
export function parseCsvPreview(csvText, maxRows = 30) {
  const rows = [];
  let currentRow = [];
  let cell = "";
  let inQuotes = false;

  for (let i = 0; i < csvText.length; i++) {
    const ch = csvText[i];
    const next = csvText[i + 1];

    if (inQuotes) {
      if (ch === '"' && next === '"') {
        cell += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        cell += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      currentRow.push(cell);
      cell = "";
    } else if (ch === "\r" && next === "\n") {
      currentRow.push(cell);
      rows.push(currentRow);
      currentRow = [];
      cell = "";
      i++;
      if (rows.length > maxRows) break;
    } else if (ch === "\n") {
      currentRow.push(cell);
      rows.push(currentRow);
      currentRow = [];
      cell = "";
      if (rows.length > maxRows) break;
    } else {
      cell += ch;
    }
  }

  if (cell.length > 0 || currentRow.length > 0) {
    currentRow.push(cell);
    rows.push(currentRow);
  }

  if (rows.length === 0) return { headers: [], rows: [] };
  return { headers: rows[0], rows: rows.slice(1, maxRows + 1) };
}
