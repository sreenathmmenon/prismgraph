window.API_BASE = window.API_BASE || "/api";

const PrismAPI = {
  async request(path, options = {}) {
    const url = `${window.API_BASE}${path}`;
    const res = await fetch(url, options);
    const text = await res.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      throw new Error(`Invalid JSON from ${url} (HTTP ${res.status})`);
    }
    if (!res.ok) {
      const msg = (data && (data.detail || data.message)) || `HTTP ${res.status}`;
      throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
    }
    return data;
  },

  search(payload) {
    return this.request("/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  searchPhoto(formData) {
    return this.request("/search/photo", {
      method: "POST",
      body: formData,
    });
  },

  compareFaces(query) {
    return this.request("/compare-faces", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
    });
  },

  addToCart(runId, productId, idempotencyKey, expectedRevision = 0) {
    return this.request(`/search/${encodeURIComponent(runId)}/cart`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Idempotency-Key": idempotencyKey,
      },
      body: JSON.stringify({
        product_id: productId,
        expected_revision: expectedRevision,
      }),
    });
  },

  getShoppers() {
    return this.request("/shoppers");
  },

  getCoverage() {
    return this.request("/coverage");
  },

  getProof() {
    return this.request("/proof");
  },

  getTrace(runId) {
    return this.request(`/trace/${encodeURIComponent(runId)}`);
  },

  getRecentTraces() {
    return this.request("/traces");
  },

  getStaff() {
    return this.request("/staff");
  },

  decideStaff(itemId, verdict, idempotencyKey) {
    return this.request(`/staff/${encodeURIComponent(itemId)}`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Idempotency-Key": idempotencyKey,
      },
      body: JSON.stringify({ verdict }),
    });
  },

  promoteFailure(caseId) {
    return this.request(`/staff/promote/${encodeURIComponent(caseId)}`, {
      method: "POST",
    });
  },
};

// Safe DOM builder — always uses textContent for strings (zero innerHTML XSS)
function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "style" && typeof v === "object") Object.assign(node.style, v);
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2).toLowerCase(), v);
    else node.setAttribute(k, String(v));
  }
  const arr = Array.isArray(children) ? children : [children];
  for (const child of arr) {
    if (child === null || child === undefined || child === false) continue;
    if (typeof child === "string" || typeof child === "number") {
      node.appendChild(document.createTextNode(String(child)));
    } else if (child instanceof Node) {
      node.appendChild(child);
    }
  }
  return node;
}

function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}
