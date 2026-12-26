// Centralized API endpoint base; override with VITE_API_URL in deployed environments.
const API_BASE = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");

async function parseResponse(response) {
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data?.detail || `Request failed with status ${response.status}`;
    throw new Error(detail);
  }
  return data;
}

export async function fetchHealth() {
  const res = await fetch(`${API_BASE}/api/health`);
  return parseResponse(res);
}

export async function fetchMetrics() {
  const res = await fetch(`${API_BASE}/api/metrics`);
  return parseResponse(res);
}

export async function fetchSamples() {
  const res = await fetch(`${API_BASE}/api/samples`);
  return parseResponse(res);
}

export async function fetchSampleFile(sample) {
  const res = await fetch(`${API_BASE}/api/samples/${encodeURIComponent(sample.id)}`);
  if (!res.ok) {
    throw new Error("Could not load sample image");
  }
  const blob = await res.blob();
  return new File([blob], sample.filename, { type: blob.type || "image/jpeg" });
}

export async function screenImage(file, options) {
  const form = new FormData();
  form.append("file", file);
  const params = new URLSearchParams({
    model_type: options.modelType,
    diag_threshold: String(options.diagThreshold),
    enable_tta: String(options.enableTTA),
    enable_xai: String(options.enableXAI)
  });
  const res = await fetch(`${API_BASE}/api/screen?${params.toString()}`, {
    method: "POST",
    body: form
  });
  return parseResponse(res);
}

export async function compareModels(file, options) {
  const form = new FormData();
  form.append("file", file);
  const params = new URLSearchParams({
    diag_threshold: String(options.diagThreshold),
    enable_tta: String(options.enableTTA)
  });
  const res = await fetch(`${API_BASE}/api/compare?${params.toString()}`, {
    method: "POST",
    body: form
  });
  return parseResponse(res);
}

export function plotUrl(filename) {
  return `${API_BASE}/api/plots/${encodeURIComponent(filename)}`;
}

export function formatParams(count) {
  if (count == null || Number.isNaN(Number(count))) return "—";
  const n = Number(count);
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(0)}K`;
  return String(n);
}
