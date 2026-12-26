import { useState } from "react";
import { formatParams } from "../api.js";
import {
  AlertIcon,
  CheckCircleIcon,
  CloseIcon,
  PrinterIcon,
  ShieldIcon,
  ZoomIcon
} from "./Icons.jsx";

// Render animated SVG progress ring mapped to glaucoma probability (0-100%).
function RadialGauge({ probability, isGlaucoma }) {
  const pct = Math.max(0, Math.min(100, probability * 100));
  const r = 74;
  const circ = 2 * Math.PI * r;
  const dash = (pct / 100) * circ;
  const strokeColor = isGlaucoma ? "var(--status-danger)" : "var(--status-ok)";

  return (
    <div className="gauge-wrap">
      <svg width="190" height="190" viewBox="0 0 190 190" style={{ transform: "rotate(-90deg)" }}>
        <circle
          cx="95"
          cy="95"
          r={r}
          fill="none"
          stroke="var(--bg-hover)"
          strokeWidth="12"
        />
        <circle
          cx="95"
          cy="95"
          r={r}
          fill="none"
          stroke={strokeColor}
          strokeWidth="12"
          strokeLinecap="round"
          strokeDasharray={`${dash} ${circ}`}
          style={{ transition: "stroke-dasharray 0.55s ease" }}
        />
      </svg>
      <div className="gauge-center">
        <div className="gauge-percent" style={{ color: strokeColor }}>
          {pct.toFixed(1)}%
        </div>
        <div className="gauge-caption">Glaucoma Risk</div>
      </div>
    </div>
  );
}

export default function DiagnosticResults({
  results,
  previewUrl,
  heatmapOpacity,
  onOpacityChange,
  fileName
}) {
  const [zoomPanel, setZoomPanel] = useState(null);
  const isGlaucoma = results.diagnosis === "Glaucoma";
  const diagClass = isGlaucoma ? "glaucoma" : "normal";
  const cdrPct = Math.max(0, Math.min(100, (results.cup_to_disc_ratio || 0) * 100));

  const riskBadgeClass =
    results.cdr_risk_level === "High Risk"
      ? "tag-danger"
      : results.cdr_risk_level === "Borderline"
      ? "tag-warn"
      : results.cdr_risk_level === "Normal"
      ? "tag-ok"
      : "tag-muted";

  const panels = [
    {
      id: "seg",
      title: "Optic Disc & Cup Segmentation",
      badge: results.disc_detected ? `CDR ${results.cup_to_disc_ratio.toFixed(2)}` : "No Disc",
      badgeClass: riskBadgeClass,
      src: `data:image/jpeg;base64,${results.segmentation_overlay}`,
      blend: false,
      footer: (
        <span>
          <span className="legend-dot" style={{ background: "var(--accent-disc)" }} />
          Disc
          <span style={{ margin: "0 8px", opacity: 0.4 }}>|</span>
          <span className="legend-dot" style={{ background: "var(--accent-cup)" }} />
          Cup
        </span>
      )
    },
    {
      id: "gradcam",
      title: "Grad-CAM Attention",
      badge: "CBAM Layer",
      badgeClass: "tag-teal",
      src: results.gradcam_heatmap ? `data:image/jpeg;base64,${results.gradcam_heatmap}` : null,
      blend: true,
      footer: <span>Regional activation overlay ({Math.round(heatmapOpacity * 100)}%)</span>
    },
    {
      id: "ig",
      title: "Integrated Gradients",
      badge: "Captum",
      badgeClass: "tag-cyan",
      src: results.integrated_gradients_heatmap
        ? `data:image/jpeg;base64,${results.integrated_gradients_heatmap}`
        : null,
      blend: true,
      footer: <span>Pixel-level attribution ({Math.round(heatmapOpacity * 100)}%)</span>
    }
  ];

  return (
    <>
      <div className="print-only-header">
        <div style={{ fontSize: 18, fontWeight: 800, color: "#0f2942" }}>
          VisionGuard AI v2 — Clinical Glaucoma Screening Report
        </div>
        <div style={{ fontSize: 12, color: "#475569", marginTop: 4 }}>
          File: {fileName || "Uploaded Fundus Scan"} &bull; Model: {results.model_type} &bull; Generated: {new Date().toLocaleString()}
        </div>
      </div>

      {!results.weights_loaded && (
        <div className="notice-banner no-print">
          <AlertIcon size={18} />
          <div>
            <strong>Preview Mode (Untrained Weights):</strong> Trained checkpoint for{" "}
            <span className="mono">{results.model_type}</span> is not yet placed in{" "}
            <span className="mono">model/</span>. Output probabilities and segmentation masks reflect initialized architecture verification only until RTX 4060 training finishes.
          </div>
        </div>
      )}

      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">
            <ShieldIcon size={16} />
            Executive Diagnostic Assessment
          </h2>
          <button
            type="button"
            className="btn btn-secondary btn-sm no-print"
            onClick={() => window.print()}
          >
            <PrinterIcon size={14} />
            Export PDF Report
          </button>
        </div>

        <div className="exec-grid">
          <RadialGauge probability={results.glaucoma_probability} isGlaucoma={isGlaucoma} />

          <div className="exec-details">
            <div className="verdict-row">
              <div>
                <div className="verdict-label">Screening Verdict</div>
                <div className={`verdict-value ${diagClass}`}>{results.diagnosis}</div>
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                <span className="tag tag-teal mono">{results.model_type.toUpperCase()}</span>
                <span className="tag tag-muted mono">{formatParams(results.params)} params</span>
                <span className={`tag ${results.tta_enabled ? "tag-cyan" : "tag-muted"}`}>
                  {results.tta_enabled ? "3× TTA On" : "Single Pass"}
                </span>
              </div>
            </div>

            <div className="kpi-mini-grid">
              <div className="kpi-mini">
                <div className="kpi-mini-label">Confidence</div>
                <div className="kpi-mini-val">{(results.confidence * 100).toFixed(1)}%</div>
              </div>
              <div className="kpi-mini">
                <div className="kpi-mini-label">Threshold</div>
                <div className="kpi-mini-val">{results.diagnostic_threshold_used.toFixed(2)}</div>
              </div>
              <div className="kpi-mini">
                <div className="kpi-mini-label">Entropy (OOD)</div>
                <div className="kpi-mini-val">{results.entropy_score.toFixed(3)}</div>
              </div>
              <div className="kpi-mini">
                <div className="kpi-mini-label">Latency</div>
                <div className="kpi-mini-val">{results.latency_ms.toFixed(0)} ms</div>
              </div>
            </div>

            <div className="cdr-card">
              <div className="cdr-top">
                <span>Vertical Cup-to-Disc Ratio (vCDR)</span>
                <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
                  <span className="mono">{results.disc_detected ? results.cup_to_disc_ratio.toFixed(3) : "N/A"}</span>
                  <span className={`tag ${riskBadgeClass}`}>{results.cdr_risk_level}</span>
                </span>
              </div>
              <div className="cdr-track">
                <div className="cdr-seg-normal" />
                <div className="cdr-seg-border" />
                <div className="cdr-seg-high" />
                {results.disc_detected && (
                  <div className="cdr-marker" style={{ left: `${cdrPct}%` }} />
                )}
              </div>
              <div className="cdr-ticks">
                <span>0.00</span>
                <span>0.50 Borderline</span>
                <span>0.65 High Risk</span>
                <span>1.00</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Multimodal Explainability &amp; Segmentation</h2>
          <span className="panel-kicker">Click any panel to zoom</span>
        </div>

        <div className="imaging-grid">
          {panels.map((p) => (
            <div
              key={p.id}
              className="img-card"
              onClick={() => p.src && setZoomPanel(p)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if ((e.key === "Enter" || e.key === " ") && p.src) setZoomPanel(p);
              }}
            >
              <div className="img-card-head">
                <span>{p.title}</span>
                <span className={`tag ${p.badgeClass}`}>{p.badge}</span>
              </div>
              <div className="img-stage">
                {p.src ? (
                  <>
                    {p.blend && previewUrl && <img src={previewUrl} alt="Original fundus" />}
                    <img
                      src={p.src}
                      alt={p.title}
                      className={p.blend ? "overlay-layer" : ""}
                      style={p.blend ? { opacity: heatmapOpacity } : undefined}
                    />
                    <div className="img-zoom-pill no-print">
                      <ZoomIcon size={13} />
                    </div>
                  </>
                ) : (
                  <div style={{ display: "grid", placeItems: "center", height: "100%", color: "var(--text-muted)", fontSize: 12, padding: 16, textAlign: "center" }}>
                    Enable Dual XAI toggle to compute this attribution map.
                  </div>
                )}
              </div>
              <div className="img-card-foot">{p.footer}</div>
            </div>
          ))}
        </div>
      </section>

      <div className={`recommendation-bar ${diagClass}`}>
        {isGlaucoma ? <AlertIcon size={20} /> : <CheckCircleIcon size={20} />}
        <span>{results.recommendation}</span>
      </div>

      <p className="disclaimer-note">
        Research &amp; educational screening decision-support tool only. Final diagnosis must be performed by a qualified ophthalmologist.
      </p>

      {zoomPanel && (
        <div className="modal-backdrop" onClick={() => setZoomPanel(null)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <span>{zoomPanel.title}</span>
              <button type="button" className="icon-btn" onClick={() => setZoomPanel(null)}>
                <CloseIcon size={16} />
              </button>
            </div>
            <div className="modal-body">
              <div className="modal-img-wrap">
                {zoomPanel.blend && previewUrl && <img src={previewUrl} alt="Original fundus" />}
                <img
                  src={zoomPanel.src}
                  alt={zoomPanel.title}
                  className={zoomPanel.blend ? "modal-overlay" : ""}
                  style={zoomPanel.blend ? { opacity: heatmapOpacity } : undefined}
                />
              </div>
              {zoomPanel.blend && (
                <div className="control-block" style={{ marginBottom: 0 }}>
                  <div className="control-row">
                    <span>Overlay Blend</span>
                    <span className="control-value">{Math.round(heatmapOpacity * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    min="0"
                    max="1"
                    step="0.05"
                    value={heatmapOpacity}
                    onChange={(e) => onOpacityChange(parseFloat(e.target.value))}
                    className="range-input"
                  />
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
