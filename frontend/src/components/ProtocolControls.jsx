import { formatParams } from "../api.js";
import { CompareIcon, LayersIcon, ScanIcon } from "./Icons.jsx";

const MODEL_META = [
  { key: "ensemble", name: "Stacking Ensemble", desc: "Student + DeiT-Tiny + MLP fusion" },
  { key: "student", name: "EfficientNet-B0 + CBAM", desc: "Distilled multi-task CNN" },
  { key: "teacher", name: "ResNet-34 + CBAM", desc: "Multi-task teacher CNN" },
  { key: "transformer", name: "DeiT-Tiny", desc: "Data-efficient Vision Transformer" },
  { key: "mlp", name: "4-Layer MLP Baseline", desc: "Feedforward ANN baseline" }
];

export default function ProtocolControls({
  modelType,
  onModelChange,
  diagThreshold,
  onThresholdChange,
  heatmapOpacity,
  onOpacityChange,
  enableTTA,
  onToggleTTA,
  enableXAI,
  onToggleXAI,
  health,
  canRun,
  loadingScreen,
  loadingCompare,
  onRunScreen,
  onRunCompare
}) {
  const busy = loadingScreen || loadingCompare;

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <LayersIcon size={16} />
          Diagnostic Protocol
        </h2>
        <span className="panel-kicker">Step 02</span>
      </div>

      <div className="model-list">
        {MODEL_META.map((m) => {
          const loaded = Boolean(health?.loaded_weights?.[m.key]);
          const params = health?.param_counts?.[m.key];
          return (
            <button
              key={m.key}
              type="button"
              className={`model-option ${modelType === m.key ? "selected" : ""}`}
              onClick={() => onModelChange(m.key)}
            >
              <div>
                <div className="model-option-name">
                  <span className={`weight-dot ${loaded ? "ready" : ""}`} title={loaded ? "Trained weights loaded" : "Pending trained weights"} />
                  {m.name}
                </div>
                <div className="model-option-desc">{m.desc}</div>
              </div>
              <div className="model-option-meta">
                <span className="model-param-badge">{formatParams(params)}</span>
                <span style={{ fontSize: 10, color: loaded ? "var(--status-ok)" : "var(--status-warn)", fontWeight: 700 }}>
                  {loaded ? "TRAINED" : "INIT"}
                </span>
              </div>
            </button>
          );
        })}
      </div>

      <div className="control-block">
        <div className="control-row">
          <span>Decision Threshold</span>
          <span className="control-value">{diagThreshold.toFixed(2)}</span>
        </div>
        <input
          type="range"
          min="0.10"
          max="0.90"
          step="0.05"
          value={diagThreshold}
          onChange={(e) => onThresholdChange(parseFloat(e.target.value))}
          className="range-input"
        />
        <div className="range-scale">
          <span>Higher Sensitivity</span>
          <span>Balanced (0.50)</span>
          <span>Higher Specificity</span>
        </div>
      </div>

      <div className="control-block">
        <div className="control-row">
          <span>XAI Overlay Opacity</span>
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

      <div className="toggle-list">
        <button type="button" className="toggle-card" onClick={onToggleTTA}>
          <span>3&times; TTA</span>
          <span className={`switch ${enableTTA ? "on" : ""}`}>
            <span className="switch-knob" />
          </span>
        </button>
        <button type="button" className="toggle-card" onClick={onToggleXAI}>
          <span>Dual XAI</span>
          <span className={`switch ${enableXAI ? "on" : ""}`}>
            <span className="switch-knob" />
          </span>
        </button>
      </div>

      <div className="action-stack">
        <button
          type="button"
          className="btn btn-primary"
          disabled={!canRun || busy}
          onClick={onRunScreen}
        >
          <ScanIcon size={16} />
          {loadingScreen ? "Running Screening..." : "Run Clinical Screening"}
        </button>
        <button
          type="button"
          className="btn btn-secondary"
          disabled={!canRun || busy}
          onClick={onRunCompare}
        >
          <CompareIcon size={16} />
          {loadingCompare ? "Comparing 5 Models..." : "Compare All 5 Models"}
        </button>
      </div>
    </section>
  );
}
