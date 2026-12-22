import { formatParams } from "../api.js";
import { CompareIcon } from "./Icons.jsx";

export default function ModelComparisonPanel({ comparison }) {
  const isGlaucoma = comparison.consensus_diagnosis === "Glaucoma";

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <CompareIcon size={16} />
          5-Model Consensus Comparison
        </h2>
        <span className="panel-kicker">Cross-Paradigm Check</span>
      </div>

      <div className="consensus-head">
        <div>
          <div className="verdict-label">Majority Consensus Verdict</div>
          <div className={`verdict-value ${isGlaucoma ? "glaucoma" : "normal"}`} style={{ fontSize: 22 }}>
            {comparison.consensus_diagnosis}
          </div>
        </div>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
          <span className={`tag ${isGlaucoma ? "tag-danger" : "tag-ok"}`}>
            {comparison.agreement_count}/{comparison.total_models} Models Agree
          </span>
          <span className="tag tag-muted mono">
            Threshold {comparison.diagnostic_threshold_used.toFixed(2)}
          </span>
        </div>
      </div>

      <div className="data-table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>Model Architecture</th>
              <th>Glaucoma Prob.</th>
              <th>Verdict</th>
              <th>Params</th>
              <th>Latency</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {comparison.models.map((row) => {
              const rowGlaucoma = row.diagnosis === "Glaucoma";
              return (
                <tr key={row.model_type}>
                  <td style={{ fontWeight: 700 }}>{row.label}</td>
                  <td>
                    <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                      <div className="prob-bar-track">
                        <div
                          className="prob-bar-fill"
                          style={{
                            width: `${(row.glaucoma_probability * 100).toFixed(1)}%`,
                            background: rowGlaucoma ? "var(--status-danger)" : "var(--status-ok)"
                          }}
                        />
                      </div>
                      <span className="mono" style={{ fontSize: 12, fontWeight: 700, width: 48 }}>
                        {(row.glaucoma_probability * 100).toFixed(1)}%
                      </span>
                    </div>
                  </td>
                  <td>
                    <span className={`tag ${rowGlaucoma ? "tag-danger" : "tag-ok"}`}>
                      {row.diagnosis}
                    </span>
                  </td>
                  <td className="mono">{formatParams(row.params)}</td>
                  <td className="mono">{row.latency_ms.toFixed(0)} ms</td>
                  <td>
                    <span className={`tag ${row.weights_loaded ? "tag-ok" : "tag-warn"}`}>
                      {row.weights_loaded ? "Trained" : "Init"}
                    </span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
