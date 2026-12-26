import { useCallback, useEffect, useState } from "react";
import {
  compareModels,
  fetchHealth,
  fetchMetrics,
  fetchSampleFile,
  fetchSamples,
  screenImage
} from "./api.js";
import BenchmarksView from "./components/BenchmarksView.jsx";
import DiagnosticResults from "./components/DiagnosticResults.jsx";
import Header from "./components/Header.jsx";
import { AlertIcon, CloseIcon, IrisLogo } from "./components/Icons.jsx";
import ImageUploader from "./components/ImageUploader.jsx";
import ModelComparisonPanel from "./components/ModelComparisonPanel.jsx";
import ProtocolControls from "./components/ProtocolControls.jsx";

export default function App() {
  const [theme, setTheme] = useState("dark");
  const [activeTab, setActiveTab] = useState("screen");
  const [health, setHealth] = useState(null);
  const [metricsData, setMetricsData] = useState(null);
  const [samples, setSamples] = useState([]);

  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loadingSampleId, setLoadingSampleId] = useState(null);

  const [modelType, setModelType] = useState("ensemble");
  const [diagThreshold, setDiagThreshold] = useState(0.5);
  const [heatmapOpacity, setHeatmapOpacity] = useState(0.6);
  const [enableTTA, setEnableTTA] = useState(true);
  const [enableXAI, setEnableXAI] = useState(true);

  const [results, setResults] = useState(null);
  const [comparison, setComparison] = useState(null);
  const [loadingScreen, setLoadingScreen] = useState(false);
  const [loadingCompare, setLoadingCompare] = useState(false);
  const [alert, setAlert] = useState(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  // Bootstrap backend telemetry, real dataset audit metrics, and demo test scans in parallel.
  useEffect(() => {
    let alive = true;
    Promise.allSettled([fetchHealth(), fetchMetrics(), fetchSamples()]).then(([h, m, s]) => {
      if (!alive) return;
      if (h.status === "fulfilled") setHealth(h.value);
      if (m.status === "fulfilled") setMetricsData(m.value);
      if (s.status === "fulfilled") setSamples(s.value.samples || []);
    });
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const applyFile = useCallback((file) => {
    setSelectedFile(file);
    setPreviewUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return URL.createObjectURL(file);
    });
    setResults(null);
    setComparison(null);
    setAlert(null);
  }, []);

  const handleSelectSample = useCallback(
    async (sample) => {
      setLoadingSampleId(sample.id);
      setAlert(null);
      try {
        const file = await fetchSampleFile(sample);
        applyFile(file);
      } catch (err) {
        setAlert({ title: "Sample Load Failed", message: err.message });
      } finally {
        setLoadingSampleId(null);
      }
    },
    [applyFile]
  );

  const handleRunScreen = useCallback(async () => {
    if (!selectedFile) return;
    setLoadingScreen(true);
    setAlert(null);
    try {
      const data = await screenImage(selectedFile, {
        modelType,
        diagThreshold,
        enableTTA,
        enableXAI
      });
      if (data.status === "rejected") {
        setResults(null);
        setAlert({
          title: "Out-of-Distribution Scan Rejected",
          message: `${data.reason} (Entropy: ${data.entropy_score})`
        });
      } else {
        setResults(data);
      }
    } catch (err) {
      setAlert({ title: "Screening Failed", message: err.message });
    } finally {
      setLoadingScreen(false);
    }
  }, [selectedFile, modelType, diagThreshold, enableTTA, enableXAI]);

  const handleRunCompare = useCallback(async () => {
    if (!selectedFile) return;
    setLoadingCompare(true);
    setAlert(null);
    try {
      const data = await compareModels(selectedFile, { diagThreshold, enableTTA });
      setComparison(data);
    } catch (err) {
      setAlert({ title: "Comparison Failed", message: err.message });
    } finally {
      setLoadingCompare(false);
    }
  }, [selectedFile, diagThreshold, enableTTA]);

  const isBusy = loadingScreen || loadingCompare;

  return (
    <div className="app-shell">
      <Header
        activeTab={activeTab}
        onTabChange={setActiveTab}
        health={health}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
      />

      <main className="main-container">
        {activeTab === "screen" ? (
          <div className="workspace-grid">
            <aside className="rail-stack">
              <ImageUploader
                selectedFile={selectedFile}
                previewUrl={previewUrl}
                isBusy={isBusy}
                samples={samples}
                loadingSampleId={loadingSampleId}
                onFileSelect={applyFile}
                onSelectSample={handleSelectSample}
              />
              <ProtocolControls
                modelType={modelType}
                onModelChange={setModelType}
                diagThreshold={diagThreshold}
                onThresholdChange={setDiagThreshold}
                heatmapOpacity={heatmapOpacity}
                onOpacityChange={setHeatmapOpacity}
                enableTTA={enableTTA}
                onToggleTTA={() => setEnableTTA((v) => !v)}
                enableXAI={enableXAI}
                onToggleXAI={() => setEnableXAI((v) => !v)}
                health={health}
                canRun={Boolean(selectedFile) && Boolean(health)}
                loadingScreen={loadingScreen}
                loadingCompare={loadingCompare}
                onRunScreen={handleRunScreen}
                onRunCompare={handleRunCompare}
              />
            </aside>

            <div className="stage-stack">
              {isBusy && !results && !comparison && (
                <section className="panel loading-stage">
                  <div className="spinner" />
                  <div style={{ fontWeight: 700, fontSize: 15 }}>
                    {loadingCompare
                      ? "Evaluating all 5 architectures side-by-side..."
                      : "Running segmentation, TTA & dual XAI attribution..."}
                  </div>
                  <div style={{ color: "var(--text-secondary)", fontSize: 12.5 }}>
                    Processing optic disc &amp; cup contours and neural attribution maps
                  </div>
                </section>
              )}

              {results && (
                <DiagnosticResults
                  results={results}
                  previewUrl={previewUrl}
                  heatmapOpacity={heatmapOpacity}
                  onOpacityChange={setHeatmapOpacity}
                  fileName={selectedFile?.name}
                />
              )}

              {comparison && <ModelComparisonPanel comparison={comparison} />}

              {!results && !comparison && !isBusy && (
                <section className="panel empty-stage">
                  <div className="empty-orb">
                    <IrisLogo size={34} />
                  </div>
                  <h1 className="empty-title">Ophthalmic Screening Workstation Ready</h1>
                  <p className="empty-desc">
                    Upload a retinal fundus image or choose a held-out test scan on the left to inspect optic disc &amp; cup segmentation, vertical CDR risk staging, dual explainability heatmaps, and 5-model consensus agreement.
                  </p>
                  <div className="capability-strip">
                    <div className="capability-card">
                      <strong>Disc &amp; Cup Segmentation</strong>
                      <span>Multi-task U-Net decoder trained across 1,151 verified masks</span>
                    </div>
                    <div className="capability-card">
                      <strong>Dual Explainable AI</strong>
                      <span>Grad-CAM CBAM maps paired with Integrated Gradients</span>
                    </div>
                    <div className="capability-card">
                      <strong>5-Model Consensus</strong>
                      <span>MLP, ResNet-34, EffNet-B0, DeiT-Tiny &amp; Stacking Ensemble</span>
                    </div>
                  </div>
                </section>
              )}
            </div>
          </div>
        ) : (
          <BenchmarksView metricsData={metricsData} />
        )}
      </main>

      <footer className="footer">
        VisionGuard AI v2 &bull; Ophthalmic Glaucoma Screening &amp; Optic Nerve Analysis Suite
      </footer>

      {alert && (
        <div className="toast" role="alert">
          <AlertIcon size={18} />
          <div style={{ flex: 1 }}>
            <div className="toast-title">{alert.title}</div>
            <div className="toast-body">{alert.message}</div>
          </div>
          <button type="button" className="icon-btn" onClick={() => setAlert(null)} style={{ width: 26, height: 26 }}>
            <CloseIcon size={13} />
          </button>
        </div>
      )}
    </div>
  );
}
