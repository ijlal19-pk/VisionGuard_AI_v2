import { ChartIcon, IrisLogo, MoonIcon, ScanIcon, SunIcon } from "./Icons.jsx";

export default function Header({ activeTab, onTabChange, health, theme, onToggleTheme }) {
  const online = Boolean(health);
  const loadedCount = health
    ? Object.values(health.loaded_weights || {}).filter(Boolean).length
    : 0;
  const totalModels = health
    ? Object.keys(health.loaded_weights || {}).length
    : 5;

  return (
    <header className="topbar">
      <div className="topbar-inner">
        <div className="brand">
          <div className="brand-mark">
            <IrisLogo size={22} />
          </div>
          <div style={{ minWidth: 0 }}>
            <div className="brand-name">
              VisionGuard AI
              <span className="version-chip">v2.0</span>
            </div>
            <div className="brand-sub">Multi-Dataset Glaucoma Screening &amp; Optic Nerve Analysis</div>
          </div>
        </div>

        <nav className="nav-tabs" aria-label="Primary">
          <button
            type="button"
            className={`nav-tab ${activeTab === "screen" ? "active" : ""}`}
            onClick={() => onTabChange("screen")}
          >
            <ScanIcon size={15} />
            Clinical Screening
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "benchmarks" ? "active" : ""}`}
            onClick={() => onTabChange("benchmarks")}
          >
            <ChartIcon size={15} />
            Benchmarks &amp; Audit
          </button>
        </nav>

        <div className="topbar-right">
          <div className="telemetry-pill" title="Backend & loaded weights status">
            <span className={`status-dot ${!online ? "offline" : loadedCount === 0 ? "warn" : ""}`} />
            <span>
              {!online
                ? "API Offline"
                : `${health.device.toUpperCase()} · ${loadedCount}/${totalModels} Weights`}
            </span>
          </div>
          <button
            type="button"
            className="icon-btn"
            onClick={onToggleTheme}
            aria-label="Toggle color theme"
            title={theme === "dark" ? "Switch to Light Theme" : "Switch to Dark Theme"}
          >
            {theme === "dark" ? <SunIcon size={16} /> : <MoonIcon size={16} />}
          </button>
        </div>
      </div>
    </header>
  );
}
