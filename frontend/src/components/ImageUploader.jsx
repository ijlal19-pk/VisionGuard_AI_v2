import { useRef, useState } from "react";
import { UploadIcon } from "./Icons.jsx";

function formatBytes(bytes) {
  if (!bytes) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function ImageUploader({
  selectedFile,
  previewUrl,
  isBusy,
  samples,
  onFileSelect,
  onSelectSample,
  loadingSampleId
}) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  const handleFiles = (files) => {
    const file = files?.[0];
    if (file && file.type.startsWith("image/")) {
      onFileSelect(file);
    }
  };

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <UploadIcon size={16} />
          Fundus Image Acquisition
        </h2>
        <span className="panel-kicker">Step 01</span>
      </div>

      <div
        className={`dropzone ${dragging ? "dragging" : ""} ${previewUrl ? "has-image" : ""}`}
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          handleFiles(e.dataTransfer.files);
        }}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            inputRef.current?.click();
          }
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          hidden
          onChange={(e) => handleFiles(e.target.files)}
        />

        {previewUrl ? (
          <>
            <img src={previewUrl} alt="Selected retinal fundus" className="dropzone-preview" />
            {isBusy && <div className="scan-beam" />}
          </>
        ) : (
          <>
            <div className="dropzone-empty-icon">
              <UploadIcon size={22} />
            </div>
            <div className="dropzone-cta">Drop retinal fundus photograph</div>
            <div className="dropzone-hint">Supports JPG, PNG, BMP, TIFF &bull; Click to browse</div>
          </>
        )}
      </div>

      {selectedFile && (
        <div className="file-meta-bar">
          <span className="file-meta-name" title={selectedFile.name}>{selectedFile.name}</span>
          <span className="file-meta-size">{formatBytes(selectedFile.size)}</span>
        </div>
      )}

      {samples.length > 0 && (
        <div className="samples-section">
          <div className="samples-label">Quick Demo &mdash; Held-Out Test Scans</div>
          <div className="samples-grid">
            {samples.map((s) => (
              <button
                key={s.id}
                type="button"
                className="sample-chip"
                disabled={isBusy || loadingSampleId === s.id}
                onClick={() => onSelectSample(s)}
              >
                <div className="sample-chip-top">
                  <span>{s.dataset}</span>
                  <span className={`tag ${s.label === "Glaucoma" ? "tag-danger" : "tag-ok"}`}>
                    {loadingSampleId === s.id ? "..." : s.label}
                  </span>
                </div>
                <span className="sample-chip-sub">{s.filename}</span>
              </button>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
