import { useRef, useState } from "react";

interface Props {
  file: File | null;
  previewUrl: string;
  loading: boolean;
  onSelect: (file: File) => void;
  onValidationError?: () => void;
  onRemove: () => void;
  onAnalyze: () => void;
}

export default function ImageUploader({
  file,
  previewUrl,
  loading,
  onSelect,
  onValidationError,
  onRemove,
  onAnalyze,
}: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [validationError, setValidationError] = useState("");

  function acceptFile(selected: File) {
    if (!["image/jpeg", "image/png", "image/webp"].includes(selected.type)) {
      setValidationError("Please choose a JPG, PNG, or WebP image.");
      onValidationError?.();
      return;
    }
    if (selected.size > 10 * 1024 * 1024) {
      setValidationError("Please choose an image smaller than 10 MB.");
      onValidationError?.();
      return;
    }
    setValidationError("");
    onSelect(selected);
  }

  return (
    <section className="uploader-card" aria-label="Image upload">
      {previewUrl ? (
        <div className="preview">
          <img src={previewUrl} alt="Selected fruit preview" />
          <div className="preview-actions">
            <button
              className="replace-button"
              type="button"
              onClick={() => inputRef.current?.click()}
              disabled={loading}
            >
              Replace image
            </button>
            <button className="remove-button" type="button" onClick={onRemove} disabled={loading}>
              Remove
            </button>
          </div>
        </div>
      ) : (
        <div
          className={`drop-zone ${dragging ? "dragging" : ""}`}
          onDragOver={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            const selected = event.dataTransfer.files[0];
            if (selected) acceptFile(selected);
          }}
        >
          <div className="upload-icon" aria-hidden="true">↑</div>
          <h2>Drop a fruit image here</h2>
          <p>or browse from your device</p>
          <button className="browse-button" type="button" onClick={() => inputRef.current?.click()}>
            Browse image
          </button>
          <small>JPG, PNG or WebP · Maximum 10 MB</small>
        </div>
      )}
      <input
        ref={inputRef}
        className="visually-hidden"
        type="file"
        accept="image/jpeg,image/png,image/webp"
        aria-label="Choose fruit image"
        onChange={(event) => {
          const selected = event.target.files?.[0];
          if (selected) acceptFile(selected);
          event.target.value = "";
        }}
      />
      <button
        className="analyze-button"
        type="button"
        disabled={!file || loading}
        onClick={onAnalyze}
      >
        {loading ? <><span className="spinner" /> Analyzing image...</> : "Analyze image"}
      </button>
      {validationError && <p className="upload-error" role="alert">{validationError}</p>}
    </section>
  );
}
