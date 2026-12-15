import { useEffect, useState } from "react";
import Header from "./components/Header";
import ImageUploader from "./components/ImageUploader";
import PredictionResults from "./components/PredictionResults";
import { predictImage } from "./services/predictionService";
import type { PredictionResponse } from "./types/prediction";

export default function App() {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<PredictionResponse | null>(null);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  function selectFile(selected: File) {
    setFile(selected);
    setPreviewUrl(URL.createObjectURL(selected));
    setError("");
    setResult(null);
  }

  function removeFile() {
    setFile(null);
    setPreviewUrl("");
    setError("");
    setResult(null);
  }

  async function analyze() {
    if (!file) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      setResult(await predictImage(file));
    } catch (caught) {
      setError(
        caught instanceof Error
          ? caught.message
          : "Unable to connect to the AgroGrade AI server.",
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <>
      <Header />
      <main id="main">
        <section className="hero">
          <span className="eyebrow">Quality intelligence</span>
          <h1>AI-Powered Fruit Quality Inspection</h1>
          <p>Upload a fruit image and let AI analyze its type and quality.</p>
        </section>
        <div className="workspace">
          <ImageUploader
            file={file}
            previewUrl={previewUrl}
            loading={loading}
            onSelect={selectFile}
            onValidationError={removeFile}
            onRemove={removeFile}
            onAnalyze={analyze}
          />
          {error && <div className="error-banner" role="alert">{error}</div>}
          {result && <PredictionResults data={result} />}
        </div>
        <section id="model-info" className="model-info">
          <span>Two independent classifications</span>
          <p>Fruit type and visible external quality are classified for a single image. Predictions are advisory.</p>
        </section>
      </main>
    </>
  );
}
