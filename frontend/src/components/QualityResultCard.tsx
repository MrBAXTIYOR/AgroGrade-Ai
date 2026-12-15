import type { ClassPrediction } from "../types/prediction";

interface Props {
  data: ClassPrediction;
}

function qualityName(label: string) {
  return `${label.charAt(0).toUpperCase() + label.slice(1)} Quality`;
}

export default function QualityResultCard({ data }: Props) {
  return (
    <article className={`result-card quality-card quality-${data.label}`}>
      <div className="card-heading">
        <div className="quality-symbol" aria-hidden="true">✓</div>
        <div>
          <span>Quality classification</span>
          <h2>{qualityName(data.label)}</h2>
        </div>
      </div>
      <div className="confidence">
        <span>Confidence</span>
        <strong>{(data.confidence * 100).toFixed(1)}%</strong>
      </div>
      <div className="progress"><span style={{ width: `${data.confidence * 100}%` }} /></div>
      <div className="probability-list">
        {Object.entries(data.probabilities)
          .sort(([, a], [, b]) => b - a)
          .map(([label, value]) => (
            <div className="probability-row" key={label}>
              <span>{qualityName(label)}</span>
              <strong>{(value * 100).toFixed(1)}%</strong>
            </div>
          ))}
      </div>
    </article>
  );
}
