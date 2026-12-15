import type { ClassPrediction } from "../types/prediction";

interface Props {
  data: ClassPrediction;
}

const icons: Record<string, string> = {
  apple: "🍎",
  banana: "🍌",
  guava: "🥝",
  lime: "🍋",
  orange: "🍊",
  pomegranate: "🧅",
};

export default function FruitResultCard({ data }: Props) {
  const name = data.label.charAt(0).toUpperCase() + data.label.slice(1);
  return (
    <article className="result-card fruit-card">
      <div className="card-heading">
        <div className="card-icon">{icons[data.label] || "🍃"}</div>
        <div>
          <span>Fruit classification</span>
          <h2>{name}</h2>
        </div>
      </div>
      <div className="confidence">
        <span>Confidence</span>
        <strong>{(data.confidence * 100).toFixed(1)}%</strong>
      </div>
      <div className="progress"><span style={{ width: `${data.confidence * 100}%` }} /></div>
      <ProbabilityList probabilities={data.probabilities} />
    </article>
  );
}

function ProbabilityList({ probabilities }: { probabilities: Record<string, number> }) {
  return (
    <div className="probability-list">
      {Object.entries(probabilities)
        .sort(([, a], [, b]) => b - a)
        .map(([label, value]) => (
          <div className="probability-row" key={label}>
            <span>{label.charAt(0).toUpperCase() + label.slice(1)}</span>
            <strong>{(value * 100).toFixed(1)}%</strong>
          </div>
        ))}
    </div>
  );
}
