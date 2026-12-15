import type { PredictionResponse } from "../types/prediction";
import FruitResultCard from "./FruitResultCard";
import QualityResultCard from "./QualityResultCard";

export default function PredictionResults({ data }: { data: PredictionResponse }) {
  return (
    <section className="results" aria-live="polite">
      {data.review.required && (
        <div className="review-warning" role="status">
          <strong>Manual review recommended</strong>
          <p>
            Review{" "}
            {data.review.fruit_review_required && data.review.quality_review_required
              ? "fruit and quality classification"
              : data.review.fruit_review_required
                ? "fruit classification"
                : "quality classification"}
            .
          </p>
        </div>
      )}
      <div className="results-heading">
        <div>
          <span className="eyebrow">Analysis complete</span>
          <h2>Prediction results</h2>
        </div>
        <span className="device-badge">Running on {data.device}</span>
      </div>
      <div className="result-grid">
        <FruitResultCard data={data.prediction.fruit} />
        <QualityResultCard data={data.prediction.quality} />
      </div>
      <p className="prediction-disclaimer">
        Model predictions are advisory. Low scores and uncertain cases should be reviewed by a human.
        Scores are model softmax outputs, not calibrated probabilities.
      </p>
    </section>
  );
}
