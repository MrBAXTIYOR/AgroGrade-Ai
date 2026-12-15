import type { PredictionResponse } from "../types/prediction";

export function makePrediction(
  fruitConfidence = 0.72,
  qualityConfidence = 0.85,
): PredictionResponse {
  return {
    success: true,
    filename: "fruit.jpg",
    device: "cpu",
    prediction: {
      fruit: {
        label: "pomegranate",
        confidence: fruitConfidence,
        probabilities: {
          apple: 0.04,
          banana: 0.05,
          guava: 0.06,
          lime: 0.03,
          orange: 0.1,
          pomegranate: fruitConfidence,
        },
      },
      quality: {
        label: "good",
        confidence: qualityConfidence,
        probabilities: {
          good: qualityConfidence,
          mixed: 0.1,
          bad: 1 - qualityConfidence - 0.1,
        },
      },
    },
    review: {
      required: fruitConfidence < 0.6 || qualityConfidence < 0.6,
      fruit_review_required: fruitConfidence < 0.6,
      quality_review_required: qualityConfidence < 0.6,
      reasons: [],
    },
  };
}
