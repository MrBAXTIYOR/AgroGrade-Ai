import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import PredictionResults from "./PredictionResults";
import { makePrediction } from "../test/fixtures";

describe("PredictionResults", () => {
  it("shows both classifications, probability breakdowns, and device", () => {
    render(<PredictionResults data={makePrediction()} />);
    expect(screen.getByRole("heading", { name: "Pomegranate" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Good Quality" })).toBeInTheDocument();
    expect(screen.getByText("Running on cpu")).toBeInTheDocument();
    expect(screen.getAllByText("72.0%").length).toBeGreaterThan(0);
    expect(screen.getAllByText("85.0%").length).toBeGreaterThan(0);
    expect(screen.getByText("Apple")).toBeInTheDocument();
    expect(screen.getAllByText("Mixed Quality").length).toBeGreaterThan(0);
  });

  it("shows a review warning for the affected prediction only", () => {
    render(<PredictionResults data={makePrediction(0.42, 0.8)} />);
    expect(screen.getByRole("status")).toHaveTextContent("Manual review recommended");
    expect(screen.getByRole("status")).toHaveTextContent("fruit classification");
    expect(screen.getByText(/not calibrated probabilities/)).toBeInTheDocument();
  });

  it("identifies both classifications when both scores are below threshold", () => {
    render(<PredictionResults data={makePrediction(0.42, 0.4)} />);
    expect(screen.getByRole("status")).toHaveTextContent(
      "fruit and quality classification",
    );
  });

  it("does not show a review warning when neither prediction is flagged", () => {
    render(<PredictionResults data={makePrediction()} />);
    expect(screen.queryByText("Manual review recommended")).not.toBeInTheDocument();
  });
});
