import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { predictImage } from "./services/predictionService";
import { makePrediction } from "./test/fixtures";

vi.mock("./services/predictionService", () => ({
  predictImage: vi.fn(),
}));

describe("App integration", () => {
  beforeEach(() => {
    vi.mocked(predictImage).mockReset();
    vi.stubGlobal("URL", {
      createObjectURL: vi.fn(() => "blob:preview"),
      revokeObjectURL: vi.fn(),
    });
  });

  it("uploads a selected image, shows loading, then displays model results", async () => {
    const user = userEvent.setup();
    let resolvePrediction!: (value: ReturnType<typeof makePrediction>) => void;
    vi.mocked(predictImage).mockImplementation(
      () => new Promise((resolve) => { resolvePrediction = resolve; }),
    );
    render(<App />);

    const analyzeButton = screen.getByRole("button", { name: "Analyze image" });
    expect(analyzeButton).toBeDisabled();
    await user.upload(
      screen.getByLabelText("Choose fruit image"),
      new File(["realistic image bytes"], "fruit.jpg", { type: "image/jpeg" }),
    );
    expect(screen.getByAltText("Selected fruit preview")).toBeInTheDocument();
    await user.click(analyzeButton);
    expect(screen.getByRole("button", { name: /Analyzing image/ })).toBeDisabled();
    expect(predictImage).toHaveBeenCalledWith(
      expect.objectContaining({ name: "fruit.jpg" }),
    );

    resolvePrediction(makePrediction());
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Pomegranate" })).toBeInTheDocument();
    });
    expect(screen.getByRole("heading", { name: "Good Quality" })).toBeInTheDocument();
  });

  it("shows a readable error when prediction fails", async () => {
    const user = userEvent.setup();
    vi.mocked(predictImage).mockRejectedValue(new Error("Invalid or corrupted image"));
    render(<App />);
    await user.upload(
      screen.getByLabelText("Choose fruit image"),
      new File(["broken"], "broken.jpg", { type: "image/jpeg" }),
    );
    await user.click(screen.getByRole("button", { name: "Analyze image" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Invalid or corrupted image",
    );
  });

  it("clears the previous selection when a replacement file is invalid", async () => {
    const user = userEvent.setup({ applyAccept: false });
    render(<App />);
    const input = screen.getByLabelText("Choose fruit image");
    await user.upload(input, new File(["valid"], "valid.jpg", { type: "image/jpeg" }));
    await user.upload(input, new File(["unsupported"], "unsupported.gif", {
      type: "image/gif",
    }));
    expect(screen.getByRole("alert")).toHaveTextContent("JPG, PNG, or WebP");
    expect(screen.queryByAltText("Selected fruit preview")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Analyze image" })).toBeDisabled();
  });

  it("removes and replaces the selected image", async () => {
    const user = userEvent.setup();
    vi.mocked(predictImage).mockResolvedValue(makePrediction());
    render(<App />);
    const input = screen.getByLabelText("Choose fruit image");
    await user.upload(input, new File(["a"], "first.jpg", { type: "image/jpeg" }));
    expect(screen.getByAltText("Selected fruit preview")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Replace image" }));
    await user.upload(input, new File(["b"], "second.png", { type: "image/png" }));
    expect(screen.getByAltText("Selected fruit preview")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Analyze image" }));
    await waitFor(() => {
      expect(predictImage).toHaveBeenCalledWith(
        expect.objectContaining({ name: "second.png" }),
      );
    });
    await user.click(screen.getByRole("button", { name: "Remove" }));
    expect(screen.queryByAltText("Selected fruit preview")).not.toBeInTheDocument();
  });
});
