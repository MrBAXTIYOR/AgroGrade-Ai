import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import ImageUploader from "./ImageUploader";

function renderUploader(overrides: Partial<React.ComponentProps<typeof ImageUploader>> = {}) {
  const props = {
    file: null,
    previewUrl: "",
    loading: false,
    onSelect: vi.fn(),
    onRemove: vi.fn(),
    onAnalyze: vi.fn(),
    ...overrides,
  };
  render(<ImageUploader {...props} />);
  return props;
}

describe("ImageUploader", () => {
  it("renders upload instructions and disables analysis until a file is selected", () => {
    renderUploader();
    expect(screen.getByText("Drop a fruit image here")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Analyze image" })).toBeDisabled();
  });

  it.each([
    ["image/jpeg", "fruit.jpg"],
    ["image/png", "fruit.png"],
    ["image/webp", "fruit.webp"],
  ])("accepts %s files", async (type, name) => {
    const user = userEvent.setup();
    const props = renderUploader();
    await user.upload(
      screen.getByLabelText("Choose fruit image"),
      new File(["image"], name, { type }),
    );
    expect(props.onSelect).toHaveBeenCalledWith(
      expect.objectContaining({ name, type }),
    );
  });

  it("rejects unsupported files with an accessible message", async () => {
    const user = userEvent.setup({ applyAccept: false });
    const props = renderUploader();
    await user.upload(
      screen.getByLabelText("Choose fruit image"),
      new File(["text"], "notes.txt", { type: "text/plain" }),
    );
    expect(screen.getByRole("alert")).toHaveTextContent("JPG, PNG, or WebP");
    expect(props.onSelect).not.toHaveBeenCalled();
  });

  it("rejects files larger than 10 MB", async () => {
    const user = userEvent.setup({ applyAccept: false });
    const props = renderUploader();
    const tooLarge = new File([new Uint8Array(10 * 1024 * 1024 + 1)], "large.jpg", {
      type: "image/jpeg",
    });
    await user.upload(screen.getByLabelText("Choose fruit image"), tooLarge);
    expect(screen.getByRole("alert")).toHaveTextContent("smaller than 10 MB");
    expect(props.onSelect).not.toHaveBeenCalled();
  });

  it("shows a preview and handles remove and analyze actions", async () => {
    const user = userEvent.setup();
    const file = new File(["image"], "fruit.jpg", { type: "image/jpeg" });
    const props = renderUploader({ file, previewUrl: "blob:preview" });
    expect(screen.getByAltText("Selected fruit preview")).toHaveAttribute(
      "src",
      "blob:preview",
    );
    await user.click(screen.getByRole("button", { name: "Remove" }));
    await user.click(screen.getByRole("button", { name: "Analyze image" }));
    expect(props.onRemove).toHaveBeenCalledOnce();
    expect(props.onAnalyze).toHaveBeenCalledOnce();
  });

  it("allows replacing a preview image", async () => {
    const user = userEvent.setup();
    const props = renderUploader({
      file: new File(["first"], "first.jpg", { type: "image/jpeg" }),
      previewUrl: "blob:first",
    });
    const input = screen.getByLabelText("Choose fruit image") as HTMLInputElement;
    const clickSpy = vi.spyOn(input, "click");
    await user.click(screen.getByRole("button", { name: "Replace image" }));
    expect(clickSpy).toHaveBeenCalledOnce();
    await user.upload(
      input,
      new File(["second"], "second.png", { type: "image/png" }),
    );
    expect(props.onSelect).toHaveBeenCalledWith(
      expect.objectContaining({ name: "second.png" }),
    );
  });

  it("disables removal and analysis while loading", () => {
    const file = new File(["image"], "fruit.jpg", { type: "image/jpeg" });
    renderUploader({ file, previewUrl: "blob:preview", loading: true });
    expect(screen.getByRole("button", { name: "Remove" })).toBeDisabled();
    expect(screen.getByRole("button", { name: /Analyzing image/ })).toBeDisabled();
  });

  it("accepts dropped files", () => {
    const props = renderUploader();
    const file = new File(["image"], "fruit.webp", { type: "image/webp" });
    fireEvent.drop(screen.getByText("Drop a fruit image here").parentElement!, {
      dataTransfer: { files: [file] },
    });
    expect(props.onSelect).toHaveBeenCalledWith(file);
  });
});
