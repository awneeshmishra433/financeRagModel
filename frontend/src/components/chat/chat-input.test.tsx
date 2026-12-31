import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { ChatInput } from "./chat-input";

const uploadFileMock = vi.fn();

vi.mock("@/lib/file-api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/file-api")>();
  return {
    ...actual,
    uploadFile: (...args: unknown[]) => uploadFileMock(...args),
  };
});

describe("ChatInput paperclip file selection", () => {
  beforeEach(() => {
    uploadFileMock.mockReset();
  });

  it("copies FileList before clearing input.value so selected PDF uploads and renders chip", async () => {
    const pdf = new File(["%PDF-1.4 test content"], "paperclip_test.pdf", {
      type: "application/pdf",
    });

    uploadFileMock.mockResolvedValueOnce({
      id: "file-123",
      filename: "paperclip_test.pdf",
      mime_type: "application/pdf",
      size: pdf.size,
      file_type: "pdf",
    });

    const onSend = vi.fn();
    const { container } = render(<ChatInput onSend={onSend} />);
    const input = container.querySelector('input[type="file"]') as HTMLInputElement;
    expect(input).toBeTruthy();

    // Simulate Chromium/Firefox live FileList: setting input.value = "" clears it in place!
    let liveFiles: File[] = [pdf];
    Object.defineProperty(input, "files", {
      configurable: true,
      get() {
        return {
          length: liveFiles.length,
          item: (i: number) => liveFiles[i] ?? null,
          [Symbol.iterator]: function* () {
            yield* liveFiles;
          },
          0: liveFiles[0],
        } as unknown as FileList;
      },
    });
    const origValueDesc = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!;
    Object.defineProperty(input, "value", {
      configurable: true,
      get() {
        return origValueDesc.get?.call(this) ?? "";
      },
      set(v: string) {
        if (v === "") {
          liveFiles = []; // Live FileList wiped when input.value is cleared!
        }
        origValueDesc.set?.call(this, v);
      },
    });

    fireEvent.change(input);

    await waitFor(() => {
      expect(uploadFileMock).toHaveBeenCalledTimes(1);
    });
    expect(uploadFileMock).toHaveBeenCalledWith(pdf);
    expect(await screen.findByText("paperclip_test.pdf")).toBeInTheDocument();

    // Remove button clears the attached file chip cleanly.
    const removeBtn = screen.getByRole("button", { name: /Remove paperclip_test\.pdf/i });
    fireEvent.click(removeBtn);
    await waitFor(() => {
      expect(screen.queryByText("paperclip_test.pdf")).not.toBeInTheDocument();
    });
  });

  it("shows inline error banner when upload fails", async () => {
    const pdf = new File(["%PDF-1.4"], "broken.pdf", { type: "application/pdf" });
    uploadFileMock.mockRejectedValueOnce(new Error("File too large. Maximum size is 10MB."));

    const { container } = render(<ChatInput onSend={vi.fn()} />);
    const input = container.querySelector('input[type="file"]') as HTMLInputElement;
    Object.defineProperty(input, "files", {
      configurable: true,
      value: [pdf],
    });
    fireEvent.change(input);

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "File too large. Maximum size is 10MB.",
    );
  });
});
