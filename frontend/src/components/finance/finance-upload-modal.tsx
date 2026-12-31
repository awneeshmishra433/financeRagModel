"use client";

import { useState, type ChangeEvent } from "react";
import { AlertCircle, CheckCircle2, Loader2, Lock, Upload, X } from "lucide-react";
import {
  SHARED_MAX_UPLOAD_MB,
  SHARED_UPLOAD_ACCEPT,
  SHARED_UPLOAD_PRIVACY_NOTE,
  uploadFile,
  validateUploadFile,
  type FileUploadResponse,
} from "@/lib/file-api";

export function FinanceUploadModal({
  open,
  onClose,
  onUploaded,
}: {
  open: boolean;
  onClose: () => void;
  onUploaded: (file: FileUploadResponse) => void;
}) {
  const [selected, setSelected] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<FileUploadResponse | null>(null);

  if (!open) return null;

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0] ?? null;
    setSuccess(null);
    if (!f) {
      setSelected(null);
      setError(null);
      return;
    }
    const check = validateUploadFile(f);
    if (!check.ok) {
      setSelected(null);
      setError(check.error);
      return;
    }
    setSelected(f);
    setError(null);
  };

  const handleUpload = async () => {
    if (!selected) {
      setError("Please select a supported file first.");
      return;
    }
    setUploading(true);
    setError(null);
    try {
      const data = await uploadFile(selected);
      setSuccess(data);
      onUploaded(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/45 p-4"
      role="dialog"
      aria-modal="true"
      aria-label="Upload private document"
      onClick={onClose}
    >
      <div
        className="bg-background border-border w-full max-w-md rounded-2xl border p-5 shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-base font-semibold">Upload Private Document</h2>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close upload modal"
            className="hover:bg-muted rounded-md p-1"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="mb-4 flex items-start gap-2 rounded-lg border border-blue-500/30 bg-blue-500/10 p-3 text-xs text-blue-800 dark:text-blue-300">
          <Lock className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <span>{SHARED_UPLOAD_PRIVACY_NOTE}</span>
        </div>

        <label className="border-border hover:bg-muted/40 flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed p-6 text-center transition-colors">
          <Upload className="text-muted-foreground h-6 w-6" />
          <span className="text-sm font-medium">
            {selected ? selected.name : "Choose a PDF, DOCX, TXT, MD, CSV, JSON, or image"}
          </span>
          <span className="text-muted-foreground text-xs">
            {selected
              ? `${(selected.size / 1024).toFixed(1)} KB`
              : `Max ${SHARED_MAX_UPLOAD_MB} MB · private to your account`}
          </span>
          <input
            type="file"
            accept={SHARED_UPLOAD_ACCEPT}
            className="sr-only"
            onChange={handleFileChange}
          />
        </label>

        {error && (
          <div
            role="alert"
            className="mt-3 flex items-center gap-2 rounded-lg border border-red-500/30 bg-red-500/10 p-2.5 text-xs text-red-700 dark:text-red-300"
          >
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {success && (
          <div className="mt-3 flex items-center gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-2.5 text-xs text-emerald-700 dark:text-emerald-300">
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            <span>Uploaded &ldquo;{success.filename}&rdquo; and attached to chat.</span>
          </div>
        )}

        <div className="mt-4 flex justify-end gap-2">
          <button
            type="button"
            onClick={onClose}
            className="border-border hover:bg-muted rounded-lg border px-3 py-1.5 text-sm"
          >
            {success ? "Done" : "Cancel"}
          </button>
          {!success && (
            <button
              type="button"
              onClick={handleUpload}
              disabled={uploading || !selected}
              className="bg-primary text-primary-foreground inline-flex items-center gap-1.5 rounded-lg px-4 py-1.5 text-sm font-medium disabled:opacity-50"
            >
              {uploading && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              {uploading ? "Uploading..." : "Upload & attach"}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
