/**
 * Shared private file upload rules, validation, error parsing, and API client.
 * Used identically by BOTH the top "Upload PDF" modal and the chat paperclip / drag-and-drop.
 */

import { ApiError } from "./api-client";

export interface FileUploadResponse {
  id: string;
  filename: string;
  mime_type: string;
  size: number;
  file_type: string;
}

/** Matches backend `app.services.file_storage.MAX_UPLOAD_SIZE` (10 MB). */
export const SHARED_MAX_UPLOAD_MB = 10;
export const SHARED_MAX_UPLOAD_BYTES = SHARED_MAX_UPLOAD_MB * 1024 * 1024;

export const SHARED_UPLOAD_ACCEPT =
  ".pdf,.docx,.txt,.md,.csv,.json,image/jpeg,image/png,image/gif,image/webp";

export const SHARED_UPLOAD_ALLOWED_EXTENSIONS = new Set([
  "pdf",
  "docx",
  "txt",
  "md",
  "csv",
  "json",
  "jpg",
  "jpeg",
  "png",
  "gif",
  "webp",
]);

export const SHARED_UPLOAD_PRIVACY_NOTE =
  "Private to your account only. Questions about uploaded files stay isolated and are never used as SEC filing evidence.";

export function extractUploadError(payload: unknown, fallback = "Upload failed"): string {
  if (!payload || typeof payload !== "object") return fallback;
  const obj = payload as { detail?: unknown; error?: { message?: unknown } | unknown };
  if (typeof obj.detail === "string" && obj.detail.trim()) return obj.detail;
  if (obj.error && typeof obj.error === "object") {
    const msg = (obj.error as { message?: unknown }).message;
    if (typeof msg === "string" && msg.trim()) return msg;
  }
  return fallback;
}

export function validateUploadFile(file: File): { ok: true } | { ok: false; error: string } {
  if (file.size === 0) {
    return { ok: false, error: `"${file.name}" is empty.` };
  }
  if (file.size > SHARED_MAX_UPLOAD_BYTES) {
    return {
      ok: false,
      error: `"${file.name}" is too large (${(file.size / (1024 * 1024)).toFixed(1)} MB). Maximum size is ${SHARED_MAX_UPLOAD_MB} MB.`,
    };
  }
  const fileExt = file.name.includes(".") ? (file.name.toLowerCase().split(".").pop() ?? "") : "";
  if (!SHARED_UPLOAD_ALLOWED_EXTENSIONS.has(fileExt)) {
    return {
      ok: false,
      error: `"${file.name}" is not a supported file type. Allowed: PDF, DOCX, TXT, MD, CSV, JSON, PNG, JPG, GIF, WEBP.`,
    };
  }
  return { ok: true };
}

export async function uploadFile(file: File): Promise<FileUploadResponse> {
  const check = validateUploadFile(file);
  if (!check.ok) {
    throw new ApiError(400, check.error, { detail: check.error });
  }

  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch("/api/files/upload", {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const raw = await response.json().catch(() => null);
    const message = extractUploadError(raw, `Upload failed (HTTP ${response.status})`);
    throw new ApiError(response.status, message, raw);
  }

  return (await response.json()) as FileUploadResponse;
}

export function getFileUrl(fileId: string): string {
  return `/api/files/${fileId}`;
}
