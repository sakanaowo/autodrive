type FolderError = {
  status?: number;
  missing?: string[];
  detail?: { code?: string; missing_cameras?: string[] };
};

export function folderPickError(error: unknown): "fallback" | "folder.native_busy" | "folder.choose_failed" {
  const status = (error as FolderError | null)?.status;
  if (status === 501) return "fallback";
  if (status === 409) return "folder.native_busy";
  return "folder.choose_failed";
}

export function clipAddError(error: unknown, t: (key: string, vars?: Record<string, string | number>) => string): string {
  const failure = error as FolderError | null;
  if (failure?.status === 422 && failure.missing?.length) {
    const items = failure.missing.flatMap((issue) => {
      if (issue.startsWith("CAMERA/")) {
        const cameras = failure.detail?.missing_cameras;
        return cameras?.length ? cameras : [t("folder.cameras")];
      }
      if (issue.startsWith("OTHERS/")) return ["NAV"];
      return [t("folder.calibration")];
    });
    return t("run.clip_missing", { items: items.join(", ") });
  }
  return t(failure?.detail?.code === "clip_already_added" ? "folder.clip_already_added" : "folder.choose_failed");
}
