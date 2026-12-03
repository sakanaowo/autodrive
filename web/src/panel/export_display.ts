import type { NodeStatus } from "../api";

const allTabs = ["overview", "data", "technical"] as const;
const exportTabs = ["overview", "technical"] as const;
export type PanelTab = typeof allTabs[number];

export function panelTabs(phase?: 1 | 2): readonly PanelTab[] {
  return phase ? exportTabs : allTabs;
}

export function panelTab(phase: 1 | 2 | undefined, tab: PanelTab): PanelTab {
  return panelTabs(phase).includes(tab) ? tab : "overview";
}

export function nodeStatusKey(status: NodeStatus, isExport: boolean): string {
  if (isExport && status === "run") return "status.exported";
  if (isExport && status === "not_run") return "status.not_exported";
  return `status.${status}`;
}

export function exportTimestamp(created: string): string {
  const match = /^\d{4}-(\d{2})-(\d{2})T(\d{2}:\d{2})/.exec(created);
  return match ? `${match[2]}/${match[1]} ${match[3]}` : "—";
}

const MB_PER_GB = 1000;

export function formatStorageSize(megabytes: number, lang: string) {
  const roundedMb = Math.round(megabytes * 10) / 10;
  const inGigabytes = roundedMb >= MB_PER_GB;
  const digits = inGigabytes ? 2 : 1;
  const format = new Intl.NumberFormat(lang, { minimumFractionDigits: digits, maximumFractionDigits: digits });
  return {
    unit: inGigabytes ? "gb" : "mb",
    value: format.format(inGigabytes ? megabytes / MB_PER_GB : megabytes),
  };
}

export function missingSourceImageCount(error: unknown) {
  if (!error || typeof error !== "object" || !("status" in error) || error.status !== 422
      || !("detail" in error)) return undefined;
  const { detail } = error;
  if (!detail || typeof detail !== "object" || !("code" in detail) || detail.code !== "missing_source_images"
      || !("count" in detail) || typeof detail.count !== "number"
      || !Number.isInteger(detail.count) || detail.count <= 0) return undefined;
  return detail.count;
}

const windowsPath = /^(?:[a-z]:[\\/]|\\\\)/i;

export function shortFolderName(path: string): string {
  if (windowsPath.test(path)) {
    const segments = path.split(/[\\/]+/).filter(Boolean);
    return segments.length === 1 && /^[a-z]:$/i.test(segments[0]) ? path.slice(0, 3) : (segments.at(-1) ?? path);
  }
  return path.replace(/\/+$/, "").split("/").at(-1) || "/";
}

export function exportFolder(path: string): string {
  const slash = path.lastIndexOf("/");
  if (!windowsPath.test(path)) return path.slice(0, slash) || "/";
  const separator = Math.max(slash, path.lastIndexOf("\\"));
  return path.slice(0, separator === 2 && /^[a-z]:/i.test(path) ? 3 : separator);
}
