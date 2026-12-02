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
