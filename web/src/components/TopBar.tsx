import type { RunSummary } from "../api";
import { useLanguage, useT } from "../i18n";

import { runLabel } from "./run_display";

interface TopBarProps {
  runs: RunSummary[];
  runId: string | null;
  onSelectRun: (runId: string | null) => void;
  onNewRun: () => void;
}

export default function TopBar({ runs, runId, onSelectRun, onNewRun }: TopBarProps) {
  const t = useT();
  const { lang, setLang } = useLanguage();

  return (
    <header className="topbar">
      <strong>{t("app.name")}</strong>
      <label className="topbar-run">
        {t("run.select")}
        <select value={runId ?? ""} onChange={(event) => onSelectRun(event.target.value || null)}>
          <option value="">{t("pipeline.definition")}</option>
          {runId && !runs.some((run) => run.run_id === runId) && <option value={runId}>{runLabel(runId, undefined, () => "")}</option>}
          {runs.map((run) => (
            <option key={run.run_id} value={run.run_id}>
              {runLabel(run.run_id, run.clips.length, (count) => t("run.clip_count", { count }))}
            </option>
          ))}
        </select>
      </label>
      <button className="plain" type="button" onClick={onNewRun}>
        {t("action.new_run")}
      </button>
      <button
        className="plain language-toggle"
        type="button"
        aria-label={t("action.switch_language")}
        onClick={() => setLang(lang === "vi" ? "en" : "vi")}
      >
        <span className={lang === "vi" ? "active" : undefined}>{t("language.vi")}</span>
        {" / "}
        <span className={lang === "en" ? "active" : undefined}>{t("language.en")}</span>
      </button>
    </header>
  );
}
