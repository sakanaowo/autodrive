import { useT } from "../i18n";

export default function ReportError({ error }: { error: string }) {
  const t = useT();
  return <p className="muted">{t("panel.result_unreadable")} <small><code>{error.split(":", 1)[0]}</code></small></p>;
}
