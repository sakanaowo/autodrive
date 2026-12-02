import { useT } from "../i18n";

export default function ReportError({ error, messageKey = "panel.result_unreadable" }: {
  error: string; messageKey?: string;
}) {
  const t = useT();
  return <p className="muted">{t(messageKey)} <small><code>{error.split(":", 1)[0]}</code></small></p>;
}
