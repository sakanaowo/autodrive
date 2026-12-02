import type { CheckDefinition } from "../api";
import { useTermText } from "../components/Term";
import { useT } from "../i18n";
import { useReportFormatting } from "./reportFormatting";
import stepArtifacts from "./steps.json";

interface Artifacts {
  inputs: readonly string[];
  outputs: readonly string[];
}

const packFiles = ["samples.jsonl", "dataset.json", "arrays/", "clips/"];
// The data-step entries are the inputs and outputs from the pipeline's steps.json.
const artifacts: Record<string, Artifacts> = {
  ...stepArtifacts,
  raw: { inputs: [], outputs: ["raw/<clip>"] },
  E1: { inputs: ["P1.1", "samples.jsonl", "dataset.json"], outputs: packFiles },
  E2: { inputs: ["P2.5", "samples.jsonl", "dataset.json"], outputs: packFiles },
};

export function PanelSource({ nodeId }: { nodeId: string }) {
  const t = useT();
  const key = `source.${nodeId}`;
  const source = t(key);
  return source !== key && <p className="panel-source">{t("panel.source", { source })}</p>;
}

function ArtifactList({ items }: { items: readonly string[] }) {
  const t = useT();
  if (items.length === 0) return <p className="muted">{t("panel.none")}</p>;

  return (
    <ul className="artifact-list">
      {items.map((item) => {
        if (!item.startsWith("artifact.")) return <li key={item}><code>{item}</code></li>;
        const label = t(item);
        return (
          <li key={item}>
            {label.split("`").map((part, index) => index % 2 ? <code key={index}>{part}</code> : part)}
          </li>
        );
      })}
    </ul>
  );
}

export default function DefinitionPanel({ nodeId, checks = [], metrics = [] }: {
  nodeId: string;
  checks?: CheckDefinition[];
  metrics?: string[];
}) {
  const t = useT();
  const withTerms = useTermText();
  const { formatThreshold } = useReportFormatting();
  const { inputs, outputs } = artifacts[nodeId] ?? { inputs: [], outputs: [] };

  return (
    <div className="definition-panel">
      <section>
        <h3>{t("panel.goal")}</h3>
        <p>{withTerms(t(`node.${nodeId}.goal`))}</p>
      </section>
      <div className="definition-artifacts">
        <section>
          <h3>{t("panel.inputs")}</h3>
          <ArtifactList items={inputs} />
        </section>
        <section>
          <h3>{t("panel.outputs")}</h3>
          <ArtifactList items={outputs} />
        </section>
      </div>
      <section>
        <h3>{t("panel.checks")}</h3>
        {checks.length ? (
          <ul className="definition-checks">
            {checks.map((check) => (
              <li key={check.key}>
                {withTerms(t(`check.${nodeId}.${check.key}`))}
                <div className="muted">{formatThreshold(check)}</div>
              </li>
            ))}
          </ul>
        ) : <p className="muted">{t("panel.no_checks")}</p>}
      </section>
      <section>
        <h3>{t("panel.metrics")}</h3>
        <ul>{metrics.map((key) => <li key={key}>{withTerms(t(`metric.${nodeId}.${key}`))}</li>)}</ul>
      </section>
      <PanelSource nodeId={nodeId} />
    </div>
  );
}
