import type { CheckDefinition, PipelineNode } from "../api";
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
  E1: { inputs: ["artifact.p12_checked_samples", "samples.jsonl", "dataset.json"], outputs: packFiles },
  E2: { inputs: ["P2.5", "samples.jsonl", "dataset.json"], outputs: packFiles },
};

const artifactFlow: Record<string, readonly [input: string, output: string]> = {
  raw: ["vehicle_logs", "raw_clips"],
  T1: ["raw_clips", "standard_clips"],
  T2: ["motion", "meta_actions"],
  T3: ["raw_clips", "scenario_tags"],
  T3e: ["scenario_and_human_tags", "tagger_metrics"],
  "P1.1": ["standard_clips", "trajectory_samples"],
  "P1.2": ["trajectory_samples", "checked_samples"],
  E1: ["checked_samples", "trajectory_dataset"],
  "P2.1": ["clips_and_tags", "keyframes"],
  "P2.2": ["keyframes_and_actions", "coc_labels"],
  "P2.3": ["coc_labels", "validation_scores"],
  "P2.4": ["labels_and_scores", "reviewed_labels"],
  "P2.5": ["reviewed_labels_and_clips", "coc_samples"],
  E2: ["coc_samples", "coc_dataset"],
};

function StepGoal({ nodeId }: { nodeId: string }) {
  const t = useT();
  const withTerms = useTermText();
  return <p>{withTerms(t(`node.${nodeId}.goal`))}</p>;
}

export function NodePurpose({ nodeId, node }: { nodeId: string; node?: PipelineNode }) {
  const t = useT();
  const withTerms = useTermText();
  const [input, output] = artifactFlow[nodeId];
  return (
    <section className="node-purpose" aria-label={t("panel.goal")}>
      <StepGoal nodeId={nodeId} />
      <div className="node-artifact-flow" role="group" aria-label={t("panel.artifact_flow", {
        input: t(`flow.${input}`), output: t(`flow.${output}`),
      })}>
        <span>{withTerms(t(`flow.${input}`))}</span>
        <span aria-hidden="true">→</span>
        <span>{withTerms(t(`flow.${output}`))}</span>
      </div>
      <details className="node-full-definition">
        <summary>{t("panel.full_definition")}</summary>
        <DefinitionPanel nodeId={nodeId} checks={node?.checks} metrics={node?.metrics} showGoal={false} />
      </details>
    </section>
  );
}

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

export default function DefinitionPanel({ nodeId, checks = [], metrics = [], showGoal = true }: {
  nodeId: string;
  checks?: CheckDefinition[];
  metrics?: string[];
  showGoal?: boolean;
}) {
  const t = useT();
  const withTerms = useTermText();
  const { formatThreshold } = useReportFormatting();
  const { inputs, outputs } = artifacts[nodeId] ?? { inputs: [], outputs: [] };

  return (
    <div className="definition-panel">
      {showGoal && <section>
        <h3>{t("panel.goal")}</h3>
        <StepGoal nodeId={nodeId} />
      </section>}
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
