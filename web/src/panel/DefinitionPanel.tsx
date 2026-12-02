import { useTermText } from "../components/Term";
import { useT } from "../i18n";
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

const checksByNode: Record<string, string[]> = {
  T1: ["nav_poor", "speed_mismatch", "camera_gap"],
  T2: ["coverage"],
  T4: ["no_empty_split"],
  "P1.2": ["loss_tokens"],
};

const exportMetrics = ["exports", "last_samples", "last_size_mb"];
const metricsByNode: Record<string, string[]> = {
  raw: ["clips", "dates", "vehicles"],
  T1: ["clips", "valid_t0", "poor_intervals", "duration_s"],
  T2: ["long_segments", "lat_segments", "share"],
  T3: ["cut_in_tags", "tracks", "cut_in_duration_s"],
  T3e: ["tp", "fp", "fn", "precision", "recall", "tiou_mean", "d_start_s", "d_end_s", "unlabeled_clips"],
  T4: ["train.clips", "train.samples", "val.clips", "val.samples", "test.clips", "test.samples"],
  "P1.1": ["samples", "skipped", "decode_err_median_m", "decode_err_max_m"],
  "P1.2": ["total_tokens", "image_tokens", "loss_tokens"],
  E1: exportMetrics,
  "P2.1": ["keyframes", "dropped"],
  "P2.2": ["traces", "input_tokens", "output_tokens", "cost_usd"],
  "P2.3": [
    "stage1.visual_evidence_score", "stage1.scene_factor_hallucination_score",
    "stage2.behavior_match_score", "stage2.longitudinal_match_score", "stage2.lateral_match_score",
    "stage2.behavior_hallucination_score", "stage3.causal_evidence_score",
    "stage3.causal_consistency_score", "stage3.causal_hallucination_score",
  ],
  "P2.4": ["reviewed", "total", "ok", "wrong", "unsure", "corrected"],
  "P2.5": ["samples", "skipped", "source", "decode_err_median_m", "decode_err_max_m"],
  E2: exportMetrics,
};

export function PanelSource({ nodeId }: { nodeId: string }) {
  const t = useT();
  const key = `source.${nodeId}`;
  const source = t(key);
  return source !== key && <p className="panel-source">{t("panel.source", { source })}</p>;
}

function ArtifactList({ items, descriptionKey }: { items: readonly string[]; descriptionKey?: string }) {
  const t = useT();
  if (items.length === 0) return <p className="muted">{t("panel.none")}</p>;

  return (
    <ul className="artifact-list">
      {items.map((item, index) => {
        const key = `${descriptionKey}.${index + 1}`;
        const description = descriptionKey ? t(key) : key;
        const label = description === key ? item : description;
        return <li key={item}><code>{label.replaceAll("`", "")}</code></li>;
      })}
    </ul>
  );
}

export default function DefinitionPanel({ nodeId }: { nodeId: string }) {
  const t = useT();
  const withTerms = useTermText();
  const { inputs, outputs } = artifacts[nodeId] ?? { inputs: [], outputs: [] };
  const checks = checksByNode[nodeId] ?? [];
  const metrics = metricsByNode[nodeId] ?? [];

  return (
    <div className="definition-panel">
      <section>
        <h3>{t("panel.goal")}</h3>
        <p>{withTerms(t(`node.${nodeId}.goal`))}</p>
      </section>
      <div className="definition-artifacts">
        <section>
          <h3>{t("panel.inputs")}</h3>
          <ArtifactList items={inputs} descriptionKey={`artifact.${nodeId}.input`} />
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
            {checks.map((key) => (
              <li key={key}>
                {withTerms(t(`check.${nodeId}.${key}`))}
                <span className="muted">{t(`rule.${nodeId}.${key}`)}</span>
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
