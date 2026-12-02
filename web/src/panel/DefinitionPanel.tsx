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

const artifactDescriptions: Record<string, string> = {
  "`raw/<clip>`: JPG 8 camera, NAV, calibration": "all_raw_cameras",
  "egomotion của T1": "t1_egomotion",
  "`raw/<clip>`: `CAM_P_F`, LiDAR, calibration": "cut_in_raw_inputs",
  "weights YOLO11s": "yolo_weights",
  "`tags.jsonl` của T3": "t3_tags",
  "nhãn cut-in do người gán (`human_labels/`)": "human_cut_in_labels",
  "`meta.json` của T1, mọi clip": "t1_clip_metadata",
  "clip chuẩn T1, mọi clip": "t1_clips",
  "`split.json` của T4 (mode full)": "t4_split",
  "một mẫu của P1.1": "p11_sample",
  "processor Qwen3-VL-8B (`data/hf`)": "vlm_processor",
  "clip chuẩn T1": "t1_clips",
  "meta-action T2": "t2_meta_actions",
  "tag cut-in T3": "t3_cut_in_tags",
  "keyframe P2.1": "p21_keyframes",
  "16 ảnh `CAM_P_F` (2 Hz)": "front_camera_images",
  "meta-action dạng chữ": "meta_action_text",
  "prompt CoC có cấu trúc": "structured_coc_prompt",
  "câu CoC của P2.2": "p22_traces",
  "cùng bộ ảnh": "p22_images",
  "câu CoC P2.2": "p22_traces",
  "kết quả duyệt P2.4": "p24_review",
  "pack/ (smoke)": "smoke_pack",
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
        const description = artifactDescriptions[item];
        if (!description && !item.includes("`")) {
          return <li key={item}><code>{item}</code></li>;
        }
        const label = description ? t(`artifact.${description}`) : item;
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
