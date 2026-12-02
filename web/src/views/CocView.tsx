import { clipLabel, frameByIdxUrl, type CocItem } from "../api";
import { MediaCaption } from "../components/ColorLegend";
import { useCoc } from "../hooks";
import { useT } from "../i18n";
import { useDataFormatting, type StepViewProps } from "./common";

const FRONT = "CAM_P_F";
const STAGES = ["stage1", "stage2", "stage3"] as const;

export function FrameStrip({ runId, item, w = 320 }: { runId: string; item: CocItem; w?: number }) {
  const t = useT();
  const format = useDataFormatting();
  const camera = t("data.camera.F");
  if (!item.frames.length) return <p className="muted">{t("data.frames_unavailable")}</p>;

  return (
    <figure className="data-media">
      <div className="gallery cocframes">
        {item.frames.map((frame, index) => {
          const time = format(frame.t_s, "s");
          const offset = frame.t_s - item.t_s;
          return (
            <figure key={`${frame.idx}/${index}`} className="plain">
              <img loading="lazy" src={frameByIdxUrl(runId, item.clip_id, FRONT, frame.idx, w)}
                alt={t("data.camera_at", { camera, time })} />
              <figcaption className="mono muted" title={t("data.keyframe_frame", { time, offset: format(offset, "s") })}>{time}</figcaption>
            </figure>
          );
        })}
      </div>
      <MediaCaption items={[{ label: t("data.camera_color") }]} />
    </figure>
  );
}

export function KeyframeHeading({ item }: { item: CocItem }) {
  const t = useT();
  const format = useDataFormatting();
  return (
    <h3 className="keyframe-heading">
      {t("data.keyframe_at", { time: format(item.t_s, "s") })}
      <span className="muted mono" title={item.clip_id}>{clipLabel(item.clip_id)}</span>
    </h3>
  );
}

export function Decision({ item }: { item: CocItem }) {
  const t = useT();
  const structured = item.structured;
  if (!structured) return null;
  const decisionText = (value: string) => value.trim().toLowerCase() === "none" ? t("panel.none") : value;
  const decision = structured.driving_decision;
  return (
    <table className="kv">
      <tbody>
        <tr><th>{t("data.coc_decision_long")}</th><td>{decisionText(decision.longitudinal)}</td></tr>
        <tr><th>{t("data.coc_decision_lat")}</th>
          <td>{decisionText(decision.lateral)}{decision.lateral_direction.toLowerCase() !== "none" ? ` (${decision.lateral_direction})` : ""}</td></tr>
        <tr><th>{t("data.coc_components")}</th>
          <td>{structured.critical_components.map((component, index) => (
            <div key={index}>
              [{component.category}] {component.description}
              {component.uncertainty !== "none" && <span className="muted"> ({t("data.coc_uncertainty", { value: component.uncertainty })})</span>}
            </div>
          ))}</td>
        </tr>
      </tbody>
    </table>
  );
}

export function Sentence({ item, showCorrection = true }: { item: CocItem; showCorrection?: boolean }) {
  const t = useT();
  const fixed = item.review.corrected_coc;
  return (
    <div className="cocsentence">
      <p><strong>{t("data.coc_sentence")}</strong> · {item.sentence}</p>
      {showCorrection && fixed && <p>
        <strong>{t("data.coc_corrected")}{item.review.reviewer ? ` (${item.review.reviewer})` : ""}</strong> · {fixed}
      </p>}
    </div>
  );
}

export function CocStatus({ error, loading }: { error: string | null; loading: boolean }) {
  const t = useT();
  if (error) return <p className="error">{t("data.coc_error", { error })}</p>;
  return <p className="muted">{t(loading ? "panel.loading" : "data.coc_none")}</p>;
}

/** P2.2: the input frames, meta-action text sent to the VLM, and output for each keyframe. */
export function P22View({ runId }: StepViewProps) {
  const t = useT();
  const { data: items, error } = useCoc(runId);
  if (!items?.length) return <CocStatus error={error} loading={!items} />;
  return (
    <section className="view">
      {items.map((item) => (
        <div key={`${item.clip_id}/${item.t_us}`} className="coccard">
          <KeyframeHeading item={item} />
          <FrameStrip runId={runId} item={item} />
          <details>
            <summary>{t("data.coc_meta")}</summary>
            <pre className="mono">{item.meta_action_text}</pre>
          </details>
          <Sentence item={item} />
          <Decision item={item} />
        </div>
      ))}
    </section>
  );
}

export function ScoreTable({ item }: { item: CocItem }) {
  const t = useT();
  const format = useDataFormatting();
  return (
    <>
      {STAGES.map((stage) => {
        const scores = Object.entries(item.scores[stage]);
        return (
          <div key={stage} className="cocstage">
            <h4>{t(`data.coc_stage.${stage}`)}</h4>
            {scores.length ? (
              <table className="kv"><tbody>
                {scores.map(([name, value]) => {
                  const key = `data.coc_score.${name}`;
                  const label = t(key);
                  const score = typeof value === "boolean" ? t(value ? "data.yes" : "data.no") : format(value, "score");
                  return <tr key={name}><th>{label === key ? name : label}</th><td className="mono">{score}</td></tr>;
                })}
              </tbody></table>
            ) : <p className="muted">{t("panel.no_result")}</p>}
            {item.explanations[stage] && <p className="muted">{t("data.coc_explanation")} · {item.explanations[stage]}</p>}
          </div>
        );
      })}
    </>
  );
}

export function P23View({ runId }: StepViewProps) {
  const { data: items, error } = useCoc(runId);
  if (!items?.length) return <CocStatus error={error} loading={!items} />;
  return (
    <section className="view">
      {items.map((item) => (
        <div key={`${item.clip_id}/${item.t_us}`} className="coccard">
          <KeyframeHeading item={item} />
          <Sentence item={item} />
          <ScoreTable item={item} />
        </div>
      ))}
    </section>
  );
}
