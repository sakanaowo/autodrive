import type { ReactNode } from "react";
import { clipLabel, frameByIdxUrl, type CocItem } from "../api";
import { MediaCaption } from "../components/ColorLegend";
import { useCoc, useInitialItemKey } from "../hooks";
import { useT } from "../i18n";
import { useDataFormatting, type StepViewProps } from "./common";
import { cocValueKey, keyframeKey } from "./coc_data";
import ImageFrame from "../components/ImageFrame";

const FRONT = "CAM_P_F";
const STAGES = ["stage1", "stage2", "stage3"] as const;

export function KeyframeBrowser({ items, error, itemKey, onSelectItem, disabled, children }: {
  items: CocItem[] | null; error: string | null; disabled?: boolean; children: (item: CocItem) => ReactNode;
} & Pick<StepViewProps, "itemKey" | "onSelectItem">) {
  const t = useT();
  const format = useDataFormatting();
  const item = items?.find((item) => keyframeKey(item) === itemKey) ?? items?.[0];
  useInitialItemKey(itemKey, item && keyframeKey(item), onSelectItem);
  if (!item || !items) {
    return error ? <p className="error">{t("data.coc_error", { error })}</p>
      : <p className="muted">{t(items ? "data.coc_none" : "panel.loading")}</p>;
  }

  return (
    <section className="view">
      <label className="data-clip">
        {t("data.keyframe")}
        <select value={keyframeKey(item)} title={item.clip_id} disabled={disabled}
          onChange={(event) => onSelectItem?.(event.target.value)}>
          {items.map((item) => <option key={keyframeKey(item)} value={keyframeKey(item)} title={item.clip_id}>
            {t("data.time_clip", { time: format(item.t_s, "s"), clip: clipLabel(item.clip_id) })}
          </option>)}
        </select>
      </label>
      {children(item)}
    </section>
  );
}

export function FrameStrip({ runId, item }: { runId: string; item: CocItem }) {
  const t = useT();
  const format = useDataFormatting();
  const camera = t("data.camera.F");
  return (
    <section className="data-block">
      <h3>{t("data.keyframe_images")}</h3>
      {item.frames.length ? (
        <figure className="data-media">
          <div className="gallery cocframes">
            {item.frames.map((frame, index) => {
              const time = format(frame.t_s, "s");
              const offset = frame.t_s - item.t_s;
              return (
                <figure key={`${frame.idx}/${index}`} className="plain">
                  <ImageFrame src={frameByIdxUrl(runId, item.clip_id, FRONT, frame.idx, 240)}
                    alt={t("data.camera_at", { camera, time })} />
                  <figcaption className="numeric muted" title={t("data.keyframe_frame", { time, offset: format(offset, "s") })}>
                    {time}
                  </figcaption>
                </figure>
              );
            })}
          </div>
          <MediaCaption items={[{ label: t("data.keyframe_camera_color") }]} />
        </figure>
      ) : <p className="muted">{t("data.frames_unavailable")}</p>}
    </section>
  );
}

export function Decision({ item }: { item: CocItem }) {
  const t = useT();
  const structured = item.structured;
  if (!structured) return null;
  const localizedValue = (value: string) => {
    if (value.trim().toLowerCase() === "none") return t("panel.none");
    const key = cocValueKey(value);
    const label = t(key);
    return label === key ? value : label;
  };
  const decision = structured.driving_decision;
  return (
    <table className="kv coc-decision">
      <tbody>
        <tr><th scope="row">{t("data.coc_decision_long")}</th><td>{localizedValue(decision.longitudinal)}</td></tr>
        <tr><th scope="row">{t("data.coc_decision_lat")}</th>
          <td>{localizedValue(decision.lateral)}{decision.lateral_direction.toLowerCase() !== "none"
            ? ` (${localizedValue(decision.lateral_direction)})` : ""}</td>
        </tr>
        <tr><th scope="row">{t("data.coc_components")}</th>
          <td>{structured.critical_components.map((component, index) => (
            <div key={index}>
              {localizedValue(component.category)} · {component.description}
              {component.uncertainty !== "none" && <span className="muted">
                {" "}({t("data.coc_uncertainty", { value: localizedValue(component.uncertainty) })})
              </span>}
            </div>
          ))}</td>
        </tr>
      </tbody>
    </table>
  );
}

export function Sentence({ item }: { item: CocItem }) {
  const t = useT();
  return <blockquote className="coc-sentence" aria-label={t("data.coc_sentence")}>{item.sentence}</blockquote>;
}

export function P22View({ runId, revision, itemKey, onSelectItem }: StepViewProps) {
  const t = useT();
  const { data: items, error } = useCoc(runId, revision);
  return (
    <KeyframeBrowser items={items} error={error} itemKey={itemKey} onSelectItem={onSelectItem}>{(item) => (
      <div className="view" key={keyframeKey(item)}>
        <FrameStrip runId={runId} item={item} />
        <section className="data-block">
          <h3>{t("data.vlm_output")}</h3>
          <Sentence item={item} />
          <Decision item={item} />
        </section>
        {item.meta_action_text && <details className="data-disclosure">
          <summary>{t("data.coc_meta")}</summary>
          <p className="vlm-explanation">{item.meta_action_text}</p>
        </details>}
      </div>
    )}</KeyframeBrowser>
  );
}

export function ScoreTable({ item }: { item: CocItem }) {
  const t = useT();
  const format = useDataFormatting();
  return (
    <div className="data-table-scroll">
      <table className="grid coc-score-table">
        <thead><tr>
          <th scope="col">{t("data.coc_pass")}</th>
          <th scope="col">{t("data.coc_criterion")}</th>
          <th scope="col">{t("panel.result")}</th>
        </tr></thead>
        {STAGES.map((stage) => {
          const scores = Object.entries(item.scores[stage]);
          const heading = t(`data.coc_stage.${stage}`);
          return (
            <tbody key={stage}>{scores.length ? scores.map(([name, value], index) => {
              const key = `data.coc_score.${name}`;
              const label = t(key);
              const score = typeof value === "boolean" ? t(value ? "data.yes" : "data.no") : format(value, "score");
              return (
                <tr key={name}>
                  {index === 0 && <th scope="rowgroup" rowSpan={scores.length}>{heading}</th>}
                  <th scope="row">{label === key ? name : label}</th>
                  <td className="numeric">{score}</td>
                </tr>
              );
            }) : <tr><th scope="row">{heading}</th><td colSpan={2} className="muted">{t("panel.no_result")}</td></tr>}</tbody>
          );
        })}
      </table>
    </div>
  );
}

export function ScoreExplanations({ item }: { item: CocItem }) {
  const t = useT();
  const stages = STAGES.filter((stage) => item.explanations[stage]);
  if (!stages.length) return null;
  return (
    <details className="data-disclosure">
      <summary>{t("data.coc_explanation")}</summary>
      {stages.map((stage) => <section key={stage}>
        <h4>{t(`data.coc_stage.${stage}`)}</h4>
        <p className="vlm-explanation">{item.explanations[stage]}</p>
      </section>)}
    </details>
  );
}

export function P23View({ runId, revision, itemKey, onSelectItem }: StepViewProps) {
  const t = useT();
  const { data: items, error } = useCoc(runId, revision);
  return (
    <KeyframeBrowser items={items} error={error} itemKey={itemKey} onSelectItem={onSelectItem}>{(item) => (
      <div className="view" key={keyframeKey(item)}>
        <FrameStrip runId={runId} item={item} />
        <section className="data-block">
          <h3>{t("data.coc_scores")}</h3>
          <Sentence item={item} />
          <ScoreTable item={item} />
          <ScoreExplanations item={item} />
        </section>
      </div>
    )}</KeyframeBrowser>
  );
}
