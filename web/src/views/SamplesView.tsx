import { useMemo } from "react";
import { clipLabel, frameByIdxUrl, type SampleDetail, type SampleItem } from "../api";
import { CAMERA_ORDER } from "../components/CameraGrid";
import { MediaCaption } from "../components/ColorLegend";
import TokenStrip from "../components/TokenStrip";
import TrajectoryPlot from "../components/TrajectoryPlot";
import { useCursor, useDebounced, useInitialItemKey, useSample, useSamples } from "../hooks";
import { useT } from "../i18n";
import { hashWith } from "../routing";
import { useDataFormatting, type StepViewProps } from "./common";
import ImageFrame from "../components/ImageFrame";

type Phase = 1 | 2;

const HISTORY_BINS = 1000;
const FUTURE_BINS = 3000;

function sampleHash(sample: SampleItem) {
  return hashWith(window.location.hash, { clip: sample.clip_id, t: sample.t0_s.toFixed(2), key: sample.id });
}

function nearest(items: SampleItem[], time: number): SampleItem | null {
  let best: SampleItem | null = null;
  for (const item of items) {
    if (!best || Math.abs(item.t0_s - time) < Math.abs(best.t0_s - time)) best = item;
  }
  return best;
}

function SampleDetailView({ runId, sample }: { runId: string; sample: SampleDetail }) {
  const t = useT();
  const format = useDataFormatting();
  const cameras = CAMERA_ORDER.filter(({ cam }) => sample.cameras.includes(cam));
  return (
    <>
      {sample.cot && <blockquote className="cot"><span className="muted">{t("data.sample_cot")} · </span>{sample.cot}</blockquote>}
      <h3>{t("data.sample_frames", { time: format(sample.t0_s, "s") })}</h3>
      <figure className="data-media">
        <div className="framegrid">
          {cameras.map(({ cam, captionKey }) => (
            <div key={cam} className="framerow">
              <div className="framecap">{t(captionKey)}</div>
              {sample.frames[cam].map((frame, index) => (
                <figure key={index} className="plain">
                  <ImageFrame src={frameByIdxUrl(runId, sample.clip_id, cam, frame.idx, 240)}
                    alt={t("data.camera_at", { camera: t(captionKey), time: format(frame.t_s, "s") })} />
                  <figcaption className="mono muted">{t("data.sample_frame", {
                    index: format(index, "count"), time: format(frame.t_s, "s"),
                  })}</figcaption>
                </figure>
              ))}
            </div>
          ))}
        </div>
        <MediaCaption items={[{ label: t("data.camera_color") }]} />
      </figure>
      <div className="media-pair">
        <div>
          <h3>{t("data.trajectory")}</h3>
          <TrajectoryPlot history={sample.history_xyz} future={sample.future_xyz} decoded={sample.decoded_future_xyz} />
          {sample.decoded_error && <p className="muted">{t("data.sample_decode_error", { error: sample.decoded_error })}</p>}
        </div>
        <div>
          <h3>{t("data.sample_checks")}</h3>
          <table className="kv">
            <tbody>
              {Object.entries(sample.checks).map(([key, value]) => {
                const labelKey = `data.sample_check.${key}`;
                const label = t(labelKey);
                const unit = key === "saturated_tokens" ? "count" : key.endsWith("_m") ? "m" : "";
                return <tr key={key}><th>{label === labelKey ? key : label}</th><td>{format(value, unit)}</td></tr>;
              })}
            </tbody>
          </table>
        </div>
      </div>
      <TokenStrip title={t("data.sample_past")} tokens={sample.history_tokens} bins={HISTORY_BINS} group={3}
        names={["x", "y", "z"]} stepName={t("data.sample_step_displacement")} />
      <TokenStrip title={t("data.sample_future")} tokens={sample.future_tokens} bins={FUTURE_BINS} group={2}
        names={[t("data.sample_accel"), t("data.sample_curvature")]} stepName={t("data.sample_step")} />
    </>
  );
}

function SamplesView({ runId, clip, phase, revision, itemKey, onSelectItem }: StepViewProps & { phase: Phase }) {
  const t = useT();
  const format = useDataFormatting();
  const { data: list, error } = useSamples(runId, phase, revision);
  const [cursor, setCursor] = useCursor();
  const items = useMemo(() => (list?.items ?? []).filter((item) => item.clip_id === clip), [list, clip]);
  const exact = phase === 2 ? list?.items.find(({ id }) => id === itemKey) : undefined;
  const selected = exact ?? nearest(items, cursor) ?? (phase === 2 ? list?.items[0] : null);
  useInitialItemKey(itemKey, phase === 2 ? selected?.id : undefined, onSelectItem);
  const id = useDebounced(selected?.id ?? null, 150);
  const { data: detail, error: detailError } = useSample(runId, phase, id);

  if (error) return <p className="error">{t("data.sample_list_error", { error })}</p>;
  if (!list) return <p className="muted">{t("panel.loading")}</p>;
  const index = selected ? items.indexOf(selected) : 0;

  return (
    <section className="view">
      {phase === 2 && (
        <>
          {selected && <label className="data-clip">
            {t("data.sample")}
            <select value={selected.id} title={selected.clip_id} onChange={(event) => {
              const sample = list.items.find((item) => item.id === event.target.value);
              if (sample) window.location.hash = sampleHash(sample);
            }}>
              {list.items.map((sample) => <option value={sample.id} key={sample.id} title={sample.clip_id}>
                {t("data.time_clip", { time: format(sample.t0_s, "s"), clip: clipLabel(sample.clip_id) })}
              </option>)}
            </select>
          </label>}
          <details className="data-disclosure">
            <summary>{t("data.sample_list")}</summary>
            <div className="data-table-scroll">
              <table className="grid">
                <thead><tr><th>{t("data.clip")}</th><th>t0</th><th>{t("metric.P2.5.source")}</th><th>{t("data.sample_cot")}</th></tr></thead>
                <tbody>
                  {list.items.map((item) => {
                    const href = sampleHash(item);
                    const sourceKey = `metric.P2.5.source.${item.cot_source}`;
                    const source = t(sourceKey);
                    return (
                      <tr key={item.id} className={`clickable${item.id === selected?.id ? " active" : ""}`}
                        onClick={(event) => { if (!(event.target instanceof HTMLAnchorElement)) window.location.hash = href; }}>
                        <td className="mono" title={item.clip_id}>{clipLabel(item.clip_id)}</td>
                        <td className="mono"><a href={href} aria-current={item.id === selected?.id || undefined}>{format(item.t0_s, "s")}</a></td>
                        <td>{source === sourceKey ? item.cot_source ?? "—" : source}</td>
                        <td>{item.cot}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </details>
          {!!list.skipped?.length && (
            <details className="data-disclosure">
              <summary>{t("data.sample_skipped")}</summary>
              <div className="data-table-scroll">
                <table className="grid">
                  <thead><tr><th>{t("data.clip")}</th><th>t0</th><th>{t("data.reason")}</th><th>{t("data.coc_sentence")}</th></tr></thead>
                  <tbody>
                    {list.skipped.map((sample, index) => {
                      const key = `metric.P2.5.skipped.${sample.reason}`;
                      const reason = t(key);
                      return (
                        <tr key={index}>
                          <td className="mono" title={sample.clip_id}>{clipLabel(sample.clip_id)}</td>
                          <td className="mono">{format(sample.t0_s, "s")}</td>
                          <td>{reason === key ? sample.reason : reason}</td>
                          <td>{sample.vlm_cot}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </details>
          )}
        </>
      )}

      {phase === 1 && selected && (
        <div className="sampleslider">
          <input type="range" min={0} max={items.length - 1} value={index} aria-label={t("data.sample_select")}
            onChange={(event) => setCursor(items[Number(event.target.value)].t0_s)} />
          <span className="mono">{format(selected.t0_s, "s")} · {t("data.sample_index", {
            index: format(index + 1, "count"), total: format(items.length, "count"),
          })}</span>
        </div>
      )}

      {!selected && <p className="muted">{t(phase === 1 ? "data.sample_none" : "panel.no_result")}</p>}
      {detailError && <p className="error">{t("data.sample_error", { error: detailError })}</p>}
      {detail && detail.id === selected?.id && <SampleDetailView runId={runId} sample={detail} />}
      {selected && !detail && !detailError && <p className="muted">{t("panel.loading")}</p>}
    </section>
  );
}

export const P11View = (props: StepViewProps) => <SamplesView {...props} phase={1} />;
export const P25View = (props: StepViewProps) => <SamplesView {...props} phase={2} />;
