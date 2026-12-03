import { clipLabel, fileUrl, type NodeReport } from "../api";
import CameraGrid from "../components/CameraGrid";
import { LegendItems, MediaCaption } from "../components/ColorLegend";
import TokenStrip from "../components/TokenStrip";
import { useInitialItemKey, useRunText, useSample } from "../hooks";
import { useT } from "../i18n";
import { useDataFormatting, ViewStatus, type StepViewProps } from "./common";
import { inspectionSamples, parseConversation, parseTokens, tokenCounts } from "./conversation_data";
import ImageFrame from "../components/ImageFrame";

const ROLE_COLORS = { system: "var(--tone-0)", user: "var(--tone-1)", assistant: "var(--tone-4)" };
type InspectionSample = ReturnType<typeof inspectionSamples>[number];

function ModelInput({ runId, output, clipId, conversation, loaded }: {
  runId: string; output: InspectionSample; clipId: string | null;
  conversation?: ReturnType<typeof parseConversation>; loaded: boolean;
}) {
  const t = useT();
  const { data: sample, error } = useSample(runId, 1, conversation?.sampleId ?? null);
  const inputCameras = Object.keys(conversation?.images ?? {});
  const cameras = sample && inputCameras.length
    ? inputCameras.filter((camera) => sample.cameras.includes(camera))
    : sample?.cameras ?? [];
  const waiting = !loaded || !!(clipId && !sample && !error);

  return (
    <section className="data-block">
      <h3>{t("data.input_images")}</h3>
      {sample && cameras.length > 0
        ? <CameraGrid runId={runId} clip={sample.clip_id} cameras={cameras} frames={sample.frames} />
        : waiting ? <ViewStatus />
          : output.input ? <figure className="plain inspection-image">
            <ImageFrame src={fileUrl(runId, output.input)} alt={t("data.input_images")} />
            <MediaCaption items={[{ label: t("data.camera_color") }]} />
          </figure> : <ViewStatus noResult />}
    </section>
  );
}

function SampleErrors({ report }: { report?: NodeReport }) {
  const t = useT();
  const format = useDataFormatting();
  const errors = report?.sample_errors;
  if (!errors?.length) return null;
  const total = report?.checks.find(({ key }) => key === "all_samples_valid")?.value ?? errors.length;
  return (
    <section className="data-block inspection-errors">
      <h3>{t("data.inspection.invalid_title")}</h3>
      {total > errors.length && <p className="muted">{t("data.inspection.invalid_count", {
        shown: format(errors.length, "count"), total: format(total, "count"),
      })}</p>}
      <div className="data-table-scroll">
        <table className="grid">
          <thead><tr>
            <th scope="col">{t("data.clip")}</th>
            <th scope="col">{t("data.inspection.invalid_time")}</th>
            <th scope="col">{t("data.inspection.invalid_reason")}</th>
          </tr></thead>
          <tbody>
            {errors.map(({ id, clip_id, t0_us, reason }, index) => (
              <tr key={`${id}/${index}`}>
                <th scope="row" title={id ?? clip_id ?? undefined}>{clip_id ? clipLabel(clip_id) : "—"}</th>
                <td className="numeric">{format(t0_us === null ? null : t0_us / 1e6, "s")}</td>
                <td>{t(`data.inspection.reason.${reason}`)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export default function ConversationView({ runId, files, itemKey, onSelectItem, report }: StepViewProps & { report?: NodeReport }) {
  const t = useT();
  const format = useDataFormatting();
  const samples = inspectionSamples(files.map(({ path }) => path), report?.example_summary);
  const selected = samples.find(({ stem }) => stem === itemKey) ?? samples[0];
  useInitialItemKey(itemKey, selected?.stem, onSelectItem);
  const convText = useRunText(runId, selected?.conversation ?? null);
  const tokText = useRunText(runId, selected?.tokens ?? null);
  const conversation = convText.data === null ? undefined : parseConversation(convText.data);
  const parsed = tokText.data === null ? undefined : parseTokens(tokText.data);
  const counts = tokenCounts(parsed?.rows ?? []);
  const clipId = conversation?.sampleId?.split("/")[0] ?? null;
  const cameraFrames = Object.values(conversation?.images ?? {});
  const cameraCount = cameraFrames.length;
  const framesPerCamera = cameraFrames[0] ?? 0;
  const imageLabel = cameraCount > 0 && cameraFrames.every((count) => count === framesPerCamera)
    ? t("data.input_image_count", { cameras: cameraCount, frames: framesPerCamera }) : t("data.input_images");

  if (!selected) return <div className="view">
    <SampleErrors report={report} />
    <ViewStatus noResult />
  </div>;

  return (
    <section className="view">
      <SampleErrors report={report} />
      <label className="data-clip">
        {t("data.sample")}
        <select title={clipId ?? undefined} value={selected.stem} onChange={(event) => onSelectItem?.(event.target.value)}>
          {samples.map(({ stem, clipLabel, time }, index) => (
            <option key={stem} value={stem} title={stem === selected.stem ? clipId ?? undefined : undefined}>
              {clipLabel && time !== undefined ? t("data.time_clip", { time: format(time, "s"), clip: clipLabel })
                : t("data.sample_number", { number: index + 1 })}
            </option>
          ))}
        </select>
      </label>

      <div className="inspection-content">
        <ModelInput key={selected.stem} runId={runId} output={selected} clipId={clipId} conversation={conversation}
          loaded={!selected.conversation || !!conversation || !!convText.error} />

        <div className="inspection-details">
          {selected.conversation && (
            <section className="data-block">
              <h3>{t("data.conversation")}</h3>
              {convText.error ? <p className="error">{t("data.conversation_read_error", { error: convText.error })}</p>
                : !conversation ? <ViewStatus />
                  : !conversation.messages.length ? <ViewStatus noResult /> : (
                    <>
                      <div className="model-dialogue">
                        {conversation.messages.map(({ role, parts }, index) => (
                          <article className={`model-turn model-turn-${role}`} key={index}>
                            <strong>{t(`data.role.${role}`)}</strong>
                            <div className="model-turn-content">
                              {parts.map((part, partIndex) => part.kind === "text"
                                ? <p key={partIndex}>{part.text}</p>
                                : <span key={partIndex} className={`model-chip model-chip-${part.kind}`}>
                                  {part.kind === "image" ? imageLabel
                                    : parsed?.rows.length ? t(`data.dialogue_${part.kind}`, { count: format(counts[part.kind], "count") })
                                      : t(`data.token_kind.${part.kind}`)}
                                </span>)}
                            </div>
                          </article>
                        ))}
                      </div>
                      <div className="color-legend"><LegendItems items={Object.entries(ROLE_COLORS).map(
                        ([role, color]) => ({ label: t(`data.role.${role}`), color }),
                      )} /></div>
                    </>
                  )}
            </section>
          )}

          {selected.tokens && (
            <section className="data-block">
              {parsed?.rows.length ? <TokenStrip title={t("data.tokens")} total={counts.total} segments={[
                { label: t("data.token_kind.image"), count: counts.image, color: "var(--tone-1)" },
                { label: t("data.token_kind.text"), count: counts.text, color: "var(--tone-0)" },
                { label: t("data.token_kind.past"), count: counts.past, color: "var(--tone-2)" },
                { label: t("data.token_loss_span"), count: counts.loss, color: "var(--tone-3)" },
              ]} /> : <>
                <h3>{t("data.tokens")}</h3>
                {tokText.error ? <p className="error">{t("data.token_read_error", { error: tokText.error })}</p>
                  : <ViewStatus noResult={!!parsed} />}
              </>}
            </section>
          )}
        </div>
      </div>
    </section>
  );
}
