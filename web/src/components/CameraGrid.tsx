import { frameByIdxUrl, frameUrl, type SampleDetail } from "../api";
import { useDebounced } from "../hooks";
import { useT } from "../i18n";
import { useReportFormatting } from "../panel/reportFormatting";
import { MediaCaption } from "./ColorLegend";
import ImageFrame from "./ImageFrame";

/** Vehicle layout: front row, sides, rear row. */
export const CAMERA_ORDER = ["FL", "F", "FR", "L", "R", "LB", "B", "RB"].map((position) => ({
  cam: `CAM_P_${position}`,
  captionKey: `data.camera.${position}`,
}));

type Props = { runId: string; clip: string; cameras: string[] } & (
  { tS: number; frames?: never } | { tS?: never; frames: SampleDetail["frames"] }
);

/** The clip's cameras at the cursor time (latest frame not after it); requests wait until dragging pauses. */
export default function CameraGrid({ runId, clip, cameras, tS, frames }: Props) {
  const t = useT();
  const { formatValue } = useReportFormatting();
  const time = useDebounced(Math.round((tS ?? 0) * 100) / 100, 150);
  const shown = CAMERA_ORDER.filter(({ cam }) => cameras.includes(cam));

  if (frames) {
    return (
      <figure className="data-media">
        <div className="framegrid camera-sequence">
          {cameras.map((cam) => {
            const camera = t(shown.find((entry) => entry.cam === cam)?.captionKey ?? cam);
            return (
              <div key={cam} className="framerow">
                <div className="framecap">{camera}</div>
                {(frames[cam] ?? []).map((frame, index) => (
                  <ImageFrame key={index} src={frameByIdxUrl(runId, clip, cam, frame.idx, 240)}
                    alt={t("data.camera_at", { camera, time: formatValue(frame.t_s, "s") })} />
                ))}
              </div>
            );
          })}
        </div>
        <MediaCaption items={[{ label: t("data.camera_color") }]} />
      </figure>
    );
  }

  return (
    <figure className="data-media">
      <div className="cameragrid">
        {shown.map(({ cam, captionKey }) => (
          <figure key={cam}>
            <ImageFrame src={frameUrl(runId, clip, cam, time, 480)}
              alt={t("data.camera_at", { camera: t(captionKey), time: formatValue(time, "s") })} />
            <figcaption>{t(captionKey)}</figcaption>
          </figure>
        ))}
      </div>
      <MediaCaption items={[{ label: t("data.camera_color") }]} />
    </figure>
  );
}
