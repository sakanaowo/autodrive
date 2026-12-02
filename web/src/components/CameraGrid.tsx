import { frameUrl } from "../api";
import { useDebounced } from "../hooks";
import { useT } from "../i18n";
import { useReportFormatting } from "../panel/reportFormatting";
import { MediaCaption } from "./ColorLegend";

/** Vehicle layout: front row, sides, rear row. */
export const CAMERA_ORDER = ["FL", "F", "FR", "L", "R", "LB", "B", "RB"].map((position) => ({
  cam: `CAM_P_${position}`,
  captionKey: `data.camera.${position}`,
}));

interface Props { runId: string; clip: string; cameras: string[]; tS: number }

/** The clip's cameras at the cursor time (latest frame not after it); requests wait until dragging pauses. */
export default function CameraGrid({ runId, clip, cameras, tS }: Props) {
  const t = useT();
  const { formatValue } = useReportFormatting();
  const time = useDebounced(Math.round(tS * 100) / 100, 150);
  const shown = CAMERA_ORDER.filter(({ cam }) => cameras.includes(cam));

  return (
    <figure className="data-media">
      <div className="cameragrid">
        {shown.map(({ cam, captionKey }) => (
          <figure key={cam}>
            <img src={frameUrl(runId, clip, cam, time, 480)}
              alt={t("data.camera_at", { camera: t(captionKey), time: formatValue(time, "s") })} />
            <figcaption>{t(captionKey)} <span className="mono muted">{cam}</span></figcaption>
          </figure>
        ))}
      </div>
      <MediaCaption items={[{ label: t("data.camera_color") }]} />
    </figure>
  );
}
