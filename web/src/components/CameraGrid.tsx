import { frameUrl } from "../api";
import { useDebounced } from "../hooks";

/** Vehicle layout: front row, sides, rear row. */
export const CAMERA_ORDER: [string, string][] = [
  ["CAM_P_FL", "Trước trái"], ["CAM_P_F", "Trước"], ["CAM_P_FR", "Trước phải"], ["CAM_P_L", "Trái"],
  ["CAM_P_R", "Phải"], ["CAM_P_LB", "Sau trái"], ["CAM_P_B", "Sau"], ["CAM_P_RB", "Sau phải"],
];

interface Props { runId: string; clip: string; cameras: string[]; tS: number }

/** The clip's cameras at the cursor time (latest frame not after it); requests wait until dragging pauses. */
export default function CameraGrid({ runId, clip, cameras, tS }: Props) {
  const t = useDebounced(Math.round(tS * 100) / 100, 150);
  const shown = CAMERA_ORDER.filter(([cam]) => cameras.includes(cam));
  return (
    <div className="cameragrid">
      {shown.map(([cam, caption]) => (
        <figure key={cam}>
          <img src={frameUrl(runId, clip, cam, t, 480)} alt={`${caption} tại ${t.toFixed(2)} s`} />
          <figcaption>{caption} <span className="mono muted">{cam}</span></figcaption>
        </figure>
      ))}
    </div>
  );
}
