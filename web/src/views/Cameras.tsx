// Camera pictures at time t: the 8 cameras placed around the car, and the front camera with tracker boxes.
import type { Cameras, Track } from "../api";
import { frameUrl } from "../api";
import { indexAt } from "../util";

const SRC_W = 1920;
const SRC_H = 1536;

// 3 x 3 grid around the car (front at the top); null = the car in the middle
const LAYOUT: (string | null)[] = ["CAM_P_FL", "CAM_P_F", "CAM_P_FR", "CAM_P_L", null, "CAM_P_R", "CAM_P_LB", "CAM_P_B", "CAM_P_RB"];

export function CameraGrid({ clip, cameras, t }: { clip: string; cameras: Cameras; t: number }) {
  return (
    <div className="camgrid">
      {LAYOUT.map((cam, i) => {
        if (!cam)
          return (
            <div key={i} className="camcar" aria-hidden="true">
              <div className="car" />
              <span>xe, mũi xe hướng lên</span>
            </div>
          );
        const ft = cameras.frame_t[cam];
        if (!ft) return <div key={i} className="camcell empty">{cam}: không có</div>;
        const idx = indexAt(ft, t);
        return (
          <figure key={cam} className="camcell">
            <img src={frameUrl(clip, cam, idx, 480)} alt={`${cam} tại ${t.toFixed(2)} s`} loading="lazy" />
            <figcaption>
              {cam.replace("CAM_P_", "")} <span>frame {idx}, {ft[idx].toFixed(2)} s</span>
            </figcaption>
          </figure>
        );
      })}
    </div>
  );
}

type FrameProps = {
  clip: string;
  frameT: number[];
  t: number;
  tracks?: Track[];
  hot?: Set<number>; // track ids drawn highlighted (cut-in)
  camera?: string;
};

export function FrameView({ clip, frameT, t, tracks = [], hot, camera = "CAM_P_F" }: FrameProps) {
  const idx = indexAt(frameT, t);
  const boxes = tracks.flatMap((tr) => {
    const k = tr.frame.indexOf(idx);
    if (k < 0) return [];
    const [x1, y1, x2, y2] = tr.box[k];
    return [{ id: tr.id, cls: tr.cls, x1, y1, x2, y2, y: tr.y_lat[k] }];
  });
  return (
    <div className="frame">
      <img src={frameUrl(clip, camera, idx, 960)} alt={`${camera} tại ${t.toFixed(2)} s`} />
      <svg viewBox={`0 0 ${SRC_W} ${SRC_H}`} aria-hidden="true">
        {boxes.map((b) => (
          <g key={b.id} className={hot?.has(b.id) ? "bx hot" : "bx"}>
            <rect x={b.x1} y={b.y1} width={b.x2 - b.x1} height={b.y2 - b.y1} />
            <text x={b.x1} y={b.y1 - 8}>
              {b.cls} {b.id}
              {b.y !== null ? ` ${b.y > 0 ? "+" : ""}${b.y.toFixed(1)} m` : ""}
            </text>
          </g>
        ))}
      </svg>
      <span className="finfo">
        {camera} frame {idx}, {frameT[idx]?.toFixed(2)} s{tracks.length ? `, ${boxes.length} xe` : ""}
      </span>
    </div>
  );
}
