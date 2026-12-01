import { fileUrl } from "../api";
import CameraGrid from "../components/CameraGrid";
import Timeline, { fmtS } from "../components/Timeline";
import { useRunJson } from "../hooks";
import { findFile, num, useClipView, ViewStatus, type StepViewProps } from "./common";

interface Checks {
  valid_t0?: { step_s: number; CAM_P_F?: number; all_cameras?: number; range_s?: [number, number] };
  quality_intervals?: number;
  samples?: { t0_s: number; ok: boolean }[];
  calib?: { camera: string; ground_z_lidar_m: number; times: { t_s: number; lidar_dt_ms: number; points_in_image: number }[] };
}
interface Quality { intervals?: { kind: string; camera?: string; start_us: number; end_us: number }[] }

/** T1: the 8 cameras at the cursor, LiDAR projected on the front camera, and the checks table. */
export default function T1View({ runId, clip, files }: StepViewProps) {
  const { tl, error, cursor, setCursor } = useClipView(runId, clip);
  const checks = useRunJson<Checks>(runId, findFile(files, /\/checks\/checks\.json$/)?.path ?? null).data;
  const quality = useRunJson<Quality>(runId, findFile(files, /\/quality\.json$/)?.path ?? null).data;
  const calibs = files
    .map((f) => ({ f, m: /\/checks\/calib_([\d.]+)s\.jpg$/.exec(f.path) }))
    .filter((x) => x.m)
    .map((x) => ({ path: x.f.path, t: Number(x.m![1]) }))
    .sort((a, b) => a.t - b.t);

  if (!tl) return <ViewStatus error={error} />;
  const gaps = (quality?.intervals ?? []).map((q) => ({
    start_s: q.start_us / 1e6, end_s: q.end_us / 1e6, label: `${q.kind}${q.camera ? ` ${q.camera}` : ""}`,
  }));

  return (
    <section className="view">
      <h2>8 camera tại con trỏ</h2>
      <Timeline durationS={tl.duration_s} cursorS={cursor} onSeek={setCursor}
        lanes={[{ key: "quality", title: "Khoảng lỗi dữ liệu", tone: 5, segments: gaps }]} />
      <CameraGrid runId={runId} clip={clip} cameras={tl.cameras} tS={cursor} />

      {checks && (
        <>
          <h2>Kiểm tra</h2>
          <table className="kv">
            <tbody>
              {checks.valid_t0 && (
                <tr>
                  <th>t0 hợp lệ (bước {checks.valid_t0.step_s} s)</th>
                  <td>CAM_P_F: {checks.valid_t0.CAM_P_F ?? "–"}, đủ 8 camera: {checks.valid_t0.all_cameras ?? "–"}
                    {checks.valid_t0.range_s && <> · trong {num(checks.valid_t0.range_s[0], 1)}–{num(checks.valid_t0.range_s[1], 1)} s</>}
                  </td>
                </tr>
              )}
              <tr><th>Khoảng lỗi dữ liệu</th><td>{checks.quality_intervals ?? gaps.length}{gaps.map((g) => <span key={g.start_s} className="muted"> · {g.label} {num(g.start_s)}–{num(g.end_s)} s</span>)}</td></tr>
              {checks.samples && (
                <tr>
                  <th>Mẫu thử</th>
                  <td>{checks.samples.map((s) => (
                    <button key={s.t0_s} className={`chip ${s.ok ? "chip-ok" : "chip-err"}`} onClick={() => setCursor(s.t0_s)}>
                      t0 {s.t0_s} s: {s.ok ? "đạt" : "lỗi"}
                    </button>
                  ))}</td>
                </tr>
              )}
              {checks.calib && (
                <tr><th>Mặt đường (LiDAR)</th><td>z = {checks.calib.ground_z_lidar_m} m</td></tr>
              )}
            </tbody>
          </table>
        </>
      )}

      {calibs.length > 0 && (
        <>
          <h2>LiDAR chiếu lên {checks?.calib?.camera ?? "camera trước"}</h2>
          <div className="gallery">
            {calibs.map((c) => {
              const row = checks?.calib?.times.find((x) => Math.abs(x.t_s - c.t) < 0.05);
              return (
                <figure key={c.path} className={Math.abs(cursor - c.t) < 0.05 ? "active" : ""} onClick={() => setCursor(c.t)}>
                  <img src={fileUrl(runId, c.path)} loading="lazy" alt={`LiDAR chiếu lên camera tại ${c.t} s`} />
                  <figcaption>
                    {fmtS(c.t)}
                    {row && <span className="muted"> · lệch LiDAR {row.lidar_dt_ms} ms · {row.points_in_image.toLocaleString("vi-VN")} điểm trong ảnh</span>}
                  </figcaption>
                </figure>
              );
            })}
          </div>
        </>
      )}
    </section>
  );
}
