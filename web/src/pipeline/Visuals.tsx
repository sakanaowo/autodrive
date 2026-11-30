// The picture of a data node or a process step on the selected clip, plus the attributes at the cursor.
import type { ReactNode } from "react";
import type { Cameras, Fields, Keyframe, KeyframeDetail, Labels, NavPath, ReviewEntry, SampleB, SampleC, Sensors, T0s, Timeline as TL, Tracks } from "../api";
import { CameraGrid, FrameView } from "../views/Cameras";
import { FieldTable, FieldsView } from "../views/FieldsView";
import { LidarView } from "../views/LidarView";
import { LateralPlot, PathPlot, QualityChart, SENSOR_LEGEND, SensorChart, SeriesPlot, metaBands, type Mark } from "../views/Plots";
import { CarsTable, KeyframesTable, SegmentsTable, TagsTable, cutInIds } from "../views/Tables";
import { KeysTable, SampleImages, T0Strip, TimeTicks, TrajPlot, reasonName, sampleRows } from "../views/SampleB";
import { CocCard, KfPicker, PromptView, ReviewForm, STAGES, Scores, StagesView, StructuredView, Window16, minScore } from "../views/Label";
import { ActionPlot, ArraysTable, LabelsTable, RebuildBar, SampleCCard } from "../views/SampleC";
import { statusName } from "../util";

export type Ctx = {
  clip: string;
  t: number;
  onSeek: (t: number) => void;
  tl: TL | null;
  tracks: Tracks | null;
  cameras: Cameras | null;
  sensors: Sensors | null;
  nav: NavPath | null;
  fields: Fields | null;
  // A -> C steps 3-6 work on one keyframe of the VLM run
  run?: string;
  kfs: Keyframe[] | null;
  kf: number | null;
  onKf: (t_us: number) => void;
  detail: KeyframeDetail | null;
  detailStale: boolean; // detail is still the previously selected keyframe
  detailError: string | null;
  onSaved: (e: ReviewEntry, next: boolean) => void;
  play: (from: number, to: number) => void;
  // A -> B: candidate t0 of the clip and the sample at t0 = cursor on the 0.1 s grid
  t0s: T0s | null;
  sampleB: SampleB | null;
  // B -> C (fetched only on those pages): labels of the run, B sample at t0 = keyframe, C sample on disk
  labels: Labels | null;
  sampleKf: SampleB | null;
  sampleC: SampleC | null;
  sampleCStale: boolean;
  sampleCError: string | null;
  refresh: () => void;
};

const Loading = () => <p className="muted">Đang tải dữ liệu...</p>;

/**
 * How a figure shares a row. ar = width / height of the picture: figures in one row grow in proportion to
 * their ar, so they come out the same height. fill = a table beside a picture: as tall as the picture,
 * scrolls inside. wide = a whole row.
 */
type FigProps = { title: string; note?: string; children: ReactNode; ar?: number; maxW?: number; size?: "wide" | "fill" };

function Fig({ title, note, children, ar, maxW, size }: FigProps) {
  const style = ar ? { flex: `${ar} 1 0px`, minWidth: `min(100%, ${Math.round(280 * Math.sqrt(ar))}px)`, maxWidth: maxW } : undefined;
  return (
    <figure className={`fig${size ? ` ${size}` : ""}`} style={style}>
      <figcaption>
        <b>{title}</b>
        {note && <span>{note}</span>}
      </figcaption>
      {size === "fill" ? <div className="fill-body">{children}</div> : children}
    </figure>
  );
}

/** Ends a row of figures. */
const Br = () => <i className="br" aria-hidden />;

// measured width / height of each picture (with its own labels)
const AR = { frame: 1.25, square: 1, camgrid: 1.586, lidar: 0.922, sensors: 3.488, quality: 4.859 };

// NAV columns prep reads to build egomotion (prep/egomotion.py _NAV_COLUMNS)
export const NAV_USED = ["Timestamp", "GPSWeek", "GPSTime", "Latitude", "Longitude", "Altitude", "Heading", "Pitch", "Roll", "Ve", "Vn", "Vu", "Latitude_std", "Longitude_std", "Heading_std"];

/** Keyframe picker on top, then the step picture of the selected keyframe. */
function OnKeyframe({ ctx, children }: { ctx: Ctx; children: (d: KeyframeDetail, tl: TL) => ReactNode }) {
  if (!ctx.run) return <p className="muted">Clip này chưa có lần chạy VLM nào (scripts/run_coc_pipeline.py).</p>;
  if (!ctx.kfs || !ctx.tl) return <Loading />;
  return (
    <>
      <KfPicker items={ctx.kfs} kf={ctx.kf} onPick={ctx.onKf} />
      {ctx.detailError ? (
        <p className="err">Không tải được nhãn: {ctx.detailError}</p>
      ) : ctx.detail ? (
        <div className={`kfbody${ctx.detailStale ? " stale" : ""}`} aria-busy={ctx.detailStale} inert={ctx.detailStale}>
          {children(ctx.detail, ctx.tl)}
        </div>
      ) : (
        <Loading />
      )}
    </>
  );
}

type ValidB = Extract<SampleB, { valid: true }>;

/** B -> C: keyframe picker, then the C sample written for the selected keyframe. */
function OnSampleC({ ctx, children }: { ctx: Ctx; children: (s: SampleC) => ReactNode }) {
  if (!ctx.run) return <p className="muted">Clip này chưa có lần chạy VLM nào (scripts/run_coc_pipeline.py).</p>;
  if (!ctx.kfs) return <Loading />;
  return (
    <>
      <KfPicker items={ctx.kfs} kf={ctx.kf} onPick={ctx.onKf} />
      <RebuildBar run={ctx.run} labels={ctx.labels} onDone={ctx.refresh} />
      {ctx.sampleCError && ctx.sampleCStale ? (
        <p className="pending">Keyframe này chưa có mẫu C ({ctx.sampleCError}). Bấm Dựng lại mẫu C.</p>
      ) : ctx.sampleC ? (
        <div className={`kfbody${ctx.sampleCStale ? " stale" : ""}`} aria-busy={ctx.sampleCStale} inert={ctx.sampleCStale}>
          {children(ctx.sampleC)}
        </div>
      ) : (
        <Loading />
      )}
    </>
  );
}

/** Acceleration and curvature of the C sample, one plot each. */
function ActionFigs({ s, ctx }: { s: SampleC; ctx: Ctx }) {
  return (
    <>
      <Fig title="action: gia tốc" note="64 mốc × 0.1 s sau keyframe, từ quỹ đạo tương lai (traj_to_action); + tăng tốc, − giảm tốc" size="wide">
        <ActionPlot s={s} col="accel_mps2" t={ctx.t} onSeek={ctx.onSeek} />
      </Fig>
      <Fig title="action: độ cong" note="1 / bán kính vòng quay; + rẽ trái, − rẽ phải, 0 là đi thẳng" size="wide">
        <ActionPlot s={s} col="curvature_1pm" t={ctx.t} onSeek={ctx.onSeek} />
      </Fig>
    </>
  );
}

/** "193 hợp lệ, 3 thiếu ảnh CAM_P_B, ..." */
const span = ([a, b]: number[]) => `${a.toFixed(1)} → ${b.toFixed(1)} s`;

function t0Counts(r: T0s): string {
  const by = new Map<string, number>();
  r.status.forEach((s, i) => {
    const k = reasonName(s, r.camera[i]);
    by.set(k, (by.get(k) ?? 0) + 1);
  });
  return `${r.t0_us.length} t0: ` + [...by].map(([k, n]) => `${n} ${k}`).join(", ");
}

/** The sample at t0 = cursor; an invalid t0 says why and how to get a valid one. */
function OnSample({ ctx, children }: { ctx: Ctx; children: (s: ValidB) => ReactNode }) {
  const s = ctx.sampleB;
  if (!s) return <Loading />;
  if (!s.valid)
    return (
      <div className="figs">
        <p className="pending">
          t0 = {(s.t0_us / 1e6).toFixed(1)} s (con trỏ làm tròn 0.1 s) không cho mẫu: <b>{reasonName(s.kind, s.camera)}</b>. Kéo con trỏ vào vùng xanh của dải dưới.
        </p>
        {ctx.t0s && ctx.tl && (
          <Fig title="t0 hợp lệ / bị loại" size="wide">
            <T0Strip r={ctx.t0s} tl={ctx.tl} t={ctx.t} onSeek={ctx.onSeek} />
          </Fig>
        )}
      </div>
    );
  return <>{children(s)}</>;
}

const t0Note = (s: ValidB) => `t0 = ${(s.t0_us / 1e6).toFixed(1)} s (con trỏ làm tròn 0.1 s)`;

/** Fixed decimals without "-0.00". */
const fx = (v: number, d: number) => (Math.round(v * 10 ** d) / 10 ** d || 0).toFixed(d);

/** A few poses of the sample: t, x forward, y left, heading. */
function PoseTable({ s }: { s: ValidB }) {
  const rows = [
    ...[0, 5, 10, 15].map((k) => ({ t: s.history_t[k], p: s.history_xyz[k], yaw: s.history_yaw_deg[k] })),
    ...[9, 19, 29, 39, 49, 63].map((k) => ({ t: s.future_t[k], p: s.future_xyz[k], yaw: s.future_yaw_deg[k] })),
  ];
  return (
    <table className="kftable cars">
      <thead>
        <tr>
          <th className="num">t (s)</th>
          <th className="num">x trước (m)</th>
          <th className="num">y trái (m)</th>
          <th className="num">hướng (độ)</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.t} className={Math.abs(r.t) < 1e-6 ? "hot" : undefined}>
            <td className="num">{r.t > 0 ? `+${r.t.toFixed(1)}` : r.t.toFixed(1)}</td>
            <td className="num">{fx(r.p[0], 2)}</td>
            <td className="num">{fx(r.p[1], 2)}</td>
            <td className="num">{fx(r.yaw, 1)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

const ATTR = "Thuộc tính tại con trỏ";

export function NodeVisual({ view, ctx }: { view: string | null; ctx: Ctx }) {
  const { clip, t, tl } = ctx;
  if (view === "raw") {
    if (!ctx.cameras || !ctx.sensors || !ctx.nav) return <Loading />;
    return (
      <div className="figs">
        <Fig title="8 camera tại con trỏ" note="xếp theo vị trí quanh xe; mỗi camera ~30 ảnh/giây" ar={AR.camgrid}>
          <CameraGrid clip={clip} cameras={ctx.cameras} t={t} />
        </Fig>
        <Fig title="LiDAR nhìn từ trên" note="mũi xe hướng lên, khung vàng là xe" ar={AR.lidar}>
          <LidarView clip={clip} t={t} />
        </Fig>
        <Br />
        <Fig title="Mỗi cảm biến ghi từ lúc nào tới lúc nào" note={SENSOR_LEGEND} ar={AR.sensors}>
          <SensorChart sensors={ctx.sensors} t={t} />
        </Fig>
        {ctx.nav.available && (
          <Fig title="Đường đi theo NAV" note="cả file CSV; đoạn đậm: lúc camera ghi; chấm vàng: vị trí tại con trỏ" ar={AR.square}>
            <PathPlot xs={ctx.nav.east} ys={ctx.nav.north} ts={ctx.nav.t} t={t} span={ctx.sensors.camera_span} />
          </Fig>
        )}
        <Fig title={ATTR} note="dòng gần con trỏ nhất của từng file gốc; bấm tên file để thu gọn" size="wide">
          <FieldsView fields={ctx.fields} keys={["nav", "imu", "vehicle_info", "vehicle_steer", "lidar"]} />
        </Fig>
      </div>
    );
  }
  if (view === "clip") {
    if (!tl) return <Loading />;
    return (
      <div className="figs">
        <Fig title="Ảnh CAM_P_F tại con trỏ" note="đọc qua chỉ mục ảnh, không chép ảnh" ar={AR.frame}>
          <FrameView clip={clip} frameT={tl.frame_t} t={t} />
        </Fig>
        <Fig title="Quỹ đạo xe (egomotion)" note="mét từ vị trí đầu clip, bắc hướng lên" ar={AR.square}>
          <PathPlot xs={tl.ego.x} ys={tl.ego.y} ts={tl.ego.t} t={t} />
        </Fig>
        <Fig title="Tốc độ xe" size="wide">
          <SeriesPlot ts={tl.speed.t} vs={tl.speed.v} t={t} onSeek={ctx.onSeek} unit="m/s" />
        </Fig>
        <Fig title={ATTR} note="các file của clip chuẩn; bấm tên file để mở / thu gọn" size="wide">
          <FieldsView fields={ctx.fields} keys={["egomotion", "frames", "quality", "calibration", "meta"]} closed={["calibration"]} />
        </Fig>
      </div>
    );
  }
  if (view === "sample_b") {
    if (!ctx.t0s || !tl) return <Loading />;
    return (
      <div className="figs">
        <Fig title="Mẫu lái lấy được ở những t0 nào" note={`${t0Counts(ctx.t0s)}; con trỏ là t0 của mẫu bên dưới`} size="wide">
          <T0Strip r={ctx.t0s} tl={tl} t={t} onSeek={ctx.onSeek} />
        </Fig>
        <OnSample ctx={ctx}>
          {(s) => (
            <>
              <Fig title="Quỹ đạo của mẫu" note={`${t0Note(s)}; xanh dương: 16 mốc quá khứ, xanh lá: 64 mốc tương lai`} ar={AR.square} maxW={420}>
                <TrajPlot s={s} />
              </Fig>
              <Fig title="8 camera × 4 ảnh của mẫu" note="số dưới ảnh: frame, độ lệch so với mốc" size="fill">
                <SampleImages clip={clip} s={s} onSeek={ctx.onSeek} />
              </Fig>
              <Fig title="Các khoá của mẫu (giống load_physical_aiavdataset)" size="wide">
                <KeysTable s={s} />
              </Fig>
            </>
          )}
        </OnSample>
      </div>
    );
  }
  if (view === "coc_trace") {
    if (!ctx.run) return <p className="muted">Clip này chưa có lần chạy VLM nào (scripts/run_coc_pipeline.py).</p>;
    return (
      <>
        <div className="figs">
          <Fig title={`CoC trace của clip trong lần chạy ${ctx.run}`} note="mỗi keyframe đã gán nhãn có một CoC trace; bấm một dòng để xem bên dưới" size="wide">
            {ctx.labels ? <LabelsTable items={ctx.labels.items} kf={ctx.kf} onPick={ctx.onKf} /> : <Loading />}
          </Fig>
        </div>
        <OnKeyframe ctx={ctx}>
          {(d) => (
            <div className="figs">
              <Fig title="CoC trace tại keyframe (cot_<t>.yaml)" size="wide">
                <CocCard detail={d} />
              </Fig>
            </div>
          )}
        </OnKeyframe>
      </>
    );
  }
  if (view === "sample_c") {
    if (!ctx.run) return <p className="muted">Clip này chưa có lần chạy VLM nào (scripts/run_coc_pipeline.py).</p>;
    return (
      <>
        <RebuildBar run={ctx.run} labels={ctx.labels} onDone={ctx.refresh} />
        <div className="figs">
          <Fig title={`Mẫu C của clip trong lần chạy ${ctx.run}`} note="mỗi CoC trace cho một mẫu; bấm một dòng để xem mẫu đó bên dưới" size="wide">
            {ctx.labels ? <LabelsTable items={ctx.labels.items} kf={ctx.kf} onPick={ctx.onKf} /> : <Loading />}
          </Fig>
          {ctx.sampleCError && ctx.sampleCStale ? (
            <p className="pending">Keyframe này chưa có mẫu C ({ctx.sampleCError}).</p>
          ) : ctx.sampleC ? (
            <div className={`figs kfbody${ctx.sampleCStale ? " stale" : ""}`} inert={ctx.sampleCStale}>
              <Fig title="Quỹ đạo" note={`keyframe ${(ctx.sampleC.t_us / 1e6).toFixed(2)} s; xanh dương: 1.5 s trước, xanh lá: 6.4 s sau`} ar={AR.square} maxW={360}>
                <TrajPlot s={ctx.sampleC} />
              </Fig>
              <Fig title="Lý do và kết quả duyệt" size="fill">
                <SampleCCard s={ctx.sampleC} />
              </Fig>
              <ActionFigs s={ctx.sampleC} ctx={ctx} />
            </div>
          ) : (
            <Loading />
          )}
        </div>
      </>
    );
  }
  return <p className="muted">Hình của node này đang làm.</p>;
}

export function StepVisual({ view, ctx }: { view: string | null; ctx: Ctx }) {
  const { clip, t, tl } = ctx;
  const sec = (k: string) => ctx.fields?.sections[k];
  switch (view) {
    case "sensors":
      if (!ctx.sensors) return <Loading />;
      return (
        <div className="figs">
          <Fig title="Mỗi cảm biến có tần số riêng; trục chung lấy frame camera sớm nhất làm 0 s" note={SENSOR_LEGEND} ar={AR.sensors}>
            <SensorChart sensors={ctx.sensors} t={t} />
          </Fig>
          <Fig title="Output: meta.json" size="fill">
            <FieldsView fields={ctx.fields} keys={["meta"]} />
          </Fig>
        </div>
      );
    case "cameras":
      if (!ctx.cameras) return <Loading />;
      return (
        <div className="figs">
          <Fig title="Output: với một thời điểm, chỉ mục cho biết frame nào của từng camera" note="kéo con trỏ ở dải thời gian để đổi thời điểm" ar={AR.camgrid}>
            <CameraGrid clip={clip} cameras={ctx.cameras} t={t} />
          </Fig>
          <Fig title={ATTR} size="fill">
            <FieldsView fields={ctx.fields} keys={["frames"]} />
          </Fig>
        </div>
      );
    case "lidar":
      return (
        <div className="figs">
          <Fig title="Calibration đặt điểm LiDAR vào hệ toạ độ xe" note="x hướng mũi xe, y sang trái; cùng thông số dùng để chiếu xe trong ảnh xuống mặt đường" ar={AR.lidar} maxW={520}>
            <LidarView clip={clip} t={t} />
          </Fig>
          <Fig title={ATTR} size="fill">
            <FieldsView fields={ctx.fields} keys={["calibration", "lidar"]} />
          </Fig>
        </div>
      );
    case "trajectory": {
      if (!ctx.nav || !tl || !ctx.sensors) return <Loading />;
      const nav = sec("nav");
      const ego = sec("egomotion");
      return (
        <div className="figs">
          {ctx.nav.available && (
            <Fig title="Input: NAV thô (lat/lon, cả file)" note="đoạn đậm: lúc camera ghi" ar={AR.square} maxW={420}>
              <PathPlot xs={ctx.nav.east} ys={ctx.nav.north} ts={ctx.nav.t} t={t} span={ctx.sensors.camera_span} />
            </Fig>
          )}
          <Fig title="Input: dòng NAV tại con trỏ" note={nav ? `${nav.rows.length} cột; tô vàng: ${NAV_USED.length} cột prep đọc` : undefined} size="fill">
            {nav ? <FieldTable sec={nav} mark={NAV_USED} /> : <Loading />}
          </Fig>
          <Fig title="Output: egomotion trên trục của clip" note="mét, gốc tại vị trí đầu" ar={AR.square} maxW={420}>
            <PathPlot xs={tl.ego.x} ys={tl.ego.y} ts={tl.ego.t} t={t} />
          </Fig>
          <Fig title="Output: dòng egomotion tại con trỏ" note="dòng nghiêng: tính thêm, không có trong file" size="fill">
            {ego ? <FieldTable sec={ego} /> : <Loading />}
          </Fig>
          <Fig title="Hướng xe so với đầu clip" note="độ, quay trái là dương" size="wide">
            <SeriesPlot ts={tl.ego.t} vs={tl.ego.heading_deg} t={t} onSeek={ctx.onSeek} unit="độ" />
          </Fig>
        </div>
      );
    }
    case "quality":
      if (!tl || !ctx.cameras) return <Loading />;
      return (
        <div className="figs">
          <Fig title="Output: các đoạn lỗi" note="đỏ: mất frame / định vị kém / tốc độ lệch; mẫu lái và keyframe chạm đoạn lỗi sẽ bị loại" ar={AR.quality}>
            <QualityChart tl={tl} cameras={Object.keys(ctx.cameras.frame_t)} t={t} onSeek={ctx.onSeek} />
          </Fig>
          <Fig title={ATTR} size="fill">
            <FieldsView fields={ctx.fields} keys={["quality"]} />
          </Fig>
        </div>
      );
    case "tracker": {
      if (!tl || !ctx.tracks) return <Loading />;
      if (!ctx.tracks.available) return <p className="muted">Clip này chưa chạy tracker (scripts/run_cut_in.py).</p>;
      const hot = cutInIds(tl);
      return (
        <div className="figs">
          <Fig title="Input: ảnh CAM_P_F; output: box từng xe" note="số sau tên là khoảng cách ngang tới tâm làn ego (+ trái, − phải)" ar={AR.frame}>
            <FrameView clip={clip} frameT={tl.frame_t} t={t} tracks={ctx.tracks.tracks} hot={hot} />
          </Fig>
          <Fig title="Output: các xe ở frame này (tracks.csv)" note={hot.size ? "dòng xanh: xe bị gắn tag cut-in" : undefined} size="fill">
            <CarsTable tl={tl} tracks={ctx.tracks} t={t} />
            <p className="fill-sub">
              <b>Output: tag cut-in (tags.jsonl)</b> bấm một dòng để tới lúc bắt đầu
            </p>
            <TagsTable tl={tl} onSeek={ctx.onSeek} />
          </Fig>
          <Fig
            title="Output: khoảng cách ngang từng xe theo thời gian"
            note={hot.size ? "đường xanh đậm: xe bị gắn tag cut-in; dải vàng: làn ego theo vạch sơn" : "dải vàng: làn ego theo vạch sơn; không xe nào đi vào dải này nên không có tag cut-in"}
            size="wide"
          >
            <LateralPlot tracks={ctx.tracks} t={t} onSeek={ctx.onSeek} hot={hot} t1={tl.frame_t[tl.frame_t.length - 1]} />
          </Fig>
        </div>
      );
    }
    case "meta_action": {
      if (!tl) return <Loading />;
      const long = tl.meta_action.filter((m) => m.tag.startsWith("ego.long."));
      const lat = tl.meta_action.filter((m) => m.tag.startsWith("ego.lat."));
      return (
        <div className="figs">
          <Fig title="Input: tốc độ → output: đoạn hành vi dọc" note="cắt đoạn khi gia tốc vượt ±0.1 hoặc ±1.25 m/s²" size="wide">
            <SeriesPlot ts={tl.speed.t} vs={tl.speed.v} t={t} onSeek={ctx.onSeek} unit="m/s" lanes={[{ label: "hành vi dọc", bands: metaBands(long) }]} />
          </Fig>
          <Fig title="Input: hướng xe → output: đoạn hành vi ngang" note="cắt đoạn khi tốc độ đổi hướng vượt ngưỡng" size="wide">
            <SeriesPlot ts={tl.ego.t} vs={tl.ego.heading_deg} t={t} onSeek={ctx.onSeek} unit="độ" lanes={[{ label: "hành vi ngang", bands: metaBands(lat) }]} />
          </Fig>
          <Fig title="Output: các đoạn" note="dòng xanh: đoạn chứa con trỏ; bấm một dòng để tới đầu đoạn" size="wide">
            <SegmentsTable tl={tl} t={t} onSeek={ctx.onSeek} />
          </Fig>
        </div>
      );
    }
    case "keyframes": {
      if (!tl) return <Loading />;
      const long = tl.meta_action.filter((m) => m.tag.startsWith("ego.long."));
      const lat = tl.meta_action.filter((m) => m.tag.startsWith("ego.lat."));
      const cut = tl.cut_in.map((c) => ({ start_s: c.start_s, end_s: c.end_s, label: `cut-in xe ${c.track_id ?? ""}`, color: "#2756c0" }));
      const marks: Mark[] = tl.keyframes.map((k) => {
        const s = k.t_us / 1e6;
        const from = k.clamped_from_us === null ? "" : ` (dời từ ${(k.clamped_from_us / 1e6).toFixed(2)})`;
        return { t: s, ok: k.status === "ok", label: k.status === "ok" ? `${s.toFixed(2)}${from}` : undefined, title: `${s.toFixed(2)} s${from}: ${statusName(k.status)}` };
      });
      return (
        <div className="figs">
          <Fig
            title="Input: đầu mỗi đoạn và mỗi cut-in → output: keyframe"
            note={`vạch xanh: dùng; vạch đứt: bị loại; phần mờ: ngoài vùng hợp lệ ${tl.window[0].toFixed(1)}–${tl.window[1].toFixed(1)} s (cần 2 s trước, 6 s sau)`}
            size="wide"
          >
            <SeriesPlot
              ts={tl.speed.t}
              t={t}
              onSeek={ctx.onSeek}
              window={tl.window}
              marks={marks}
              lanes={[
                { label: "hành vi dọc", bands: metaBands(long) },
                { label: "hành vi ngang", bands: metaBands(lat) },
                { label: "cut-in", bands: cut },
              ]}
            />
          </Fig>
          <Fig title={`Output: các mốc (${tl.keyframes_source === "run" ? "keyframes.json của lần chạy" : "tính lại, chưa có lần chạy"})`} note="bấm một dòng để đưa con trỏ tới mốc" size="wide">
            <KeyframesTable tl={tl} onSeek={ctx.onSeek} />
          </Fig>
        </div>
      );
    }
    case "valid_t0":
      if (!ctx.t0s || !tl) return <Loading />;
      return (
        <div className="figs">
          <Fig title="Input: t0 cách nhau 0.1 s; output: t0 hợp lệ hoặc lý do bị loại" note={`${t0Counts(ctx.t0s)}. Bỏ t0 khi (1) cửa sổ quỹ đạo ra ngoài egomotion (${span(ctx.t0s.ego_span_s)}), (2) cửa sổ ảnh ra ngoài lúc camera ghi (${span(ctx.t0s.camera_span_s)}), hoặc (3) một cửa sổ chạm đoạn lỗi. Cửa sổ làm t0 bị loại tô đỏ; kéo con trỏ để xem từng t0`} size="wide">
            <T0Strip r={ctx.t0s} tl={tl} t={t} onSeek={ctx.onSeek} />
          </Fig>
        </div>
      );
    case "sample_times":
      return (
        <OnSample ctx={ctx}>
          {(s) => (
            <div className="figs">
              <Fig title="Output: 80 mốc quỹ đạo và 4 mốc ảnh quanh t0" note={`${t0Note(s)}; hàng trên cùng: các dòng egomotion thật (~100 dòng/giây)`} size="wide">
                <TimeTicks from={s.t0_us / 1e6 - 1.7} to={s.t0_us / 1e6 + 6.6} t0={s.t0_us / 1e6} rows={sampleRows(s)} />
              </Fig>
            </div>
          )}
        </OnSample>
      );
    case "interp":
      return (
        <OnSample ctx={ctx}>
          {(s) => (
            <div className="figs">
              <Fig title="Phóng to 0.7 s quanh t0: mốc 0.1 s rơi giữa các dòng egomotion" note="vì vậy vị trí được nội suy bằng spline, hướng bằng slerp" size="wide">
                <TimeTicks from={s.t0_us / 1e6 - 0.45} to={s.t0_us / 1e6 + 0.25} t0={s.t0_us / 1e6} rows={sampleRows(s)} />
              </Fig>
              <Fig title="Cả cửa sổ 8 s" note={t0Note(s)} size="wide">
                <TimeTicks from={s.t0_us / 1e6 - 1.7} to={s.t0_us / 1e6 + 6.6} t0={s.t0_us / 1e6} rows={sampleRows(s)} />
              </Fig>
            </div>
          )}
        </OnSample>
      );
    case "traj_b":
      return (
        <OnSample ctx={ctx}>
          {(s) => (
            <div className="figs">
              {tl && (
                <Fig title="Input: vị trí ENU (bắc ↑)" note="đoạn đậm: cửa sổ quỹ đạo của t0" ar={AR.square} maxW={400}>
                  <PathPlot xs={tl.ego.x} ys={tl.ego.y} ts={tl.ego.t} t={s.t0_us / 1e6} span={[s.t0_us / 1e6 - 1.5, s.t0_us / 1e6 + 6.4]} />
                </Fig>
              )}
              <Fig title="Output: hệ xe lúc t0 (mũi xe ↑)" note={t0Note(s)} ar={AR.square} maxW={400}>
                <TrajPlot s={s} />
              </Fig>
              <Fig title="Output: vài mốc của quỹ đạo" note="dòng xanh: t0, gốc (0, 0)" size="fill">
                <PoseTable s={s} />
              </Fig>
            </div>
          )}
        </OnSample>
      );
    case "sample_b_images":
      return (
        <OnSample ctx={ctx}>
          {(s) => (
            <div className="figs">
              <Fig
                title="Output: 8 camera × 4 ảnh, mỗi ảnh là frame mới nhất không sau mốc"
                note={`${t0Note(s)}; số dưới ảnh: frame và độ lệch so với mốc (đỏ khi lệch hơn 1 frame); camera_tmin ${(s.camera_tmin / 1e6).toFixed(3)} s, ego_t0_relative ${s.ego_t0_relative.toFixed(3)} s`}
                size="wide"
              >
                <SampleImages clip={clip} s={s} onSeek={ctx.onSeek} />
              </Fig>
            </div>
          )}
        </OnSample>
      );
    case "sample_keys":
      return (
        <OnSample ctx={ctx}>
          {(s) => (
            <div className="figs">
              <Fig title="Output: một mẫu B, cùng khoá với load_physical_aiavdataset của Alpamayo 2" note={`${t0Note(s)}; image_frames đọc từ JPG lúc tạo mẫu nên không hiện giá trị`} size="wide">
                <KeysTable s={s} />
              </Fig>
            </div>
          )}
        </OnSample>
      );
    case "window16":
      return (
        <OnKeyframe ctx={ctx}>
          {(d, tl) => (
            <div className="figs">
              <Fig title="Output: 16 ảnh VLM thấy, 2 ảnh mỗi giây" note="dưới mỗi ảnh: meta-action và tốc độ dọc mà prompt ghi cho ảnh đó; viền vàng: keyframe; viền xanh: ảnh tại con trỏ" size="wide">
                <Window16 clip={clip} frames={d.label?.frames ?? []} kf={d.t_us} t={t} tl={tl} onSeek={ctx.onSeek} lateral={Boolean(d.label?.extra.feed_lateral_meta_action)} prompt={d.label?.prompt} />
              </Fig>
              <Fig title="Output: 8 tin nhắn gửi VLM" note="bấm một dòng để xem nguyên văn; tin nhắn ảnh chỉ ghi tên file" size="wide">
                {d.label ? <PromptView prompt={d.label.prompt} /> : <p className="muted">Keyframe này chưa có nhãn.</p>}
              </Fig>
            </div>
          )}
        </OnKeyframe>
      );
    case "coc":
      return (
        <OnKeyframe ctx={ctx}>
          {(d, tl) => (
            <div className="figs">
              <Fig title="Ảnh CAM_P_F tại con trỏ" note="bấm Xem lại 8 s ở bước Người duyệt để phát cả cửa sổ" ar={AR.frame} maxW={760}>
                <FrameView clip={clip} frameT={tl.frame_t} t={t} />
              </Fig>
              <Fig title="Output: câu CoC (cot_<t>.yaml)" size="fill">
                <CocCard detail={d} />
                {d.label && (
                  <>
                    <p className="fill-sub">
                      <b>Input: 8 tin nhắn VLM đọc</b> bấm một dòng để xem nguyên văn
                    </p>
                    <PromptView prompt={d.label.prompt} />
                  </>
                )}
              </Fig>
              <Fig title="Input: 16 ảnh đã gửi" note="bấm ảnh để dời con trỏ" size="wide">
                <Window16 clip={clip} frames={d.label?.frames ?? []} kf={d.t_us} t={t} tl={tl} onSeek={ctx.onSeek} compact />
              </Fig>
            </div>
          )}
        </OnKeyframe>
      );
    case "validation":
      return (
        <OnKeyframe ctx={ctx}>
          {(d) => (
            <div className="figs">
              <Fig title="Output: 3 lượt VLM tự chấm câu CoC" note={`câu: "${d.label?.coc ?? ""}"`} size="wide">
                <StagesView clip={clip} detail={d} onSeek={ctx.onSeek} />
              </Fig>
            </div>
          )}
        </OnKeyframe>
      );
    case "review":
      return (
        <OnKeyframe ctx={ctx}>
          {(d, tl) => {
            const labeled = (ctx.kfs ?? []).filter((k) => k.has_label);
            const i = labeled.findIndex((k) => k.t_us === d.t_us);
            const lo = Math.max(0, d.t_us / 1e6 - 2);
            const low = minScore(d);
            return (
              <div className="figs">
                <Fig title="Ảnh CAM_P_F và box của tracker" note="số sau tên là lệch ngang so với tâm làn ego (+ trái, − phải)" ar={AR.frame} maxW={760}>
                  <FrameView clip={clip} frameT={tl.frame_t} t={t} tracks={ctx.tracks?.tracks ?? []} hot={cutInIds(tl)} />
                  <div className="replay">
                    <button onClick={() => ctx.play(lo, d.t_us / 1e6 + 6)}>Xem lại 8 s</button>
                    <span className="muted small">
                      từ {lo.toFixed(1)} tới {(d.t_us / 1e6 + 6).toFixed(1)} s, đúng cửa sổ VLM xem; phím cách: phát / dừng
                    </span>
                  </div>
                </Fig>
                <Fig title={`Duyệt keyframe ${(d.t_us / 1e6).toFixed(2)} s`} size="fill">
                  {d.label ? (
                    <>
                      <blockquote className="coc-q">{d.label.coc}</blockquote>
                      <StructuredView s={d.label.structured} />
                      <ul className="stagesum">
                        {STAGES.map((st) => {
                          const r = d.validation[st.no];
                          return (
                            <li key={st.no} title={String(r?.evaluation?.explanation ?? "")}>
                              <span>{st.name}</span>
                              {r?.ok && r.evaluation ? <Scores ev={r.evaluation} /> : <span className="muted small">chưa chạy</span>}
                            </li>
                          );
                        })}
                      </ul>
                      {low !== null && <p className="muted small">Điểm thấp nhất {low.toFixed(2)}. Điểm do chính VLM chấm, không thay được mắt người.</p>}
                      {ctx.run && <ReviewForm key={`${ctx.run}.${d.t_us}`} run={ctx.run} clip={clip} detail={d} onSaved={ctx.onSaved} hasNext={i >= 0 && i + 1 < labeled.length} active={!ctx.detailStale} />}
                    </>
                  ) : (
                    <p className="muted">Keyframe này chưa có nhãn.</p>
                  )}
                </Fig>
                <Fig title="16 ảnh VLM đã thấy" note="bấm ảnh để dời con trỏ" size="wide">
                  <Window16 clip={clip} frames={d.label?.frames ?? []} kf={d.t_us} t={t} tl={tl} onSeek={ctx.onSeek} compact />
                </Fig>
              </div>
            );
          }}
        </OnKeyframe>
      );
    case "labels":
      if (!ctx.run) return <p className="muted">Clip này chưa có lần chạy VLM nào.</p>;
      return (
        <div className="figs">
          <Fig title="Output: CoC trace của clip và kết quả người duyệt" note="cột người duyệt quyết định câu nào dùng để train; L1–L3: điểm tự kiểm thấp nhất mỗi lượt, chỉ để tham khảo; bấm một dòng để chọn keyframe cho bước 2–3" size="wide">
            {ctx.labels ? <LabelsTable items={ctx.labels.items} kf={ctx.kf} onPick={ctx.onKf} /> : <Loading />}
          </Fig>
        </div>
      );
    case "sample_kf":
      if (!ctx.run) return <p className="muted">Clip này chưa có lần chạy VLM nào.</p>;
      return (
        <>
          {ctx.kfs && <KfPicker items={ctx.kfs} kf={ctx.kf} onPick={ctx.onKf} />}
          {!ctx.sampleKf ? (
            <Loading />
          ) : !ctx.sampleKf.valid ? (
            <p className="pending">
              Keyframe {(ctx.sampleKf.t0_us / 1e6).toFixed(2)} s không cho mẫu lái: <b>{reasonName(ctx.sampleKf.kind, ctx.sampleKf.camera)}</b>.
            </p>
          ) : (
            <div className="figs">
              <Fig title="Output: quỹ đạo đã đi và sẽ đi" note={`t0 = keyframe ${(ctx.sampleKf.t0_us / 1e6).toFixed(2)} s; xanh dương: 16 điểm quá khứ (quan sát), xanh lá: 64 điểm tương lai (hành động)`} ar={AR.square} maxW={420}>
                <TrajPlot s={ctx.sampleKf} />
              </Fig>
              <Fig title="Output: 8 camera × 4 ảnh (quan sát)" note="mẫu chỉ ghi chỉ số frame và đường dẫn JPG, không chép ảnh" size="fill">
                <SampleImages clip={clip} s={ctx.sampleKf} onSeek={ctx.onSeek} />
              </Fig>
            </div>
          )}
        </>
      );
    case "sample_c":
      return (
        <OnSampleC ctx={ctx}>
          {(s) => (
            <div className="figs">
              <Fig title="Output: phần lý do của mẫu C" note="cot là câu của VLM, không bị thay; kết quả duyệt nằm ở human_review" size="fill">
                <SampleCCard s={s} />
              </Fig>
              <Fig title="Input: quỹ đạo của mẫu B" note="action tính từ quỹ đạo này" ar={AR.square} maxW={360}>
                <TrajPlot s={s} />
              </Fig>
              <ActionFigs s={s} ctx={ctx} />
              <Fig title="Output: các mảng trong .npz" size="wide">
                <ArraysTable s={s} />
              </Fig>
            </div>
          )}
        </OnSampleC>
      );
    case null:
      return null;
    default:
      return <p className="muted pending">Hình của bước này đang làm (lượt sau): xem tạm phần Input / Output ở trên.</p>;
  }
}

export const LANES: Record<string, ("speed" | "long" | "lat" | "cut" | "gap" | "kf")[]> = {
  meta_action: ["speed", "long", "lat"],
  keyframes: ["long", "lat", "cut", "kf"],
  tracker: ["cut"],
  quality: ["gap"],
  trajectory: ["speed"],
  valid_t0: ["gap"],
  window16: ["kf"],
  coc: ["kf"],
  validation: ["kf"],
  review: ["cut", "kf"],
  labels: ["kf"],
  sample_kf: ["kf"],
  sample_c: ["kf"],
};
