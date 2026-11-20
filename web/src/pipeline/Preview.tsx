// Contents of the quick-view cards: an input / output of a step at the cursor, or the detailed method
// behind "Làm gì". Refs are the keys of PREVIEWS in server/graph.py.
import type { ReactNode } from "react";
import type { FieldSection, How, Io } from "../api";
import { CameraGrid, FrameView } from "../views/Cameras";
import { FieldTable } from "../views/FieldsView";
import { LidarView } from "../views/LidarView";
import { PathPlot } from "../views/Plots";
import { CarsTable, KeyframesTable, SegmentsTable, TagsTable, cutInIds } from "../views/Tables";
import { CocCard, PromptView, StagesView, VERDICT_VI, Window16 } from "../views/Label";
import { KeysTable, SampleImages, T0Strip, TrajPlot } from "../views/SampleB";
import { ArraysTable, LabelsTable, SampleCCard } from "../views/SampleC";
import { NAV_USED, type Ctx } from "./Visuals";

const Wait = () => <p className="muted small">Đang tải...</p>;

/** Field-table sections each ref shows (from GET /fields). */
const SECTIONS: Record<string, string> = {
  frames: "frames",
  cameras: "frames",
  front: "frames",
  calibration: "calibration",
  meta: "meta",
  nav: "nav",
  vehicle_info: "vehicle_info",
  egomotion: "egomotion",
  quality: "quality",
  lidar: "lidar",
};

/** File the card shows, for the line under the title. */
export function previewFile(ref: string, ctx: Ctx): string | null {
  const k = SECTIONS[ref];
  if (k) return ctx.fields?.sections[k]?.title ?? null;
  const kf = ctx.detail ? `${(ctx.detail.t_us / 1e6).toFixed(2)} s` : "";
  return (
    {
      tags: "outputs/cut_in/<clip>/tags.jsonl, do CutInTagger tạo ở A → C bước 0,",
      tracks: "outputs/cut_in/<clip>/tracks.csv, do CutInTagger tạo ở A → C bước 0,",
      meta_action: "meta-action (tính từ egomotion)",
      keyframes: "keyframes.json",
      prompt: `prompt trong cot_<t>.yaml, keyframe ${kf}`,
      coc: `cot_<t>.yaml, keyframe ${kf}`,
      validation: `coc_eval_stage1..3.json, keyframe ${kf}`,
      review: `review.yaml của lần chạy ${ctx.run ?? ""}`,
      t0s: "t0 ứng viên của clip (mỗi 0.1 s)",
      sample_b: `mẫu B tại t0 ${ctx.sampleB ? (ctx.sampleB.t0_us / 1e6).toFixed(1) : ""} s`,
      sample_images: `ảnh của mẫu B tại t0 ${ctx.sampleB ? (ctx.sampleB.t0_us / 1e6).toFixed(1) : ""} s`,
      labels: `nhãn của clip trong lần chạy ${ctx.run ?? ""}`,
      sample_kf: `mẫu B tại t0 = keyframe ${ctx.kf !== null ? (ctx.kf / 1e6).toFixed(2) : ""} s`,
      sample_c: ctx.sampleC ? `samples/${ctx.sampleC.files.npz} + .json` : "samples/<t>.npz + .json",
    }[ref] ?? null
  );
}

export function IoPreview({ io, ctx }: { io: Io; ctx: Ctx }) {
  const { clip, t, tl } = ctx;
  const ref = io.ref ?? "";
  const k = SECTIONS[ref];
  let sec: FieldSection | undefined = k ? ctx.fields?.sections[k] : undefined;
  if (ref === "front" && sec) sec = { ...sec, rows: sec.rows.filter((r) => r.name === "CAM_P_F") };

  let picture: ReactNode = null;
  switch (ref) {
    case "cameras":
      picture = ctx.cameras ? <CameraGrid clip={clip} cameras={ctx.cameras} t={t} /> : <Wait />;
      break;
    case "front":
      picture = tl ? <FrameView clip={clip} frameT={tl.frame_t} t={t} /> : <Wait />;
      break;
    case "lidar":
      picture = <LidarView clip={clip} t={t} />;
      break;
    case "egomotion":
      picture = tl ? (
        <div className="pop-sq">
          <PathPlot xs={tl.ego.x} ys={tl.ego.y} ts={tl.ego.t} t={t} />
        </div>
      ) : (
        <Wait />
      );
      break;
    case "tracks":
      picture =
        tl && ctx.tracks?.available ? (
          <>
            <FrameView clip={clip} frameT={tl.frame_t} t={t} tracks={ctx.tracks.tracks} hot={cutInIds(tl)} />
            <CarsTable tl={tl} tracks={ctx.tracks} t={t} />
          </>
        ) : (
          <p className="muted small">Clip này chưa chạy tracker.</p>
        );
      break;
    case "tags":
      picture = tl ? <TagsTable tl={tl} onSeek={ctx.onSeek} /> : <Wait />;
      break;
    case "meta_action":
      picture = tl ? <SegmentsTable tl={tl} t={t} onSeek={ctx.onSeek} /> : <Wait />;
      break;
    case "keyframes":
      picture = tl ? <KeyframesTable tl={tl} onSeek={ctx.onSeek} /> : <Wait />;
      break;
    case "prompt":
    case "coc":
    case "validation":
      picture = !ctx.detail?.label || !tl ? (
        <p className="muted small">Chưa chọn keyframe có nhãn (chọn ở bước 3–6 của Quy trình A → C).</p>
      ) : ref === "prompt" ? (
        <>
          <Window16 clip={clip} frames={ctx.detail.label.frames} kf={ctx.detail.t_us} t={t} tl={tl} onSeek={ctx.onSeek} compact />
          <PromptView prompt={ctx.detail.label.prompt} />
        </>
      ) : ref === "coc" ? (
        <CocCard detail={ctx.detail} />
      ) : (
        <StagesView clip={clip} detail={ctx.detail} onSeek={ctx.onSeek} />
      );
      break;
    case "t0s":
      picture = ctx.t0s && tl ? <T0Strip r={ctx.t0s} tl={tl} t={t} onSeek={ctx.onSeek} /> : <Wait />;
      break;
    case "sample_b":
    case "sample_images":
      picture = !ctx.sampleB ? (
        <Wait />
      ) : !ctx.sampleB.valid ? (
        <p className="muted small">t0 tại con trỏ không cho mẫu: {ctx.sampleB.reason}</p>
      ) : ref === "sample_b" ? (
        <>
          <div className="pop-sq">
            <TrajPlot s={ctx.sampleB} />
          </div>
          <KeysTable s={ctx.sampleB} />
        </>
      ) : (
        <SampleImages clip={clip} s={ctx.sampleB} onSeek={ctx.onSeek} />
      );
      break;
    case "labels":
      picture = !ctx.run ? (
        <p className="muted small">Chưa có lần chạy VLM.</p>
      ) : ctx.labels ? (
        <LabelsTable items={ctx.labels.items} kf={ctx.kf} onPick={ctx.onKf} />
      ) : (
        <p className="muted small">Mở Quy trình B → C hoặc node C để tải bảng nhãn.</p>
      );
      break;
    case "sample_kf":
      picture = !ctx.sampleKf ? (
        <p className="muted small">Mở Quy trình B → C để tải mẫu tại keyframe.</p>
      ) : !ctx.sampleKf.valid ? (
        <p className="muted small">Keyframe không cho mẫu: {ctx.sampleKf.reason}</p>
      ) : (
        <>
          <div className="pop-sq">
            <TrajPlot s={ctx.sampleKf} />
          </div>
          <KeysTable s={ctx.sampleKf} />
        </>
      );
      break;
    case "sample_c":
      picture = ctx.sampleC ? (
        <>
          <SampleCCard s={ctx.sampleC} />
          <ArraysTable s={ctx.sampleC} />
        </>
      ) : (
        <p className="muted small">{ctx.sampleCError ? `Chưa có mẫu C: ${ctx.sampleCError}` : "Mở Quy trình B → C hoặc node C để tải mẫu C."}</p>
      );
      break;
    case "review": {
      const labeled = (ctx.kfs ?? []).filter((k) => k.has_label);
      picture = labeled.length ? (
        <table className="kftable cars">
          <thead>
            <tr>
              <th className="num">keyframe (s)</th>
              <th>kết quả duyệt</th>
            </tr>
          </thead>
          <tbody>
            {labeled.map((k) => (
              <tr key={k.t_us} className={`go${k.verdict === "wrong" ? " bad" : ""}`} onClick={() => ctx.onKf(k.t_us)}>
                <td className="num">{(k.t_us / 1e6).toFixed(2)}</td>
                <td>{k.verdict ? VERDICT_VI[k.verdict] : "chưa duyệt"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <p className="muted small">Chưa có nhãn nào để duyệt.</p>
      );
      break;
    }
  }
  return (
    <>
      {picture}
      {k && (sec ? <FieldTable sec={sec} mark={ref === "nav" ? NAV_USED : undefined} /> : <Wait />)}
      {!picture && !k && <p className="muted small">Mục này chưa có xem nhanh.</p>}
    </>
  );
}

/** `code` spans inside a sentence written with backticks. */
function Inline({ text }: { text: string }) {
  return (
    <>
      {text.split("`").map((part, i) => (i % 2 ? <code key={i}>{part}</code> : <span key={i}>{part}</span>))}
    </>
  );
}

export function HowCard({ does, how, onNote }: { does: string; how: How | null; onNote?: () => void }) {
  if (!how)
    return (
      <>
        <p>{does}</p>
        <p className="muted small">Chi tiết cách làm của bước này sẽ viết cùng hình của bước (task 4.a–4.c trong plan).</p>
      </>
    );
  return (
    <>
      <ol className="how-steps">
        {how.steps.map((s, i) => (
          <li key={i}>
            <Inline text={s} />
          </li>
        ))}
      </ol>
      {how.params.length > 0 && (
        <table className="kftable cars params">
          <thead>
            <tr>
              <th>Tham số</th>
              <th>Giá trị</th>
              <th>Nghĩa</th>
              <th>Lấy từ</th>
            </tr>
          </thead>
          <tbody>
            {how.params.map((p) => (
              <tr key={p.source + p.name}>
                <td>{p.name}</td>
                <td className="pv">{p.value ?? <span className="muted">không tìm thấy</span>}</td>
                <td>{p.desc}</td>
                <td className="muted">{p.from}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <div className="how-code">
        <span>Code (trong repo tagdrive):</span>
        {how.code.map((c) => (
          <code key={c}>{c}</code>
        ))}
      </div>
      {onNote && (
        <button className="link small" onClick={onNote}>
          Đọc thêm trong note vault
        </button>
      )}
    </>
  );
}
