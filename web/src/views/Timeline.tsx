// Shared timeline under every view: ego speed, meta-action segments, cut-in tags, CAM_P_F gaps and
// keyframes on one time axis with one cursor. Click or drag to move the cursor.
import { useRef } from "react";
import type { Timeline as TL } from "../api";
import { metaColor, metaName, statusName } from "../util";

const W = 1400; // ~1:1 on a laptop screen, so the strip stays low
const L = 92; // left label column
const ROW = { speed: [4, 34], long: [40, 53], lat: [57, 70], cut: [76, 86], gap: [92, 100], kf: [106, 122] } as const;
const H = 136;

export type Lane = keyof typeof ROW;

/** Where each lane comes from: shown as a tooltip, clicking the label opens that step. */
export type LaneSource = { title: string; open: () => void };

type Props = { tl: TL; t: number; onSeek: (t: number) => void; focus?: Lane[]; sources?: Partial<Record<Lane, LaneSource>> };

export function Timeline({ tl, t, onSeek, focus = [], sources = {} }: Props) {
  const ref = useRef<SVGSVGElement>(null);
  const t0 = Math.min(0, tl.frame_t[0] ?? 0);
  const t1 = Math.max(tl.duration_s, tl.frame_t[tl.frame_t.length - 1] ?? 0);
  const x = (s: number) => L + ((s - t0) / (t1 - t0)) * (W - L - 8);
  const vmax = Math.max(1, ...tl.speed.v) * 1.1;
  const ys = (v: number) => ROW.speed[1] - (v / vmax) * (ROW.speed[1] - ROW.speed[0]);
  const dim = (lane: Lane) => (focus.length && !focus.includes(lane) ? 0.35 : 1);

  const seek = (clientX: number) => {
    const r = ref.current!.getBoundingClientRect();
    const sx = ((clientX - r.left) / r.width) * W;
    onSeek(Math.min(t1, Math.max(t0, t0 + ((sx - L) / (W - L - 8)) * (t1 - t0))));
  };

  const ticks = [];
  for (let s = Math.ceil(t0); s <= t1; s += 1) ticks.push(s);
  const speedPath = tl.speed.t.map((s, i) => `${i ? "L" : "M"}${x(s).toFixed(1)},${ys(tl.speed.v[i]).toFixed(1)}`).join("");
  const label = (lane: Lane, y: number, text: string) => {
    const src = sources[lane];
    const txt = (
      <text className="tl-lab" x={4} y={y}>
        {text}
      </text>
    );
    if (!src) return txt;
    return (
      <g className="tl-link" onPointerDown={(e) => e.stopPropagation()} onClick={src.open}>
        <title>Tạo bởi {src.title}; bấm để mở bước này</title>
        <rect x={0} y={ROW[lane][0] - 2} width={L - 6} height={ROW[lane][1] - ROW[lane][0] + 4} rx={3} />
        {txt}
      </g>
    );
  };

  return (
    <svg
      ref={ref}
      className="timeline"
      viewBox={`0 0 ${W} ${H}`}
      role="slider"
      aria-label="Thời gian"
      aria-valuemin={t0}
      aria-valuemax={t1}
      aria-valuenow={t}
      onPointerDown={(e) => {
        (e.target as Element).setPointerCapture?.(e.pointerId);
        seek(e.clientX);
      }}
      onPointerMove={(e) => e.buttons === 1 && seek(e.clientX)}
    >
      <rect className="tl-window" x={x(tl.window[0])} y={0} width={Math.max(0, x(tl.window[1]) - x(tl.window[0]))} height={ROW.kf[1]}>
        <title>
          Vùng keyframe hợp lệ {tl.window[0].toFixed(1)}–{tl.window[1].toFixed(1)} s (đủ 2 s trước, 6 s sau)
        </title>
      </rect>
      {ticks.map((s) => (
        <g key={s}>
          <line className="tl-grid" x1={x(s)} x2={x(s)} y1={0} y2={ROW.kf[1]} />
          <text className="tl-tick" x={x(s)} y={H - 2}>
            {s}
          </text>
        </g>
      ))}
      <g opacity={dim("speed")}>
        {label("speed", 16, "tốc độ")}
        <text className="tl-sub" x={4} y={29} pointerEvents="none">
          0–{vmax.toFixed(0)} m/s
        </text>
        <path className="tl-speed" d={speedPath} />
      </g>
      {(["long", "lat"] as const).map((ch) => (
        <g key={ch} opacity={dim(ch)}>
          {label(ch, ROW[ch][1] - 4, ch === "long" ? "hành vi dọc" : "hành vi ngang")}
          {tl.meta_action
            .filter((m) => m.tag.startsWith(`ego.${ch}.`))
            .map((m) => (
              <g key={`${m.tag}${m.start_s}`}>
                <rect x={x(m.start_s)} y={ROW[ch][0]} width={Math.max(1, x(m.end_s) - x(m.start_s))} height={ROW[ch][1] - ROW[ch][0]} fill={metaColor(m.tag)} className="tl-seg">
                  <title>
                    {metaName(m.tag)} {m.start_s.toFixed(1)}–{m.end_s.toFixed(1)} s
                  </title>
                </rect>
                {x(m.end_s) - x(m.start_s) > 60 && (
                  <text className="tl-seglab" x={x(m.start_s) + 4} y={ROW[ch][1] - 4}>
                    {metaName(m.tag)}
                  </text>
                )}
              </g>
            ))}
        </g>
      ))}
      <g opacity={dim("cut")}>
        {label("cut", ROW.cut[1] - 1, "cut-in")}
        {tl.cut_in.length === 0 && (
          <text className="tl-none" x={L + 4} y={ROW.cut[1] - 2}>
            tracker không thấy cut-in
          </text>
        )}
        {tl.cut_in.map((c, i) => (
          <rect key={i} className="tl-cut" x={x(c.start_s)} y={ROW.cut[0]} width={x(c.end_s) - x(c.start_s)} height={ROW.cut[1] - ROW.cut[0]}>
            <title>
              cut-in xe {c.track_id} từ {c.side === "right" ? "phải" : "trái"} {c.start_s.toFixed(2)}–{c.end_s.toFixed(2)} s
            </title>
          </rect>
        ))}
      </g>
      <g opacity={dim("gap")}>
        {label("gap", ROW.gap[1] + 1, "mất frame")}
        {tl.quality
          .filter((q) => q.camera === tl.camera)
          .map((q, i) => (
            <rect key={i} className="tl-gap" x={x(q.start_s) - 1.5} y={ROW.gap[0]} width={Math.max(3, x(q.end_s) - x(q.start_s))} height={ROW.gap[1] - ROW.gap[0]}>
              <title>
                {tl.camera} mất frame {q.start_s.toFixed(2)} s
              </title>
            </rect>
          ))}
      </g>
      <g opacity={dim("kf")}>
        {label("kf", ROW.kf[1] - 3, "keyframe")}
        {tl.keyframes.map((k, i) => {
          const s = k.t_us / 1e6;
          const ok = k.status === "ok";
          return (
            <g key={i} className={ok ? "tl-kf" : "tl-kf off"}>
              <line x1={x(s)} x2={x(s)} y1={ROW.kf[0]} y2={ROW.kf[1]} />
              {ok && (
                <text x={x(s) + 3} y={ROW.kf[0] + 9}>
                  {s.toFixed(2)}
                </text>
              )}
              <title>
                {s.toFixed(2)} s: {statusName(k.status)}
              </title>
            </g>
          );
        })}
      </g>
      <line className="tl-cursor" x1={x(t)} x2={x(t)} y1={0} y2={ROW.kf[1]} />
      <text className="tl-now" x={Math.min(W - 40, x(t) + 4)} y={10}>
        {t.toFixed(2)} s
      </text>
    </svg>
  );
}
