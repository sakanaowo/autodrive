// Small tables of the clip's outputs at / around the cursor, shared by the step pictures and the quick-view cards.
import type { Timeline as TL, Tracks } from "../api";
import { indexAt, metaName, statusName } from "../util";

export function cutInIds(tl: TL | null): Set<number> {
  return new Set((tl?.cut_in ?? []).map((c) => c.track_id).filter((x): x is number => x !== null));
}

const sec = (v: number | null) => (v === null ? "–" : v.toFixed(2));

/** tracks.csv: the cars the tracker sees on the CAM_P_F frame at t. */
export function CarsTable({ tl, tracks, t }: { tl: TL; tracks: Tracks; t: number }) {
  const idx = indexAt(tl.frame_t, t);
  const hot = cutInIds(tl);
  const rows = tracks.tracks.flatMap((tr) => {
    const k = tr.frame.indexOf(idx);
    return k < 0 ? [] : [{ tr, k }];
  });
  const lat = (v: number | null) => (v === null ? "–" : `${v > 0 ? "+" : ""}${v.toFixed(2)}`);
  return (
    <table className="kftable cars">
      <thead>
        <tr>
          <th>xe</th>
          <th>loại</th>
          <th className="num">trước (m)</th>
          <th className="num">ngang (m)</th>
          <th className="num">box x1, y1, x2, y2</th>
        </tr>
      </thead>
      <tbody>
        {rows.length === 0 && (
          <tr>
            <td colSpan={5} className="muted">
              frame {idx}: không có xe nào
            </td>
          </tr>
        )}
        {rows.map(({ tr, k }) => (
          <tr key={tr.id} className={hot.has(tr.id) ? "hot" : undefined}>
            <td>{tr.id}</td>
            <td>{tr.cls}</td>
            <td className="num">{tr.x_fwd[k] === null ? "–" : tr.x_fwd[k]!.toFixed(1)}</td>
            <td className="num">{lat(tr.y_lat[k])}</td>
            <td className="num">{tr.box[k].map((v) => Math.round(v)).join(", ")}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** tags.jsonl: the cut-in tags of the clip; a row moves the cursor to the tag start. */
export function TagsTable({ tl, onSeek }: { tl: TL; onSeek: (t: number) => void }) {
  return (
    <table className="kftable cars">
      <thead>
        <tr>
          <th>xe</th>
          <th>từ phía</th>
          <th className="num">bắt đầu (s)</th>
          <th className="num">chạm làn (s)</th>
          <th className="num">kết thúc (s)</th>
          <th className="num">tin cậy</th>
          <th>tagger</th>
        </tr>
      </thead>
      <tbody>
        {tl.cut_in.length === 0 && (
          <tr>
            <td colSpan={7} className="muted">
              không có tag cut-in nào
            </td>
          </tr>
        )}
        {tl.cut_in.map((c, i) => (
          <tr key={i} className="go" onClick={() => onSeek(c.start_s)}>
            <td>{c.track_id ?? "–"}</td>
            <td>{c.side === "right" ? "phải" : c.side === "left" ? "trái" : "–"}</td>
            <td className="num">{sec(c.start_s)}</td>
            <td className="num">{sec(c.enter_s)}</td>
            <td className="num">{sec(c.end_s)}</td>
            <td className="num">{c.confidence.toFixed(2)}</td>
            <td>{c.source}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** Meta-action segments of one channel ("long" / "lat"), or both; the row under the cursor is marked. */
export function SegmentsTable({ tl, t, onSeek, channel }: { tl: TL; t: number; onSeek: (t: number) => void; channel?: "long" | "lat" }) {
  const rows = tl.meta_action.filter((m) => !channel || m.tag.startsWith(`ego.${channel}.`));
  return (
    <table className="kftable cars">
      <thead>
        <tr>
          <th>đoạn</th>
          {!channel && <th>loại</th>}
          <th className="num">từ (s)</th>
          <th className="num">tới (s)</th>
          <th className="num">dài (s)</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((m) => (
          <tr key={m.tag + m.start_s} className={`go${m.start_s <= t && t < m.end_s ? " hot" : ""}`} onClick={() => onSeek(m.start_s)}>
            <td>{metaName(m.tag)}</td>
            {!channel && <td>{m.tag.startsWith("ego.long.") ? "dọc" : "ngang"}</td>}
            <td className="num">{m.start_s.toFixed(2)}</td>
            <td className="num">{m.end_s.toFixed(2)}</td>
            <td className="num">{(m.end_s - m.start_s).toFixed(2)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** keyframes.json: every candidate, where it comes from and whether it is used. */
export function KeyframesTable({ tl, onSeek }: { tl: TL; onSeek: (t: number) => void }) {
  return (
    <table className="kftable">
      <thead>
        <tr>
          <th className="num">t (s)</th>
          <th>Từ đâu</th>
          <th>Kết quả</th>
        </tr>
      </thead>
      <tbody>
        {tl.keyframes.map((k, i) => (
          <tr key={i} className={k.status === "ok" ? "ok" : "off"} onClick={() => onSeek(k.t_us / 1e6)}>
            <td className="num">
              {(k.t_us / 1e6).toFixed(2)}
              {k.clamped_from_us !== null && <span className="muted"> (gốc {(k.clamped_from_us / 1e6).toFixed(2)})</span>}
            </td>
            <td>{k.sources.map((s) => (s.kind === "cut_in" ? `cut-in xe ${s.track_id ?? ""}` : metaName(s.tag ?? ""))).join(", ")}</td>
            <td>{statusName(k.status)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
