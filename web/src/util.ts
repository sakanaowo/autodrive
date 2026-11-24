import { useEffect, useState } from "react";

/** Load data when deps change; stale responses are dropped. */
export function useFetch<T>(load: (() => Promise<T>) | null, deps: unknown[]): { data: T | null; error: string | null } {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!load) return;
    let alive = true;
    setError(null);
    load()
      .then((d) => alive && setData(d))
      .catch((e: Error) => alive && setError(e.message));
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return { data, error };
}

/** Index of the latest time <= t (0 when t is before the first). */
export function indexAt(times: number[], t: number): number {
  let lo = 0;
  let hi = times.length - 1;
  if (hi < 0 || t <= times[0]) return 0;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (times[mid] <= t) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

export const META_VI: Record<string, string> = {
  gentle_acceleration: "tăng tốc nhẹ",
  strong_acceleration: "tăng tốc mạnh",
  gentle_deceleration: "giảm tốc nhẹ",
  strong_deceleration: "giảm tốc mạnh",
  maintain_speed: "giữ tốc",
  stop: "dừng",
  reverse: "lùi",
  go_straight: "đi thẳng",
  steer_left: "đánh lái trái",
  steer_right: "đánh lái phải",
  sharp_steer_left: "đánh lái gắt trái",
  sharp_steer_right: "đánh lái gắt phải",
  reverse_left: "lùi trái",
  reverse_right: "lùi phải",
};

export const metaName = (tag: string) => {
  const k = tag.split(".").pop() ?? tag;
  return META_VI[k] ?? k.replace(/_/g, " ");
};

/** Fill colour of a meta-action segment: green speeding up, red slowing, blue / violet steering. */
export function metaColor(tag: string): string {
  const k = tag.split(".").pop() ?? "";
  if (k.includes("acceleration")) return k.startsWith("strong") ? "#2C8A57" : "#7DBF95";
  if (k.includes("deceleration")) return k.startsWith("strong") ? "#C4433A" : "#E39A92";
  if (k === "stop") return "#24282B";
  if (k.includes("left")) return k.startsWith("sharp") ? "#2756C0" : "#86A4E3";
  if (k.includes("right")) return k.startsWith("sharp") ? "#7A3FB0" : "#B99AD8";
  return "#C8CBC5";
}

export const STATUS_VI: Record<string, string> = {
  ok: "dùng",
  outside_window: "bị loại: ngoài cửa sổ",
};

export const statusName = (s: string) => STATUS_VI[s] ?? `bị loại: ${s.replace(/_/g, " ")}`;
