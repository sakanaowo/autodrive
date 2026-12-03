import { useEffect, useRef, useState } from "react";
import { useT } from "../i18n";

interface Props {
  src: string;
  /** Cursor time (s). The pipeline videos start at the clip's first CAM_P_F frame, so video time = clip time. */
  cursorS: number;
  onTime: (t: number) => void;
}

/** Video that follows the shared cursor and moves it while playing or when its own scrubber is used. */
export default function SyncedVideo({ src, cursorS, onTime }: Props) {
  const t = useT();
  const ref = useRef<HTMLVideoElement>(null);
  const reported = useRef<number | null>(null); // last time this video sent to the cursor
  const target = useRef<number | null>(null); // last seek made to follow the cursor
  const [state, setState] = useState<"loading" | "ready" | "error">("loading");

  useEffect(() => { setState("loading"); reported.current = null; }, [src]);

  // Cursor -> video, unless the cursor value came from this video
  useEffect(() => {
    const v = ref.current;
    if (!v || state !== "ready" || cursorS === reported.current) return;
    if (Math.abs(v.currentTime - cursorS) > 0.02) {
      v.currentTime = Math.min(cursorS, v.duration || cursorS);
      target.current = v.currentTime;
    }
  }, [cursorS, state]);

  // Video -> cursor: every animation frame while playing, and after each seek
  useEffect(() => {
    const v = ref.current;
    if (!v) return;
    let raf = 0;
    const report = () => {
      reported.current = v.currentTime;
      onTime(v.currentTime);
    };
    const loop = () => { report(); raf = requestAnimationFrame(loop); };
    const onPlay = () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(loop); };
    const onStop = () => { cancelAnimationFrame(raf); report(); };
    // Seeks made to follow the cursor are not sent back to it
    const onSeeked = () => { if (v.paused && v.currentTime !== target.current) report(); };
    v.addEventListener("play", onPlay);
    v.addEventListener("pause", onStop);
    v.addEventListener("ended", onStop);
    v.addEventListener("seeked", onSeeked);
    return () => {
      cancelAnimationFrame(raf);
      v.removeEventListener("play", onPlay);
      v.removeEventListener("pause", onStop);
      v.removeEventListener("ended", onStop);
      v.removeEventListener("seeked", onSeeked);
    };
  }, [onTime, src]);

  return (
    <div className="syncedvideo">
      <video ref={ref} src={src} controls muted playsInline preload="auto"
        onLoadedData={() => setState("ready")} onError={() => setState("error")} />
      {state === "loading" && <div className="video-overlay">{t("data.video_loading")}</div>}
      {state === "error" && <div className="video-overlay error">{t("data.video_error")}</div>}
    </div>
  );
}
