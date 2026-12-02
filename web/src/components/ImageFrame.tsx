import { useEffect, useRef, useState } from "react";
import { useT } from "../i18n";
import { createImageQueue } from "./image_queue";

const enqueueImage = createImageQueue();
type Props = { src: string; alt: string };
type LoadedImage = Props & { url: string };

async function decodeImage(url: string, signal: AbortSignal) {
  const image = new Image();
  const cancel = () => image.removeAttribute("src");
  signal.addEventListener("abort", cancel, { once: true });
  try {
    image.src = url;
    await image.decode();
  } finally {
    signal.removeEventListener("abort", cancel);
  }
}

export default function ImageFrame({ src, alt }: Props) {
  const t = useT();
  const [image, setImage] = useState<LoadedImage>();
  const [failedSrc, setFailedSrc] = useState<string>();
  const [attempt, setAttempt] = useState(0);
  const displayed = useRef<LoadedImage>(undefined);
  const requestedAlt = useRef(alt);
  useEffect(() => { requestedAlt.current = alt; }, [alt]);

  useEffect(() => () => {
    if (displayed.current) URL.revokeObjectURL(displayed.current.url);
    displayed.current = undefined;
  }, []);

  // The displayed image owns its URL across requests. Each request owns its candidate until decoded.
  useEffect(() => {
    if (displayed.current?.src === src) return;
    let live = true;
    setFailedSrc(undefined);
    const cancel = enqueueImage(async (signal) => {
      let candidate: string | undefined;
      try {
        const response = await fetch(src, { signal });
        if (!response.ok) throw new Error(String(response.status));
        const blob = await response.blob();
        signal.throwIfAborted();
        candidate = URL.createObjectURL(blob);
        await decodeImage(candidate, signal);
        signal.throwIfAborted();
        if (!live) return;
        const previous = displayed.current;
        const next = { src, alt: requestedAlt.current, url: candidate };
        displayed.current = next;
        candidate = undefined;
        setImage(next);
        if (previous) URL.revokeObjectURL(previous.url);
      } catch {
        if (live) setFailedSrc(src);
      } finally {
        if (candidate) URL.revokeObjectURL(candidate);
      }
    });
    return () => {
      live = false;
      cancel();
    };
  }, [src, attempt]);

  const failed = failedSrc === src;
  const state = failed ? "error" : image ? "ready" : "loading";
  return (
    <div className="image-frame" data-state={state}>
      {state === "loading" && <span className="visually-hidden">{t("image.loading", { image: alt })}</span>}
      {image && <img src={image.url} alt={image.src === src ? alt : image.alt} aria-hidden={failed || undefined} />}
      {failed && (
        <div className="image-frame-error">
          <div className="image-frame-error-panel">
            <span className="image-frame-error-label" role="img" aria-label={t("image.error_for", { image: alt })}>
              <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.4" aria-hidden="true">
                <rect x="2.5" y="3.5" width="15" height="13" rx="2" />
                <path d="m5 13 3-4 2.5 3 2-2 2.5 3M4 2l12 16" />
              </svg>
              <span>{t("image.error")}</span>
            </span>
            <button className="image-frame-retry" type="button" aria-label={t("image.retry_for", { image: alt })}
              onClick={() => { setFailedSrc(undefined); setAttempt((previous) => previous + 1); }}>
              {t("image.retry")}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
