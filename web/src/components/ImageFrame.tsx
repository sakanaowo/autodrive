import { useEffect, useState } from "react";
import { useT } from "../i18n";
import { createImageQueue } from "./image_queue";

const enqueueImage = createImageQueue();
type Props = { src: string; alt: string };

export default function ImageFrame({ src, alt }: Props) {
  return <QueuedImage key={src} src={src} alt={alt} />;
}

function QueuedImage({ src, alt }: Props) {
  const t = useT();
  const [image, setImage] = useState<{ url: string; loaded: boolean } | "error">();

  useEffect(() => {
    const controller = new AbortController();
    let url: string | undefined;
    const remove = enqueueImage(async () => {
      try {
        const response = await fetch(src, { signal: controller.signal });
        if (!response.ok) throw new Error(String(response.status));
        const blob = await response.blob();
        if (controller.signal.aborted) return;
        url = URL.createObjectURL(blob);
        setImage({ url, loaded: false });
      } catch {
        if (!controller.signal.aborted) setImage("error");
      }
    });
    return () => {
      remove();
      controller.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [src]);

  const state = image === "error" ? "error" : image?.loaded ? "ready" : "loading";
  return (
    <div className="image-frame" data-state={state}>
      {state === "loading" && <span className="visually-hidden">{t("image.loading", { image: alt })}</span>}
      {image && image !== "error" && (
        <img src={image.url} alt={alt} decoding="async" aria-hidden={!image.loaded}
          onLoad={() => setImage({ ...image, loaded: true })} onError={() => setImage("error")} />
      )}
      {state === "error" && (
        <div className="image-frame-error">
          <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.4" aria-hidden="true">
            <rect x="2.5" y="3.5" width="15" height="13" rx="2" />
            <path d="m5 13 3-4 2.5 3 2-2 2.5 3M4 2l12 16" />
          </svg>
          <span>{t("image.error")}</span>
        </div>
      )}
    </div>
  );
}
