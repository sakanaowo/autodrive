// Floating card next to the item that opened it. Closes on Esc, the close button, or a click elsewhere;
// clicks on the shared timeline keep it open, so the card follows the cursor while scrubbing.
import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";

type Props = { anchor: DOMRect; title: ReactNode; sub?: ReactNode; onClose: () => void; children: ReactNode };

const GAP = 6;
const EDGE = 12;

export function Popover({ anchor, title, sub, onClose, children }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState({ left: anchor.left, top: anchor.bottom + GAP });

  // keep the card on screen: shift left if needed, open above the item when there is no room below
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const w = el.offsetWidth;
    const h = el.offsetHeight;
    const left = Math.max(EDGE, Math.min(anchor.left, window.innerWidth - w - EDGE));
    let top = anchor.bottom + GAP;
    if (top + h > window.innerHeight - EDGE) top = Math.max(EDGE, anchor.top - h - GAP);
    setPos({ left, top });
  }, [anchor]);

  useEffect(() => {
    const key = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    const down = (e: PointerEvent) => {
      const target = e.target as Element;
      if (ref.current?.contains(target) || target.closest?.(".tlbar, [data-pop-trigger]")) return;
      onClose();
    };
    window.addEventListener("keydown", key);
    window.addEventListener("pointerdown", down, true);
    return () => {
      window.removeEventListener("keydown", key);
      window.removeEventListener("pointerdown", down, true);
    };
  }, [onClose]);

  return (
    <div ref={ref} className="pop" role="dialog" style={{ left: pos.left, top: pos.top }}>
      <header>
        <div>
          <b>{title}</b>
          {sub && <span>{sub}</span>}
        </div>
        <button className="pop-x" onClick={onClose} aria-label="Đóng">
          ×
        </button>
      </header>
      <div className="pop-body">{children}</div>
    </div>
  );
}
