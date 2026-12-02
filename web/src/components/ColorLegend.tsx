import type { ReactNode } from "react";

export interface LegendItem {
  label: string;
  color?: string;
  mark?: "dashed" | "outline" | "gradient";
}

export function LegendItems({ items }: { items: LegendItem[] }) {
  return items.map(({ label, color, mark }, index) => (
    <span className="color-legend-item" key={index}>
      {(color || mark === "gradient") && <span aria-hidden="true"
        className={`color-legend-mark${mark ? ` color-legend-${mark}` : ""}`} style={{ color }} />}
      {label}
    </span>
  ));
}

export function MediaCaption({ items, children }: { items: LegendItem[]; children?: ReactNode }) {
  return <figcaption className="color-legend">{children}<LegendItems items={items} /></figcaption>;
}
