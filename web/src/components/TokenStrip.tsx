import { useT } from "../i18n";
import { useReportFormatting } from "../panel/reportFormatting";
import { MediaCaption, type LegendItem } from "./ColorLegend";

interface CellProps {
  title: string;
  tokens: number[];
  /** Number of bins: the cell color runs over 0..bins-1. */
  bins: number;
  /** Cells per group (3 = x, y, z of a step; 2 = acceleration, curvature of a step). */
  group: number;
  /** Names of the cells within a group, for the hover text. */
  names: string[];
  stepName: string;
}

type Segment = LegendItem & { count: number };
interface ProportionProps { title: string; segments: Segment[]; total: number }

const color = (v: number, bins: number) => `hsl(${Math.round(240 - 240 * (v / (bins - 1)))} 65% 52%)`;

function ProportionStrip({ title, segments, total }: ProportionProps) {
  const t = useT();
  const { formatValue } = useReportFormatting();
  const countLabel = ({ label, count }: Segment) =>
    t("data.token_category_count", { label, count: formatValue(count, "count") });
  return (
    <figure className="tokenstrip data-media">
      <h3>{title}</h3>
      <div className="segbar" aria-hidden="true">
        {segments.filter(({ count }) => count > 0).map((segment) => (
          <span key={segment.label} style={{ flexGrow: segment.count, background: segment.color }}
            title={countLabel(segment)} />
        ))}
      </div>
      <MediaCaption items={segments.map((segment) => ({ ...segment, label: countLabel(segment) }))}>
        <strong>{t("data.token_category_count", { label: t("data.tokens_total"), count: formatValue(total, "count") })}</strong>
      </MediaCaption>
    </figure>
  );
}

export default function TokenStrip(props: CellProps | ProportionProps) {
  return "segments" in props ? <ProportionStrip {...props} /> : <TokenCells {...props} />;
}

/** One cell per token, colored by its bin; hovering shows the index and the value. */
function TokenCells({ title, tokens, bins, group, names, stepName }: CellProps) {
  const t = useT();
  const { formatValue } = useReportFormatting();
  const count = (value: number) => formatValue(value, "count");
  const groups: number[][] = [];
  for (let i = 0; i < tokens.length; i += group) groups.push(tokens.slice(i, i + group));
  return (
    <figure className="tokenstrip data-media">
      <h3>{title}</h3>
      <div className="cells">
        {groups.map((g, gi) => (
          <span key={gi} className="cellgroup">
            {g.map((v, k) => (
              <span key={k} className="cell" style={{ background: color(v, bins) }}
                title={t("data.token_tooltip", {
                  index: count(gi * group + k), step: stepName, group: count(gi), name: names[k], bin: count(v),
                })} />
            ))}
          </span>
        ))}
      </div>
    <MediaCaption items={[{ label: t("data.tokens_scale", { min: count(0), max: count(bins - 1) }) }]} />
    </figure>
  );
}
