import { useT } from "../i18n";
import { useReportFormatting } from "../panel/reportFormatting";
import { MediaCaption } from "./ColorLegend";

interface Props {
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

const color = (v: number, bins: number) => `hsl(${Math.round(240 - 240 * (v / (bins - 1)))} 65% 52%)`;

/** One cell per token, colored by its bin; hovering shows the index and the value. */
export default function TokenStrip({ title, tokens, bins, group, names, stepName }: Props) {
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
