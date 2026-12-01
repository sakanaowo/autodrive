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
  const groups: number[][] = [];
  for (let i = 0; i < tokens.length; i += group) groups.push(tokens.slice(i, i + group));
  return (
    <div className="tokenstrip">
      <h3>{title} <span className="muted">({tokens.length} token, mỗi ô một bin trong 0..{bins - 1})</span></h3>
      <div className="cells">
        {groups.map((g, gi) => (
          <span key={gi} className="cellgroup">
            {g.map((v, k) => (
              <span key={k} className="cell" style={{ background: color(v, bins) }}
                title={`token ${gi * group + k}: ${stepName} ${gi}, ${names[k]}\nbin ${v}`} />
            ))}
          </span>
        ))}
      </div>
    </div>
  );
}
