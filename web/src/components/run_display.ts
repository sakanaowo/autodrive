export function runLabel(id: string, count: number | undefined, formatCount: (count: number) => string): string {
  const parts = /^\d{4}-(\d{2})-(\d{2})_(?:full|smoke)(_[b-z])?$/.exec(id);
  if (!parts) return id;
  const [, month, day, suffix = ""] = parts;
  return `${day}/${month}${count === undefined ? "" : ` · ${formatCount(count)}`}${suffix}`;
}
