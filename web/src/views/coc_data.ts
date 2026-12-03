import type { CocItem } from "../api";

export const keyframeKey = ({ clip_id, t_us }: Pick<CocItem, "clip_id" | "t_us">) => `${clip_id}/${t_us}`;

export function cocValueKey(value: string) {
  const name = value.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");
  return `data.coc_value.${name}`;
}
