export function rawClipFilter(filter: string, clips: readonly string[]): string {
  return clips.includes(filter) ? filter : "";
}
