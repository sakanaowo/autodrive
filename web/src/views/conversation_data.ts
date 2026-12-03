type TokenKind = "text" | "image" | "past" | "future";
interface TokenRow { from: number; to: number; count: number; kind: TokenKind; loss: boolean; content: string }

const TOKEN_KINDS: Record<string, TokenKind> = {
  text: "text", image: "image", "past trajectory": "past", "future trajectory": "future",
};
// Existing token artifacts mark positions that contribute to loss with a localized flag.
const TOKEN_ROW = /^\s*(\d+)\s*-\s*(\d+)\s+(\d+)\s+(text|image|past trajectory|future trajectory)\s+(c\u00f3(?=\s|$))?\s*(.*)$/;

export function parseTokens(text: string) {
  const lines = text.split(/\r?\n/);
  const rows: TokenRow[] = [];
  let last = -1;
  lines.forEach((line, index) => {
    const match = TOKEN_ROW.exec(line);
    if (!match) return;
    rows.push({
      from: Number(match[1]), to: Number(match[2]), count: Number(match[3]),
      kind: TOKEN_KINDS[match[4]], loss: Boolean(match[5]), content: match[6],
    });
    last = index;
  });
  return { rows, rest: last < 0 ? "" : lines.slice(last + 1).filter((line) => !line.startsWith("#")).join("\n").trim() };
}

export function tokenCounts(rows: TokenRow[]) {
  const counts = { total: 0, image: 0, text: 0, past: 0, future: 0, loss: 0 };
  for (const row of rows) {
    counts.total += row.count;
    if (row.loss) counts.loss += row.count;
    if (row.kind !== "text" || !row.loss) counts[row.kind] += row.count;
  }
  return counts;
}

interface InspectionSample {
  stem: string;
  clipLabel?: string;
  time?: number;
  conversation?: string;
  tokens?: string;
  input?: string;
}

export function inspectionSamples(paths: string[], exampleSummary?: string | null): InspectionSample[] {
  if (exampleSummary === null) return [];
  const exampleStem = exampleSummary?.slice(0, -"_summary.json".length);
  const samples = new Map<string, InspectionSample>();
  for (const path of paths) {
    const match = /^(.*)_(conversation\.txt|tokens\.txt|input\.png)$/.exec(path);
    if (!match) continue;
    const [, stem, suffix] = match;
    if (exampleStem !== undefined && stem !== exampleStem) continue;
    let sample = samples.get(stem);
    if (!sample) {
      const label = /(?:^|\/)(\d{2})-(\d{2})_t0_(\d+(?:\.\d+)?)s$/.exec(stem);
      sample = label ? { stem, clipLabel: `${label[1]}/${label[2]}`, time: Number(label[3]) } : { stem };
      samples.set(stem, sample);
    }
    if (suffix === "conversation.txt") sample.conversation = path;
    else if (suffix === "tokens.txt") sample.tokens = path;
    else sample.input = path;
  }
  return [...samples.values()];
}

type Role = "system" | "user" | "assistant";
type Part = { kind: "text"; text: string } | { kind: "image" | "past" | "future" };
interface Message { role: Role; parts: Part[] }

export function parseConversation(text: string) {
  const lines = text.split(/\r?\n/);
  const sampleId = /^# .+ ([^/\s]+\/\d+)\s*$/.exec(lines[0])?.[1] ?? null;
  const messages: Message[] = [];
  const images: Record<string, number> = {};
  let message: Message | undefined;
  let paragraph: string[] = [];

  function flushText() {
    const value = paragraph.join("\n").trim();
    paragraph = [];
    if (!message || !value) return;
    if (message.role === "user" &&
      /^(?:(?:Front|Rear)(?: left| right)?|Left|Right) camera:$|^frame \d+$/.test(value)) return;
    if (/<\|traj_history(?:_start|_end)?\|>/.test(value)) message.parts.push({ kind: "past" });
    else if (/<\|traj_future(?:_start|_end)?\|>/.test(value)) message.parts.push({ kind: "future" });
    else message.parts.push({ kind: "text", text: value });
  }

  for (const line of lines) {
    if (message && line.startsWith("# ")) break;
    const role = /^\[(system|user|assistant)\]\s*$/.exec(line)?.[1] as Role | undefined;
    const item = /^  (text|image):\s*(.*)$/.exec(line);
    if (role) {
      flushText();
      message = { role, parts: [] };
      messages.push(message);
    } else if (message && item) {
      flushText();
      if (item[1] === "text") paragraph.push(item[2]);
      else {
        if (!message.parts.some((part) => part.kind === "image")) message.parts.push({ kind: "image" });
        const camera = /(?:^|\/)(CAM_P_[A-Z]+)\//.exec(item[2])?.[1];
        if (camera) images[camera] = (images[camera] ?? 0) + 1;
      }
    } else if (message) {
      paragraph.push(line);
    }
  }
  flushText();
  return { sampleId, messages, images };
}
