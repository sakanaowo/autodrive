// Read-only vault note. Obsidian syntax is mapped to plain Markdown before rendering:
// ![[file]] -> image from the vault, [[target|alias]] -> bold text, "> [!type] title" -> bold callout title.
import { useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { api, vaultFileUrl } from "./api";

const LIST_ITEM = /^\s*(\d+\.|[-*+])\s/;

/** Obsidian lets a list start right under a text line; CommonMark needs a blank line (and never
 *  starts a list at "0." inside a paragraph). */
function separateLists(md: string): string {
  const out: string[] = [];
  for (const line of md.split("\n")) {
    const prev = out[out.length - 1] ?? "";
    if (LIST_ITEM.test(line) && !/^\s/.test(line) && prev.trim() && !LIST_ITEM.test(prev) && !prev.startsWith(">"))
      out.push("");
    out.push(line);
  }
  return out.join("\n");
}

export function obsidianToMarkdown(md: string): string {
  return separateLists(md)
    .replace(/!\[\[([^\]|]+)(\|[^\]]*)?\]\]/g, (_, f: string) => `![${f}](${vaultFileUrl(f.trim())})`)
    .replace(/\[\[([^\]|]+)\|([^\]]+)\]\]/g, "**$2**")
    .replace(/\[\[([^\]]+)\]\]/g, "**$1**")
    .replace(/^(>\s*)\[!(\w+)\]\s*(.*)$/gm, (_, q: string, kind: string, title: string) => `${q}**${title || kind}**`);
}

type Props = { path: string | null; title: string; onClose: () => void };

export function NoteDrawer({ path, title, onClose }: Props) {
  const [text, setText] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!path) return;
    setText(null);
    setError(null);
    api
      .note(path)
      .then((r) => setText(obsidianToMarkdown(r.text)))
      .catch((e: Error) => setError(e.message));
    closeRef.current?.focus();
  }, [path]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  if (!path) return null;
  return (
    <>
      <div className="scrim" onClick={onClose} />
      <aside className="drawer" role="dialog" aria-label={`Note ${title}`}>
        <div className="dh">
          <h2>{title}</h2>
          <button ref={closeRef} className="btn quiet" onClick={onClose}>
            Đóng
          </button>
        </div>
        <div className="dbody md">
          {error && <p className="err">Không đọc được note: {error}</p>}
          {text === null && !error && <p className="muted">Đang tải...</p>}
          {text !== null && <Markdown remarkPlugins={[remarkGfm]}>{text}</Markdown>}
          <p className="small muted">
            Chỉ đọc. File: <code>vault/{path}</code>
          </p>
        </div>
      </aside>
    </>
  );
}
