import { createContext, useContext, useId, useMemo, type ReactNode } from "react";
import type { PipelineLaneId } from "../api";
import { glossary, type TermContext, type TermId } from "../glossary";
import { useLanguage, useT } from "../i18n";

const Context = createContext<TermContext>("default");
const termIds = Object.keys(glossary) as TermId[];

export function useTermText() {
  const t = useT();
  const { terms, pattern } = useMemo(() => {
    const terms = new Map(termIds.map((id) => [t(`term.${id}`), id]));
    const labels = [...terms.keys()].sort((a, b) => b.length - a.length);
    const escaped = labels.map((label) => label.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    const word = "[\\p{L}\\p{N}\\p{M}_]";
    const pattern = new RegExp(`(?<!${word})(${escaped.join("|")})(?!${word})`, "u");
    return { terms, pattern };
  }, [t]);

  return (text: string) => text.split(pattern).map((part, index) => {
    const id = terms.get(part);
    return id && index % 2 === 1 ? <Term key={index} id={id} /> : part;
  });
}

export function TermContextProvider({ lane, children }: { lane?: PipelineLaneId; children: ReactNode }) {
  const context = lane && lane !== "phase0" ? lane : "default";
  return <Context.Provider value={context}>{children}</Context.Provider>;
}

export default function Term({ id }: { id: TermId }) {
  const { lang } = useLanguage();
  const t = useT();
  const context = useContext(Context);
  const tooltipId = useId();
  const entry = glossary[id];

  return (
    <span className="term" tabIndex={0} aria-describedby={tooltipId}>
      {t(`term.${id}`)}
      <span className="term-tooltip" id={tooltipId} role="tooltip">
        {(entry[context] ?? entry.default)[lang]}
      </span>
    </span>
  );
}
