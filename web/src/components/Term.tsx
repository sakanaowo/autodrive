import { createContext, useContext, useId, type ReactNode } from "react";
import type { PipelineLaneId } from "../api";
import { glossary, type TermContext, type TermId } from "../glossary";
import { useLanguage, useT } from "../i18n";

const Context = createContext<TermContext>("default");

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
