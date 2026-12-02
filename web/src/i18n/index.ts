import { createContext, createElement, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import en from "./en";
import vi from "./vi";

export type Lang = "vi" | "en";
type Vars = Record<string, string | number>;

const LANGUAGE_KEY = "tagdrive.lang";
const dictionaries: Record<Lang, Record<string, string>> = { vi, en };

const LanguageContext = createContext<{ lang: Lang; setLang: (lang: Lang) => void }>({
  lang: "vi",
  setLang: () => undefined,
});

function initialLanguage(): Lang {
  try {
    return localStorage.getItem(LANGUAGE_KEY) === "en" ? "en" : "vi";
  } catch {
    return "vi";
  }
}

export function I18nProvider({ children }: { children: ReactNode }) {
  const [lang, setLang] = useState<Lang>(initialLanguage);

  useEffect(() => {
    document.documentElement.lang = lang;
    try {
      localStorage.setItem(LANGUAGE_KEY, lang);
    } catch {
      // The current language still applies when storage is unavailable.
    }
  }, [lang]);

  return createElement(LanguageContext.Provider, { value: { lang, setLang } }, children);
}

export function useLanguage() {
  return useContext(LanguageContext);
}

function translate(lang: Lang, key: string, vars?: Vars): string {
  const dictionary = dictionaries[lang];
  const breakdown = /^(metric\.[^.]+(?:\.[^.]+)?\.(?:skipped|dropped|source))\.(.+)$/.exec(key);
  if (breakdown && Object.hasOwn(dictionary, breakdown[1])) {
    return `${dictionary[breakdown[1]]} · ${dictionary[key] ?? breakdown[2]}`;
  }

  if (Object.hasOwn(dictionary, key)) {
    return dictionary[key].replace(/\{(\w+)\}/g, (placeholder, name: string) =>
      vars && Object.hasOwn(vars, name) ? String(vars[name]) : placeholder);
  }

  const metric = /^(metric\.T2\.share)\.(.+)$/.exec(key);
  if (metric) return `${dictionary[metric[1]]} · ${metric[2]}`;

  const stage = /^metric\.P2\.3\.stage(\d+)\.(.+)$/.exec(key);
  if (stage) return `${dictionary["metric.P2.3.stage"]} ${stage[1]} · ${stage[2]}`;

  return key;
}

export function useT(): (key: string, vars?: Vars) => string {
  const { lang } = useLanguage();
  return useCallback((key, vars) => translate(lang, key, vars), [lang]);
}
