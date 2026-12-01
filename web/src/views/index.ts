import type { ComponentType } from "react";
import type { StepViewProps } from "./common";
import ConversationView from "./ConversationView";
import P21View from "./P21View";
import { P11View, P25View } from "./SamplesView";
import T1View from "./T1View";
import T2View from "./T2View";
import T3eView from "./T3eView";
import T3View from "./T3View";

/** Step id -> view that draws the step's data; steps without one show the generic file list. */
export const VIEWS: Record<string, ComponentType<StepViewProps>> = {
  T1: T1View, T2: T2View, T3: T3View, T3e: T3eView, "P2.1": P21View, "P1.1": P11View, "P1.2": ConversationView, "P2.5": P25View,
};

export type { StepViewProps };
