import type { PipelineLaneId } from "./api";
import type { Lang } from "./i18n";

export type TermContext = "default" | Exclude<PipelineLaneId, "phase0">;
type Definition = Record<Lang, string>;
type Entry = { default: Definition } & Partial<Record<TermContext, Definition>>;

const entries = {
  t0: {
    default: {
      vi: "Thời điểm tham chiếu trong clip để lấy dữ liệu trước và sau mốc đó.",
      en: "The reference time in a clip for selecting data before and after that point.",
    },
    phase1: {
      vi: "Thời điểm cắt mẫu. Các mốc cắt cách nhau 0.1 s.",
      en: "The sample cut time. Samples are cut every 0.1 s.",
    },
    phase2: {
      vi: "Thời điểm keyframe, lúc xe ra quyết định.",
      en: "The keyframe timestamp, when the ego vehicle makes a decision.",
    },
  },
  keyframe: {
    default: {
      vi: "Khung hình tại thời điểm xe ra quyết định, được chọn để gán nhãn CoC.",
      en: "A frame selected at a driving decision point for CoC labeling.",
    },
  },
  meta_action: {
    default: {
      vi: "Nhãn mô tả hành vi dọc hoặc ngang của xe ego trong một khoảng thời gian.",
      en: "A label describing the ego vehicle's longitudinal or lateral behavior over a time interval.",
    },
  },
  coc: {
    default: {
      vi: "Chain of Causation. Câu giải thích liên hệ tình huống quan sát được với quyết định lái.",
      en: "Chain of Causation. A sentence connecting an observed situation to a driving decision.",
    },
  },
  ego: {
    default: {
      vi: "Xe đang thu thập dữ liệu và có quỹ đạo cần dự đoán.",
      en: "The vehicle collecting the data and whose trajectory is being predicted.",
    },
  },
  token: {
    default: {
      vi: "Một đơn vị mã hoá văn bản, hình ảnh hoặc quỹ đạo mà mô hình xử lý.",
      en: "An encoded unit of text, imagery, or trajectory that the model processes.",
    },
  },
  saturated_tokens: {
    default: {
      vi: "Token quỹ đạo bị ép về ô đầu hoặc ô cuối của khoảng mã hoá.",
      en: "A trajectory token clipped to the first or last bin of its encoding range.",
    },
  },
  track: {
    default: {
      vi: "Chuỗi vị trí của cùng một đối tượng qua nhiều khung hình.",
      en: "A sequence of positions for the same object across multiple frames.",
    },
  },
  tiou: {
    default: {
      vi: "Tỉ lệ giữa thời gian giao nhau và thời gian hợp của hai đoạn.",
      en: "The duration of the overlap divided by the duration of the union of two intervals.",
    },
  },
  tp: {
    default: {
      vi: "Sự kiện gán nhãn tự động khớp với một sự kiện trong nhãn của người.",
      en: "An automatically tagged event that matches a human-labeled event.",
    },
  },
  fp: {
    default: {
      vi: "Sự kiện gán nhãn tự động không khớp với sự kiện nào trong nhãn của người.",
      en: "An automatically tagged event with no matching human-labeled event.",
    },
  },
  fn: {
    default: {
      vi: "Sự kiện trong nhãn của người mà bộ gán nhãn tự động bỏ sót.",
      en: "A human-labeled event missed by the automatic tagger.",
    },
  },
  vlm: {
    default: {
      vi: "Mô hình thị giác và ngôn ngữ, xử lý cả hình ảnh lẫn văn bản.",
      en: "A vision-language model that processes both images and text.",
    },
  },
  calibration: {
    default: {
      vi: "Các thông số mô tả hình học và vị trí cảm biến, dùng để căn chỉnh dữ liệu giữa các cảm biến.",
      en: "Parameters describing sensor geometry and placement, used to align data across sensors.",
    },
  },
  smoke: {
    default: {
      vi: "Chế độ chạy thử pipeline trên một tập clip nhỏ, bỏ qua bước phân chia tập dữ liệu.",
      en: "A trial mode for a small set of clips that skips dataset splitting.",
    },
  },
  full: {
    default: {
      vi: "Chế độ chạy pipeline dữ liệu có phân chia tập train, val và test.",
      en: "A mode that includes splitting the data into train, validation, and test sets.",
    },
  },
} satisfies Record<string, Entry>;

export type TermId = keyof typeof entries;
export const glossary: Record<TermId, Entry> = entries;
