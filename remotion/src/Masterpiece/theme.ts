import type { CSSProperties } from "react";

/**
 * Elevated deep-space holographic palette built directly on SpaceLang's
 * cyan / emerald / gold / purple identity from `SpaceLangIntro` & `Tour56`.
 */
export const colors = {
  void: "#03080E",
  background: "#050E16",
  panel: "rgba(10, 24, 34, 0.78)",
  panelDeep: "rgba(6, 15, 22, 0.88)",
  panelSolid: "#0B1923",
  edge: "rgba(96, 180, 204, 0.24)",
  edgeBright: "rgba(116, 232, 255, 0.56)",
  cyan: "#4CE8FF",
  teal: "#2DE2C8",
  green: "#4EF2A1",
  gold: "#FFCA5C",
  amber: "#FF9F43",
  purple: "#B392FF",
  violet: "#8A6BFF",
  coral: "#FF6482",
  text: "#F0F7FA",
  textDim: "#B7CBD4",
  muted: "#7D9AA6",
} as const;

export type AccentColor =
  | "cyan"
  | "teal"
  | "green"
  | "gold"
  | "amber"
  | "purple"
  | "violet"
  | "coral";

export const FONT_DISPLAY =
  '"Inter", "DejaVu Sans", "Liberation Sans", "Noto Sans CJK SC", sans-serif';
export const FONT_MONO =
  '"Cascadia Code", "DejaVu Sans Mono", "Liberation Mono", "Noto Sans Mono CJK SC", monospace';

export const GUTTER = 88;

export const clamp01 = (v: number): number => Math.min(1, Math.max(0, v));

export const ramp = (frame: number, from: number, to: number): number =>
  clamp01((frame - from) / Math.max(1, to - from));

export const lerp = (a: number, b: number, t: number): number =>
  a + (b - a) * clamp01(t);

export const easeOutCubic = (t: number): number => {
  const c = clamp01(t);
  return 1 - Math.pow(1 - c, 3);
};

export const easeInOutCubic = (t: number): number => {
  const c = clamp01(t);
  return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) / 2;
};

export const easeOutExpo = (t: number): number => {
  const c = clamp01(t);
  return c >= 1 ? 1 : 1 - Math.pow(2, -10 * c);
};

export const easeOutBack = (t: number): number => {
  const c = clamp01(t);
  const c1 = 1.70158;
  const c3 = c1 + 1;
  return 1 + c3 * Math.pow(c - 1, 3) + c1 * Math.pow(c - 1, 2);
};

/** Pure deterministic pseudo-random in [0, 1) — safe for Remotion frames. */
export const seededRandom = (seed: number): number => {
  const x = Math.sin(seed * 12.9898 + 78.233) * 43758.5453123;
  return x - Math.floor(x);
};

export const hexToRgb = (hex: string): [number, number, number] => {
  const clean = hex.replace("#", "");
  const full =
    clean.length === 3
      ? clean
          .split("")
          .map((c) => c + c)
          .join("")
      : clean;
  const num = parseInt(full, 16);
  return [(num >> 16) & 255, (num >> 8) & 255, num & 255];
};

export const hexToRgba = (hex: string, alpha: number): string => {
  const [r, g, b] = hexToRgb(hex);
  return `rgba(${r}, ${g}, ${b}, ${clamp01(alpha).toFixed(3)})`;
};

export const mixHex = (a: string, b: string, t: number): string => {
  const [r1, g1, b1] = hexToRgb(a);
  const [r2, g2, b2] = hexToRgb(b);
  const k = clamp01(t);
  const toHex = (v: number): string =>
    Math.min(255, Math.max(0, Math.round(v)))
      .toString(16)
      .padStart(2, "0");
  return `#${toHex(r1 + (r2 - r1) * k)}${toHex(g1 + (g2 - g1) * k)}${toHex(b1 + (b2 - b1) * k)}`;
};

export const eyebrowStyle: CSSProperties = {
  color: colors.cyan,
  fontFamily: FONT_MONO,
  fontSize: 15,
  fontWeight: 700,
  letterSpacing: 3.2,
  textTransform: "uppercase",
};

export const enterSlide = (
  frame: number,
  from: number,
  duration = 16,
  distance = 22,
): CSSProperties => {
  const t = easeOutCubic(ramp(frame, from, from + duration));
  return {
    opacity: t,
    transform: `translateY(${(1 - t) * distance}px)`,
  };
};
