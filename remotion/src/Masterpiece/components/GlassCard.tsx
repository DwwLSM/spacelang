import type { CSSProperties, ReactNode } from "react";
import { colors, hexToRgba } from "../theme";

type GlassCardProps = {
  readonly children: ReactNode;
  readonly accent?: string;
  readonly glow?: number;
  readonly radius?: number;
  readonly padding?: number | string;
  readonly style?: CSSProperties;
  readonly sheenPos?: number;
};

/**
 * Frosted glassmorphism panel with luminous top specular highlight,
 * inner depth rim, and optional animated holographic sheen sweep.
 */
export const GlassCard: React.FC<GlassCardProps> = ({
  children,
  accent = colors.cyan,
  glow = 0.22,
  radius = 20,
  padding = 24,
  style,
  sheenPos,
}) => {
  return (
    <div
      style={{
        background: `linear-gradient(155deg, rgba(16, 36, 50, 0.84) 0%, rgba(7, 18, 27, 0.9) 100%)`,
        border: `1px solid ${hexToRgba(accent, 0.34)}`,
        borderRadius: radius,
        boxShadow: [
          "0 26px 70px rgba(0, 0, 0, 0.56)",
          `0 0 ${Math.round(38 * glow + 12)}px ${hexToRgba(accent, glow * 0.42)}`,
          `inset 0 1px 0 ${hexToRgba("#FFFFFF", 0.16)}`,
          `inset 0 0 28px ${hexToRgba(accent, 0.05)}`,
        ].join(", "),
        boxSizing: "border-box",
        overflow: "hidden",
        padding,
        position: "relative",
        ...style,
      }}
    >
      {/* Luminous specular top rim */}
      <div
        style={{
          background: `linear-gradient(90deg, transparent 4%, ${hexToRgba(accent, 0.78)} 50%, transparent 96%)`,
          height: 1.5,
          left: 0,
          pointerEvents: "none",
          position: "absolute",
          right: 0,
          top: 0,
        }}
      />
      {sheenPos !== undefined ? (
        <div
          style={{
            background: `linear-gradient(110deg, transparent 30%, ${hexToRgba(accent, 0.14)} 50%, transparent 70%)`,
            inset: 0,
            pointerEvents: "none",
            position: "absolute",
            transform: `translateX(${(sheenPos * 2 - 1) * 110}%)`,
          }}
        />
      ) : null}
      {children}
    </div>
  );
};
