import type { CSSProperties, ReactNode } from "react";
import { colors, FONT_MONO, hexToRgba } from "../theme";

type BadgeProps = {
  readonly children: ReactNode;
  readonly color?: string;
  readonly filled?: boolean;
  readonly style?: CSSProperties;
};

export const Badge: React.FC<BadgeProps> = ({
  children,
  color = colors.cyan,
  filled = false,
  style,
}) => (
  <span
    style={{
      alignItems: "center",
      backgroundColor: filled ? hexToRgba(color, 0.24) : hexToRgba(color, 0.12),
      border: `1px solid ${hexToRgba(color, filled ? 0.68 : 0.44)}`,
      borderRadius: 999,
      boxShadow: `0 0 18px ${hexToRgba(color, 0.18)}`,
      color,
      display: "inline-flex",
      fontFamily: FONT_MONO,
      fontSize: 13.5,
      fontWeight: 700,
      gap: 8,
      letterSpacing: 1.3,
      padding: "5px 14px",
      textTransform: "uppercase",
      whiteSpace: "nowrap",
      ...style,
    }}
  >
    {children}
  </span>
);
