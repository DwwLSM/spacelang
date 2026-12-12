import { colors, FONT_DISPLAY, hexToRgba, ramp } from "../theme";

type CaptionCue = {
  readonly from: number;
  readonly to: number;
  readonly text: string;
};

export const CinemaCaption: React.FC<{
  readonly frame: number;
  readonly cues: readonly CaptionCue[];
  readonly accent?: string;
}> = ({ frame, cues, accent = colors.cyan }) => {
  const active = cues.find((c) => frame >= c.from && frame <= c.to);
  if (!active) return null;

  const fadeIn = ramp(frame, active.from, active.from + 7);
  const fadeOut = 1 - ramp(frame, active.to - 7, active.to);
  const opacity = Math.min(fadeIn, fadeOut);
  if (opacity <= 0.01) return null;

  return (
    <div
      style={{
        bottom: 30,
        display: "flex",
        justifyContent: "center",
        left: 0,
        opacity,
        pointerEvents: "none",
        position: "absolute",
        right: 0,
        transform: `translateY(${(1 - fadeIn) * 8}px)`,
        zIndex: 50,
      }}
    >
      <div
        style={{
          backgroundColor: "rgba(3, 10, 16, 0.84)",
          border: `1px solid ${hexToRgba(accent, 0.3)}`,
          borderRadius: 14,
          boxShadow: "0 14px 40px rgba(0, 0, 0, 0.62)",
          color: colors.text,
          fontFamily: FONT_DISPLAY,
          fontSize: 22,
          fontWeight: 520,
          letterSpacing: 0.15,
          lineHeight: 1.38,
          maxWidth: 1380,
          padding: "11px 28px",
          textAlign: "center",
        }}
      >
        {active.text}
      </div>
    </div>
  );
};
