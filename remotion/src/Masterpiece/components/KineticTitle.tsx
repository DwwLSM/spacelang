import {
  colors,
  easeOutCubic,
  eyebrowStyle,
  FONT_DISPLAY,
  hexToRgba,
  lerp,
  ramp,
} from "../theme";

type KineticTitleProps = {
  readonly frame: number;
  readonly eyebrow: string;
  readonly title: string;
  readonly highlight?: string;
  readonly subtitle?: string;
  readonly accent?: string;
  readonly align?: "left" | "center";
  readonly size?: number;
  readonly startFrame?: number;
};

export const KineticTitle: React.FC<KineticTitleProps> = ({
  frame,
  eyebrow,
  title,
  highlight,
  subtitle,
  accent = colors.cyan,
  align = "left",
  size = 54,
  startFrame = 4,
}) => {
  const words = title.split(" ");
  const eyeT = easeOutCubic(ramp(frame, startFrame, startFrame + 12));
  const lineT = easeOutCubic(ramp(frame, startFrame + 10, startFrame + 28));
  const subT = easeOutCubic(ramp(frame, startFrame + 16, startFrame + 30));

  return (
    <div
      style={{
        alignItems: align === "center" ? "center" : "flex-start",
        display: "flex",
        flexDirection: "column",
        textAlign: align,
      }}
    >
      <div
        style={{
          ...eyebrowStyle,
          color: accent,
          opacity: eyeT,
          transform: `translateY(${lerp(12, 0, eyeT)}px)`,
        }}
      >
        {eyebrow}
      </div>

      <div
        style={{
          color: colors.text,
          display: "flex",
          flexWrap: "wrap",
          fontFamily: FONT_DISPLAY,
          fontSize: size,
          fontWeight: 800,
          gap: `0 ${Math.round(size * 0.24)}px`,
          justifyContent: align === "center" ? "center" : "flex-start",
          letterSpacing: -1.4,
          lineHeight: 1.08,
          marginTop: 10,
        }}
      >
        {words.map((word, idx) => {
          const wt = easeOutCubic(
            ramp(frame, startFrame + 4 + idx * 3, startFrame + 18 + idx * 3),
          );
          const isHighlight =
            highlight !== undefined &&
            word.toLowerCase().indexOf(highlight.toLowerCase()) !== -1;
          return (
            <span
              key={`${word}-${idx}`}
              style={{
                color: isHighlight ? accent : colors.text,
                display: "inline-block",
                opacity: wt,
                textShadow: isHighlight
                  ? `0 0 28px ${hexToRgba(accent, 0.45)}`
                  : "0 8px 24px rgba(0, 0, 0, 0.45)",
                transform: `translateY(${lerp(20, 0, wt)}px)`,
              }}
            >
              {word}
            </span>
          );
        })}
      </div>

      <div
        style={{
          background:
            align === "center"
              ? `linear-gradient(90deg, transparent, ${accent}, ${colors.green}, transparent)`
              : `linear-gradient(90deg, ${accent}, ${hexToRgba(accent, 0.12)}, transparent)`,
          borderRadius: 99,
          boxShadow: `0 0 16px ${hexToRgba(accent, 0.45)}`,
          height: 2.5,
          marginTop: 14,
          opacity: lineT,
          width: `${Math.round(lineT * (align === "center" ? 260 : 210))}px`,
        }}
      />

      {subtitle ? (
        <div
          style={{
            color: colors.textDim,
            fontFamily: FONT_DISPLAY,
            fontSize: 20,
            fontWeight: 450,
            lineHeight: 1.42,
            marginTop: 12,
            maxWidth: align === "center" ? 840 : 620,
            opacity: subT,
            transform: `translateY(${lerp(10, 0, subT)}px)`,
          }}
        >
          {subtitle}
        </div>
      ) : null}
    </div>
  );
};
