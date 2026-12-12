import { ACT_STARTS, ACTS, TOTAL_FRAMES } from "../script";
import { colors, FONT_MONO, GUTTER, hexToRgba } from "../theme";

export const ActProgressHUD: React.FC<{
  readonly frame: number;
  readonly activeIndex: number;
  readonly hideHeader?: boolean;
}> = ({ frame, activeIndex, hideHeader = false }) => {
  const act = ACTS[activeIndex];
  const accentHex = colors[act.accent];

  return (
    <>
      {!hideHeader ? (
        <div
          style={{
            alignItems: "center",
            display: "flex",
            justifyContent: "space-between",
            left: GUTTER,
            pointerEvents: "none",
            position: "absolute",
            right: GUTTER,
            top: 32,
            zIndex: 40,
          }}
        >
          <div style={{ alignItems: "center", display: "flex", gap: 14 }}>
            <span
              style={{
                backgroundColor: accentHex,
                borderRadius: 99,
                boxShadow: `0 0 12px ${accentHex}`,
                display: "inline-block",
                height: 8,
                width: 8,
              }}
            />
            <span
              style={{
                color: colors.text,
                fontFamily: FONT_MONO,
                fontSize: 15,
                fontWeight: 800,
                letterSpacing: 3.2,
              }}
            >
              SPACELANG
            </span>
            <span
              style={{
                backgroundColor: hexToRgba(accentHex, 0.4),
                height: 1,
                width: 30,
              }}
            />
            <span
              style={{
                color: accentHex,
                fontFamily: FONT_MONO,
                fontSize: 14,
                fontWeight: 700,
                letterSpacing: 2.2,
              }}
            >
              {act.number} · {act.shortTitle.toUpperCase()}
            </span>
          </div>

          <div
            style={{
              backgroundColor: "rgba(6, 16, 24, 0.72)",
              border: `1px solid ${hexToRgba(accentHex, 0.3)}`,
              borderRadius: 999,
              color: colors.textDim,
              fontFamily: FONT_MONO,
              fontSize: 13,
              fontWeight: 600,
              letterSpacing: 1.4,
              padding: "5px 14px",
            }}
          >
            v1 CORE IR · 1080P
          </div>
        </div>
      ) : null}

      {/* Sleek 10-act segmented timeline along the bottom edge */}
      <div
        style={{
          bottom: 10,
          display: "flex",
          gap: 6,
          left: GUTTER,
          pointerEvents: "none",
          position: "absolute",
          right: GUTTER,
          zIndex: 45,
        }}
      >
        {ACTS.map((item, idx) => {
          const start = ACT_STARTS[idx];
          const localProgress = Math.min(
            1,
            Math.max(0, (frame - start) / item.duration),
          );
          const itemAccent = colors[item.accent];
          return (
            <div
              key={item.id}
              style={{
                backgroundColor: "rgba(120, 175, 196, 0.16)",
                borderRadius: 99,
                flex: item.duration / TOTAL_FRAMES,
                height: 4,
                overflow: "hidden",
              }}
            >
              <div
                style={{
                  backgroundColor:
                    idx === activeIndex
                      ? itemAccent
                      : hexToRgba(itemAccent, 0.55),
                  borderRadius: 99,
                  boxShadow:
                    idx === activeIndex ? `0 0 12px ${itemAccent}` : "none",
                  height: "100%",
                  width: `${(localProgress * 100).toFixed(2)}%`,
                }}
              />
            </div>
          );
        })}
      </div>
    </>
  );
};
