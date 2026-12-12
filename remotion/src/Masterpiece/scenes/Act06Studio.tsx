import { AbsoluteFill } from "remotion";
import { Badge } from "../components/Badge";
import { GlassCard } from "../components/GlassCard";
import { KineticTitle } from "../components/KineticTitle";
import { Canvas3D } from "../engine3d/Canvas3D";
import {
  buildCameraBasis,
  drawBeam3D,
  drawGlowOrb,
  drawPerspectiveGrid,
  projectPoint,
  vec3,
} from "../engine3d/math3d";
import {
  STUDIO_DEMO_PY,
  STUDIO_DEMO_SPASM,
  STUDIO_TRACE_STEPS,
} from "../script";
import {
  colors,
  easeInOutCubic,
  easeOutCubic,
  FONT_DISPLAY,
  FONT_MONO,
  GUTTER,
  hexToRgba,
  lerp,
  ramp,
} from "../theme";

const SP_PREVIEW_RUNS = [55, 1, 17, 0, 1, 2, 0, 8, 2, 1, 3, 1, 1, 2, 6, 18, 6, 22, 16];

export const Act06Studio: React.FC<{ readonly frame: number }> = ({
  frame,
}) => {
  const deckT = easeOutCubic(ramp(frame, 18, 60));
  const traceT = easeOutCubic(ramp(frame, 130, 172));
  const tiltY = Math.sin(frame / 145) * 4.5;
  const tiltX = lerp(9, 4.5, easeOutCubic(ramp(frame, 0, 120)));

  // Active stepping index cycles cleanly through STUDIO_TRACE_STEPS
  const stepIdx = Math.min(
    STUDIO_TRACE_STEPS.length - 1,
    Math.max(0, Math.floor((frame - 165) / 68)),
  );
  const currentStep = STUDIO_TRACE_STEPS[stepIdx];
  const syncPulse = Math.sin(frame * 0.14) * 0.5 + 0.5;

  return (
    <AbsoluteFill>
      {/* 3D Background Grid & Luminous Sync Arcs Between Studio Panes */}
      <Canvas3D
        style={{ position: "absolute", inset: 0 }}
        draw={(ctx, width, height) => {
          const cam = {
            pos: vec3(Math.sin(frame / 150) * 1.2, 3.2, -13.5),
            target: vec3(0, -0.4, 0),
            fov: 40,
            width,
            height,
            centerX: width * 0.5,
            centerY: height * 0.54,
          };
          const basis = buildCameraBasis(cam);
          drawPerspectiveGrid(ctx, basis, -3.6, 18, 1.5, colors.purple, 0.18);

          const arcT = easeInOutCubic(ramp(frame, 55, 110));
          if (arcT > 0.02) {
            // Sync arc 1: py -> spasm
            drawBeam3D(
              ctx,
              [vec3(-2.6, 1.15, 0), vec3(-1.3, 1.75, -0.7), vec3(0, 1.15, 0)],
              basis,
              colors.cyan,
              2.6,
              0.72 * arcT,
            );
            // Sync arc 2: spasm -> sp
            drawBeam3D(
              ctx,
              [vec3(0.4, 1.15, 0), vec3(1.8, 1.75, -0.7), vec3(3.1, 1.15, 0)],
              basis,
              colors.purple,
              2.6,
              0.72 * arcT,
            );
            const pA = projectPoint(
              vec3(lerp(-2.6, 0, (frame * 0.026) % 1), 1.55, -0.5),
              basis,
            );
            const pB = projectPoint(
              vec3(lerp(0.4, 3.1, (frame * 0.026 + 0.5) % 1), 1.55, -0.5),
              basis,
            );
            if (pA.visible) drawGlowOrb(ctx, pA.x, pA.y, 26, colors.cyan, 0.78 * arcT);
            if (pB.visible) drawGlowOrb(ctx, pB.x, pB.y, 26, colors.purple, 0.78 * arcT);
          }
        }}
      />

      {/* Top Title */}
      <div style={{ left: GUTTER, position: "absolute", right: GUTTER, top: 88 }}>
        <KineticTitle
          frame={frame}
          eyebrow="OPT_SP BROWSER DEBUGGER · /STUDIO + PYODIDE"
          title="Three live panes, one truth"
          highlight="live"
          subtitle="Edit .py, .spasm, or .sp simultaneously with 250 ms live sync — and step execution directly in the browser."
          accent={colors.purple}
          size={46}
        />
      </div>

      {/* Floating CSS 3D Tilted Studio Hologram */}
      <div
        style={{
          left: GUTTER,
          perspective: 1800,
          position: "absolute",
          right: GUTTER,
          top: 292,
        }}
      >
        <div
          style={{
            opacity: deckT,
            transform: `rotateX(${tiltX.toFixed(2)}deg) rotateY(${tiltY.toFixed(2)}deg) translateY(${lerp(28, 0, deckT)}px)`,
            transformStyle: "preserve-3d",
          }}
        >
          {/* Three Synchronized Editor Panes */}
          <div style={{ display: "grid", gap: 18, gridTemplateColumns: "1.15fr 1.15fr 0.9fr" }}>
            {/* Pane 1: Optional .py */}
            <GlassCard accent={colors.cyan} glow={0.32} padding="16px 20px" radius={16}>
              <div style={{ alignItems: "center", display: "flex", justifyContent: "space-between", marginBottom: 12 }}>
                <Badge color={colors.cyan} filled>1 · PYTHON (.PY)</Badge>
                <span style={{ color: colors.green, fontFamily: FONT_MONO, fontSize: 12, fontWeight: 700 }}>
                  ● SYNCED
                </span>
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                {STUDIO_DEMO_PY.map((line, i) => (
                  <div
                    key={i}
                    style={{
                      backgroundColor: i === 4 ? hexToRgba(colors.cyan, 0.14) : "transparent",
                      borderLeft: `2px solid ${i === 4 ? colors.cyan : "transparent"}`,
                      borderRadius: 4,
                      color: i === 0 ? colors.gold : i === 4 ? colors.cyan : colors.text,
                      fontFamily: FONT_MONO,
                      fontSize: 15,
                      padding: "3px 8px",
                      whiteSpace: "pre",
                    }}
                  >
                    {line}
                  </div>
                ))}
              </div>
            </GlassCard>

            {/* Pane 2: .spasm Assembly */}
            <GlassCard
              accent={colors.purple}
              glow={0.36 + syncPulse * 0.15}
              padding="16px 20px"
              radius={16}
              sheenPos={ramp(frame, 80, 150)}
            >
              <div style={{ alignItems: "center", display: "flex", justifyContent: "space-between", marginBottom: 12 }}>
                <Badge color={colors.purple} filled>2 · ASSEMBLY (.SPASM)</Badge>
                <span style={{ color: colors.purple, fontFamily: FONT_MONO, fontSize: 12, fontWeight: 700 }}>
                  250ms DERIVE
                </span>
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                {STUDIO_DEMO_SPASM.map((line, i) => {
                  const isActive = i === (stepIdx + 4) % STUDIO_DEMO_SPASM.length;
                  return (
                    <div
                      key={i}
                      style={{
                        backgroundColor: isActive ? hexToRgba(colors.gold, 0.16) : "transparent",
                        borderLeft: `2.5px solid ${isActive ? colors.gold : "transparent"}`,
                        borderRadius: 4,
                        color: isActive ? colors.gold : colors.textDim,
                        fontFamily: FONT_MONO,
                        fontSize: 14.5,
                        fontWeight: isActive ? 700 : 500,
                        padding: "2px 8px",
                        whiteSpace: "pre",
                      }}
                    >
                      {line}
                    </div>
                  );
                })}
              </div>
            </GlassCard>

            {/* Pane 3: Canonical .sp Whitespace Visualizer */}
            <GlassCard accent={colors.teal} glow={0.32} padding="16px 20px" radius={16}>
              <div style={{ alignItems: "center", display: "flex", justifyContent: "space-between", marginBottom: 12 }}>
                <Badge color={colors.teal} filled>3 · SOURCE (.SP)</Badge>
                <span style={{ color: colors.muted, fontFamily: FONT_MONO, fontSize: 12 }}>
                  [55, 1]
                </span>
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                {SP_PREVIEW_RUNS.slice(0, 10).map((run, idx) => (
                  <div key={idx} style={{ alignItems: "center", display: "flex", gap: 8 }}>
                    <span style={{ color: colors.muted, fontFamily: FONT_MONO, fontSize: 11.5, width: 24 }}>
                      {String(run).padStart(2, "0")}
                    </span>
                    <div
                      style={{
                        background:
                          idx < 2
                            ? `linear-gradient(90deg, ${colors.cyan}, ${colors.teal})`
                            : `linear-gradient(90deg, ${colors.purple}, ${colors.cyan})`,
                        borderRadius: 99,
                        boxShadow: `0 0 10px ${hexToRgba(colors.cyan, 0.35)}`,
                        height: 8,
                        width: `${Math.min(100, Math.max(8, run * 1.7))}%`,
                      }}
                    />
                  </div>
                ))}
              </div>
            </GlassCard>
          </div>

          {/* Live Pyodide Stepping Trace Drawer */}
          <GlassCard
            accent={colors.gold}
            glow={0.34 * traceT}
            padding="18px 24px"
            radius={18}
            style={{
              marginTop: 18,
              opacity: traceT,
              transform: `translateY(${lerp(24, 0, traceT)}px)`,
            }}
          >
            <div style={{ alignItems: "center", display: "flex", justifyContent: "space-between" }}>
              <div style={{ alignItems: "center", display: "flex", gap: 14 }}>
                <Badge color={colors.gold} filled>PYODIDE IN-BROWSER TRACE</Badge>
                <span style={{ color: colors.text, fontFamily: FONT_MONO, fontSize: 16, fontWeight: 700 }}>
                  STEP {stepIdx + 1} / {STUDIO_TRACE_STEPS.length} ·{" "}
                  <span style={{ color: colors.gold }}>{currentStep.op}</span>
                </span>
              </div>
              <span style={{ color: colors.muted, fontFamily: FONT_MONO, fontSize: 13 }}>
                IP = {currentStep.ip} · ZERO SERVER EXEC · WORKER READY
              </span>
            </div>

            <div
              style={{
                display: "grid",
                gap: 18,
                gridTemplateColumns: "1.4fr 1fr 0.8fr",
                marginTop: 14,
              }}
            >
              {/* Operand Stack */}
              <div
                style={{
                  backgroundColor: "rgba(5, 13, 20, 0.72)",
                  border: `1px solid ${hexToRgba(colors.cyan, 0.3)}`,
                  borderRadius: 12,
                  padding: "12px 16px",
                }}
              >
                <div style={{ color: colors.cyan, fontFamily: FONT_MONO, fontSize: 12, fontWeight: 700, letterSpacing: 1.8 }}>
                  OPERAND STACK
                </div>
                <div style={{ display: "flex", gap: 10, marginTop: 10, minHeight: 38 }}>
                  {currentStep.stack.length === 0 ? (
                    <span style={{ color: colors.muted, fontFamily: FONT_MONO, fontSize: 15 }}>
                      [ empty ]
                    </span>
                  ) : (
                    currentStep.stack.map((val, sIdx) => (
                      <div
                        key={`${val}-${sIdx}`}
                        style={{
                          backgroundColor: hexToRgba(colors.cyan, 0.18),
                          border: `1px solid ${colors.cyan}`,
                          borderRadius: 8,
                          color: colors.text,
                          fontFamily: FONT_MONO,
                          fontSize: 18,
                          fontWeight: 800,
                          padding: "6px 18px",
                        }}
                      >
                        {val}
                      </div>
                    ))
                  )}
                </div>
              </div>

              {/* Call Frame & Heap */}
              <div
                style={{
                  backgroundColor: "rgba(5, 13, 20, 0.72)",
                  border: `1px solid ${hexToRgba(colors.purple, 0.3)}`,
                  borderRadius: 12,
                  padding: "12px 16px",
                }}
              >
                <div style={{ color: colors.purple, fontFamily: FONT_MONO, fontSize: 12, fontWeight: 700, letterSpacing: 1.8 }}>
                  CALL FRAME · LOCALS
                </div>
                <div style={{ color: colors.text, fontFamily: FONT_MONO, fontSize: 14.5, marginTop: 10 }}>
                  score(xs=<span style={{ color: colors.green }}>[3,5,9]</span>, n=<span style={{ color: colors.gold }}>3</span>)
                </div>
              </div>

              {/* Live Output */}
              <div
                style={{
                  backgroundColor: "rgba(5, 13, 20, 0.72)",
                  border: `1px solid ${hexToRgba(colors.green, 0.35)}`,
                  borderRadius: 12,
                  padding: "12px 16px",
                }}
              >
                <div style={{ color: colors.green, fontFamily: FONT_MONO, fontSize: 12, fontWeight: 700, letterSpacing: 1.8 }}>
                  STDOUT
                </div>
                <div style={{ color: colors.green, fontFamily: FONT_DISPLAY, fontSize: 28, fontWeight: 850, marginTop: 4 }}>
                  {currentStep.out || "…"}
                </div>
              </div>
            </div>
          </GlassCard>
        </div>
      </div>
    </AbsoluteFill>
  );
};
