import { AbsoluteFill } from "remotion";
import { Badge } from "../components/Badge";
import { GlassCard } from "../components/GlassCard";
import { KineticTitle } from "../components/KineticTitle";
import { Canvas3D } from "../engine3d/Canvas3D";
import {
  buildCameraBasis,
  buildCrystalFaces,
  buildTorusFaces,
  drawBeam3D,
  drawGlowOrb,
  drawPerspectiveGrid,
  projectPoint,
  renderMeshFaces,
  vec3,
  type Face3D,
} from "../engine3d/math3d";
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

const PY_LINES = [
  { text: "@trace_call", color: colors.gold, tag: "@decorator" },
  { text: "def filter_xor(xs, mask=0xFF):", color: colors.text, tag: "defaults" },
  { text: "    mix = lambda v: (v << 2) ^ ~mask", color: colors.purple, tag: "lambda + bitwise" },
  { text: "    return [", color: colors.text, tag: "" },
  { text: "        y for x in xs", color: colors.cyan, tag: "comprehension" },
  { text: "        if (y := mix(x)) & 1", color: colors.green, tag: "PEP 572 :=" },
  { text: "    ]", color: colors.text, tag: "" },
] as const;

const IR_LINES = [
  { text: "; pyfront_desugar → pyfront → Core IR v1", color: colors.muted },
  { text: "MAKE_CLOSURE 0 1 0 1 0 0 0 0  ; lambda", color: colors.purple },
  { text: "LOAD_LOCAL 0                  ; x", color: colors.text },
  { text: "PUSH_INT 2 ; OP 18            ; << shift", color: colors.gold },
  { text: "LOAD_DEREF 0 ; UNARY_INVERT   ; ~mask", color: colors.cyan },
  { text: "OP 22                         ; ^ xor", color: colors.gold },
  { text: "STORE_LOCAL 2 ; OP 20         ; y := & 1", color: colors.green },
  { text: "CALL_OBJ 1 ; STORE_GLOBAL 0   ; @trace_call", color: colors.gold },
] as const;

export const Act04Pyfront: React.FC<{ readonly frame: number }> = ({
  frame,
}) => {
  const leftT = easeOutCubic(ramp(frame, 20, 56));
  const rightT = easeOutCubic(ramp(frame, 105, 148));
  const badgeT = easeOutCubic(ramp(frame, 185, 225));
  const beamT = easeInOutCubic(ramp(frame, 64, 145));

  return (
    <AbsoluteFill>
      {/* Center 3D Refractive Desugaring Prism Canvas */}
      <Canvas3D
        style={{ position: "absolute", inset: 0 }}
        draw={(ctx, width, height) => {
          const cam = {
            pos: vec3(Math.sin(frame / 130) * 1.6, 1.8, -11.5),
            target: vec3(0, -0.25, 0),
            fov: 40,
            width,
            height,
            centerX: width * 0.5,
            centerY: height * 0.56,
          };
          const basis = buildCameraBasis(cam);

          drawPerspectiveGrid(ctx, basis, -3.2, 16, 1.4, colors.gold, 0.16);

          // Incoming golden beams from left .py pane into center 3D prism
          if (beamT > 0.02) {
            const inOffsets = [-0.9, -0.3, 0.3, 0.9];
            for (let i = 0; i < inOffsets.length; i++) {
              const y = inOffsets[i];
              drawBeam3D(
                ctx,
                [
                  vec3(-4.2, y * 1.15, 0.2),
                  vec3(-1.35, y * 0.45, 0),
                  vec3(0, 0, 0),
                ],
                basis,
                i % 2 === 0 ? colors.gold : colors.purple,
                2.2,
                0.78 * beamT,
              );
              const tOrb = ((frame * 0.028 + i * 0.25) % 1);
              const px = lerp(-4.1, 0, tOrb);
              const py = lerp(y * 1.15, 0, tOrb);
              const p = projectPoint(vec3(px, py, 0.1), basis);
              if (p.visible) {
                drawGlowOrb(ctx, p.x, p.y, 20, colors.gold, 0.8 * beamT);
              }
            }
          }

          // Outgoing refracted cyan/emerald Core IR beams to right pane
          const outT = easeOutCubic(ramp(frame, 95, 160));
          if (outT > 0.02) {
            const outColors = [colors.cyan, colors.green, colors.purple, colors.gold];
            const outY = [-1.05, -0.35, 0.35, 1.05];
            for (let i = 0; i < outY.length; i++) {
              drawBeam3D(
                ctx,
                [
                  vec3(0, 0, 0),
                  vec3(1.5, outY[i] * 0.55, 0),
                  vec3(4.2, outY[i] * 1.15, 0.2),
                ],
                basis,
                outColors[i],
                2.3,
                0.82 * outT,
              );
              const tOrb = ((frame * 0.03 + i * 0.27) % 1);
              const px = lerp(0, 4.1, tOrb);
              const py = lerp(0, outY[i] * 1.15, tOrb);
              const p = projectPoint(vec3(px, py, 0.1), basis);
              if (p.visible) {
                drawGlowOrb(ctx, p.x, p.y, 20, outColors[i], 0.82 * outT);
              }
            }
          }

          // Center rotating 3D faceted desugaring prism + orbital ring
          const faces: Face3D[] = [
            ...buildCrystalFaces(
              vec3(0, 0, 0),
              1.38,
              1.95,
              6,
              { x: 0.22, y: frame * 0.024, z: Math.sin(frame / 80) * 0.12 },
              {
                color: colors.gold,
                alpha: 0.68,
                stroke: "#FFF8DC",
                strokeAlpha: 0.9,
                emissive: 0.42,
                specular: 1.0,
                doubleSided: true,
              },
            ),
            ...buildTorusFaces(
              vec3(0, 0, 0),
              1.95,
              0.06,
              28,
              8,
              { x: 1.18, y: -frame * 0.02, z: 0.3 },
              {
                color: colors.cyan,
                alpha: 0.85,
                stroke: "#FFFFFF",
                strokeAlpha: 0.5,
                emissive: 0.55,
                specular: 0.95,
              },
            ),
          ];

          renderMeshFaces(ctx, faces, basis);

          const coreP = projectPoint(vec3(0, 0, 0), basis);
          if (coreP.visible) {
            drawGlowOrb(
              ctx,
              coreP.x,
              coreP.y,
              95 + Math.sin(frame / 18) * 14,
              colors.gold,
              0.52,
            );
          }
        }}
      />

      {/* Top Centered Kinetic Title */}
      <div
        style={{
          left: GUTTER,
          position: "absolute",
          right: GUTTER,
          top: 90,
        }}
      >
        <KineticTitle
          frame={frame}
          eyebrow="OPTIONAL .PY SURFACE FRONTEND · PYFRONT_DESUGAR"
          title="Expressive syntax, zero VM bloat"
          highlight="zero"
          subtitle="Decorators, PEP 572 walrus :=, lambdas, closures, and bitwise operators lower cleanly into canonical .sp."
          accent={colors.gold}
          align="center"
          size={48}
        />
      </div>

      {/* Left Tilted CSS 3D Optional .py Panel */}
      <div
        style={{
          left: GUTTER,
          perspective: 1400,
          position: "absolute",
          top: 325,
          width: 660,
        }}
      >
        <GlassCard
          accent={colors.gold}
          glow={0.35}
          padding="20px 24px"
          radius={18}
          style={{
            opacity: leftT,
            transform: `rotateY(${lerp(22, 8, leftT)}deg) translateX(${lerp(-40, 0, leftT)}px)`,
          }}
        >
          <div style={{ alignItems: "center", display: "flex", justifyContent: "space-between", marginBottom: 14 }}>
            <Badge color={colors.gold} filled>OPTIONAL .PY SUGAR</Badge>
            <span style={{ color: colors.muted, fontFamily: FONT_MONO, fontSize: 12.5 }}>
              filter_xor.py
            </span>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {PY_LINES.map((line, i) => {
              const lt = easeOutCubic(ramp(frame, 36 + i * 9, 54 + i * 9));
              return (
                <div
                  key={i}
                  style={{
                    alignItems: "center",
                    backgroundColor: line.tag ? hexToRgba(line.color, 0.08) : "transparent",
                    borderLeft: `2.5px solid ${line.tag ? line.color : "transparent"}`,
                    borderRadius: 6,
                    display: "flex",
                    justifyContent: "space-between",
                    opacity: lt,
                    padding: "5px 10px",
                  }}
                >
                  <span
                    style={{
                      color: line.color,
                      fontFamily: FONT_MONO,
                      fontSize: 17,
                      fontWeight: 600,
                      whiteSpace: "pre",
                    }}
                  >
                    {line.text}
                  </span>
                  {line.tag ? (
                    <span
                      style={{
                        color: line.color,
                        fontFamily: FONT_MONO,
                        fontSize: 11.5,
                        fontWeight: 700,
                        letterSpacing: 0.8,
                        opacity: 0.9,
                      }}
                    >
                      {line.tag}
                    </span>
                  ) : null}
                </div>
              );
            })}
          </div>
        </GlassCard>
      </div>

      {/* Right Tilted CSS 3D Lowered Core IR Panel */}
      <div
        style={{
          perspective: 1400,
          position: "absolute",
          right: GUTTER,
          top: 325,
          width: 660,
        }}
      >
        <GlassCard
          accent={colors.cyan}
          glow={0.38}
          padding="20px 24px"
          radius={18}
          sheenPos={ramp(frame, 165, 225)}
          style={{
            opacity: rightT,
            transform: `rotateY(${lerp(-22, -8, rightT)}deg) translateX(${lerp(40, 0, rightT)}px)`,
          }}
        >
          <div style={{ alignItems: "center", display: "flex", justifyContent: "space-between", marginBottom: 14 }}>
            <Badge color={colors.cyan} filled>CORE IR V1 · .SP</Badge>
            <Badge color={colors.green}>0 VM OPCODE EDITS</Badge>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 7 }}>
            {IR_LINES.map((line, i) => {
              const lt = easeOutCubic(ramp(frame, 120 + i * 10, 138 + i * 10));
              return (
                <div
                  key={i}
                  style={{
                    color: line.color,
                    fontFamily: FONT_MONO,
                    fontSize: 15.5,
                    fontWeight: i === 0 ? 500 : 650,
                    opacity: lt,
                    padding: "4px 8px",
                    whiteSpace: "pre",
                  }}
                >
                  {line.text}
                </div>
              );
            })}
          </div>
        </GlassCard>
      </div>

      {/* Bottom Center Pure-Desugar Callout Pill */}
      <div
        style={{
          bottom: 122,
          display: "flex",
          gap: 14,
          justifyContent: "center",
          left: GUTTER,
          opacity: badgeT,
          position: "absolute",
          right: GUTTER,
          transform: `translateY(${lerp(18, 0, badgeT)}px)`,
        }}
      >
        {[
          { label: "@decorator desugaring", color: colors.gold },
          { label: "PEP 572 walrus :=", color: colors.green },
          { label: "lambda + closures", color: colors.purple },
          { label: "<< >> & | ^ ~ bitwise", color: colors.cyan },
          { label: "*args / **kwargs / pos-only", color: colors.teal },
        ].map((pill) => (
          <div
            key={pill.label}
            style={{
              backgroundColor: "rgba(7, 19, 28, 0.85)",
              border: `1px solid ${hexToRgba(pill.color, 0.45)}`,
              borderRadius: 999,
              color: colors.text,
              fontFamily: FONT_DISPLAY,
              fontSize: 15,
              fontWeight: 650,
              padding: "9px 18px",
            }}
          >
            <span style={{ color: pill.color, marginRight: 8 }}>◆</span>
            {pill.label}
          </div>
        ))}
      </div>
    </AbsoluteFill>
  );
};
