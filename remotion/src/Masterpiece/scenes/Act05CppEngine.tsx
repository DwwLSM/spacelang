import { AbsoluteFill } from "remotion";
import { Badge } from "../components/Badge";
import { GlassCard } from "../components/GlassCard";
import { KineticTitle } from "../components/KineticTitle";
import { Canvas3D } from "../engine3d/Canvas3D";
import {
  buildBoxFaces,
  buildCameraBasis,
  buildTorusFaces,
  drawBeam3D,
  drawGlowOrb,
  drawPerspectiveGrid,
  projectPoint,
  renderMeshFaces,
  vec3,
  type Face3D,
} from "../engine3d/math3d";
import { PERF_BENCHMARKS } from "../script";
import {
  colors,
  easeInOutCubic,
  easeOutCubic,
  easeOutExpo,
  FONT_DISPLAY,
  FONT_MONO,
  GUTTER,
  hexToRgba,
  lerp,
  ramp,
} from "../theme";

export const Act05CppEngine: React.FC<{ readonly frame: number }> = ({
  frame,
}) => {
  // Phase A (0..250): 3D 24-byte Flat Instr + Vectorcall Turbine Pipeline
  // Phase B (250..600): 3D Isometric Rising Benchmark Bar Arena (up to 114.7x)
  const phaseMix = easeInOutCubic(ramp(frame, 232, 272));
  const phaseAOpacity = 1 - phaseMix;
  const phaseBOpacity = phaseMix;
  const barsRise = easeOutExpo(ramp(frame, 266, 376));
  const heroSpeedup = lerp(1, 114.7, barsRise);

  return (
    <AbsoluteFill>
      {/* Full-bleed 3D Hardware Pipeline + 3D Benchmark Bar Arena */}
      <Canvas3D
        style={{ position: "absolute", inset: 0 }}
        draw={(ctx, width, height) => {
          const camYaw = lerp(-0.22, 0.28, easeInOutCubic(ramp(frame, 235, 595)));
          const cam = {
            pos: vec3(
              Math.sin(camYaw) * lerp(13.8, 16.0, phaseMix),
              lerp(2.4, 4.9, phaseMix),
              -Math.cos(camYaw) * lerp(13.8, 16.0, phaseMix),
            ),
            target: vec3(0, lerp(-0.15, 0.45, phaseMix), 0),
            fov: 39,
            width,
            height,
            centerX: width * 0.5,
            centerY: height * lerp(0.49, 0.47, phaseMix),
          };
          const basis = buildCameraBasis(cam);

          drawPerspectiveGrid(ctx, basis, -2.55, 18, 1.4, colors.gold, 0.2);

          const faces: Face3D[] = [];

          // PHASE A: 24-Byte Metallic Cubes blazing through 3 Vectorcall/Goto 3D Rings
          if (phaseAOpacity > 0.02) {
            const gateXs = [-2.4, 0.0, 2.4];
            const gateColors = [colors.cyan, colors.gold, colors.green];

            for (let g = 0; g < gateXs.length; g++) {
              faces.push(
                ...buildTorusFaces(
                  vec3(gateXs[g], -0.25, 0),
                  1.48,
                  0.09,
                  26,
                  8,
                  { x: 0, y: Math.PI * 0.5, z: frame * 0.03 * (g % 2 === 0 ? 1 : -1) },
                  {
                    color: gateColors[g],
                    alpha: 0.85 * phaseAOpacity,
                    stroke: "#FFFFFF",
                    strokeAlpha: 0.5 * phaseAOpacity,
                    emissive: 0.55,
                    specular: 1,
                  },
                ),
              );
            }

            // Stream of compact 24-byte flat Instr metallic gold cubes flying fast
            for (let c = 0; c < 11; c++) {
              const t = ((frame * 0.024 + c / 11) % 1);
              const x = lerp(-6.2, 6.2, t);
              const bob = Math.sin(t * Math.PI * 4 + c) * 0.14;
              faces.push(
                ...buildBoxFaces(
                  vec3(x, -0.25 + bob, 0),
                  vec3(0.58, 0.42, 0.42),
                  { x: frame * 0.025 + c, y: frame * 0.04 + c, z: 0 },
                  {
                    color: colors.gold,
                    alpha: 0.92 * phaseAOpacity,
                    stroke: "#FFF6D8",
                    strokeAlpha: 0.85 * phaseAOpacity,
                    strokeWidth: 1.2,
                    emissive: 0.46,
                    specular: 1.0,
                  },
                ),
              );
            }

            // Legacy slow scattered heap cubes above (coral, jittery, dragging)
            for (let s = 0; s < 5; s++) {
              const t = ((frame * 0.0055 + s / 5) % 1);
              const x = lerp(-5.5, 5.5, t);
              const y = 2.0 + Math.sin(s * 2.1) * 0.3;
              faces.push(
                ...buildBoxFaces(
                  vec3(x, y, 0.8),
                  vec3(0.76, 0.34, 0.62),
                  { x: 0.3, y: s + frame * 0.006, z: 0.2 },
                  {
                    color: colors.coral,
                    alpha: 0.45 * phaseAOpacity,
                    stroke: colors.coral,
                    strokeAlpha: 0.72 * phaseAOpacity,
                    emissive: 0.22,
                    doubleSided: true,
                  },
                ),
              );
            }

            drawBeam3D(
              ctx,
              [vec3(-6.4, -0.25, 0), vec3(6.4, -0.25, 0)],
              basis,
              colors.gold,
              3.2,
              0.7 * phaseAOpacity,
            );
          }

          // PHASE B: 3D Isometric Rising Benchmark Bar Monoliths (ascending left -> right to 114.7x)
          const orderedBars = [...PERF_BENCHMARKS].reverse();
          if (phaseBOpacity > 0.02) {
            const count = orderedBars.length;
            const spacing = 1.54;
            const startX = -((count - 1) * spacing) * 0.5;

            for (let i = 0; i < count; i++) {
              const bm = orderedBars[i];
              const isPeak = i === count - 1;
              const barDelay = easeOutExpo(
                ramp(frame, 265 + i * 11, 345 + i * 11),
              );
              const h = (bm.speedup / 114.7) * 4.9 * barDelay * phaseBOpacity;
              const bx = startX + i * spacing;

              faces.push(
                ...buildBoxFaces(
                  vec3(bx, -2.55 + h * 0.5, 0),
                  vec3(0.95, Math.max(0.08, h), 0.95),
                  { x: 0, y: 0.14, z: 0 },
                  {
                    color: bm.color,
                    alpha: 0.88 * phaseBOpacity,
                    stroke: "#FFFFFF",
                    strokeAlpha: 0.68 * phaseBOpacity,
                    strokeWidth: 1.4,
                    emissive: isPeak ? 0.52 : 0.38,
                    specular: 0.95,
                  },
                ),
              );
            }
          }

          renderMeshFaces(ctx, faces, basis);

          // Phase B glowing bar labels projected right above & neatly below each 3D monolith
          if (phaseBOpacity > 0.15) {
            const count = orderedBars.length;
            const spacing = 1.54;
            const startX = -((count - 1) * spacing) * 0.5;

            ctx.save();
            ctx.textAlign = "center";
            for (let i = 0; i < count; i++) {
              const bm = orderedBars[i];
              const isPeak = i === count - 1;
              const barDelay = easeOutExpo(
                ramp(frame, 265 + i * 11, 345 + i * 11),
              );
              const h = (bm.speedup / 114.7) * 4.9 * barDelay * phaseBOpacity;
              const bx = startX + i * spacing;
              const topP = projectPoint(vec3(bx, -2.55 + h + 0.45, 0), basis);
              const baseP = projectPoint(vec3(bx, -2.55, -0.82), basis);

              if (topP.visible && barDelay > 0.3) {
                if (isPeak) {
                  drawGlowOrb(ctx, topP.x, topP.y + 16, 76, colors.gold, 0.6 * phaseBOpacity);
                }
                ctx.fillStyle = bm.color;
                ctx.font = `800 ${isPeak ? 28 : 22}px ${FONT_MONO}`;
                ctx.globalAlpha = phaseBOpacity * barDelay;
                ctx.fillText(`${(bm.speedup * barDelay).toFixed(1)}×`, topP.x, topP.y);
                ctx.fillStyle = colors.textDim;
                ctx.font = `600 13px ${FONT_MONO}`;
                ctx.fillText(`${bm.nsPerInstr} ns/i`, topP.x, topP.y + 18);
              }
              if (baseP.visible) {
                ctx.fillStyle = colors.text;
                ctx.font = `700 14.5px ${FONT_MONO}`;
                ctx.globalAlpha = phaseBOpacity;
                ctx.fillText(bm.name, baseP.x, baseP.y + 20);
              }
            }
            ctx.restore();
          }
        }}
      />

      {/* Top Header Strip */}
      <div
        style={{
          alignItems: "flex-start",
          display: "flex",
          justifyContent: "space-between",
          left: GUTTER,
          position: "absolute",
          right: GUTTER,
          top: 90,
        }}
      >
        <KineticTitle
          frame={frame}
          eyebrow="C++17 STATELESS VM + STANDALONE SPVM"
          title={
            phaseMix < 0.5
              ? "24-byte flat Instr turbine"
              : "Up to 114.7× faster execution"
          }
          highlight={phaseMix < 0.5 ? "24-byte" : "114.7×"}
          subtitle="Flat 24B structs, dense 0-based tables, PEP 590 Vectorcall, and GCC/Clang computed-goto dispatch."
          accent={colors.gold}
          size={48}
        />

        {/* Big Speedup Hero Pill */}
        <GlassCard
          accent={colors.gold}
          glow={0.48}
          padding="16px 26px"
          radius={18}
          sheenPos={ramp(frame, 340, 405)}
          style={{
            minWidth: 310,
            opacity: easeOutCubic(ramp(frame, 24, 55)),
            textAlign: "right",
          }}
        >
          <div style={{ color: colors.gold, fontFamily: FONT_MONO, fontSize: 13, fontWeight: 700, letterSpacing: 2 }}>
            {phaseMix < 0.5 ? "INSTRUCTION SIZE" : "PEAK SPEEDUP VS PY VM"}
          </div>
          <div
            style={{
              color: colors.text,
              fontFamily: FONT_DISPLAY,
              fontSize: 54,
              fontWeight: 900,
              letterSpacing: -2,
              lineHeight: 1.05,
              marginTop: 4,
              textShadow: `0 0 30px ${hexToRgba(colors.gold, 0.5)}`,
            }}
          >
            {phaseMix < 0.5 ? "24 Bytes" : `${heroSpeedup.toFixed(1)}×`}
          </div>
          <div style={{ color: colors.textDim, fontFamily: FONT_MONO, fontSize: 13, marginTop: 4 }}>
            {phaseMix < 0.5 ? "cache-packed · zero vector heap" : "7.2–7.4 ns / instr · docs/PERF.md"}
          </div>
        </GlassCard>
      </div>

      {/* Phase A Bottom Architecture Gate Cards */}
      {phaseAOpacity > 0.02 ? (
        <div
          style={{
            bottom: 122,
            display: "grid",
            gap: 18,
            gridTemplateColumns: "repeat(3, 1fr)",
            left: GUTTER,
            opacity: phaseAOpacity,
            position: "absolute",
            right: GUTTER,
          }}
        >
          {[
            {
              title: "Dense 0-Based Tables",
              desc: "O(1) array dispatch for names, funcs & builtins (0..30) — no hash lookups.",
              color: colors.cyan,
            },
            {
              title: "PEP 590 Vectorcall",
              desc: "Zero-tuple scratch slot calls for builtins, methods & positional closures.",
              color: colors.gold,
            },
            {
              title: "Computed-Goto + spvm",
              desc: "Direct threaded GCC/Clang dispatch + standalone Python-free native/spvm.",
              color: colors.green,
            },
          ].map((item, idx) => {
            const ct = easeOutCubic(ramp(frame, 48 + idx * 24, 78 + idx * 24));
            return (
              <GlassCard
                key={item.title}
                accent={item.color}
                glow={0.3}
                padding="16px 20px"
                radius={16}
                style={{
                  opacity: ct,
                  transform: `translateY(${lerp(22, 0, ct)}px)`,
                }}
              >
                <Badge color={item.color} filled>{`STAGE 0${idx + 1}`}</Badge>
                <div style={{ color: colors.text, fontFamily: FONT_DISPLAY, fontSize: 20, fontWeight: 750, marginTop: 10 }}>
                  {item.title}
                </div>
                <div style={{ color: colors.textDim, fontFamily: FONT_DISPLAY, fontSize: 14.5, lineHeight: 1.4, marginTop: 5 }}>
                  {item.desc}
                </div>
              </GlassCard>
            );
          })}
        </div>
      ) : null}

      {/* Phase B Standalone spvm Badge Footer */}
      {phaseBOpacity > 0.1 ? (
        <div
          style={{
            bottom: 118,
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            left: GUTTER,
            opacity: phaseBOpacity,
            position: "absolute",
            right: GUTTER,
          }}
        >
          <Badge color={colors.gold}>
            MEASURED ON GCC -O2 COMPUTED-GOTO · 7 REAL WORKLOADS
          </Badge>
          <Badge color={colors.green} filled>
            + STANDALONE NATIVE/SPVM · ZERO PYTHON RUNTIME REQUIRED
          </Badge>
        </div>
      ) : null}
    </AbsoluteFill>
  );
};
