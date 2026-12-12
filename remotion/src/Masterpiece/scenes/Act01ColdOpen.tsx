import { AbsoluteFill } from "remotion";
import { Badge } from "../components/Badge";
import { GlassCard } from "../components/GlassCard";
import { Canvas3D } from "../engine3d/Canvas3D";
import {
  buildBoxFaces,
  buildCameraBasis,
  drawBeam3D,
  drawGlowOrb,
  drawPerspectiveGrid,
  projectPoint,
  renderMeshFaces,
  vec3,
  type Face3D,
} from "../engine3d/math3d";
import { COLD_OPEN_TOKENS } from "../script";
import {
  clamp01,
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

export const Act01ColdOpen: React.FC<{ readonly frame: number }> = ({
  frame,
}) => {
  const headlineT = easeOutCubic(ramp(frame, 8, 36));
  const scanProgress = easeInOutCubic(ramp(frame, 55, 290));
  const outputT = easeOutExpo(ramp(frame, 278, 326));
  const brandT = easeOutCubic(ramp(frame, 336, 378));

  const words = ["The", "spaces", "are", "the", "code."];

  return (
    <AbsoluteFill>
      {/* Full-bleed 3D Whitespace Laser-Decode Stage */}
      <Canvas3D
        style={{ position: "absolute", inset: 0 }}
        draw={(ctx, width, height) => {
          const orbit = lerp(-0.32, 0.24, easeInOutCubic(ramp(frame, 0, 450)));
          const camRadius = lerp(12.2, 10.6, easeOutCubic(ramp(frame, 0, 260)));
          const cam = {
            pos: vec3(
              Math.sin(orbit) * camRadius,
              2.6 + Math.sin(frame / 90) * 0.25,
              -Math.cos(orbit) * camRadius,
            ),
            target: vec3(0.4, -0.35, 0),
            fov: 42,
            width,
            height,
            centerX: width * 0.44,
            centerY: height * 0.56,
          };
          const basis = buildCameraBasis(cam);

          drawPerspectiveGrid(ctx, basis, -2.55, 16, 1.35, colors.cyan, 0.22);

          const faces: Face3D[] = [];
          const slabRot = { x: 0.08, y: Math.sin(frame / 140) * 0.06, z: 0 };

          // Floating 3D glass tablet representing hello.sp
          faces.push(
            ...buildBoxFaces(vec3(0, -0.2, 0), vec3(7.4, 3.8, 0.22), slabRot, {
              color: "#0C2533",
              alpha: 0.56,
              stroke: colors.cyan,
              strokeAlpha: 0.58,
              strokeWidth: 1.5,
              emissive: 0.22,
              specular: 0.85,
              doubleSided: true,
            }),
          );

          // 5 rows of proportional 3D unary space-run prisms on the tablet
          const scanY = lerp(1.65, -1.95, scanProgress);
          const rowVisualCounts = [20, 2, 11, 7, 17];
          const rowHexes = [
            colors.cyan,
            colors.teal,
            colors.gold,
            colors.purple,
            colors.green,
          ];

          for (let row = 0; row < COLD_OPEN_TOKENS.length; row++) {
            const ry = 1.25 - row * 0.72;
            const count = rowVisualCounts[row];
            const lit = clamp01((ry - scanY + 0.48) / 0.55);
            const rowHex = rowHexes[row];
            const barPop = easeOutCubic(
              ramp(frame, 20 + row * 10, 48 + row * 10),
            );
            const zDepth = lerp(0.16, 0.42, lit) * barPop;

            for (let col = 0; col < count; col++) {
              const bx = -3.05 + col * 0.31;
              const cubeColor = lit > 0.2 ? rowHex : "#254B5C";
              faces.push(
                ...buildBoxFaces(
                  vec3(bx, ry, -0.18 - zDepth * 0.45),
                  vec3(0.21, 0.24, Math.max(0.05, zDepth)),
                  slabRot,
                  {
                    color: cubeColor,
                    alpha: lerp(0.42, 0.94, lit) * barPop,
                    stroke: lit > 0.2 ? "#E8FFFF" : colors.cyan,
                    strokeAlpha: lerp(0.2, 0.7, lit) * barPop,
                    strokeWidth: 0.9,
                    emissive: lerp(0.18, 0.55, lit),
                    specular: 0.9,
                  },
                ),
              );
            }
          }

          renderMeshFaces(ctx, faces, basis);

          // Glowing 3D Laser Scanner Beam sweeping vertically down the .sp tablet
          if (scanProgress > 0.01 && scanProgress < 0.99) {
            drawBeam3D(
              ctx,
              [vec3(-3.95, scanY, -0.58), vec3(3.95, scanY, -0.58)],
              basis,
              colors.cyan,
              3.2,
              0.95,
            );
            const leftP = projectPoint(vec3(-3.8, scanY, -0.58), basis);
            const rightP = projectPoint(vec3(3.8, scanY, -0.58), basis);
            if (leftP.visible) drawGlowOrb(ctx, leftP.x, leftP.y, 44, colors.cyan, 0.85);
            if (rightP.visible) drawGlowOrb(ctx, rightP.x, rightP.y, 44, colors.cyan, 0.85);
          }

          // Volumetric bloom orbs at active lit rows
          for (let row = 0; row < COLD_OPEN_TOKENS.length; row++) {
            const ry = 1.25 - row * 0.72;
            const lit = clamp01((ry - scanY + 0.48) / 0.55);
            if (lit > 0.4) {
              const pt = projectPoint(vec3(3.25, ry, -0.35), basis);
              if (pt.visible) {
                drawGlowOrb(ctx, pt.x, pt.y, 32 * lit, rowHexes[row], 0.55 * lit);
              }
            }
          }

          // Output projection beam into result card
          if (outputT > 0.05) {
            drawBeam3D(
              ctx,
              [
                vec3(3.6, -0.2, -0.3),
                vec3(4.9, 0.35, -0.45),
                vec3(6.2, 0.85, -0.2),
              ],
              basis,
              colors.green,
              2.6,
              0.85 * outputT,
            );
          }
        }}
      />

      {/* Top Kinetic Opening Title */}
      <div
        style={{
          alignItems: "center",
          display: "flex",
          flexDirection: "column",
          left: GUTTER,
          position: "absolute",
          right: GUTTER,
          top: 52,
        }}
      >
        <div style={{ opacity: headlineT }}>
          <Badge color={colors.cyan} filled>
            SPACELANG · CANONICAL V1 SOURCE (.SP)
          </Badge>
        </div>

        <div
          style={{
            display: "flex",
            gap: 20,
            marginTop: 18,
          }}
        >
          {words.map((w, idx) => {
            const t = easeOutCubic(ramp(frame, 10 + idx * 5, 26 + idx * 5));
            const highlight = w === "spaces" || w === "code.";
            return (
              <span
                key={w}
                style={{
                  color: highlight ? colors.cyan : colors.text,
                  display: "inline-block",
                  fontFamily: FONT_DISPLAY,
                  fontSize: 74,
                  fontWeight: 850,
                  letterSpacing: -2.2,
                  lineHeight: 1.04,
                  opacity: t,
                  textShadow: highlight
                    ? `0 0 36px ${hexToRgba(colors.cyan, 0.5)}`
                    : "0 10px 30px rgba(0,0,0,0.55)",
                  transform: `translateY(${lerp(26, 0, t)}px)`,
                }}
              >
                {w}
              </span>
            );
          })}
        </div>
      </div>

      {/* Right-Hand Live Decoded Token Rail */}
      <div
        style={{
          display: "flex",
          flexDirection: "column",
          gap: 12,
          position: "absolute",
          right: GUTTER,
          top: 256,
          width: 470,
        }}
      >
        <div
          style={{
            color: colors.muted,
            fontFamily: FONT_MONO,
            fontSize: 13,
            fontWeight: 700,
            letterSpacing: 2.4,
            opacity: easeOutCubic(ramp(frame, 40, 62)),
            textTransform: "uppercase",
          }}
        >
          LIVE UNARY SPACE-RUN DECODER
        </div>

        {COLD_OPEN_TOKENS.map((tok, idx) => {
          const activateAt = 68 + idx * 42;
          const active = easeOutCubic(ramp(frame, activateAt, activateAt + 18));
          const hex = colors[tok.tone];
          return (
            <GlassCard
              key={tok.label}
              accent={hex}
              glow={active * 0.42}
              padding="12px 18px"
              radius={14}
              style={{
                opacity: 0.24 + active * 0.76,
                transform: `translateX(${lerp(24, 0, active)}px) scale(${lerp(0.96, 1, active)})`,
              }}
            >
              <div
                style={{
                  alignItems: "center",
                  display: "flex",
                  justifyContent: "space-between",
                }}
              >
                <div style={{ alignItems: "center", display: "flex", gap: 12 }}>
                  <span
                    style={{
                      backgroundColor: hexToRgba(hex, 0.18),
                      border: `1px solid ${hexToRgba(hex, 0.55)}`,
                      borderRadius: 8,
                      color: hex,
                      fontFamily: FONT_MONO,
                      fontSize: 14,
                      fontWeight: 800,
                      minWidth: 96,
                      padding: "4px 8px",
                      textAlign: "center",
                    }}
                  >
                    {tok.spaces} {tok.spaces === 1 ? "space" : "spaces"}
                  </span>
                  <span
                    style={{
                      color: colors.text,
                      fontFamily: FONT_MONO,
                      fontSize: 16,
                      fontWeight: 700,
                    }}
                  >
                    {tok.label}
                  </span>
                </div>
                <span
                  style={{
                    color: colors.textDim,
                    fontFamily: FONT_MONO,
                    fontSize: 13.5,
                  }}
                >
                  {tok.detail}
                </span>
              </div>
            </GlassCard>
          );
        })}

        {/* Projected Output Terminal Card */}
        <GlassCard
          accent={colors.green}
          glow={outputT * 0.65}
          padding="16px 20px"
          radius={16}
          sheenPos={ramp(frame, 290, 355)}
          style={{
            marginTop: 6,
            opacity: outputT,
            transform: `translateY(${lerp(18, 0, outputT)}px)`,
          }}
        >
          <div
            style={{
              alignItems: "center",
              display: "flex",
              justifyContent: "space-between",
            }}
          >
            <div>
              <div
                style={{
                  color: colors.green,
                  fontFamily: FONT_MONO,
                  fontSize: 12,
                  fontWeight: 700,
                  letterSpacing: 2.2,
                }}
              >
                STDOUT · HELLO.SP
              </div>
              <div
                style={{
                  color: colors.text,
                  fontFamily: FONT_MONO,
                  fontSize: 28,
                  fontWeight: 800,
                  marginTop: 4,
                  textShadow: `0 0 22px ${hexToRgba(colors.green, 0.45)}`,
                }}
              >
                Hello, world!
              </div>
            </div>
            <Badge color={colors.green} filled>
              EXIT 0
            </Badge>
          </div>
        </GlassCard>
      </div>

      {/* Bottom-Left Brand Anchor Stamp */}
      <div
        style={{
          bottom: 118,
          left: GUTTER,
          opacity: brandT,
          position: "absolute",
          transform: `translateY(${lerp(16, 0, brandT)}px)`,
        }}
      >
        <div
          style={{
            color: colors.text,
            fontFamily: FONT_DISPLAY,
            fontSize: 34,
            fontWeight: 850,
            letterSpacing: 5,
          }}
        >
          SPACE<span style={{ color: colors.cyan }}>LANG</span>
        </div>
        <div
          style={{
            color: colors.textDim,
            fontFamily: FONT_MONO,
            fontSize: 14,
            letterSpacing: 1.5,
            marginTop: 4,
          }}
        >
          COMPILER · 4 VMs · STUDIO · SELF-HOSTING FIXED POINT
        </div>
      </div>
    </AbsoluteFill>
  );
};
