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
import { HARDENING_RINGS } from "../script";
import {
  colors,
  easeInOutCubic,
  easeOutCubic,
  FONT_DISPLAY,
  FONT_MONO,
  GUTTER,
  lerp,
  ramp,
} from "../theme";

export const Act08Fortress: React.FC<{ readonly frame: number }> = ({
  frame,
}) => {
  const testCount = Math.round(
    lerp(0, 534, easeOutCubic(ramp(frame, 180, 290))),
  );

  return (
    <AbsoluteFill>
      {/* Left 3D Concentric Security Fortress Canvas */}
      <Canvas3D
        style={{ position: "absolute", inset: 0 }}
        draw={(ctx, width, height) => {
          const orbit = lerp(-0.35, 0.3, easeInOutCubic(ramp(frame, 0, 480)));
          const cam = {
            pos: vec3(Math.sin(orbit) * 12.8, 3.1, -Math.cos(orbit) * 12.8),
            target: vec3(0, 0, 0),
            fov: 40,
            width,
            height,
            centerX: width * 0.29,
            centerY: height * 0.53,
          };
          const basis = buildCameraBasis(cam);

          drawPerspectiveGrid(ctx, basis, -3.5, 16, 1.4, colors.green, 0.2);

          const faces: Face3D[] = [];

          // Central protected core crystal
          faces.push(
            ...buildCrystalFaces(
              vec3(0, 0, 0),
              1.1,
              1.55,
              8,
              { x: 0.14, y: frame * 0.02, z: 0 },
              {
                color: colors.green,
                alpha: 0.85,
                stroke: "#ECFFF7",
                strokeAlpha: 0.92,
                emissive: 0.5,
                specular: 1.0,
                doubleSided: true,
              },
            ),
          );

          // 4 Concentric Counter-Rotating 3D Defense Shield Rings
          const ringRadii = [1.85, 2.45, 3.05, 3.65];
          const ringTilts = [
            { x: 0.55, y: frame * 0.028, z: 0.2 },
            { x: -0.62, y: -frame * 0.023, z: 0.48 },
            { x: 0.35, y: frame * 0.019, z: -0.58 },
            { x: 1.15, y: -frame * 0.015, z: 0.18 },
          ];

          for (let i = 0; i < HARDENING_RINGS.length; i++) {
            const appear = easeOutCubic(ramp(frame, 18 + i * 24, 52 + i * 24));
            if (appear <= 0.02) continue;
            faces.push(
              ...buildTorusFaces(
                vec3(0, 0, 0),
                ringRadii[i] * lerp(0.5, 1, appear),
                0.085,
                30,
                8,
                ringTilts[i],
                {
                  color: HARDENING_RINGS[i].color,
                  alpha: 0.86 * appear,
                  stroke: "#FFFFFF",
                  strokeAlpha: 0.45 * appear,
                  emissive: 0.5,
                  specular: 0.95,
                },
              ),
            );
          }

          renderMeshFaces(ctx, faces, basis);

          // Incoming red threat probes cleanly deflected by outer emerald ring!
          for (let p = 0; p < 3; p++) {
            const cycle = ((frame * 0.018 + p * 0.33) % 1);
            const angle = p * 2.1 + 0.6;
            const sx = Math.cos(angle) * 6.4;
            const sy = Math.sin(angle * 0.7) * 2.2;
            const hitX = Math.cos(angle) * 3.65;
            const hitY = Math.sin(angle * 0.7) * 1.3;

            if (cycle < 0.6) {
              const t = cycle / 0.6;
              const cur = vec3(lerp(sx, hitX, t), lerp(sy, hitY, t), 0);
              const tail = vec3(
                lerp(sx, hitX, Math.max(0, t - 0.25)),
                lerp(sy, hitY, Math.max(0, t - 0.25)),
                0,
              );
              drawBeam3D(ctx, [tail, cur], basis, colors.coral, 2.5, 0.9);
            } else {
              const flash = 1 - (cycle - 0.6) / 0.4;
              const hitP = projectPoint(vec3(hitX, hitY, 0), basis);
              if (hitP.visible) {
                drawGlowOrb(ctx, hitP.x, hitP.y, 64 * flash, colors.green, 0.85 * flash);
              }
            }
          }

          const coreP = projectPoint(vec3(0, 0, 0), basis);
          if (coreP.visible) {
            drawGlowOrb(ctx, coreP.x, coreP.y, 105, colors.green, 0.45);
          }
        }}
      />

      {/* Bottom-Left Verified Test Counter Badge */}
      <div
        style={{
          bottom: 122,
          left: GUTTER,
          opacity: easeOutCubic(ramp(frame, 160, 200)),
          position: "absolute",
          width: 470,
        }}
      >
        <GlassCard accent={colors.gold} glow={0.45} padding="16px 22px" radius={16}>
          <div style={{ alignItems: "center", display: "flex", justifyContent: "space-between" }}>
            <div>
              <div style={{ color: colors.gold, fontFamily: FONT_MONO, fontSize: 12.5, fontWeight: 700, letterSpacing: 2 }}>
                CROSS-PLATFORM CI MATRIX
              </div>
              <div style={{ color: colors.text, fontFamily: FONT_DISPLAY, fontSize: 38, fontWeight: 900, lineHeight: 1.08, marginTop: 4 }}>
                {testCount}+ <span style={{ color: colors.green, fontSize: 22 }}>tests</span>
              </div>
            </div>
            <div style={{ textAlign: "right" }}>
              <Badge color={colors.green} filled>PY 3.10–3.14</Badge>
              <div style={{ color: colors.textDim, fontFamily: FONT_MONO, fontSize: 12, marginTop: 6 }}>
                Linux · macOS · Windows
              </div>
            </div>
          </div>
        </GlassCard>
      </div>

      {/* Right Column: Title + 4 Defense-in-Depth Hardening Cards */}
      <div
        style={{
          display: "flex",
          flexDirection: "column",
          position: "absolute",
          right: GUTTER,
          top: 90,
          width: 820,
        }}
      >
        <KineticTitle
          frame={frame}
          eyebrow="PR #24 ARCHITECTURE HARDENING · BATCHES 1–4"
          title="Defense in depth, verified"
          highlight="depth,"
          subtitle="End-to-end security and memory-safety hardening across the sandbox, C++ VMs, local web server, and release pipeline."
          accent={colors.green}
          size={46}
        />

        <div
          style={{
            display: "grid",
            gap: 16,
            gridTemplateColumns: "repeat(2, 1fr)",
            marginTop: 26,
          }}
        >
          {HARDENING_RINGS.map((ring, idx) => {
            const ct = easeOutCubic(
              ramp(frame, 44 + idx * 32, 74 + idx * 32),
            );
            return (
              <GlassCard
                key={ring.title}
                accent={ring.color}
                glow={0.34}
                padding="18px 20px"
                radius={16}
                sheenPos={ramp(frame, 140 + idx * 55, 195 + idx * 55)}
                style={{
                  opacity: ct,
                  transform: `translateY(${lerp(24, 0, ct)}px)`,
                }}
              >
                <div style={{ alignItems: "center", display: "flex", justifyContent: "space-between", marginBottom: 10 }}>
                  <Badge color={ring.color} filled>{ring.badge}</Badge>
                  <span style={{ color: ring.color, fontFamily: FONT_MONO, fontSize: 13, fontWeight: 800 }}>
                    RING 0{idx + 1}
                  </span>
                </div>
                <div style={{ color: colors.text, fontFamily: FONT_DISPLAY, fontSize: 20, fontWeight: 800, marginBottom: 10 }}>
                  {ring.title}
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  {ring.items.map((item) => (
                    <div
                      key={item}
                      style={{
                        color: colors.textDim,
                        display: "flex",
                        fontFamily: FONT_MONO,
                        fontSize: 13,
                        gap: 8,
                        lineHeight: 1.35,
                      }}
                    >
                      <span style={{ color: ring.color }}>▸</span>
                      <span>{item}</span>
                    </div>
                  ))}
                </div>
              </GlassCard>
            );
          })}
        </div>
      </div>
    </AbsoluteFill>
  );
};
