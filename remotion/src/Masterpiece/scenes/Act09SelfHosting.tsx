import { AbsoluteFill } from "remotion";
import { Badge } from "../components/Badge";
import { GlassCard } from "../components/GlassCard";
import { KineticTitle } from "../components/KineticTitle";
import { Canvas3D } from "../engine3d/Canvas3D";
import {
  buildCameraBasis,
  buildCrystalFaces,
  buildMobiusRibbonFaces,
  buildTorusFaces,
  drawBeam3D,
  drawGlowOrb,
  drawPerspectiveGrid,
  projectPoint,
  renderMeshFaces,
  rotate3,
  vec3,
  type Face3D,
  type Vec3,
} from "../engine3d/math3d";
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
  mixHex,
  ramp,
} from "../theme";

const STAGES = [
  {
    id: "STAGE 0",
    title: "Bootstrap Seed",
    detail: "pyfront.py → spc1.sp → compiler1",
    color: colors.cyan,
    angle: Math.PI * 0.92,
    at: 48,
  },
  {
    id: "STAGE 1",
    title: "Self-Compile #1",
    detail: "compiler1(spc.py) → spc2.sp (501 KB)",
    color: colors.gold,
    angle: Math.PI * 0.16,
    at: 135,
  },
  {
    id: "STAGE 2",
    title: "Self-Compile #2",
    detail: "compiler2(spc.py) → spc3.sp (501 KB)",
    color: colors.green,
    angle: Math.PI * 1.56,
    at: 225,
  },
] as const;

const mobiusColorAt = (u: number): string => {
  if (u < 0.33) return mixHex(colors.cyan, colors.gold, u / 0.33);
  if (u < 0.67) return mixHex(colors.gold, colors.green, (u - 0.33) / 0.34);
  return mixHex(colors.green, colors.cyan, (u - 0.67) / 0.33);
};

export const Act09SelfHosting: React.FC<{ readonly frame: number }> = ({
  frame,
}) => {
  const lockT = easeOutExpo(ramp(frame, 305, 368));
  const shockwaveT = ramp(frame, 308, 378);

  return (
    <AbsoluteFill>
      {/* Monumental 3D Twisted Metallic-Glass Ouroboros Möbius Climax (Concept Keyframe 2) */}
      <Canvas3D
        style={{ position: "absolute", inset: 0 }}
        draw={(ctx, width, height) => {
          const orbit = lerp(-0.28, 0.32, easeInOutCubic(ramp(frame, 0, 540)));
          const dolly = lerp(15.4, 13.6, easeInOutCubic(ramp(frame, 240, 420)));
          const cam = {
            pos: vec3(Math.sin(orbit) * dolly, 3.2 + Math.sin(frame / 100) * 0.3, -Math.cos(orbit) * dolly),
            target: vec3(0, -0.2, 0),
            fov: 42,
            width,
            height,
            centerX: width * 0.5,
            centerY: height * 0.505,
          };
          const basis = buildCameraBasis(cam);

          drawPerspectiveGrid(ctx, basis, -3.55, 18, 1.45, colors.cyan, 0.2);

          const ringRot = {
            x: 0.42 + Math.sin(frame / 140) * 0.08,
            y: frame * 0.011,
            z: 0.16,
          };

          const faces: Face3D[] = [
            // 1. Twisted 3D Metallic-Glass Ouroboros Möbius Ribbon
            ...buildMobiusRibbonFaces(
              vec3(0, 0, 0),
              3.25,
              0.56,
              54,
              4,
              ringRot,
              mobiusColorAt,
              0.68,
            ),
            // 2. Outer translucent luminous orbital halo track
            ...buildTorusFaces(
              vec3(0, 0, 0),
              3.88,
              0.045,
              44,
              6,
              { x: ringRot.x + 0.12, y: -frame * 0.008, z: ringRot.z - 0.12 },
              {
                color: colors.gold,
                alpha: 0.52,
                stroke: "#FFF6D6",
                strokeAlpha: 0.38,
                emissive: 0.5,
              },
            ),
            // 3. Central 3D Faceted Emerald-Gold SHA-256 Fixed-Point Prism
            ...buildCrystalFaces(
              vec3(0, 0, 0),
              0.92 + lockT * 0.3,
              1.35 + lockT * 0.36,
              6,
              { x: 0.18, y: -frame * 0.032, z: 0 },
              {
                color: lockT > 0.3 ? colors.green : colors.gold,
                alpha: 0.88,
                stroke: "#FFFFFF",
                strokeAlpha: 0.94,
                emissive: 0.48 + lockT * 0.34,
                specular: 1.0,
                doubleSided: true,
              },
            ),
          ];

          renderMeshFaces(ctx, faces, basis);

          // 3 Glowing Orbital Stage Nodes + Converging Fiber-Optic Streams into the Central Prism
          const nodePositions: Vec3[] = STAGES.map((st) => {
            const local = vec3(
              Math.cos(st.angle) * 3.25,
              Math.sin(st.angle * 0.5) * 0.25,
              Math.sin(st.angle) * 3.25,
            );
            return rotate3(local, ringRot);
          });

          for (let i = 0; i < STAGES.length; i++) {
            const st = STAGES[i];
            const nodeAppear = easeOutCubic(ramp(frame, st.at, st.at + 36));
            if (nodeAppear <= 0.02) continue;
            const pos = nodePositions[i];
            const pt = projectPoint(pos, basis);
            if (pt.visible) {
              drawGlowOrb(ctx, pt.x, pt.y, 72 * nodeAppear, st.color, 0.92 * nodeAppear);
            }

            // Converging fiber-optic beam into the central crystal
            const mid = vec3(pos.x * 0.5, pos.y * 0.5 + 0.55, pos.z * 0.5);
            drawBeam3D(
              ctx,
              [pos, mid, vec3(0, 0, 0)],
              basis,
              st.color,
              i > 0 ? 2.8 : 2.1,
              0.85 * nodeAppear,
            );

            // Flowing spark particles orbiting the Ouroboros loop
            for (let k = 0; k < 6; k++) {
              const u = ((st.angle / (Math.PI * 2) + frame * 0.008 + k * 0.055) % 1) * Math.PI * 2;
              const orbLocal = vec3(Math.cos(u) * 3.55, Math.sin(u * 2) * 0.32, Math.sin(u) * 3.55);
              const orbWorld = rotate3(orbLocal, ringRot);
              const op = projectPoint(orbWorld, basis);
              if (op.visible) {
                drawGlowOrb(ctx, op.x, op.y, 14, st.color, 0.72 * nodeAppear);
              }
            }
          }

          // Central prism bloom + expanding golden-emerald fixed-point shockwave!
          const centerP = projectPoint(vec3(0, 0, 0), basis);
          if (centerP.visible) {
            drawGlowOrb(
              ctx,
              centerP.x,
              centerP.y,
              95 + lockT * 85,
              lockT > 0.3 ? colors.green : colors.gold,
              0.55 + lockT * 0.4,
            );
            if (shockwaveT > 0.01 && shockwaveT < 0.99) {
              ctx.save();
              ctx.globalCompositeOperation = "lighter";
              ctx.strokeStyle = hexToRgba(colors.green, (1 - shockwaveT) * 0.85);
              ctx.lineWidth = 5 * (1 - shockwaveT) + 1;
              ctx.beginPath();
              ctx.arc(centerP.x, centerP.y, shockwaveT * 380, 0, Math.PI * 2);
              ctx.stroke();
              ctx.restore();
            }
          }
        }}
      />

      {/* Top Centered Climax Title */}
      <div style={{ left: GUTTER, position: "absolute", right: GUTTER, top: 72 }}>
        <KineticTitle
          frame={frame}
          eyebrow="THREE-STAGE COMPILER BOOTSTRAP · PYTHON-FREE"
          title="The self-hosting fixed point"
          highlight="fixed"
          subtitle="SpaceLang's native compiler compiles its own source twice — proving byte-identical convergence."
          accent={colors.gold}
          align="center"
          size={50}
        />
      </div>

      {/* Floating Side Stage Cards */}
      <div
        style={{
          display: "flex",
          flexDirection: "column",
          gap: 16,
          left: GUTTER,
          position: "absolute",
          top: 326,
          width: 410,
        }}
      >
        {STAGES.slice(0, 2).map((st) => {
          const t = easeOutCubic(ramp(frame, st.at, st.at + 26));
          return (
            <GlassCard
              key={st.id}
              accent={st.color}
              glow={0.36}
              padding="16px 20px"
              radius={16}
              style={{
                opacity: t,
                transform: `translateX(${lerp(-32, 0, t)}px)`,
              }}
            >
              <Badge color={st.color} filled>{st.id}</Badge>
              <div style={{ color: colors.text, fontFamily: FONT_DISPLAY, fontSize: 21, fontWeight: 800, marginTop: 10 }}>
                {st.title}
              </div>
              <div style={{ color: colors.textDim, fontFamily: FONT_MONO, fontSize: 13.5, marginTop: 4 }}>
                {st.detail}
              </div>
            </GlassCard>
          );
        })}
      </div>

      <div
        style={{
          display: "flex",
          flexDirection: "column",
          gap: 16,
          position: "absolute",
          right: GUTTER,
          top: 326,
          width: 410,
        }}
      >
        {/* Stage 2 Card */}
        {(() => {
          const st = STAGES[2];
          const t = easeOutCubic(ramp(frame, st.at, st.at + 26));
          return (
            <GlassCard
              accent={st.color}
              glow={0.42}
              padding="16px 20px"
              radius={16}
              style={{
                opacity: t,
                transform: `translateX(${lerp(32, 0, t)}px)`,
              }}
            >
              <Badge color={st.color} filled>{st.id}</Badge>
              <div style={{ color: colors.text, fontFamily: FONT_DISPLAY, fontSize: 21, fontWeight: 800, marginTop: 10 }}>
                {st.title}
              </div>
              <div style={{ color: colors.textDim, fontFamily: FONT_MONO, fontSize: 13.5, marginTop: 4 }}>
                {st.detail}
              </div>
            </GlassCard>
          );
        })()}

        {/* Runtime Self-Hosting Companion Card */}
        <GlassCard
          accent={colors.purple}
          glow={0.34}
          padding="16px 20px"
          radius={16}
          style={{
            opacity: easeOutCubic(ramp(frame, 265, 298)),
            transform: `translateX(${lerp(32, 0, easeOutCubic(ramp(frame, 265, 298)))}px)`,
          }}
        >
          <Badge color={colors.purple} filled>RUNTIME SELF-HOSTING</Badge>
          <div style={{ color: colors.text, fontFamily: FONT_DISPLAY, fontSize: 20, fontWeight: 800, marginTop: 10 }}>
            bootstrap/sp_vm.sp
          </div>
          <div style={{ color: colors.textDim, fontFamily: FONT_MONO, fontSize: 13.5, marginTop: 4 }}>
            ~578 KB VM in .sp executing itself cleanly
          </div>
        </GlassCard>
      </div>

      {/* Climax Bottom Fixed-Point Hash Lock Banner */}
      <div
        style={{
          bottom: 120,
          display: "flex",
          justifyContent: "center",
          left: GUTTER,
          opacity: lockT,
          position: "absolute",
          right: GUTTER,
          transform: `translateY(${lerp(24, 0, lockT)}px) scale(${lerp(0.92, 1, lockT)})`,
        }}
      >
        <GlassCard
          accent={colors.green}
          glow={0.72}
          padding="18px 34px"
          radius={20}
          sheenPos={ramp(frame, 345, 425)}
          style={{ maxWidth: 1180, width: "100%" }}
        >
          <div style={{ alignItems: "center", display: "flex", justifyContent: "space-between", gap: 24 }}>
            <div style={{ alignItems: "center", display: "flex", gap: 18 }}>
              <Badge color={colors.green} filled>FIXED POINT PROVEN</Badge>
              <div style={{ color: colors.text, fontFamily: FONT_MONO, fontSize: 23, fontWeight: 850 }}>
                SHA-256(<span style={{ color: colors.gold }}>spc2.sp</span>) == SHA-256(
                <span style={{ color: colors.green }}>spc3.sp</span>)
              </div>
            </div>
            <div style={{ color: colors.cyan, fontFamily: FONT_MONO, fontSize: 16, fontWeight: 750 }}>
              501 KB · 0 BYTES DIFF
            </div>
          </div>
        </GlassCard>
      </div>
    </AbsoluteFill>
  );
};
