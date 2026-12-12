import { AbsoluteFill } from "remotion";
import { Badge } from "../components/Badge";
import { GlassCard } from "../components/GlassCard";
import { Canvas3D } from "../engine3d/Canvas3D";
import {
  buildCameraBasis,
  buildCrystalFaces,
  buildTorusFaces,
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
  easeOutExpo,
  FONT_DISPLAY,
  FONT_MONO,
  GUTTER,
  hexToRgba,
  lerp,
  ramp,
} from "../theme";

const CMD_INSTALL = "python -m pip install spacelanguage";
const CMD_LAUNCH = "spacelang-opt-sp --port 8000";

export const Act10Finale: React.FC<{ readonly frame: number }> = ({
  frame,
}) => {
  const heroT = easeOutExpo(ramp(frame, 8, 46));
  const termT = easeOutCubic(ramp(frame, 42, 76));
  const installChars = Math.floor(ramp(frame, 64, 130) * CMD_INSTALL.length);
  const launchChars = Math.floor(ramp(frame, 146, 204) * CMD_LAUNCH.length);
  const chipsT = easeOutCubic(ramp(frame, 195, 232));
  const fadeOut = 1 - easeInOutCubic(ramp(frame, 296, 330));

  return (
    <AbsoluteFill style={{ opacity: fadeOut }}>
      {/* Majestic Cosmic Horizon & Floating 3D Emblem */}
      <Canvas3D
        style={{ position: "absolute", inset: 0 }}
        draw={(ctx, width, height) => {
          const pullBack = lerp(12.2, 15.6, easeInOutCubic(ramp(frame, 0, 330)));
          const cam = {
            pos: vec3(Math.sin(frame / 140) * 1.9, 2.2, -pullBack),
            target: vec3(0, 0.1, 0),
            fov: 40,
            width,
            height,
            centerX: width * 0.5,
            centerY: height * 0.42,
          };
          const basis = buildCameraBasis(cam);

          drawPerspectiveGrid(ctx, basis, -3.4, 20, 1.5, colors.cyan, 0.22);

          const faces: Face3D[] = [
            ...buildCrystalFaces(
              vec3(0, 2.55, 1.8),
              0.78,
              1.15,
              6,
              { x: 0.16, y: frame * 0.024, z: 0 },
              {
                color: colors.cyan,
                alpha: 0.72,
                stroke: "#E8FFFF",
                strokeAlpha: 0.88,
                emissive: 0.48,
                specular: 1.0,
                doubleSided: true,
              },
            ),
            ...buildTorusFaces(
              vec3(0, 2.55, 1.8),
              1.55,
              0.045,
              36,
              6,
              { x: 1.15, y: -frame * 0.018, z: 0.22 },
              {
                color: colors.gold,
                alpha: 0.72,
                stroke: "#FFF5D6",
                strokeAlpha: 0.55,
                emissive: 0.5,
              },
            ),
            ...buildTorusFaces(
              vec3(0, 2.55, 1.8),
              2.05,
              0.038,
              40,
              6,
              { x: -0.95, y: frame * 0.014, z: -0.3 },
              {
                color: colors.purple,
                alpha: 0.58,
                stroke: "#F0E6FF",
                strokeAlpha: 0.42,
                emissive: 0.45,
              },
            ),
          ];

          renderMeshFaces(ctx, faces, basis);

          const pt = projectPoint(vec3(0, 2.55, 1.8), basis);
          if (pt.visible) {
            drawGlowOrb(ctx, pt.x, pt.y, 125, colors.cyan, 0.45);
            drawGlowOrb(ctx, pt.x, pt.y, 70, colors.gold, 0.34);
          }
        }}
      />

      {/* Centered Finale Showcase */}
      <div
        style={{
          alignItems: "center",
          bottom: 112,
          display: "flex",
          flexDirection: "column",
          justifyContent: "flex-end",
          left: GUTTER,
          position: "absolute",
          right: GUTTER,
          top: 230,
        }}
      >
        <div style={{ opacity: heroT, transform: `translateY(${lerp(24, 0, heroT)}px)` }}>
          <Badge color={colors.cyan} filled>OPEN SOURCE · MIT LICENSE · V0.2.5</Badge>
        </div>

        <div
          style={{
            color: colors.text,
            fontFamily: FONT_DISPLAY,
            fontSize: 96,
            fontWeight: 900,
            letterSpacing: 8,
            lineHeight: 1.02,
            marginTop: 22,
            opacity: heroT,
            textShadow: `0 0 48px ${hexToRgba(colors.cyan, 0.42)}`,
            transform: `scale(${lerp(0.92, 1, heroT)})`,
          }}
        >
          SPACE<span style={{ color: colors.cyan }}>LANG</span>
        </div>

        <div
          style={{
            color: colors.textDim,
            fontFamily: FONT_DISPLAY,
            fontSize: 24,
            fontWeight: 500,
            marginTop: 12,
            opacity: heroT,
          }}
        >
          A full compiler, 4 VMs, live browser Studio &amp; self-hosting toolchain — built on spaces.
        </div>

        {/* Frosted 3D Glass Terminal Card */}
        <GlassCard
          accent={colors.cyan}
          glow={0.48}
          padding="24px 32px"
          radius={20}
          sheenPos={ramp(frame, 185, 250)}
          style={{
            marginTop: 34,
            opacity: termT,
            transform: `translateY(${lerp(28, 0, termT)}px)`,
            width: 920,
          }}
        >
          <div style={{ alignItems: "center", display: "flex", justifyContent: "space-between", marginBottom: 16 }}>
            <div style={{ display: "flex", gap: 8 }}>
              <span style={{ backgroundColor: colors.coral, borderRadius: 99, height: 11, width: 11 }} />
              <span style={{ backgroundColor: colors.gold, borderRadius: 99, height: 11, width: 11 }} />
              <span style={{ backgroundColor: colors.green, borderRadius: 99, height: 11, width: 11 }} />
            </div>
            <span style={{ color: colors.muted, fontFamily: FONT_MONO, fontSize: 12.5 }}>
              PREBUILT WHEELS · ZERO C++ TOOLCHAIN NEEDED
            </span>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 14, fontFamily: FONT_MONO, fontSize: 24 }}>
            <div>
              <span style={{ color: colors.green, fontWeight: 800, marginRight: 14 }}>$</span>
              <span style={{ color: colors.text, fontWeight: 700 }}>
                {CMD_INSTALL.slice(0, installChars)}
              </span>
              {installChars < CMD_INSTALL.length ? (
                <span style={{ color: colors.cyan }}>▍</span>
              ) : null}
            </div>
            {frame >= 142 ? (
              <div>
                <span style={{ color: colors.cyan, fontWeight: 800, marginRight: 14 }}>$</span>
                <span style={{ color: colors.gold, fontWeight: 700 }}>
                  {CMD_LAUNCH.slice(0, launchChars)}
                </span>
                {launchChars < CMD_LAUNCH.length ? (
                  <span style={{ color: colors.gold }}>▍</span>
                ) : null}
              </div>
            ) : null}
          </div>
        </GlassCard>

        {/* Platform & Repository Pills */}
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            gap: 14,
            justifyContent: "center",
            marginTop: 28,
            opacity: chipsT,
            transform: `translateY(${lerp(16, 0, chipsT)}px)`,
          }}
        >
          <Badge color={colors.cyan}>CPython 3.10–3.14</Badge>
          <Badge color={colors.green}>Linux x64 / ARM64</Badge>
          <Badge color={colors.purple}>macOS Intel / Apple Silicon</Badge>
          <Badge color={colors.gold}>Windows x64</Badge>
          <Badge color={colors.teal} filled>github.com/DwwLSM/spacelang</Badge>
        </div>
      </div>
    </AbsoluteFill>
  );
};
