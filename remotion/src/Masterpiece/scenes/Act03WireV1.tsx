import { AbsoluteFill } from "remotion";
import { Badge } from "../components/Badge";
import { GlassCard } from "../components/GlassCard";
import { KineticTitle } from "../components/KineticTitle";
import { Canvas3D } from "../engine3d/Canvas3D";
import {
  buildBoxFaces,
  buildCameraBasis,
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

const IR_SPECS = [
  { num: "49", label: "Core Opcodes", sub: "0 .. 48 dense", color: colors.cyan },
  { num: "22", label: "Binary Ops", sub: "incl. bitwise", color: colors.gold },
  { num: "31", label: "Builtins", sub: "0 .. 30 dense", color: colors.green },
  { num: "5", label: "Modules", sub: "math..sys", color: colors.purple },
] as const;

export const Act03WireV1: React.FC<{ readonly frame: number }> = ({
  frame,
}) => {
  const compressT = easeInOutCubic(ramp(frame, 88, 208));
  const lifterT = easeOutCubic(ramp(frame, 260, 310));
  const spcSizeKB = Math.round(lerp(5600, 501, compressT));
  const vmSizeKB = Math.round(lerp(2820, 578, compressT));

  return (
    <AbsoluteFill>
      {/* Left 3D Volumetric Compression Arena */}
      <Canvas3D
        style={{ position: "absolute", inset: 0 }}
        draw={(ctx, width, height) => {
          const orbit = lerp(-0.34, 0.22, easeInOutCubic(ramp(frame, 0, 510)));
          const cam = {
            pos: vec3(
              Math.sin(orbit) * 14.8,
              4.3,
              -Math.cos(orbit) * 14.8,
            ),
            target: vec3(0.15, 0.35, 0),
            fov: 38,
            width,
            height,
            centerX: width * 0.28,
            centerY: height * 0.44,
          };
          const basis = buildCameraBasis(cam);

          drawPerspectiveGrid(ctx, basis, -2.5, 15, 1.35, colors.cyan, 0.22);

          const faces: Face3D[] = [];
          const spin = { x: 0, y: 0.42 + frame * 0.004, z: 0 };
          const rise = easeOutExpo(ramp(frame, 12, 72));

          // Pair 1 (Left): Legacy v0 spc (5.6 MB) vs Compressed v1 spc (501 KB — 11x smaller!)
          const hV0Spc = 6.2 * rise;
          const hV1Spc = lerp(6.2, 0.68, compressT) * rise;

          faces.push(
            ...buildBoxFaces(
              vec3(-2.6, -2.5 + hV0Spc * 0.5, 0.4),
              vec3(1.25, Math.max(0.1, hV0Spc), 1.25),
              spin,
              {
                color: colors.coral,
                alpha: 0.58,
                stroke: colors.coral,
                strokeAlpha: 0.85,
                strokeWidth: 1.4,
                emissive: 0.26,
                specular: 0.7,
                doubleSided: true,
              },
            ),
          );

          faces.push(
            ...buildBoxFaces(
              vec3(-0.75, -2.5 + hV1Spc * 0.5, 0.4),
              vec3(1.25, Math.max(0.1, hV1Spc), 1.25),
              spin,
              {
                color: colors.cyan,
                alpha: 0.86,
                stroke: "#E8FFFF",
                strokeAlpha: 0.9,
                strokeWidth: 1.6,
                emissive: 0.44,
                specular: 0.95,
              },
            ),
          );

          // Pair 2 (Right): Legacy v0 sp_vm (2.82 MB) vs v1 sp_vm (578 KB)
          const hV0Vm = 3.25 * rise;
          const hV1Vm = lerp(3.25, 0.76, compressT) * rise;

          faces.push(
            ...buildBoxFaces(
              vec3(1.3, -2.5 + hV0Vm * 0.5, -0.35),
              vec3(1.15, Math.max(0.1, hV0Vm), 1.15),
              spin,
              {
                color: colors.amber,
                alpha: 0.5,
                stroke: colors.amber,
                strokeAlpha: 0.8,
                strokeWidth: 1.3,
                emissive: 0.24,
                specular: 0.65,
                doubleSided: true,
              },
            ),
          );

          faces.push(
            ...buildBoxFaces(
              vec3(2.95, -2.5 + hV1Vm * 0.5, -0.35),
              vec3(1.15, Math.max(0.1, hV1Vm), 1.15),
              spin,
              {
                color: colors.green,
                alpha: 0.86,
                stroke: "#E8FFF5",
                strokeAlpha: 0.9,
                strokeWidth: 1.5,
                emissive: 0.42,
                specular: 0.92,
              },
            ),
          );

          // Sweeping 3D compression halo ring descending over v1 spc monolith
          if (compressT > 0.02 && compressT < 0.98) {
            const ringY = -2.5 + hV1Spc + 0.15;
            faces.push(
              ...buildTorusFaces(
                vec3(-0.75, ringY, 0.4),
                1.18,
                0.08,
                24,
                8,
                { x: 0, y: frame * 0.05, z: 0 },
                {
                  color: colors.cyan,
                  alpha: 0.9,
                  stroke: "#FFFFFF",
                  strokeAlpha: 0.6,
                  emissive: 0.65,
                  specular: 1,
                },
              ),
            );
          }

          renderMeshFaces(ctx, faces, basis);

          // Luminous bloom on completed v1 monolith caps
          if (compressT > 0.7) {
            const p1 = projectPoint(vec3(-0.75, -2.5 + hV1Spc, 0.4), basis);
            const p2 = projectPoint(vec3(2.95, -2.5 + hV1Vm, -0.35), basis);
            if (p1.visible) drawGlowOrb(ctx, p1.x, p1.y, 70 * compressT, colors.cyan, 0.65);
            if (p2.visible) drawGlowOrb(ctx, p2.x, p2.y, 60 * compressT, colors.green, 0.58);
          }
        }}
      />

      {/* Floating Monolith Metric Labels Bottom-Left */}
      <div
        style={{
          bottom: 122,
          display: "flex",
          gap: 18,
          left: GUTTER,
          position: "absolute",
          width: 820,
        }}
      >
        <GlassCard accent={colors.cyan} glow={0.38} padding="16px 22px" style={{ flex: 1 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ color: colors.muted, fontFamily: FONT_MONO, fontSize: 13, fontWeight: 700 }}>
              COMPILER (spc2.sp)
            </span>
            <Badge color={colors.cyan} filled>11× SMALLER</Badge>
          </div>
          <div style={{ display: "flex", alignItems: "baseline", gap: 14, marginTop: 8 }}>
            <span style={{ color: colors.coral, fontFamily: FONT_MONO, fontSize: 20, textDecoration: "line-through", opacity: 0.75 }}>
              5.6 MB
            </span>
            <span style={{ color: colors.cyan, fontFamily: FONT_MONO, fontSize: 34, fontWeight: 850 }}>
              {spcSizeKB >= 1000 ? `${(spcSizeKB / 1000).toFixed(1)} MB` : `${spcSizeKB} KB`}
            </span>
          </div>
        </GlassCard>

        <GlassCard accent={colors.green} glow={0.35} padding="16px 22px" style={{ flex: 1 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ color: colors.muted, fontFamily: FONT_MONO, fontSize: 13, fontWeight: 700 }}>
              SELF-HOSTED VM (sp_vm.sp)
            </span>
            <Badge color={colors.green} filled>~5× SMALLER</Badge>
          </div>
          <div style={{ display: "flex", alignItems: "baseline", gap: 14, marginTop: 8 }}>
            <span style={{ color: colors.amber, fontFamily: FONT_MONO, fontSize: 20, textDecoration: "line-through", opacity: 0.75 }}>
              2.82 MB
            </span>
            <span style={{ color: colors.green, fontFamily: FONT_MONO, fontSize: 34, fontWeight: 850 }}>
              {vmSizeKB >= 1000 ? `${(vmSizeKB / 1000).toFixed(2)} MB` : `${vmSizeKB} KB`}
            </span>
          </div>
        </GlassCard>
      </div>

      {/* Right Column: Core IR v1 Specification & Compat Lifter */}
      <div
        style={{
          display: "flex",
          flexDirection: "column",
          position: "absolute",
          right: GUTTER,
          top: 96,
          width: 790,
        }}
      >
        <KineticTitle
          frame={frame}
          eyebrow="CANONICAL WIRE FORMAT · [55, 1]"
          title="11× leaner v1 Core IR"
          highlight="11×"
          subtitle="0-based IDs, zig-zag relative jumps, single-source OPCODE_SPECS, and marker 49 embedded names."
          accent={colors.cyan}
          size={48}
        />

        {/* 4 Spec Counter Tiles */}
        <div
          style={{
            display: "grid",
            gap: 14,
            gridTemplateColumns: "repeat(4, 1fr)",
            marginTop: 28,
          }}
        >
          {IR_SPECS.map((spec, idx) => {
            const t = easeOutCubic(ramp(frame, 48 + idx * 14, 72 + idx * 14));
            return (
              <GlassCard
                key={spec.label}
                accent={spec.color}
                glow={0.32}
                padding="18px 14px"
                radius={16}
                style={{
                  opacity: t,
                  textAlign: "center",
                  transform: `translateY(${lerp(20, 0, t)}px)`,
                }}
              >
                <div
                  style={{
                    color: spec.color,
                    fontFamily: FONT_DISPLAY,
                    fontSize: 44,
                    fontWeight: 850,
                    lineHeight: 1,
                    textShadow: `0 0 24px ${hexToRgba(spec.color, 0.45)}`,
                  }}
                >
                  {spec.num}
                </div>
                <div
                  style={{
                    color: colors.text,
                    fontFamily: FONT_DISPLAY,
                    fontSize: 15,
                    fontWeight: 700,
                    marginTop: 8,
                  }}
                >
                  {spec.label}
                </div>
                <div
                  style={{
                    color: colors.muted,
                    fontFamily: FONT_MONO,
                    fontSize: 12,
                    marginTop: 3,
                  }}
                >
                  {spec.sub}
                </div>
              </GlassCard>
            );
          })}
        </div>

        {/* v1 Wire Anatomy Strip */}
        <GlassCard
          accent={colors.cyan}
          glow={0.28}
          padding="18px 22px"
          radius={16}
          style={{
            marginTop: 18,
            opacity: easeOutCubic(ramp(frame, 130, 165)),
          }}
        >
          <div style={{ color: colors.cyan, fontFamily: FONT_MONO, fontSize: 13, fontWeight: 700, letterSpacing: 2 }}>
            WIRE STREAM ANATOMY
          </div>
          <div style={{ display: "flex", gap: 10, marginTop: 12, flexWrap: "wrap" }}>
            {[
              { tag: "[55, 1]", desc: "v1 Magic", color: colors.cyan },
              { tag: "0..48", desc: "Core Ops", color: colors.teal },
              { tag: "zig-zag Δip", desc: "Relative Jumps", color: colors.gold },
              { tag: "49 + JSON", desc: "Embedded Names", color: colors.purple },
              { tag: ".spz", desc: "Gzipped Stream", color: colors.green },
            ].map((chip) => (
              <div
                key={chip.tag}
                style={{
                  backgroundColor: hexToRgba(chip.color, 0.12),
                  border: `1px solid ${hexToRgba(chip.color, 0.42)}`,
                  borderRadius: 10,
                  padding: "8px 13px",
                }}
              >
                <div style={{ color: chip.color, fontFamily: FONT_MONO, fontSize: 14, fontWeight: 800 }}>
                  {chip.tag}
                </div>
                <div style={{ color: colors.textDim, fontFamily: FONT_DISPLAY, fontSize: 12, marginTop: 2 }}>
                  {chip.desc}
                </div>
              </div>
            ))}
          </div>
        </GlassCard>

        {/* Automatic v0 -> v1 Compatibility Lifter Card */}
        <GlassCard
          accent={colors.green}
          glow={0.35 * lifterT}
          padding="18px 22px"
          radius={16}
          sheenPos={ramp(frame, 290, 355)}
          style={{
            marginTop: 16,
            opacity: lifterT,
            transform: `translateY(${lerp(20, 0, lifterT)}px)`,
          }}
        >
          <div style={{ alignItems: "center", display: "flex", justifyContent: "space-between" }}>
            <div>
              <div style={{ color: colors.green, fontFamily: FONT_MONO, fontSize: 13, fontWeight: 700, letterSpacing: 2 }}>
                ISOLATED COMPATIBILITY · compat_v0.py
              </div>
              <div style={{ color: colors.text, fontFamily: FONT_DISPLAY, fontSize: 19, fontWeight: 700, marginTop: 6 }}>
                Legacy v0 .sp &amp; .spasm lift automatically into v1 IR
              </div>
              <div style={{ color: colors.textDim, fontFamily: FONT_MONO, fontSize: 13, marginTop: 4 }}>
                Zero legacy branches inside VMs · Verified against frozen v0 corpus
              </div>
            </div>
            <Badge color={colors.green} filled>AUTO-LIFT</Badge>
          </div>
        </GlassCard>
      </div>
    </AbsoluteFill>
  );
};
