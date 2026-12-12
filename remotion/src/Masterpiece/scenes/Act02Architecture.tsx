import { AbsoluteFill } from "remotion";
import { Badge } from "../components/Badge";
import { GlassCard } from "../components/GlassCard";
import { KineticTitle } from "../components/KineticTitle";
import { Canvas3D } from "../engine3d/Canvas3D";
import {
  buildBoxFaces,
  buildCameraBasis,
  buildCrystalFaces,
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
  lerp,
  ramp,
} from "../theme";

const LAYERS = [
  {
    index: "L1",
    title: ".sp Source & Optional .py Sugar",
    detail: "Canonical v1 [55, 1] unary format + optional Python-subset lowering",
    color: colors.cyan,
    y: 2.35,
  },
  {
    index: "L2",
    title: "Four Interoperable Execution Engines",
    detail: "Python Reference VM · C++17 Vectorcall VM · Native spvm · Self-Hosted sp_vm.sp",
    color: colors.gold,
    y: 0.78,
  },
  {
    index: "L3",
    title: "OPT_SP Live Browser Studio & AI Copilot",
    detail: "3-pane py / spasm / sp sync · Pyodide stepper · SSE chat + BM25 docs",
    color: colors.purple,
    y: -0.78,
  },
  {
    index: "L4",
    title: "Hardened Fortress & 3-Stage Self-Hosting",
    detail: "Sandboxed differential verifier · PR #24 security · SHA-256 fixed point",
    color: colors.green,
    y: -2.35,
  },
] as const;

export const Act02Architecture: React.FC<{ readonly frame: number }> = ({
  frame,
}) => {
  const explodeT = easeOutCubic(ramp(frame, 18, 95));

  return (
    <AbsoluteFill>
      {/* Left-Center 3D Exploded Glass Architecture Stack (inspired by Concept Keyframe 1) */}
      <Canvas3D
        style={{ position: "absolute", inset: 0 }}
        draw={(ctx, width, height) => {
          const orbit = lerp(
            -0.58,
            0.14,
            easeInOutCubic(ramp(frame, 0, 510)),
          );
          const cam = {
            pos: vec3(
              Math.sin(orbit) * 13.5,
              4.2 + Math.sin(frame / 110) * 0.35,
              -Math.cos(orbit) * 13.5,
            ),
            target: vec3(0, 0.05, 0),
            fov: 38,
            width,
            height,
            centerX: width * 0.31,
            centerY: height * 0.54,
          };
          const basis = buildCameraBasis(cam);

          drawPerspectiveGrid(ctx, basis, -3.7, 16, 1.4, colors.cyan, 0.2);

          const faces: Face3D[] = [];
          const rot = { x: 0, y: 0.78 + Math.sin(frame / 160) * 0.14, z: 0 };

          // 4 floating frosted-glass architectural slabs
          for (let i = 0; i < LAYERS.length; i++) {
            const layer = LAYERS[i];
            const enterT = easeOutCubic(ramp(frame, 12 + i * 16, 52 + i * 16));
            const yPos = lerp(layer.y * 0.35, layer.y, explodeT) + (1 - enterT) * 1.4;
            const hover = Math.sin(frame * 0.045 + i * 1.3) * 0.09;
            const cy = yPos + hover;

            faces.push(
              ...buildBoxFaces(vec3(0, cy, 0), vec3(4.3, 0.34, 4.3), rot, {
                color: layer.color,
                alpha: 0.32 * enterT,
                stroke: layer.color,
                strokeAlpha: 0.85 * enterT,
                strokeWidth: 1.6,
                emissive: 0.32,
                specular: 0.92,
                doubleSided: true,
              }),
            );

            // Bespoke 3D micro-architecture sitting ON TOP of each slab
            if (i === 0 && enterT > 0.2) {
              // Cyan slab: luminous 3D dot-matrix space-run wave
              for (let gx = -2; gx <= 2; gx++) {
                for (let gz = -2; gz <= 2; gz++) {
                  const wave =
                    0.18 +
                    0.16 * Math.sin(frame * 0.09 + gx * 0.8 + gz * 0.7);
                  faces.push(
                    ...buildBoxFaces(
                      vec3(gx * 0.62, cy + 0.26 + wave * 0.4, gz * 0.62),
                      vec3(0.26, wave, 0.26),
                      rot,
                      {
                        color: colors.cyan,
                        alpha: 0.86 * enterT,
                        stroke: "#E6FFFF",
                        strokeAlpha: 0.65 * enterT,
                        strokeWidth: 0.7,
                        emissive: 0.5,
                        specular: 0.9,
                      },
                    ),
                  );
                }
              }
            } else if (i === 1 && enterT > 0.2) {
              // Gold slab: 24-byte metallic crystalline engine cubes
              for (let k = 0; k < 4; k++) {
                const kx = (k % 2 === 0 ? -0.95 : 0.95);
                const kz = (k < 2 ? -0.95 : 0.95);
                faces.push(
                  ...buildBoxFaces(
                    vec3(kx, cy + 0.44, kz),
                    vec3(0.75, 0.48, 0.75),
                    { x: 0, y: rot.y + k * 0.35, z: 0 },
                    {
                      color: colors.gold,
                      alpha: 0.84 * enterT,
                      stroke: "#FFF3CE",
                      strokeAlpha: 0.75 * enterT,
                      strokeWidth: 1.0,
                      emissive: 0.42,
                      specular: 0.95,
                    },
                  ),
                );
              }
            } else if (i === 2 && enterT > 0.2) {
              // Violet slab: 3 floating studio panes standing in 3D
              for (let p = -1; p <= 1; p++) {
                faces.push(
                  ...buildBoxFaces(
                    vec3(p * 1.12, cy + 0.42, 0),
                    vec3(0.84, 0.52, 0.16),
                    rot,
                    {
                      color: colors.purple,
                      alpha: 0.78 * enterT,
                      stroke: "#F0E5FF",
                      strokeAlpha: 0.72 * enterT,
                      strokeWidth: 0.9,
                      emissive: 0.45,
                      specular: 0.85,
                    },
                  ),
                );
              }
            } else if (i === 3 && enterT > 0.2) {
              // Emerald slab: glowing geometric security core crystal
              faces.push(
                ...buildCrystalFaces(
                  vec3(0, cy + 0.56, 0),
                  0.88,
                  0.48,
                  6,
                  { x: 0, y: frame * 0.025, z: 0 },
                  {
                    color: colors.green,
                    alpha: 0.8 * enterT,
                    stroke: "#E6FFF3",
                    strokeAlpha: 0.8 * enterT,
                    emissive: 0.48,
                    specular: 0.95,
                    doubleSided: true,
                  },
                ),
              );
            }
          }

          renderMeshFaces(ctx, faces, basis);

          // Vertical volumetric light beams + flowing data packets between layers
          const beamOffsets = [
            vec3(-1.45, 0, -1.45),
            vec3(1.45, 0, -1.45),
            vec3(-1.45, 0, 1.45),
            vec3(1.45, 0, 1.45),
            vec3(0, 0, 0),
          ];
          const beamAlpha = easeOutCubic(ramp(frame, 48, 90));
          for (let b = 0; b < beamOffsets.length; b++) {
            const off = beamOffsets[b];
            const c = b === 4 ? colors.cyan : LAYERS[b % 4].color;
            drawBeam3D(
              ctx,
              [vec3(off.x, 2.5, off.z), vec3(off.x, -2.5, off.z)],
              basis,
              c,
              b === 4 ? 2.4 : 1.4,
              0.52 * beamAlpha,
            );

            // Traveling energy pulse orb along each vertical pillar
            const travel = ((frame * 0.022 + b * 0.23) % 1);
            const py = lerp(2.4, -2.4, travel);
            const pt = projectPoint(vec3(off.x, py, off.z), basis);
            if (pt.visible) {
              drawGlowOrb(ctx, pt.x, pt.y, 26, c, 0.78 * beamAlpha);
            }
          }
        }}
      />

      {/* Right Column: Title + 4 Architectural Layer Cards */}
      <div
        style={{
          display: "flex",
          flexDirection: "column",
          position: "absolute",
          right: GUTTER,
          top: 96,
          width: 780,
        }}
      >
        <KineticTitle
          frame={frame}
          eyebrow="SYSTEM ARCHITECTURE · SINGLE CORE IR"
          title="Four layers built on .sp"
          highlight=".sp"
          subtitle=".sp is the source language proper; .py is an optional frontend lowered cleanly into one canonical stack machine."
          accent={colors.cyan}
          size={48}
        />

        <div
          style={{
            display: "flex",
            flexDirection: "column",
            gap: 16,
            marginTop: 28,
          }}
        >
          {LAYERS.map((layer, idx) => {
            const cardT = easeOutCubic(
              ramp(frame, 44 + idx * 34, 72 + idx * 34),
            );
            const focusWave =
              frame >= 140 + idx * 80 && frame <= 235 + idx * 80 ? 1 : 0.35;
            return (
              <GlassCard
                key={layer.index}
                accent={layer.color}
                glow={0.22 + focusWave * 0.36}
                padding="16px 22px"
                radius={16}
                sheenPos={ramp(frame, 140 + idx * 80, 190 + idx * 80)}
                style={{
                  opacity: cardT,
                  transform: `translateX(${lerp(36, 0, cardT)}px)`,
                }}
              >
                <div
                  style={{
                    alignItems: "center",
                    display: "flex",
                    gap: 16,
                  }}
                >
                  <Badge color={layer.color} filled>
                    {layer.index}
                  </Badge>
                  <div style={{ flex: 1 }}>
                    <div
                      style={{
                        color: colors.text,
                        fontFamily: FONT_DISPLAY,
                        fontSize: 21,
                        fontWeight: 750,
                      }}
                    >
                      {layer.title}
                    </div>
                    <div
                      style={{
                        color: colors.textDim,
                        fontFamily: FONT_MONO,
                        fontSize: 13.5,
                        marginTop: 4,
                      }}
                    >
                      {layer.detail}
                    </div>
                  </div>
                </div>
              </GlassCard>
            );
          })}
        </div>
      </div>
    </AbsoluteFill>
  );
};
