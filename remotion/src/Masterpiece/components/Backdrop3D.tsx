import { AbsoluteFill } from "remotion";
import { Canvas3D } from "../engine3d/Canvas3D";
import { drawGlowOrb } from "../engine3d/math3d";
import { colors, hexToRgba, seededRandom } from "../theme";

type Star = {
  readonly x: number;
  readonly y: number;
  readonly z0: number;
  readonly size: number;
  readonly color: string;
  readonly twinkle: number;
};

const STAR_COLORS = [
  colors.cyan,
  colors.text,
  colors.purple,
  colors.green,
  colors.gold,
];

const STARS: readonly Star[] = Array.from({ length: 130 }, (_, i) => ({
  x: (seededRandom(i * 3.1 + 1) - 0.5) * 24,
  y: (seededRandom(i * 5.7 + 2) - 0.5) * 14,
  z0: seededRandom(i * 7.3 + 3) * 18 + 1.5,
  size: seededRandom(i * 11.9 + 4) * 2.1 + 0.7,
  color: STAR_COLORS[i % STAR_COLORS.length],
  twinkle: seededRandom(i * 13.7 + 5) * Math.PI * 2,
}));

export const Backdrop3D: React.FC<{
  readonly frame: number;
  readonly accentHex: string;
}> = ({ frame, accentHex }) => {
  const driftA = Math.sin(frame / 190) * 6;
  const driftB = Math.cos(frame / 230) * 5;

  return (
    <AbsoluteFill style={{ backgroundColor: colors.void, overflow: "hidden" }}>
      {/* Volumetric deep-space aurora gradients */}
      <AbsoluteFill
        style={{
          backgroundImage: [
            `radial-gradient(ellipse 68% 55% at ${22 + driftA}% ${14 + driftB}%, ${hexToRgba(accentHex, 0.14)}, transparent 68%)`,
            `radial-gradient(ellipse 56% 50% at ${84 - driftB}% ${88 - driftA}%, ${hexToRgba(colors.violet, 0.11)}, transparent 66%)`,
            `radial-gradient(ellipse 46% 36% at ${52 + driftB * 0.5}% 50%, ${hexToRgba(colors.teal, 0.06)}, transparent 70%)`,
            "linear-gradient(180deg, #03080E 0%, #06121C 52%, #03090F 100%)",
          ].join(", "),
        }}
      />

      {/* 3D parallax bokeh starfield streaming gently in Z-depth */}
      <Canvas3D
        dpr={1}
        style={{ position: "absolute", inset: 0 }}
        draw={(ctx, w, h) => {
          const cx = w * 0.5;
          const cy = h * 0.5;
          const focal = 680;
          const speed = 0.012;
          const camX = Math.sin(frame / 240) * 0.65;
          const camY = Math.cos(frame / 290) * 0.35;

          for (let i = 0; i < STARS.length; i++) {
            const s = STARS[i];
            let z = (s.z0 - frame * speed) % 18;
            if (z < 0.8) z += 18;
            const px = cx + ((s.x - camX) * focal) / z;
            const py = cy - ((s.y - camY) * focal) / z;
            if (px < -40 || px > w + 40 || py < -40 || py > h + 40) continue;

            const depthAlpha = Math.min(1, Math.max(0, (18 - z) / 14));
            const pulse = 0.65 + 0.35 * Math.sin(frame * 0.04 + s.twinkle);
            const r = (s.size * 5.2) / z;

            if (r > 1.7) {
              drawGlowOrb(ctx, px, py, r * 3.8, s.color, depthAlpha * pulse * 0.42);
            } else {
              ctx.fillStyle = hexToRgba(s.color, depthAlpha * pulse * 0.72);
              ctx.beginPath();
              ctx.arc(px, py, Math.max(0.7, r), 0, Math.PI * 2);
              ctx.fill();
            }
          }
        }}
      />

      {/* Soft cinematic edge vignette */}
      <AbsoluteFill
        style={{
          backgroundImage:
            "radial-gradient(circle at 50% 48%, transparent 48%, rgba(1, 5, 10, 0.68) 100%)",
          pointerEvents: "none",
        }}
      />
    </AbsoluteFill>
  );
};
