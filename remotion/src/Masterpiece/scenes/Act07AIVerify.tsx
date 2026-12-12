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
  easeOutExpo,
  FONT_DISPLAY,
  FONT_MONO,
  GUTTER,
  hexToRgba,
  lerp,
  ramp,
} from "../theme";

const SSE_RESPONSE_TEXT =
  "def score(xs):\n    if (n := len(xs)) == 0: return 0\n    return sum_bits(xs) ^ (n << 3)";

const BM25_DOCS = [
  { file: "spacelang/ir.py", score: "BM25 9.4", tag: "v1 OPCODE_SPECS" },
  { file: "documentation.md", score: "BM25 8.7", tag: "Bitwise & Walrus" },
  { file: "LEGACY_V0.md", score: "BM25 7.9", tag: "v0 → v1 Lifting" },
] as const;

const VERIFY_STEPS = [
  { label: "Name-Aware Canonical IR Check", result: "FALLBACK → DIFF", color: colors.cyan, at: 215 },
  { label: "Static Capability Purity Scan", result: "PURE · SAFE", color: colors.purple, at: 255 },
  { label: "Sandboxed Differential Vectors", result: "24 / 24 MATCH", color: colors.gold, at: 300 },
  { label: "Returned Closures & Globals", result: "VERIFIED", color: colors.green, at: 345 },
] as const;

export const Act07AIVerify: React.FC<{ readonly frame: number }> = ({
  frame,
}) => {
  const stalePhase = frame < 95;
  const streamProgress = ramp(frame, 88, 225);
  const charsShown = Math.floor(streamProgress * SSE_RESPONSE_TEXT.length);
  const verifiedT = easeOutExpo(ramp(frame, 355, 405));

  return (
    <AbsoluteFill>
      {/* Right-Side 3D Dual-Chamber Differential Equivalence Verifier */}
      <Canvas3D
        style={{ position: "absolute", inset: 0 }}
        draw={(ctx, width, height) => {
          const orbit = lerp(-0.25, 0.24, easeInOutCubic(ramp(frame, 0, 510)));
          const cam = {
            pos: vec3(Math.sin(orbit) * 13.0, 3.3, -Math.cos(orbit) * 13.0),
            target: vec3(0, -0.3, 0),
            fov: 40,
            width,
            height,
            centerX: width * 0.72,
            centerY: height * 0.48,
          };
          const basis = buildCameraBasis(cam);
          drawPerspectiveGrid(ctx, basis, -2.6, 14, 1.35, colors.purple, 0.18);

          const faces: Face3D[] = [];
          const rot = { x: 0.06, y: frame * 0.012, z: 0 };

          // Chamber A: Authoritative .spasm Target
          faces.push(
            ...buildBoxFaces(vec3(-2.35, 0.2, 0), vec3(1.85, 2.5, 1.85), rot, {
              color: colors.cyan,
              alpha: 0.34,
              stroke: colors.cyan,
              strokeAlpha: 0.88,
              strokeWidth: 1.5,
              emissive: 0.32,
              specular: 0.9,
              doubleSided: true,
            }),
          );

          // Chamber B: AI Candidate .py Rewritten Mirror
          faces.push(
            ...buildBoxFaces(vec3(2.35, 0.2, 0), vec3(1.85, 2.5, 1.85), { x: 0.06, y: -frame * 0.012, z: 0 }, {
              color: verifiedT > 0.4 ? colors.green : colors.purple,
              alpha: 0.34,
              stroke: verifiedT > 0.4 ? colors.green : colors.purple,
              strokeAlpha: 0.88,
              strokeWidth: 1.5,
              emissive: 0.32,
              specular: 0.9,
              doubleSided: true,
            }),
          );

          // Central Equivalence Verification Lock Crystal
          const lockColor = verifiedT > 0.4 ? colors.green : colors.gold;
          faces.push(
            ...buildCrystalFaces(
              vec3(0, 0.2, 0),
              0.88 + verifiedT * 0.18,
              1.35 + verifiedT * 0.2,
              6,
              { x: 0.15, y: frame * 0.032, z: 0 },
              {
                color: lockColor,
                alpha: 0.82,
                stroke: "#FFFFFF",
                strokeAlpha: 0.88,
                emissive: 0.45 + verifiedT * 0.25,
                specular: 1.0,
                doubleSided: true,
              },
            ),
          );

          renderMeshFaces(ctx, faces, basis);

          // Differential test vector beams firing from both chambers into the central crystal
          const testPhase = easeOutCubic(ramp(frame, 195, 245));
          if (testPhase > 0.02) {
            const ys = [-0.55, 0.2, 0.95];
            for (let i = 0; i < ys.length; i++) {
              drawBeam3D(
                ctx,
                [vec3(-1.4, ys[i], 0), vec3(0, 0.2, 0)],
                basis,
                verifiedT > 0.4 ? colors.green : colors.cyan,
                2.0,
                0.78 * testPhase,
              );
              drawBeam3D(
                ctx,
                [vec3(1.4, ys[i], 0), vec3(0, 0.2, 0)],
                basis,
                verifiedT > 0.4 ? colors.green : colors.purple,
                2.0,
                0.78 * testPhase,
              );
              const tOrb = ((frame * 0.035 + i * 0.33) % 1);
              const pL = projectPoint(vec3(lerp(-1.4, 0, tOrb), lerp(ys[i], 0.2, tOrb), 0), basis);
              const pR = projectPoint(vec3(lerp(1.4, 0, tOrb), lerp(ys[i], 0.2, tOrb), 0), basis);
              if (pL.visible) drawGlowOrb(ctx, pL.x, pL.y, 18, colors.cyan, 0.72 * testPhase);
              if (pR.visible) drawGlowOrb(ctx, pR.x, pR.y, 18, colors.purple, 0.72 * testPhase);
            }
          }

          if (verifiedT > 0.1) {
            const cPt = projectPoint(vec3(0, 0.2, 0), basis);
            if (cPt.visible) {
              drawGlowOrb(ctx, cPt.x, cPt.y, 115 * verifiedT, colors.green, 0.75 * verifiedT);
            }
          }
        }}
      />

      {/* Left Column: Title + SSE AI Copilot + BM25 Context Cards */}
      <div
        style={{
          display: "flex",
          flexDirection: "column",
          left: GUTTER,
          position: "absolute",
          top: 90,
          width: 820,
        }}
      >
        <KineticTitle
          frame={frame}
          eyebrow="OPT-IN AI MIRROR SYNC · SSE + BM25 + EQUIVALENCE"
          title="Never trust AI unverified"
          highlight="unverified"
          subtitle="Live SSE streaming + BM25 doc retrieval proposes Python repairs — accepted only after sandboxed proof."
          accent={colors.purple}
          size={46}
        />

        {/* AI Copilot Streaming Card */}
        <GlassCard
          accent={verifiedT > 0.5 ? colors.green : stalePhase ? colors.coral : colors.purple}
          glow={0.38}
          padding="18px 22px"
          radius={18}
          sheenPos={ramp(frame, 355, 415)}
          style={{
            marginTop: 24,
            opacity: easeOutCubic(ramp(frame, 20, 52)),
          }}
        >
          <div style={{ alignItems: "center", display: "flex", justifyContent: "space-between" }}>
            <div style={{ alignItems: "center", display: "flex", gap: 10 }}>
              <Badge
                color={verifiedT > 0.5 ? colors.green : stalePhase ? colors.coral : colors.purple}
                filled
              >
                {verifiedT > 0.5
                  ? "MIRROR ACCEPTED"
                  : stalePhase
                    ? "MIRROR STALE · .SPASM EDITED"
                    : "SSE STREAMING · SELF-REPAIR"}
              </Badge>
            </div>
            <span style={{ color: colors.muted, fontFamily: FONT_MONO, fontSize: 12.5 }}>
              POST /api/chat-stream · Cancelable
            </span>
          </div>

          <div
            style={{
              backgroundColor: "rgba(4, 12, 18, 0.85)",
              border: `1px solid ${hexToRgba(colors.purple, 0.3)}`,
              borderRadius: 12,
              color: colors.text,
              fontFamily: FONT_MONO,
              fontSize: 15.5,
              lineHeight: 1.55,
              marginTop: 14,
              minHeight: 88,
              padding: "12px 16px",
              whiteSpace: "pre",
            }}
          >
            {SSE_RESPONSE_TEXT.slice(0, charsShown)}
            {streamProgress > 0 && streamProgress < 1 ? (
              <span style={{ color: colors.purple }}>▍</span>
            ) : null}
          </div>

          {/* BM25 Retrieved Documentation Context Pills */}
          <div style={{ marginTop: 14 }}>
            <div style={{ color: colors.muted, fontFamily: FONT_MONO, fontSize: 11.5, fontWeight: 700, letterSpacing: 2 }}>
              BM25 DOC RETRIEVAL CONTEXT
            </div>
            <div style={{ display: "grid", gap: 10, gridTemplateColumns: "repeat(3, 1fr)", marginTop: 8 }}>
              {BM25_DOCS.map((doc, idx) => {
                const dt = easeOutCubic(ramp(frame, 64 + idx * 14, 86 + idx * 14));
                return (
                  <div
                    key={doc.file}
                    style={{
                      backgroundColor: hexToRgba(colors.purple, 0.1),
                      border: `1px solid ${hexToRgba(colors.purple, 0.36)}`,
                      borderRadius: 10,
                      opacity: dt,
                      padding: "8px 12px",
                      transform: `translateY(${lerp(12, 0, dt)}px)`,
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <span style={{ color: colors.purple, fontFamily: FONT_MONO, fontSize: 11.5, fontWeight: 800 }}>
                        {doc.score}
                      </span>
                    </div>
                    <div style={{ color: colors.text, fontFamily: FONT_MONO, fontSize: 12.5, fontWeight: 700, marginTop: 3 }}>
                      {doc.file}
                    </div>
                    <div style={{ color: colors.textDim, fontFamily: FONT_DISPLAY, fontSize: 11.5, marginTop: 2 }}>
                      {doc.tag}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </GlassCard>

        {/* Bottom Verification Gate Checklist */}
        <div
          style={{
            display: "grid",
            gap: 10,
            gridTemplateColumns: "repeat(2, 1fr)",
            marginTop: 16,
          }}
        >
          {VERIFY_STEPS.map((st) => {
            const t = easeOutCubic(ramp(frame, st.at, st.at + 20));
            return (
              <GlassCard
                key={st.label}
                accent={st.color}
                glow={t * 0.36}
                padding="12px 16px"
                radius={14}
                style={{
                  opacity: 0.25 + t * 0.75,
                  transform: `translateY(${lerp(12, 0, t)}px)`,
                }}
              >
                <div style={{ color: colors.textDim, fontFamily: FONT_DISPLAY, fontSize: 13.5, fontWeight: 600 }}>
                  {st.label}
                </div>
                <div style={{ color: st.color, fontFamily: FONT_MONO, fontSize: 14.5, fontWeight: 800, marginTop: 4 }}>
                  ✓ {st.result}
                </div>
              </GlassCard>
            );
          })}
        </div>
      </div>

      {/* Right-Bottom Verified Seal Under 3D Dual Chambers */}
      <div
        style={{
          bottom: 132,
          display: "flex",
          justifyContent: "center",
          opacity: verifiedT,
          position: "absolute",
          right: GUTTER,
          transform: `scale(${lerp(0.86, 1, verifiedT)})`,
          width: 720,
        }}
      >
        <GlassCard accent={colors.green} glow={0.68} padding="16px 30px" radius={18}>
          <div style={{ alignItems: "center", display: "flex", gap: 18 }}>
            <Badge color={colors.green} filled>PROOF LOCKED</Badge>
            <div>
              <div style={{ color: colors.green, fontFamily: FONT_DISPLAY, fontSize: 24, fontWeight: 850 }}>
                BEHAVIORALLY EQUIVALENT
              </div>
              <div style={{ color: colors.textDim, fontFamily: FONT_MONO, fontSize: 13 }}>
                Exact IR + Sandboxed C++17 / SafeVM Differential Pass
              </div>
            </div>
          </div>
        </GlassCard>
      </div>
    </AbsoluteFill>
  );
};
