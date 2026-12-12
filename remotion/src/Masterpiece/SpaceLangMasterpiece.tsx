import type { FC } from "react";
import { AbsoluteFill, Audio, staticFile, useCurrentFrame } from "remotion";
import { ActProgressHUD } from "./components/ActProgressHUD";
import { Backdrop3D } from "./components/Backdrop3D";
import { CinemaCaption } from "./components/CinemaCaption";
import { Act01ColdOpen } from "./scenes/Act01ColdOpen";
import { Act02Architecture } from "./scenes/Act02Architecture";
import { Act03WireV1 } from "./scenes/Act03WireV1";
import { Act04Pyfront } from "./scenes/Act04Pyfront";
import { Act05CppEngine } from "./scenes/Act05CppEngine";
import { Act06Studio } from "./scenes/Act06Studio";
import { Act07AIVerify } from "./scenes/Act07AIVerify";
import { Act08Fortress } from "./scenes/Act08Fortress";
import { Act09SelfHosting } from "./scenes/Act09SelfHosting";
import { Act10Finale } from "./scenes/Act10Finale";
import {
  ACT_STARTS,
  ACTS,
  GLOBAL_CAPTIONS,
  TOTAL_FRAMES,
  VIDEO,
} from "./script";
import {
  colors,
  easeInOutCubic,
  FONT_DISPLAY,
  hexToRgba,
  lerp,
  ramp,
} from "./theme";

export type MasterpieceProps = {
  readonly withAudio?: boolean;
  readonly showCaptions?: boolean;
};

const ACT_COMPONENTS: readonly FC<{ readonly frame: number }>[] = [
  Act01ColdOpen,
  Act02Architecture,
  Act03WireV1,
  Act04Pyfront,
  Act05CppEngine,
  Act06Studio,
  Act07AIVerify,
  Act08Fortress,
  Act09SelfHosting,
  Act10Finale,
];

const findActiveActIndex = (frame: number): number => {
  for (let i = ACTS.length - 1; i >= 0; i--) {
    if (frame >= ACT_STARTS[i]) return i;
  }
  return 0;
};

/**
 * `SpaceLangMasterpiece`: 1920x1080, 30 fps, 4950 frames (2m 45s).
 * Ten vivid 3D acts covering v1 Core IR [55, 1], optional .py desugaring,
 * 114.7x C++17 Vectorcall VM, OPT_SP Studio + SSE AI Copilot + Differential
 * Proof, PR #24 Security Fortress, and 3-Stage Self-Hosting Fixed Point.
 */
export const SpaceLangMasterpiece: React.FC<MasterpieceProps> = ({
  withAudio = true,
  showCaptions = true,
}) => {
  const frame = useCurrentFrame();
  const activeIndex = findActiveActIndex(frame);
  const activeAct = ACTS[activeIndex];
  const activeStart = ACT_STARTS[activeIndex];
  const localFrame = frame - activeStart;
  const accentHex = colors[activeAct.accent];

  // Smooth 3D Z-zoom + volumetric sheen crossfade across act boundaries
  const transitionLen = VIDEO.transitionFrames;
  const inTransition = activeIndex > 0 && localFrame < transitionLen;
  const transT = inTransition
    ? easeInOutCubic(ramp(localFrame, 0, transitionLen))
    : 1;

  const ActiveScene = ACT_COMPONENTS[activeIndex];
  const PrevScene = activeIndex > 0 ? ACT_COMPONENTS[activeIndex - 1] : null;
  const prevDuration = activeIndex > 0 ? ACTS[activeIndex - 1].duration : 0;

  // Hide top HUD during Cold Open (Act 01) and Finale (Act 10) for pure cinema framing
  const hideHeader = activeIndex === 0 || activeIndex === ACTS.length - 1;

  return (
    <AbsoluteFill
      style={{
        backgroundColor: colors.void,
        color: colors.text,
        fontFamily: FONT_DISPLAY,
        overflow: "hidden",
      }}
    >
      {withAudio ? (
        <Audio src={staticFile("masterpiece-audio.mp3")} volume={0.85} />
      ) : null}

      {/* Persistent cosmic 3D parallax backdrop */}
      <Backdrop3D frame={frame} accentHex={accentHex} />

      {/* Outgoing act gently receding during cross-act 3D transition */}
      {inTransition && PrevScene ? (
        <AbsoluteFill
          style={{
            opacity: 1 - transT,
            transform: `scale(${lerp(1, 1.055, transT).toFixed(4)})`,
          }}
        >
          <PrevScene frame={prevDuration - 1} />
        </AbsoluteFill>
      ) : null}

      {/* Incoming / active act zooming cleanly into crisp focus */}
      <AbsoluteFill
        style={{
          opacity: transT,
          transform: inTransition
            ? `scale(${lerp(0.955, 1, transT).toFixed(4)})`
            : undefined,
        }}
      >
        <ActiveScene frame={localFrame} />
      </AbsoluteFill>

      {/* Subtle luminous vertical wipe flash on act transitions */}
      {inTransition ? (
        <AbsoluteFill
          style={{
            background: `linear-gradient(90deg, transparent ${Math.round(transT * 100 - 18)}%, ${hexToRgba(accentHex, 0.22 * Math.sin(transT * Math.PI))} ${Math.round(transT * 100)}%, transparent ${Math.round(transT * 100 + 18)}%)`,
            pointerEvents: "none",
          }}
        />
      ) : null}

      {/* Minimal top chapter bar & bottom 10-act segmented progress line */}
      <ActProgressHUD
        frame={frame}
        activeIndex={activeIndex}
        hideHeader={hideHeader}
      />

      {/* Burned-in cinema captions */}
      {showCaptions ? (
        <CinemaCaption
          frame={frame}
          cues={GLOBAL_CAPTIONS}
          accent={accentHex}
        />
      ) : null}
    </AbsoluteFill>
  );
};

export { TOTAL_FRAMES, VIDEO, ACTS };
