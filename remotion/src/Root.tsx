import { Composition } from "remotion";
import { MyComposition } from "./Composition";
import { SpaceLangTour56 } from "./Tour56/SpaceLangTour56";
import { TOTAL_FRAMES } from "./Tour56";
import { VIDEO } from "./Tour56/script";
import { SpaceLangSelfHosting } from "./SelfHosting";
import {
  SpaceLangMasterpiece,
  TOTAL_FRAMES as MASTERPIECE_FRAMES,
  VIDEO as MASTERPIECE_VIDEO,
} from "./Masterpiece";

export const RemotionRoot: React.FC = () => {
  return (
    <>
      <MyComposition />
      <Composition
        id="SpaceLangMasterpiece"
        component={SpaceLangMasterpiece}
        durationInFrames={MASTERPIECE_FRAMES}
        fps={MASTERPIECE_VIDEO.fps}
        width={MASTERPIECE_VIDEO.width}
        height={MASTERPIECE_VIDEO.height}
        defaultProps={{
          withAudio: true,
          showCaptions: true,
        }}
      />
      <Composition
        id="SpaceLangTour56"
        component={SpaceLangTour56}
        durationInFrames={TOTAL_FRAMES}
        fps={VIDEO.fps}
        width={VIDEO.width}
        height={VIDEO.height}
      />
      <Composition
        id="SpaceLangSelfHosting"
        component={SpaceLangSelfHosting}
        durationInFrames={1800}
        fps={30}
        width={1920}
        height={1080}
      />
    </>
  );
};
