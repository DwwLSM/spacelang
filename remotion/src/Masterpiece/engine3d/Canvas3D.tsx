import type { CSSProperties } from "react";
import { useLayoutEffect, useRef } from "react";

type Canvas3DProps = {
  readonly width?: number;
  readonly height?: number;
  readonly dpr?: number;
  readonly style?: CSSProperties;
  readonly draw: (
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
  ) => void;
};

/**
 * Synchronous, frame-deterministic HiDPI 3D canvas renderer for Remotion.
 * Draws inside `useLayoutEffect` so every rendered frame is ready before paint
 * without async flicker or WebGL headless driver instability.
 */
export const Canvas3D: React.FC<Canvas3DProps> = ({
  width = 1920,
  height = 1080,
  dpr = 1.5,
  style,
  draw,
}) => {
  const ref = useRef<HTMLCanvasElement | null>(null);

  useLayoutEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    draw(ctx, width, height);
    ctx.restore();
  });

  return (
    <canvas
      ref={ref}
      width={Math.round(width * dpr)}
      height={Math.round(height * dpr)}
      style={{
        display: "block",
        height,
        pointerEvents: "none",
        width,
        ...style,
      }}
    />
  );
};
