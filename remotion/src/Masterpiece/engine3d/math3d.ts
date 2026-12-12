import { clamp01, hexToRgb } from "../theme";

export type Vec3 = {
  readonly x: number;
  readonly y: number;
  readonly z: number;
};

export type Rot3 = {
  readonly x: number;
  readonly y: number;
  readonly z: number;
};

export type Camera3D = {
  readonly pos: Vec3;
  readonly target: Vec3;
  readonly fov: number;
  readonly width: number;
  readonly height: number;
  readonly centerX?: number;
  readonly centerY?: number;
};

export type ProjectedPoint = {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly scale: number;
  readonly visible: boolean;
};

export type Face3D = {
  readonly verts: readonly Vec3[];
  readonly color: string;
  readonly alpha?: number;
  readonly stroke?: string;
  readonly strokeAlpha?: number;
  readonly strokeWidth?: number;
  readonly emissive?: number;
  readonly specular?: number;
  readonly doubleSided?: boolean;
};

export const vec3 = (x: number, y: number, z: number): Vec3 => ({ x, y, z });

export const add3 = (a: Vec3, b: Vec3): Vec3 => ({
  x: a.x + b.x,
  y: a.y + b.y,
  z: a.z + b.z,
});

export const sub3 = (a: Vec3, b: Vec3): Vec3 => ({
  x: a.x - b.x,
  y: a.y - b.y,
  z: a.z - b.z,
});

export const scale3 = (v: Vec3, s: number): Vec3 => ({
  x: v.x * s,
  y: v.y * s,
  z: v.z * s,
});

export const dot3 = (a: Vec3, b: Vec3): number =>
  a.x * b.x + a.y * b.y + a.z * b.z;

export const cross3 = (a: Vec3, b: Vec3): Vec3 => ({
  x: a.y * b.z - a.z * b.y,
  y: a.z * b.x - a.x * b.z,
  z: a.x * b.y - a.y * b.x,
});

export const len3 = (v: Vec3): number =>
  Math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z);

export const norm3 = (v: Vec3): Vec3 => {
  const l = len3(v);
  return l > 1e-6 ? scale3(v, 1 / l) : { x: 0, y: 1, z: 0 };
};

export const rotate3 = (v: Vec3, r: Rot3): Vec3 => {
  const cx = Math.cos(r.x);
  const sx = Math.sin(r.x);
  const y1 = v.y * cx - v.z * sx;
  const z1 = v.y * sx + v.z * cx;

  const cy = Math.cos(r.y);
  const sy = Math.sin(r.y);
  const x2 = v.x * cy + z1 * sy;
  const z2 = -v.x * sy + z1 * cy;

  const cz = Math.cos(r.z);
  const sz = Math.sin(r.z);
  return {
    x: x2 * cz - y1 * sz,
    y: x2 * sz + y1 * cz,
    z: z2,
  };
};

export type CameraBasis = {
  readonly right: Vec3;
  readonly up: Vec3;
  readonly forward: Vec3;
  readonly focal: number;
  readonly cx: number;
  readonly cy: number;
  readonly pos: Vec3;
};

export const buildCameraBasis = (cam: Camera3D): CameraBasis => {
  const forward = norm3(sub3(cam.target, cam.pos));
  const worldUp = { x: 0, y: 1, z: 0 };
  const right = norm3(cross3(worldUp, forward));
  const up = norm3(cross3(forward, right));
  const focal = (cam.height * 0.5) / Math.tan((cam.fov * Math.PI) / 360);
  return {
    right,
    up,
    forward,
    focal,
    cx: cam.centerX ?? cam.width * 0.5,
    cy: cam.centerY ?? cam.height * 0.5,
    pos: cam.pos,
  };
};

export const projectPoint = (p: Vec3, basis: CameraBasis): ProjectedPoint => {
  const rel = sub3(p, basis.pos);
  const z = dot3(rel, basis.forward);
  if (z <= 0.15) {
    return { x: 0, y: 0, z, scale: 0, visible: false };
  }
  const xCam = dot3(rel, basis.right);
  const yCam = dot3(rel, basis.up);
  const scale = basis.focal / z;
  return {
    x: basis.cx + xCam * scale,
    y: basis.cy - yCam * scale,
    z,
    scale,
    visible: true,
  };
};

const KEY_LIGHT = norm3({ x: -0.45, y: 0.82, z: -0.52 });
const FILL_LIGHT = norm3({ x: 0.72, y: 0.25, z: 0.64 });

/**
 * Renders an array of 3D faces with painter's-algorithm Z-sorting,
 * directional Lambert + Blinn-Phong specular + Fresnel rim lighting.
 */
export const renderMeshFaces = (
  ctx: CanvasRenderingContext2D,
  faces: readonly Face3D[],
  basis: CameraBasis,
): void => {
  type DrawItem = {
    pts: ProjectedPoint[];
    depth: number;
    fillStyle: string;
    strokeStyle: string | null;
    strokeWidth: number;
  };

  const items: DrawItem[] = [];

  for (let i = 0; i < faces.length; i++) {
    const f = faces[i];
    if (f.verts.length < 3) continue;

    let cx = 0;
    let cy = 0;
    let cz = 0;
    const pts: ProjectedPoint[] = [];
    let allVisible = true;
    for (let j = 0; j < f.verts.length; j++) {
      const v = f.verts[j];
      cx += v.x;
      cy += v.y;
      cz += v.z;
      const proj = projectPoint(v, basis);
      if (!proj.visible) {
        allVisible = false;
        break;
      }
      pts.push(proj);
    }
    if (!allVisible) continue;

    const invN = 1 / f.verts.length;
    const center = { x: cx * invN, y: cy * invN, z: cz * invN };
    const e1 = sub3(f.verts[1], f.verts[0]);
    const e2 = sub3(f.verts[2], f.verts[0]);
    let normal = norm3(cross3(e1, e2));
    const viewDir = norm3(sub3(basis.pos, center));
    let ndv = dot3(normal, viewDir);

    if (ndv < 0) {
      if (!f.doubleSided) continue;
      normal = scale3(normal, -1);
      ndv = -ndv;
    }

    const diffKey = Math.max(0, dot3(normal, KEY_LIGHT));
    const diffFill = Math.max(0, dot3(normal, FILL_LIGHT));
    const halfVec = norm3(add3(KEY_LIGHT, viewDir));
    const specPow = Math.pow(Math.max(0, dot3(normal, halfVec)), 28);
    const fresnel = Math.pow(1 - clamp01(ndv), 2.4);

    const emissive = f.emissive ?? 0.24;
    const specWeight = f.specular ?? 0.55;
    const shade = clamp01(emissive + diffKey * 0.62 + diffFill * 0.22);
    const [r0, g0, b0] = hexToRgb(f.color);
    const boost = specPow * specWeight * 175 + fresnel * 62;
    const r = Math.min(255, Math.round(r0 * shade + boost));
    const g = Math.min(255, Math.round(g0 * shade + boost));
    const b = Math.min(255, Math.round(b0 * shade + boost));
    const alpha = clamp01((f.alpha ?? 0.9) + fresnel * 0.14);

    let depthSum = 0;
    for (let j = 0; j < pts.length; j++) {
      depthSum += pts[j].z;
    }

    let strokeStyle: string | null = null;
    if (f.stroke) {
      const [sr, sg, sb] = hexToRgb(f.stroke);
      const sa = clamp01((f.strokeAlpha ?? 0.55) + fresnel * 0.32);
      strokeStyle = `rgba(${sr}, ${sg}, ${sb}, ${sa.toFixed(3)})`;
    }

    items.push({
      pts,
      depth: depthSum * invN,
      fillStyle: `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`,
      strokeStyle,
      strokeWidth: f.strokeWidth ?? 1.25,
    });
  }

  items.sort((a, b) => b.depth - a.depth);

  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    ctx.beginPath();
    ctx.moveTo(it.pts[0].x, it.pts[0].y);
    for (let j = 1; j < it.pts.length; j++) {
      ctx.lineTo(it.pts[j].x, it.pts[j].y);
    }
    ctx.closePath();
    ctx.fillStyle = it.fillStyle;
    ctx.fill();
    if (it.strokeStyle) {
      ctx.strokeStyle = it.strokeStyle;
      ctx.lineWidth = it.strokeWidth;
      ctx.lineJoin = "round";
      ctx.stroke();
    }
  }
};

/** Builds a lit 3D rectangular prism (slab, cube, or rising benchmark bar). */
export const buildBoxFaces = (
  center: Vec3,
  size: Vec3,
  rot: Rot3,
  options: {
    color: string;
    alpha?: number;
    stroke?: string;
    strokeAlpha?: number;
    strokeWidth?: number;
    emissive?: number;
    specular?: number;
    doubleSided?: boolean;
  },
): Face3D[] => {
  const hx = size.x * 0.5;
  const hy = size.y * 0.5;
  const hz = size.z * 0.5;
  const raw: Vec3[] = [
    vec3(-hx, -hy, -hz),
    vec3(hx, -hy, -hz),
    vec3(hx, hy, -hz),
    vec3(-hx, hy, -hz),
    vec3(-hx, -hy, hz),
    vec3(hx, -hy, hz),
    vec3(hx, hy, hz),
    vec3(-hx, hy, hz),
  ];
  const v = raw.map((p) => add3(rotate3(p, rot), center));
  const quads: readonly [number, number, number, number][] = [
    [0, 3, 2, 1], // -Z
    [4, 5, 6, 7], // +Z
    [0, 1, 5, 4], // -Y
    [2, 3, 7, 6], // +Y
    [0, 4, 7, 3], // -X
    [1, 2, 6, 5], // +X
  ];
  return quads.map(([a, b, c, d]) => ({
    verts: [v[a], v[b], v[c], v[d]],
    ...options,
  }));
};

/** Builds a faceted 3D diamond / bipyramid crystal prism. */
export const buildCrystalFaces = (
  center: Vec3,
  radius: number,
  halfHeight: number,
  sides: number,
  rot: Rot3,
  options: {
    color: string;
    alpha?: number;
    stroke?: string;
    strokeAlpha?: number;
    emissive?: number;
    specular?: number;
    doubleSided?: boolean;
  },
): Face3D[] => {
  const top = add3(rotate3(vec3(0, halfHeight, 0), rot), center);
  const bot = add3(rotate3(vec3(0, -halfHeight, 0), rot), center);
  const ring: Vec3[] = [];
  for (let i = 0; i < sides; i++) {
    const a = (i / sides) * Math.PI * 2;
    ring.push(
      add3(rotate3(vec3(Math.cos(a) * radius, 0, Math.sin(a) * radius), rot), center),
    );
  }
  const faces: Face3D[] = [];
  for (let i = 0; i < sides; i++) {
    const next = (i + 1) % sides;
    faces.push({ verts: [top, ring[next], ring[i]], ...options });
    faces.push({ verts: [bot, ring[i], ring[next]], ...options });
  }
  return faces;
};

/** Builds a true 3D toroidal ring (for defense shields & orbital tracks). */
export const buildTorusFaces = (
  center: Vec3,
  majorR: number,
  minorR: number,
  segU: number,
  segV: number,
  rot: Rot3,
  options: {
    color: string;
    alpha?: number;
    stroke?: string;
    strokeAlpha?: number;
    emissive?: number;
    specular?: number;
    doubleSided?: boolean;
  },
): Face3D[] => {
  const grid: Vec3[][] = [];
  for (let iu = 0; iu <= segU; iu++) {
    const u = (iu / segU) * Math.PI * 2;
    const cu = Math.cos(u);
    const su = Math.sin(u);
    const col: Vec3[] = [];
    for (let iv = 0; iv <= segV; iv++) {
      const v = (iv / segV) * Math.PI * 2;
      const r = majorR + minorR * Math.cos(v);
      const local = vec3(r * cu, minorR * Math.sin(v), r * su);
      col.push(add3(rotate3(local, rot), center));
    }
    grid.push(col);
  }
  const faces: Face3D[] = [];
  for (let iu = 0; iu < segU; iu++) {
    for (let iv = 0; iv < segV; iv++) {
      faces.push({
        verts: [
          grid[iu][iv],
          grid[iu + 1][iv],
          grid[iu + 1][iv + 1],
          grid[iu][iv + 1],
        ],
        ...options,
      });
    }
  }
  return faces;
};

/**
 * Builds a luminous twisted 3D Möbius-like Ouroboros ribbon with gradient colors
 * cycling through Stage 0 (cyan) → Stage 1 (gold) → Stage 2 (emerald).
 */
export const buildMobiusRibbonFaces = (
  center: Vec3,
  radius: number,
  halfWidth: number,
  segU: number,
  segV: number,
  rot: Rot3,
  colorAtU: (uNorm: number) => string,
  alpha = 0.72,
): Face3D[] => {
  const grid: Vec3[][] = [];
  for (let iu = 0; iu <= segU; iu++) {
    const u = (iu / segU) * Math.PI * 2;
    const cu = Math.cos(u);
    const su = Math.sin(u);
    const halfU = u * 0.5;
    const ch = Math.cos(halfU);
    const sh = Math.sin(halfU);
    const col: Vec3[] = [];
    for (let iv = 0; iv <= segV; iv++) {
      const s = ((iv / segV) * 2 - 1) * halfWidth;
      const r = radius + s * ch;
      const local = vec3(r * cu, s * sh, r * su);
      col.push(add3(rotate3(local, rot), center));
    }
    grid.push(col);
  }
  const faces: Face3D[] = [];
  for (let iu = 0; iu < segU; iu++) {
    const c = colorAtU(iu / segU);
    for (let iv = 0; iv < segV; iv++) {
      faces.push({
        verts: [
          grid[iu][iv],
          grid[iu + 1][iv],
          grid[iu + 1][iv + 1],
          grid[iu][iv + 1],
        ],
        color: c,
        alpha,
        stroke: c,
        strokeAlpha: iv === 0 || iv === segV - 1 ? 0.65 : 0.16,
        strokeWidth: iv === 0 || iv === segV - 1 ? 1.5 : 0.7,
        emissive: 0.34,
        specular: 0.85,
        doubleSided: true,
      });
    }
  }
  return faces;
};

/** Draws a crisp depth-fogged 3D horizon grid on the Y = floorY plane. */
export const drawPerspectiveGrid = (
  ctx: CanvasRenderingContext2D,
  basis: CameraBasis,
  floorY: number,
  extent: number,
  step: number,
  colorHex: string,
  maxAlpha = 0.22,
): void => {
  const [r, g, b] = hexToRgb(colorHex);
  ctx.save();
  ctx.lineWidth = 1;
  for (let x = -extent; x <= extent; x += step) {
    const p1 = projectPoint(vec3(x, floorY, -extent), basis);
    const p2 = projectPoint(vec3(x, floorY, extent), basis);
    if (!p1.visible && !p2.visible) continue;
    const a = projectPoint(vec3(x, floorY, -extent * 0.45), basis);
    const bPt = projectPoint(vec3(x, floorY, extent), basis);
    if (!a.visible || !bPt.visible) continue;
    const distAlpha = maxAlpha * (1 - Math.abs(x) / (extent * 1.15));
    const grad = ctx.createLinearGradient(a.x, a.y, bPt.x, bPt.y);
    grad.addColorStop(0, `rgba(${r},${g},${b},${(distAlpha * 0.9).toFixed(3)})`);
    grad.addColorStop(1, `rgba(${r},${g},${b},0)`);
    ctx.strokeStyle = grad;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(bPt.x, bPt.y);
    ctx.stroke();
  }
  for (let z = -extent * 0.4; z <= extent; z += step) {
    const p1 = projectPoint(vec3(-extent, floorY, z), basis);
    const p2 = projectPoint(vec3(extent, floorY, z), basis);
    if (!p1.visible || !p2.visible) continue;
    const fade = clamp01(1 - (z + extent * 0.4) / (extent * 1.45));
    const alpha = maxAlpha * fade;
    ctx.strokeStyle = `rgba(${r},${g},${b},${alpha.toFixed(3)})`;
    ctx.beginPath();
    ctx.moveTo(p1.x, p1.y);
    ctx.lineTo(p2.x, p2.y);
    ctx.stroke();
  }
  ctx.restore();
};

/** Draws an additive radial volumetric glow orb. */
export const drawGlowOrb = (
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  radius: number,
  colorHex: string,
  intensity = 0.9,
): void => {
  if (radius <= 0.5 || intensity <= 0.01) return;
  const [r, g, b] = hexToRgb(colorHex);
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  const grad = ctx.createRadialGradient(x, y, 0, x, y, radius);
  grad.addColorStop(0, `rgba(255, 255, 255, ${clamp01(intensity * 0.92).toFixed(3)})`);
  grad.addColorStop(0.22, `rgba(${r}, ${g}, ${b}, ${clamp01(intensity * 0.78).toFixed(3)})`);
  grad.addColorStop(0.55, `rgba(${r}, ${g}, ${b}, ${clamp01(intensity * 0.24).toFixed(3)})`);
  grad.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
};

/** Draws a luminous 3D curve / fiber-optic energy beam between 3D points. */
export const drawBeam3D = (
  ctx: CanvasRenderingContext2D,
  points: readonly Vec3[],
  basis: CameraBasis,
  colorHex: string,
  width = 2.4,
  alpha = 0.85,
): void => {
  const projected = points
    .map((p) => projectPoint(p, basis))
    .filter((p) => p.visible);
  if (projected.length < 2) return;
  const [r, g, b] = hexToRgb(colorHex);
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  // Soft outer bloom pass
  ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${(alpha * 0.28).toFixed(3)})`;
  ctx.lineWidth = width * 4.2;
  ctx.beginPath();
  ctx.moveTo(projected[0].x, projected[0].y);
  for (let i = 1; i < projected.length; i++) {
    ctx.lineTo(projected[i].x, projected[i].y);
  }
  ctx.stroke();

  // Crisp core pass
  ctx.strokeStyle = `rgba(${Math.min(255, r + 60)}, ${Math.min(255, g + 60)}, ${Math.min(255, b + 60)}, ${clamp01(alpha).toFixed(3)})`;
  ctx.lineWidth = width;
  ctx.stroke();
  ctx.restore();
};
