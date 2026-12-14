import {
  altitudeToFlatZoomRad,
  buildTangentBasis,
  clampLat,
  normalizeLon,
  unitPosToScreenPx,
} from './mathSphere';
import type {
  CameraViewState,
  PlanetConfig,
  ProjectionMode,
  ReferenceLayer,
  Vec3,
} from '../types/planet';

const MAX_IMPORT_DIM = 2048;

/**
 * Loads an image File/Blob, validates it, downscales if huge so IndexedDB saves stay crisp & fast,
 * and spawns a ReferenceLayer centered right on the current camera viewport.
 */
export async function createReferenceLayerFromFile(
  file: File | Blob,
  cam: CameraViewState,
  config: PlanetConfig,
  projection: ProjectionMode,
  tanHalfFov: number,
  fallbackName = 'Reference Image',
): Promise<ReferenceLayer> {
  const rawName =
    file instanceof File && file.name
      ? file.name.replace(/\.[^.]+$/, '')
      : fallbackName;

  const objectUrl = URL.createObjectURL(file);
  try {
    const img = await loadHtmlImage(objectUrl);
    const natW = Math.max(1, img.naturalWidth || img.width || 1);
    const natH = Math.max(1, img.naturalHeight || img.height || 1);
    const aspectRatio = natW / natH;

    // Resize if larger than MAX_IMPORT_DIM while preserving transparency
    const scale = Math.min(1, MAX_IMPORT_DIM / Math.max(natW, natH));
    const outW = Math.max(1, Math.round(natW * scale));
    const outH = Math.max(1, Math.round(natH * scale));

    const canvas = document.createElement('canvas');
    canvas.width = outW;
    canvas.height = outH;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('Could not initialize 2D canvas for image import.');
    }
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, 0, 0, outW, outH);

    // Keep PNG for alpha transparency; if opaque & large, WebP/JPEG saves space cleanly
    let dataUrl = '';
    const isJpegLike =
      file.type === 'image/jpeg' || file.type === 'image/jpg';
    if (isJpegLike) {
      dataUrl = canvas.toDataURL('image/jpeg', 0.88);
    } else {
      dataUrl = canvas.toDataURL('image/png');
    }

    // Compute a comfortable initial half-height (~30% of visible viewport vertical angular span)
    const viewHalfLatRad =
      projection === 'flat2d'
        ? altitudeToFlatZoomRad(cam.altitudeKm, config.radiusKm)
        : Math.min(
            Math.PI * 0.45,
            (cam.altitudeKm / Math.max(1, config.radiusKm)) * tanHalfFov,
          );
    const initialSpan = Math.max(
      0.00025,
      Math.min(Math.PI * 0.44, viewHalfLatRad * 0.62),
    );

    // Auto-detect full 2:1 world map when imported at planetary scale
    const looksLikeWorldMap =
      Math.abs(aspectRatio - 2.0) < 0.16 && viewHalfLatRad > 0.85;

    return {
      id: `ref_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
      name: rawName.slice(0, 48) || fallbackName,
      dataUrl,
      aspectRatio,
      centerLat: looksLikeWorldMap ? 0 : cam.focusLat,
      centerLon: looksLikeWorldMap ? 0 : cam.focusLon,
      spanLatRad: looksLikeWorldMap ? Math.PI * 0.5 : initialSpan,
      rotationDeg: 0,
      opacity: 0.65,
      visible: true,
      locked: false,
      blendMode: 'normal',
      mapping: looksLikeWorldMap ? 'equirect' : 'decal',
      flipX: false,
      flipY: false,
    };
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

export function loadHtmlImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to decode image file.'));
    img.src = src;
  });
}

/**
 * Maps normalized image coordinates (u in [-1, 1] left->right, v in [-1, 1] bottom->top)
 * onto an exact unit-sphere vector on the planet.
 * Mathematically identical across BOTH 3D Globe and 2D Equirectangular Map!
 */
export function referenceUvToUnitSphere(
  layer: ReferenceLayer,
  u: number,
  v: number,
): Vec3 {
  const halfH = Math.max(1e-5, Math.min(Math.PI * 0.5, layer.spanLatRad));
  const halfW =
    layer.mapping === 'equirect'
      ? Math.min(Math.PI, halfH * layer.aspectRatio)
      : Math.min(Math.PI * 0.96, halfH * layer.aspectRatio);

  const uf = layer.flipX ? -u : u;
  const vf = layer.flipY ? -v : v;
  const x0 = uf * halfW;
  const y0 = vf * halfH;

  const rotRad = (layer.rotationDeg * Math.PI) / 180;
  const cosR = Math.cos(rotRad);
  const sinR = Math.sin(rotRad);
  // Clockwise positive rotation in screen space
  const rx = x0 * cosR + y0 * sinR;
  const ry = -x0 * sinR + y0 * cosR;

  if (layer.mapping === 'equirect') {
    const lat = clampLat(layer.centerLat + ry);
    const lon = normalizeLon(layer.centerLon + rx);
    const cosLat = Math.cos(lat);
    return {
      x: cosLat * Math.cos(lon),
      y: Math.sin(lat),
      z: cosLat * Math.sin(lon),
    };
  }

  // Local spherical exponential map (geodesic decal: zero polar aspect distortion!)
  const basis = buildTangentBasis(layer.centerLat, layer.centerLon);
  const theta = Math.hypot(rx, ry);
  if (theta < 1e-9) {
    return basis.up;
  }
  const c = Math.cos(theta);
  const s = Math.sin(theta) / theta;
  const px = basis.up.x * c + (basis.east.x * rx + basis.north.x * ry) * s;
  const py = basis.up.y * c + (basis.east.y * rx + basis.north.y * ry) * s;
  const pz = basis.up.z * c + (basis.east.z * rx + basis.north.z * ry) * s;
  const len = Math.hypot(px, py, pz) || 1;
  return { x: px / len, y: py / len, z: pz / len };
}

/**
 * Exact inverse of referenceUvToUnitSphere for hit-testing clicks inside a reference layer
 * on EITHER 3D Globe or 2D Map.
 */
export function unitSphereToReferenceUv(
  layer: ReferenceLayer,
  unitPos: Vec3,
): { u: number; v: number; inside: boolean } {
  const halfH = Math.max(1e-5, Math.min(Math.PI * 0.5, layer.spanLatRad));
  const halfW =
    layer.mapping === 'equirect'
      ? Math.min(Math.PI, halfH * layer.aspectRatio)
      : Math.min(Math.PI * 0.96, halfH * layer.aspectRatio);

  let rx = 0;
  let ry = 0;

  if (layer.mapping === 'equirect') {
    const lat = Math.asin(Math.max(-1, Math.min(1, unitPos.y)));
    const lon = Math.atan2(unitPos.z, unitPos.x);
    rx = normalizeLon(lon - layer.centerLon);
    ry = lat - layer.centerLat;
  } else {
    const basis = buildTangentBasis(layer.centerLat, layer.centerLon);
    const cosTheta = Math.max(
      -1,
      Math.min(
        1,
        unitPos.x * basis.up.x +
          unitPos.y * basis.up.y +
          unitPos.z * basis.up.z,
      ),
    );
    const theta = Math.acos(cosTheta);
    if (theta > Math.PI * 0.92) {
      return { u: 99, v: 99, inside: false };
    }
    const tx =
      unitPos.x * basis.east.x +
      unitPos.y * basis.east.y +
      unitPos.z * basis.east.z;
    const ty =
      unitPos.x * basis.north.x +
      unitPos.y * basis.north.y +
      unitPos.z * basis.north.z;
    const tLen = Math.hypot(tx, ty);
    if (tLen > 1e-9) {
      rx = (tx / tLen) * theta;
      ry = (ty / tLen) * theta;
    }
  }

  // Inverse clockwise rotation
  const rotRad = (layer.rotationDeg * Math.PI) / 180;
  const cosR = Math.cos(rotRad);
  const sinR = Math.sin(rotRad);
  const x0 = rx * cosR - ry * sinR;
  const y0 = rx * sinR + ry * cosR;

  let u = x0 / halfW;
  let v = y0 / halfH;
  if (layer.flipX) u = -u;
  if (layer.flipY) v = -v;

  return { u, v, inside: Math.abs(u) <= 1.0 && Math.abs(v) <= 1.0 };
}

/**
 * Draws a single affine-mapped textured triangle with tiny 0.65px bleed expansion from
 * its centroid so adjacent mesh triangles have zero visible seams.
 */
function drawTexturedTriangle(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  sx0: number,
  sy0: number,
  sx1: number,
  sy1: number,
  sx2: number,
  sy2: number,
  u0: number,
  v0: number,
  u1: number,
  v1: number,
  u2: number,
  v2: number,
): void {
  const det = u0 * (v1 - v2) + u1 * (v2 - v0) + u2 * (v0 - v1);
  if (Math.abs(det) < 1e-6) return;

  // Backface / degenerate triangle check (allows flipped images where orientation reverses)
  const area2 = (sx1 - sx0) * (sy2 - sy0) - (sx2 - sx0) * (sy1 - sy0);
  if (Math.abs(area2) < 0.15) return;

  // Slightly expand clip triangle by 0.65px from centroid to eliminate sub-pixel seam lines
  const cx = (sx0 + sx1 + sx2) / 3;
  const cy = (sy0 + sy1 + sy2) / 3;
  const expand = (px: number, py: number) => {
    const dx = px - cx;
    const dy = py - cy;
    const d = Math.hypot(dx, dy) || 1;
    const pad = Math.min(0.75, d * 0.15);
    return [px + (dx / d) * pad, py + (dy / d) * pad] as const;
  };
  const [ex0, ey0] = expand(sx0, sy0);
  const [ex1, ey1] = expand(sx1, sy1);
  const [ex2, ey2] = expand(sx2, sy2);

  const invDet = 1 / det;
  const a = (sx0 * (v1 - v2) + sx1 * (v2 - v0) + sx2 * (v0 - v1)) * invDet;
  const b = (sy0 * (v1 - v2) + sy1 * (v2 - v0) + sy2 * (v0 - v1)) * invDet;
  const c = (sx0 * (u2 - u1) + sx1 * (u0 - u2) + sx2 * (u1 - u0)) * invDet;
  const d = (sy0 * (u2 - u1) + sy1 * (u0 - u2) + sy2 * (u1 - u0)) * invDet;
  const e =
    (sx0 * (u1 * v2 - u2 * v1) +
      sx1 * (u2 * v0 - u0 * v2) +
      sx2 * (u0 * v1 - u1 * v0)) *
    invDet;
  const f =
    (sy0 * (u1 * v2 - u2 * v1) +
      sy1 * (u2 * v0 - u0 * v2) +
      sy2 * (u0 * v1 - u1 * v0)) *
    invDet;

  ctx.save();
  ctx.beginPath();
  ctx.moveTo(ex0, ey0);
  ctx.lineTo(ex1, ey1);
  ctx.lineTo(ex2, ey2);
  ctx.closePath();
  ctx.clip();
  ctx.transform(a, b, c, d, e, f);
  ctx.drawImage(img, 0, 0);
  ctx.restore();
}

/**
 * Renders a single ReferenceLayer onto its dedicated 2D overlay canvas.
 * - Uses native fast single-drawImage in flat2d for equirectangular maps & small regional decals (razor sharp at 50m zoom!).
 * - Uses an adaptive subdivided spherical textured mesh in 3D Globe mode and for large/polar decals in flat2d!
 */
export function drawReferenceLayerCanvas(
  canvas: HTMLCanvasElement,
  layer: ReferenceLayer,
  img: HTMLImageElement,
  cam: CameraViewState,
  radiusKm: number,
  projection: ProjectionMode,
  widthPx: number,
  heightPx: number,
  tanHalfFov: number,
): void {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.max(1, Math.round(widthPx * dpr));
  const targetH = Math.max(1, Math.round(heightPx * dpr));
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, widthPx, heightPx);

  if (!layer.visible || layer.opacity <= 0.002) return;
  const imgW = img.naturalWidth || img.width;
  const imgH = img.naturalHeight || img.height;
  if (imgW <= 0 || imgH <= 0) return;

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';

  const halfH = Math.max(1e-5, Math.min(Math.PI * 0.5, layer.spanLatRad));

  // Fast razor-sharp direct drawImage path for Flat 2D equirectangular layers AND small local decals
  const useFastFlat2D =
    projection === 'flat2d' &&
    (layer.mapping === 'equirect' ||
      (halfH < 0.12 && Math.abs(layer.centerLat) < 1.25));

  if (useFastFlat2D) {
    const flatZoomRad = altitudeToFlatZoomRad(cam.altitudeKm, radiusKm);
    const pxPerRad = heightPx / (2 * flatZoomRad);
    const halfW =
      layer.mapping === 'equirect'
        ? Math.min(Math.PI, halfH * layer.aspectRatio)
        : Math.min(Math.PI * 0.96, halfH * layer.aspectRatio);

    // Local decals on flat2d need 1/cos(lat) horizontal stretch to match true spherical width at centerLat
    const cosComp =
      layer.mapping === 'decal'
        ? Math.max(0.2, Math.cos(layer.centerLat))
        : 1.0;
    const drawW = (2 * halfW * pxPerRad) / cosComp;
    const drawH = 2 * halfH * pxPerRad;
    const rotRad = (layer.rotationDeg * Math.PI) / 180;
    const baseCy = heightPx * 0.5 - (layer.centerLat - cam.focusLat) * pxPerRad;

    // Draw across antimeridian wrap offsets (-2PI, 0, +2PI) so panning past 180° stays seamless
    const baseDLon = normalizeLon(layer.centerLon - cam.focusLon);
    for (let wrap = -1; wrap <= 1; wrap++) {
      const cx = widthPx * 0.5 + (baseDLon + wrap * Math.PI * 2) * pxPerRad;
      const maxR = Math.hypot(drawW, drawH) * 0.55;
      if (
        cx + maxR < -16 ||
        cx - maxR > widthPx + 16 ||
        baseCy + maxR < -16 ||
        baseCy - maxR > heightPx + 16
      ) {
        continue;
      }
      ctx.save();
      ctx.translate(cx, baseCy);
      if (Math.abs(rotRad) > 1e-5) ctx.rotate(rotRad);
      if (layer.flipX || layer.flipY) {
        ctx.scale(layer.flipX ? -1 : 1, layer.flipY ? -1 : 1);
      }
      ctx.drawImage(img, -drawW * 0.5, -drawH * 0.5, drawW, drawH);
      ctx.restore();
    }
    return;
  }

  // Subdivided curved spherical mesh path (3D Globe OR large/high-latitude decals in 2D Map)
  const angularExtent = Math.max(halfH, halfH * layer.aspectRatio);
  const baseDiv =
    angularExtent > 1.0 ? 22 : angularExtent > 0.45 ? 16 : angularExtent > 0.14 ? 12 : 8;
  const cols = Math.max(6, Math.min(28, Math.round(baseDiv * Math.min(2.2, Math.max(0.75, layer.aspectRatio)))));
  const rows = Math.max(6, Math.min(22, baseDiv));

  const gridX = new Float32Array((rows + 1) * (cols + 1));
  const gridY = new Float32Array((rows + 1) * (cols + 1));
  const gridVis = new Uint8Array((rows + 1) * (cols + 1));

  let anyVisible = false;
  for (let r = 0; r <= rows; r++) {
    // r = 0 is top of image (v = +1), r = rows is bottom of image (v = -1)
    const v = 1 - (2 * r) / rows;
    for (let c = 0; c <= cols; c++) {
      const u = (2 * c) / cols - 1;
      const idx = r * (cols + 1) + c;
      const pt = referenceUvToUnitSphere(layer, u, v);
      const pr = unitPosToScreenPx(
        pt,
        cam,
        radiusKm,
        projection,
        widthPx,
        heightPx,
        tanHalfFov,
      );
      gridX[idx] = pr.x;
      gridY[idx] = pr.y;
      gridVis[idx] = pr.visible ? 1 : 0;
      if (pr.visible) anyVisible = true;
    }
  }

  if (!anyVisible) return;

  for (let r = 0; r < rows; r++) {
    const iv0 = (r / rows) * imgH;
    const iv1 = ((r + 1) / rows) * imgH;
    for (let c = 0; c < cols; c++) {
      const i00 = r * (cols + 1) + c;
      const i10 = i00 + 1;
      const i01 = i00 + (cols + 1);
      const i11 = i01 + 1;

      if (!gridVis[i00] || !gridVis[i10] || !gridVis[i01] || !gridVis[i11]) {
        continue;
      }

      const x00 = gridX[i00];
      const y00 = gridY[i00];
      const x10 = gridX[i10];
      const y10 = gridY[i10];
      const x01 = gridX[i01];
      const y01 = gridY[i01];
      const x11 = gridX[i11];
      const y11 = gridY[i11];

      // Cull off-screen quads quickly
      const minX = Math.min(x00, x10, x01, x11);
      const maxX = Math.max(x00, x10, x01, x11);
      const minY = Math.min(y00, y10, y01, y11);
      const maxY = Math.max(y00, y10, y01, y11);
      if (maxX < -4 || minX > widthPx + 4 || maxY < -4 || minY > heightPx + 4) {
        continue;
      }

      // Skip quads straddling the flat2d antimeridian seam
      if (projection === 'flat2d' && maxX - minX > widthPx * 0.42) {
        continue;
      }

      const iu0 = (c / cols) * imgW;
      const iu1 = ((c + 1) / cols) * imgW;

      drawTexturedTriangle(
        ctx,
        img,
        x00,
        y00,
        x10,
        y10,
        x11,
        y11,
        iu0,
        iv0,
        iu1,
        iv0,
        iu1,
        iv1,
      );
      drawTexturedTriangle(
        ctx,
        img,
        x00,
        y00,
        x11,
        y11,
        x01,
        y01,
        iu0,
        iv0,
        iu1,
        iv1,
        iu0,
        iv1,
      );
    }
  }
}

export interface ProjectedRefHandles {
  layerId: string;
  center: { x: number; y: number; visible: boolean };
  corners: { id: 'nw' | 'ne' | 'se' | 'sw'; u: number; v: number; x: number; y: number; visible: boolean }[];
  rotateKnob: { x: number; y: number; stemX: number; stemY: number; visible: boolean };
  borderPaths: string[];
}

/**
 * Projects the active reference layer's curved bounding box, 4 corner scale handles,
 * and top rotation knob into screen pixels for SVG rendering & pointer hit-testing.
 */
export function projectReferenceTransformHandles(
  layer: ReferenceLayer,
  cam: CameraViewState,
  radiusKm: number,
  projection: ProjectionMode,
  widthPx: number,
  heightPx: number,
  tanHalfFov: number,
): ProjectedRefHandles {
  const projUv = (u: number, v: number) => {
    const pt = referenceUvToUnitSphere(layer, u, v);
    return unitPosToScreenPx(pt, cam, radiusKm, projection, widthPx, heightPx, tanHalfFov);
  };

  const center = projUv(0, 0);
  const cornerDefs: { id: 'nw' | 'ne' | 'se' | 'sw'; u: number; v: number }[] = [
    { id: 'nw', u: -1, v: 1 },
    { id: 'ne', u: 1, v: 1 },
    { id: 'se', u: 1, v: -1 },
    { id: 'sw', u: -1, v: -1 },
  ];
  const corners = cornerDefs.map((cd) => {
    const pr = projUv(cd.u, cd.v);
    return { ...cd, x: pr.x, y: pr.y, visible: pr.visible };
  });

  // Top-center rotation handle extending 24px outward along the screen-space "up" normal
  const topMid = projUv(0, 1);
  const subMid = projUv(0, 0.85);
  let rotVisible = topMid.visible;
  let rotX = topMid.x;
  let rotY = topMid.y - 26;
  if (topMid.visible && subMid.visible) {
    const dx = topMid.x - subMid.x;
    const dy = topMid.y - subMid.y;
    const d = Math.hypot(dx, dy);
    if (d > 1) {
      rotX = topMid.x + (dx / d) * 26;
      rotY = topMid.y + (dy / d) * 26;
    }
  } else {
    rotVisible = false;
  }

  // Subdivided perimeter edges so the border follows globe curvature smoothly
  const borderPaths: string[] = [];
  const edges: [number, number, number, number][] = [
    [-1, 1, 1, 1],
    [1, 1, 1, -1],
    [1, -1, -1, -1],
    [-1, -1, -1, 1],
  ];
  const steps = 14;
  for (const [u0, v0, u1, v1] of edges) {
    const cmds: string[] = [];
    let penDown = false;
    let prevX = 0;
    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      const pr = projUv(u0 + (u1 - u0) * t, v0 + (v1 - v0) * t);
      if (!pr.visible) {
        penDown = false;
        continue;
      }
      const wrapped =
        penDown && projection === 'flat2d' && Math.abs(pr.x - prevX) > widthPx * 0.42;
      if (!penDown || wrapped) {
        cmds.push(`M${pr.x.toFixed(1)},${pr.y.toFixed(1)}`);
        penDown = true;
      } else {
        cmds.push(`L${pr.x.toFixed(1)},${pr.y.toFixed(1)}`);
      }
      prevX = pr.x;
    }
    if (cmds.length > 0) borderPaths.push(cmds.join(' '));
  }

  return {
    layerId: layer.id,
    center,
    corners,
    rotateKnob: {
      x: rotX,
      y: rotY,
      stemX: topMid.x,
      stemY: topMid.y,
      visible: rotVisible,
    },
    borderPaths,
  };
}
