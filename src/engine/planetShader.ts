/**
 * Infinite-Zoom Mathematical Planetary Globe & 2D Atlas Two-Pass GLSL Shaders.
 *
 * Architecture (Zero-Freeze Compilation + 3x Runtime Speedup + Zero Pixelation):
 * - Pass 1 (`PLANET_ELEVATION_FRAGMENT_SHADER`):
 *   Evaluates exact mathematical elevation ONCE per native screen pixel (not 3x!)
 *   into a 1:1 RGBA32F render target: (elevNorm, baseTectElev, stress, precip).
 *   Because Pass 1 runs once per pixel with flat zero-nesting loops, Windows Chrome
 *   ANGLE/D3D11/FXC compiles it in milliseconds instead of hanging on 3x-inlined loops.
 * - Pass 2 (`PLANET_SURFACE_FRAGMENT_SHADER`):
 *   Reads exact 1:1 central-difference neighbors from the elevation buffer for razor-sharp
 *   per-pixel hillshading, coastlines, beaches, multi-scale individual trees, dendritic
 *   rivers, animated currents, contours, and all 6 cartographic map styles.
 */

export const PLANET_VERTEX_SHADER = /* glsl */ `
  out vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

// Shared 3D Simplex Noise & Hash helpers (used in both lightweight passes)
const SHARED_NOISE_GLSL = /* glsl */ `
  const float PI = 3.14159265359;
  const float TWO_PI = 6.28318530718;

  vec3 mod289(vec3 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
  vec4 mod289(vec4 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
  vec4 permute(vec4 x) { return mod289(((x * 34.0) + 10.0) * x); }
  vec4 taylorInvSqrt(vec4 r) { return 1.79284291400159 - 0.85373472095314 * r; }

  float snoise(vec3 v) {
    const vec2 C = vec2(1.0 / 6.0, 1.0 / 3.0);
    const vec4 D = vec4(0.0, 0.5, 1.0, 2.0);

    vec3 i  = floor(v + dot(v, C.yyy));
    vec3 x0 = v - i + dot(i, C.xxx);

    vec3 g = step(x0.yzx, x0.xyz);
    vec3 l = 1.0 - g;
    vec3 i1 = min(g.xyz, l.zxy);
    vec3 i2 = max(g.xyz, l.zxy);

    vec3 x1 = x0 - i1 + C.xxx;
    vec3 x2 = x0 - i2 + C.yyy;
    vec3 x3 = x0 - D.yyy;

    i = mod289(i);
    vec4 p = permute(permute(permute(
              i.z + vec4(0.0, i1.z, i2.z, 1.0))
            + i.y + vec4(0.0, i1.y, i2.y, 1.0))
            + i.x + vec4(0.0, i1.x, i2.x, 1.0));

    float n_ = 0.142857142857;
    vec3 ns = n_ * D.wyz - D.xzx;

    vec4 j = p - 49.0 * floor(p * ns.z * ns.z);
    vec4 x_ = floor(j * ns.z);
    vec4 y_ = floor(j - 7.0 * x_);

    vec4 x = x_ * ns.x + ns.yyyy;
    vec4 y = y_ * ns.x + ns.yyyy;
    vec4 h = 1.0 - abs(x) - abs(y);

    vec4 b0 = vec4(x.xy, y.xy);
    vec4 b1 = vec4(x.zw, y.zw);

    vec4 s0 = floor(b0) * 2.0 + 1.0;
    vec4 s1 = floor(b1) * 2.0 + 1.0;
    vec4 sh = -step(h, vec4(0.0));

    vec4 a0 = b0.xzyw + s0.xzyw * sh.xxyy;
    vec4 a1 = b1.xzyw + s1.xzyw * sh.zzww;

    vec3 p0 = vec3(a0.xy, h.x);
    vec3 p1 = vec3(a0.zw, h.y);
    vec3 p2 = vec3(a1.xy, h.z);
    vec3 p3 = vec3(a1.zw, h.w);

    vec4 norm = taylorInvSqrt(vec4(dot(p0, p0), dot(p1, p1), dot(p2, p2), dot(p3, p3)));
    p0 *= norm.x;
    p1 *= norm.y;
    p2 *= norm.z;
    p3 *= norm.w;

    vec4 m = max(0.5 - vec4(dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)), 0.0);
    m = m * m;
    return 105.0 * dot(m * m, vec4(dot(p0, x0), dot(p1, x1), dot(p2, x2), dot(p3, x3)));
  }

  float hash31(vec3 p3) {
    p3 = fract(p3 * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }

  vec3 hash33(vec3 p3) {
    p3 = fract(p3 * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yxx) * p3.zyx);
  }

  float fbmSimplex4(vec3 p) {
    float sum = 0.0;
    float amp = 0.5;
    float freq = 1.0;
    float norm = 0.0;
    for (int i = 0; i < 4; i++) {
      sum += amp * snoise(p * freq);
      norm += amp;
      freq *= 2.03;
      amp *= 0.5;
    }
    return sum / norm;
  }

  vec2 unitToEquirectUv(vec3 p) {
    float lon = atan(p.z, p.x);
    float lat = asin(clamp(p.y, -1.0, 1.0));
    return vec2(lon / TWO_PI + 0.5, 0.5 - lat / PI);
  }
`;

// =============================================================================
// PASS 1: EXACT MATHEMATICAL ELEVATION BUFFER (1 evaluation per pixel!)
// Output RGBA32F: (elevNorm, baseTectElev, stress, precipNorm)
// Deep space / outside 2D map writes (-999.0, 0.0, 0.0, 0.0).
// =============================================================================
export const PLANET_ELEVATION_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  in vec2 vUv;
  layout(location = 0) out vec4 fragColor;

  uniform vec2 uResolution;
  uniform float uAspect;
  uniform float uTanHalfFov;

  uniform vec3 uBasisEast;
  uniform vec3 uBasisNorth;
  uniform vec3 uBasisUp;
  uniform float uAltNorm;
  uniform int uProjectionMode;
  uniform float uFocusLat;
  uniform float uFocusLon;
  uniform float uFlatZoomRad;

  uniform float uSeaShiftNorm;
  uniform vec3 uSeedOffset;

  uniform vec3 uMicroPhaseA;
  uniform vec3 uMicroPhaseB;
  uniform vec3 uMicroPhaseC;
  uniform vec3 uMicroPhaseD;

  uniform sampler2D uTectonicTex;
  uniform vec2 uTectonicSize;

  uniform sampler2D uEditsTex;
  uniform int uEditCount;

  uniform sampler2D uPolysTex;      // 16 x 3 RGBA32F Nearest
  uniform sampler2D uPolyEdgesTex;  // 192 x 2 RGBA32F Nearest
  uniform int uPolyEdgeCount;

  uniform sampler2D uAtollsTex;
  uniform int uAtollCount;

  ${SHARED_NOISE_GLSL}

  // Exact 3D orthonormal golden octave rotation (eliminates grid bias with ZERO swirls!)
  const mat3 OCT_ROT = mat3(
     0.00, -0.80, -0.60,
     0.80,  0.36, -0.48,
     0.60, -0.48,  0.64
  );

  // Musgrave Weight-Cascading Sharp Alpine Ridged Multifractal (5 octaves):
  // Knife-edge arêtes + concave-up glaciated valleys + branching dendritic spurs, ZERO swirls!
  float alpineRidged5(vec3 q) {
    float sum = 0.0;
    float norm = 0.0;
    float amp = 0.52;
    float weight = 1.0;
    vec3 qp = q;
    for (int i = 0; i < 5; i++) {
      float n = snoise(qp);
      float r = clamp(1.0 - sqrt(n * n + 0.004), 0.0, 1.0);
      r = r * r;
      r *= weight;
      weight = clamp(r * 1.95, 0.12, 1.0);
      sum += r * amp;
      norm += amp;
      qp = OCT_ROT * qp * 2.08 + vec3(13.7, -9.3, 5.1);
      amp *= 0.48;
    }
    return sum / norm;
  }

  // Secondary high-frequency alpine rib & cirque cascade (3 octaves)
  float alpineRidged3(vec3 q) {
    float sum = 0.0;
    float norm = 0.0;
    float amp = 0.52;
    float weight = 1.0;
    vec3 qp = q;
    for (int i = 0; i < 3; i++) {
      float n = snoise(qp);
      float r = clamp(1.0 - sqrt(n * n + 0.004), 0.0, 1.0);
      r = r * r;
      r *= weight;
      weight = clamp(r * 1.95, 0.12, 1.0);
      sum += r * amp;
      norm += amp;
      qp = OCT_ROT * qp * 2.08 + vec3(13.7, -9.3, 5.1);
      amp *= 0.48;
    }
    return sum / norm;
  }

  vec4 bsplineWeights(float f) {
    float f2 = f * f;
    float f3 = f2 * f;
    return vec4(
      (1.0 - 3.0 * f + 3.0 * f2 - f3) * (1.0 / 6.0),
      (4.0 - 6.0 * f2 + 3.0 * f3) * (1.0 / 6.0),
      (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) * (1.0 / 6.0),
      f3 * (1.0 / 6.0)
    );
  }

  vec4 fetchTectonicCell(int ix, int iy) {
    int w = max(1, int(uTectonicSize.x));
    int h = max(1, int(uTectonicSize.y));
    int wx = ((ix % w) + w) % w;
    int wy = clamp(iy, 0, h - 1);
    return texelFetch(uTectonicTex, ivec2(wx, wy), 0);
  }

  vec4 sampleTectonicBicubic(vec2 uv) {
    vec2 tc = uv * uTectonicSize - 0.5;
    vec2 i0f = floor(tc);
    vec2 f = tc - i0f;
    int ix0 = int(i0f.x);
    int iy0 = int(i0f.y);
    vec4 wx = bsplineWeights(f.x);
    vec4 wy = bsplineWeights(f.y);

    vec4 acc = vec4(0.0);
    for (int dy = -1; dy <= 2; dy++) {
      int yIdx = iy0 + dy;
      float wyv = dy == -1 ? wy.x : (dy == 0 ? wy.y : (dy == 1 ? wy.z : wy.w));
      vec4 row =
        fetchTectonicCell(ix0 - 1, yIdx) * wx.x +
        fetchTectonicCell(ix0,     yIdx) * wx.y +
        fetchTectonicCell(ix0 + 1, yIdx) * wx.z +
        fetchTectonicCell(ix0 + 2, yIdx) * wx.w;
      acc += row * wyv;
    }
    return acc;
  }

  void evalPolyEdge(vec2 q, vec2 a, vec2 b, inout float minD2, inout float signVal) {
    vec2 e = b - a;
    vec2 w = q - a;
    float eDot = dot(e, e);
    float t = eDot > 1e-12 ? clamp(dot(w, e) / eDot, 0.0, 1.0) : 0.0;
    vec2 diff = w - e * t;
    minD2 = min(minD2, dot(diff, diff));
    bool c1 = (q.y >= a.y);
    bool c2 = (q.y < b.y);
    bool c3 = (e.x * w.y > e.y * w.x);
    if ((c1 && c2 && c3) || (!c1 && !c2 && !c3)) {
      signVal = -signVal;
    }
  }

  void main() {
    vec2 ndc = vUv * 2.0 - 1.0;

    vec3 p = vec3(0.0);
    vec3 relLocal = vec3(0.0);
    vec3 relWorld = vec3(0.0);
    vec2 eqUv = vec2(0.0);
    float pixelRad = 0.002;

    if (uProjectionMode == 0) {
      float h = max(1e-6, uAltNorm);
      vec3 D = normalize(vec3(ndc.x * uAspect * uTanHalfFov, ndc.y * uTanHalfFov, -1.0));
      float b = -D.z * (1.0 + h);
      float c = h * (2.0 + h);
      float disc = b * b - c;

      if (disc < 0.0) {
        fragColor = vec4(-999.0, 0.0, 0.0, 0.0);
        return;
      }

      float t = c / (b + sqrt(disc));
      relLocal = vec3(t * D.x, t * D.y, h + t * D.z);
      relWorld = uBasisEast * relLocal.x + uBasisNorth * relLocal.y + uBasisUp * relLocal.z;
      p = normalize(uBasisUp + relWorld);
      eqUv = unitToEquirectUv(p);
      pixelRad = (t * 2.0 * uTanHalfFov) / max(1.0, uResolution.y);
    } else {
      float dLon = ndc.x * uAspect * uFlatZoomRad;
      float dLat = ndc.y * uFlatZoomRad;
      float lat = uFocusLat + dLat;
      if (abs(lat) > PI * 0.5) {
        fragColor = vec4(-999.0, 0.0, 0.0, 0.0);
        return;
      }
      float lon = uFocusLon + dLon;
      float cosLat = cos(lat);
      p = vec3(cosLat * cos(lon), sin(lat), cosLat * sin(lon));
      eqUv = vec2(fract(lon / TWO_PI + 0.5), 0.5 - lat / PI);

      float cosF = cos(uFocusLat);
      float sinF = sin(uFocusLat);
      float oneMinusCosDLon = 2.0 * sin(dLon * 0.5) * sin(dLon * 0.5);
      float oneMinusCosDLat = 2.0 * sin(dLat * 0.5) * sin(dLat * 0.5);
      float rx = cosLat * sin(dLon);
      float ry = sin(dLat) + sinF * cosLat * oneMinusCosDLon;
      float rz = -oneMinusCosDLat - cosF * cosLat * oneMinusCosDLon;

      relLocal = vec3(rx, ry, rz);
      relWorld = uBasisEast * relLocal.x + uBasisNorth * relLocal.y + uBasisUp * relLocal.z;
      pixelRad = (2.0 * uFlatZoomRad) / max(1.0, uResolution.y);
    }

    vec4 tect = sampleTectonicBicubic(eqUv);
    float baseElev = tect.r;
    float stress = tect.g;
    float macroValley = clamp(tect.b, 0.0, 1.0);

    float f1 = fbmSimplex4(p * 8.5 + uSeedOffset);
    float landMask = smoothstep(-0.06, 0.14, baseElev);
    float uplandMask = smoothstep(0.19, 0.46, baseElev);
    float orogenyMask = smoothstep(0.05, 0.48, max(0.0, stress)) * smoothstep(0.01, 0.18, baseElev);
    float mountainMask = max(uplandMask, orogenyMask);
    float coastBand = exp(-(baseElev * baseElev) / (0.11 * 0.11));

    // Swirl-free weight-cascading sharp alpine spines, pyramidal horns & branching valleys!
    float alpineRelief = 0.0;
    if (mountainMask > 0.002) {
      float rMain = alpineRidged5(p * 13.0 + vec3(-uSeedOffset.x, uSeedOffset.y, -uSeedOffset.z));
      float rRib = alpineRidged3(p * 29.0 + vec3(uSeedOffset.z + 7.1, -uSeedOffset.x - 4.3, uSeedOffset.y + 9.2));
      float spurGate = smoothstep(0.14, 0.66, rMain);
      // Keep stream-power eroded trunk gorges & passes clean while watershed divides soar into sharp peaks!
      float divideFactor = 1.0 - macroValley * 0.48;
      float profile = (rMain * 0.78 + rRib * 0.22 * spurGate) * divideFactor - 0.34 - macroValley * 0.08;
      float alpineAmp = 0.17 * uplandMask + 0.32 * orogenyMask;
      alpineRelief = profile * alpineAmp * 1.65;
    }

    float elev = baseElev + f1 * (0.044 + 0.032 * landMask) + alpineRelief;

    // Regional-to-local terrain & sharp branching alpine ribs (~80km down to ~15km)
    // Macro m1 locks in above orbital zoom so shorelines & shallow lakes never shift when zooming!
    float plainMul = 0.30 + 0.48 * landMask + 0.28 * coastBand;
    float wMedMacro = smoothstep(0.048, 0.012, pixelRad);
    float m1 = 0.0;
    if (wMedMacro > 0.001) {
      m1 = snoise(p * 56.0 + vec3(uSeedOffset.x, -uSeedOffset.y, uSeedOffset.z));
      elev += wMedMacro * (m1 * 0.0085 * plainMul * (1.0 - mountainMask * 0.65));
    }
    float wMedFine = smoothstep(0.014, 0.0028, pixelRad);
    if (wMedFine > 0.001) {
      float m2 = snoise(p * 116.0 - uSeedOffset * 0.7);
      float m3 = snoise(p * 232.0 + uSeedOffset * 0.4);
      // Sharp concave-up knife-edge ribs & gullies in mountain ranges
      float mr1 = 1.0 - sqrt(m1 * m1 + 0.006);
      float mr2 = 1.0 - sqrt(m2 * m2 + 0.006);
      float mr3 = 1.0 - sqrt(m3 * m3 + 0.006);
      float sharpRibs = (mr1 * mr1 * 0.56 + mr2 * mr2 * 0.30 * clamp(mr1 * 1.8, 0.15, 1.0) + mr3 * mr3 * 0.14 - 0.32);
      elev += wMedFine * (
        (m2 * 0.0028 + m3 * 0.0013) * plainMul * (1.0 - mountainMask * 0.65)
        + sharpRibs * mountainMask * 0.064
      );
    }

    // Local-to-Sub-km terrain & crisp scree/couloir ridges (~12km down to ~1.5km)
    float polyMicroCoast = 0.0;
    float polyMicroHill = 0.0;
    float wMicroA = smoothstep(0.0022, 0.00014, pixelRad);
    if (wMicroA > 0.001) {
      vec3 qA = uMicroPhaseA + relWorld * 512.0;
      float nA1 = snoise(qA + vec3(3.1, -5.7, 2.4));
      float nA2 = snoise(qA * 2.0 + vec3(19.4, 31.7, -11.2));
      float nA3 = snoise(qA * 4.0 + vec3(-41.8, 13.5, 27.9));
      polyMicroCoast += wMicroA * nA1 * 0.00016;
      polyMicroHill += wMicroA * nA1 * 0.0015;
      float ampA = 0.28 + 0.52 * landMask + 0.26 * coastBand;
      float ar1 = 1.0 - sqrt(nA1 * nA1 + 0.008);
      float ar2 = 1.0 - sqrt(nA2 * nA2 + 0.008);
      float microSpurs = (ar1 * ar1 * 0.66 + ar2 * ar2 * 0.34 - 0.32);
      elev += wMicroA * (
        (nA1 * 0.0011 + nA2 * 0.00055 + nA3 * 0.00028) * ampA * (1.0 - mountainMask * 0.55)
        + microSpurs * mountainMask * 0.0155
      );
    }

    // Sub-kilometer Micro terrain (~1.5km down to ~180m)
    float wMicroB = smoothstep(0.00032, 0.000018, pixelRad);
    if (wMicroB > 0.001) {
      vec3 qB = uMicroPhaseB + relWorld * 4096.0;
      float nB1 = snoise(qB + vec3(7.3, 14.1, -9.6));
      float nB2 = snoise(qB * 2.0 + vec3(-23.1, 41.2, 18.7));
      float nB3 = snoise(qB * 4.0 + vec3(53.4, -17.8, 33.2));
      polyMicroCoast += wMicroB * nB1 * 0.000045;
      polyMicroHill += wMicroB * nB1 * 0.00038;
      float ampB = 0.26 + 0.56 * landMask + 0.24 * coastBand + 0.80 * mountainMask;
      elev += wMicroB * (nB1 * 0.00052 * ampB + nB2 * 0.00026 * ampB + nB3 * 0.00013 * ampB);
    }

    // Fine Meter-Scale smooth FBM (~190m down to ~24m)
    float wMicroC = smoothstep(0.000045, 0.0000028, pixelRad);
    if (wMicroC > 0.001) {
      vec3 qC = uMicroPhaseC + relWorld * 32768.0;
      float nC1 = snoise(qC + vec3(-11.4, 6.2, 15.8));
      float nC2 = snoise(qC * 2.0 + vec3(29.7, -37.3, 12.1));
      float ampC = 0.24 + 0.64 * landMask + 0.22 * coastBand;
      elev += wMicroC * (nC1 * 0.00014 * ampC + nC2 * 0.00007 * ampC);
    }

    // Ultra-Fine Sub-50m Coastal & Terrain Micro FBM (~24m down to ~3m)
    float wMicroD = smoothstep(0.000006, 0.0000004, pixelRad);
    if (wMicroD > 0.001) {
      vec3 qD = uMicroPhaseD + relWorld * 262144.0;
      float nD1 = snoise(qD + vec3(13.7, -8.9, 4.3));
      float nD2 = snoise(qD * 2.0 + vec3(-31.2, 22.5, 39.1));
      float ampD = 0.22 + 0.60 * landMask + 0.20 * coastBand;
      elev += wMicroD * (nD1 * 0.000034 * ampD + nD2 * 0.000017 * ampD);
    }

    // Sparse multi-scale analytic terrain brush edits (50m to 2,400km, up to 1,024 active)
    if (uEditCount > 0) {
      for (int i = 0; i < 1024; i++) {
        if (i >= uEditCount) break;
        vec4 row0 = texelFetch(uEditsTex, ivec2(i, 0), 0);
        vec4 row1 = texelFetch(uEditsTex, ivec2(i, 1), 0);

        vec3 p0 = row0.xyz;
        float rad = row0.w;
        vec3 p1 = row1.xyz;

        if (
          relLocal.x < min(p0.x, p1.x) - rad || relLocal.x > max(p0.x, p1.x) + rad ||
          relLocal.y < min(p0.y, p1.y) - rad || relLocal.y > max(p0.y, p1.y) + rad ||
          relLocal.z < min(p0.z, p1.z) - rad || relLocal.z > max(p0.z, p1.z) + rad
        ) {
          continue;
        }

        float strength = row1.w;
        vec3 ab = p1 - p0;
        float abLenSq = dot(ab, ab);
        float tSeg = abLenSq > 1e-16 ? clamp(dot(relLocal - p0, ab) / abLenSq, 0.0, 1.0) : 0.0;
        vec3 dVec = relLocal - (p0 + ab * tSeg);
        float dist = length(dVec);

        if (dist < rad) {
          vec4 row2 = texelFetch(uEditsTex, ivec2(i, 2), 0);
          float u = dist / rad;
          float falloff = 1.0 - u * u;
          falloff *= falloff;

          float kind = row2.x;
          float rough = row2.y;
          float seed = row2.z;

          // Transform Float64-recentered delta back to planet-fixed world space so sculpted coastlines
          // NEVER rotate or shift when orbiting, panning, or zooming the camera!
          vec3 dWorldBrush = dVec.x * uBasisEast + dVec.y * uBasisNorth + dVec.z * uBasisUp;
          vec3 localNCoord = dWorldBrush / max(rad * 0.24, 1e-7) + vec3(seed, -seed * 0.7, seed * 1.3);
          float nLocal = snoise(localNCoord);
          float detailMul = 1.0 + rough * 0.48 * nLocal;

          if (kind < 1.5) {
            elev += strength * falloff * detailMul;
          } else if (kind < 2.5) {
            elev -= strength * falloff * detailMul;
          } else if (kind < 3.5) {
            float rNoise = 1.0 - sqrt(nLocal * nLocal + 0.07);
            elev += strength * falloff * (0.42 + 0.96 * rNoise * rNoise);
          } else if (kind < 4.5) {
            float cone = exp(-u * u * 3.8);
            float caldera = u < 0.22 ? (0.22 - u) * 0.85 : 0.0;
            elev = max(elev, -0.06) + strength * (cone * detailMul - caldera * 0.40);
          } else if (kind < 5.5) {
            float vCarve = pow(max(0.0, 1.0 - u), 1.65);
            elev -= strength * vCarve * (1.0 + rough * 0.16 * nLocal);
          } else if (kind < 6.5) {
            elev = mix(elev, strength, min(1.0, falloff * 0.88));
          } else if (kind < 7.5) {
            elev = mix(elev, baseElev, min(0.85, falloff * strength * 2.2));
          } else {
            float bowl = u < 0.70 ? -cos((u / 0.70) * PI * 0.5) * 0.85 : 0.0;
            float rim = exp(-pow((u - 0.74) / 0.14, 2.0)) * 0.42;
            elev += strength * (bowl + rim) * (1.0 + rough * 0.22 * nLocal);
          }
        }
      }
    }

    // Analytical Infinite-Zoom Krita-Style Selection Polygon Landmasses & Lakes (up to 128 polys / 2,048 edges, O(1) bbox skip!)
    if (uPolyEdgeCount > 0) {
      vec2 qCur = vec2(0.0);
      float minD2 = 1e9;
      float signVal = 1.0;
      vec4 ph0 = vec4(0.0);
      vec4 ph1 = vec4(0.0);
      vec4 ph2 = vec4(0.0);

      int eIdx = 0;
      for (int step = 0; step < 2048; step++) {
        if (eIdx >= uPolyEdgeCount) break;
        vec4 eSeg = texelFetch(uPolyEdgesTex, ivec2(eIdx, 0), 0);
        vec4 eMeta = texelFetch(uPolyEdgesTex, ivec2(eIdx, 1), 0);

        if (eMeta.y > 0.5) {
          int pIdx = clamp(int(eMeta.x + 0.5), 0, 127);
          int polyEdgeCount = max(1, int(eMeta.y + 0.5));
          ph0 = texelFetch(uPolysTex, ivec2(pIdx, 0), 0);
          ph1 = texelFetch(uPolysTex, ivec2(pIdx, 1), 0);
          ph2 = texelFetch(uPolysTex, ivec2(pIdx, 2), 0);
          vec3 dWorld = relWorld - ph0.xyz;
          float bRad = max(1e-7, ph0.w);
          float eSoft = max(1e-7, ph2.y);
          float wAmp = ph2.z * min(bRad * 0.13, max(eSoft * 1.25, bRad * 0.05));
          if (length(dWorld) > bRad + eSoft * 2.2 + wAmp * 1.5) {
            eIdx += polyEdgeCount;
            continue;
          }
          vec3 cU = ph1.xyz;
          float cHoriz = length(cU.xz);
          vec3 pE = cHoriz > 1e-4 ? vec3(-cU.z / cHoriz, 0.0, cU.x / cHoriz) : vec3(1.0, 0.0, 0.0);
          vec3 pN = normalize(cross(pE, cU));
          float invRad = 1.0 / bRad;
          qCur = vec2(dot(dWorld, pE), dot(dWorld, pN)) * invRad;
          minD2 = 1e9;
          signVal = 1.0;
        }

        evalPolyEdge(qCur, eSeg.xy, eSeg.zw, minD2, signVal);

        if (eMeta.z > 0.5) {
          float bRad = max(1e-7, ph0.w);
          float sd = signVal * sqrt(minD2) * bRad;
          float modeCode = ph1.w;
          float pStr = ph2.x;
          float eSoft = max(1e-7, ph2.y);
          float pRough = ph2.z;
          float pTarget = ph2.w;
          float pSeed = eMeta.w;

          // Scale-invariant polygon-space fractal shoreline detail (100% identical from orbit down to sub-km!)
          float localCoastN =
            snoise(vec3(qCur * 2.8 + vec2(pSeed * 0.13, -pSeed * 0.09), pSeed * 0.23)) * 0.65 +
            snoise(vec3(qCur * 6.4 - vec2(pSeed * 0.11, pSeed * 0.17), pSeed * 0.51)) * 0.35;
          float localHillN = clamp(
            0.5 + 0.5 * (
              snoise(vec3(qCur * 1.85 + vec2(pSeed * 0.19, -pSeed * 0.14), pSeed * 0.37)) * 0.65 +
              snoise(vec3(qCur * 4.1 - vec2(pSeed * 0.21, -pSeed * 0.08), pSeed * 0.61)) * 0.35
            ),
            0.0,
            1.0
          );
          float wAmp = pRough * min(bRad * 0.13, max(eSoft * 1.25, bRad * 0.05));
          // Ultra-fine shoreline crinkles appear only once feature is zoomed close (~20+ px wide),
          // tightly clamped to <= 1.2% of radius so lakes & continents NEVER change shape or size when zooming!
          float microZoomGate = smoothstep(bRad * 0.06, bRad * 0.01, pixelRad);
          float microCoastScaled = clamp(polyMicroCoast * pRough * microZoomGate, -bRad * 0.012, bRad * 0.012);
          float sdEff = sd + localCoastN * wAmp + microCoastScaled;
          float inland = clamp(-sdEff / max(eSoft * 1.45, bRad * 0.28), 0.0, 1.0);
          float sizeRelief = clamp(pow(bRad / 0.035, 0.48), 0.035, 1.0);
          float microHillScaled = clamp(polyMicroHill, -0.012 * sizeRelief, 0.012 * sizeRelief);

          if (modeCode < 1.5) {
            float shelfBlend = 1.0 - smoothstep(0.0, eSoft * 1.25, sdEff);
            if (shelfBlend > 0.001) {
              float hIn = smoothstep(0.0, eSoft * 0.95, max(0.0, -sdEff));
              float landH = uSeaShiftNorm
                + (0.002 + pStr * sizeRelief * (0.10 * hIn + 0.17 * inland)) * (0.72 + 0.56 * localHillN)
                + microHillScaled * hIn;
              float shelfH = mix(uSeaShiftNorm, min(uSeaShiftNorm, elev), smoothstep(0.0, eSoft * 1.25, max(0.0, sdEff)));
              float targetLand = sdEff <= 0.0 ? landH : shelfH;
              elev = max(elev, mix(elev, targetLand, shelfBlend));
            }
          } else if (modeCode < 2.5) {
            float basinBlend = 1.0 - smoothstep(0.0, eSoft * 1.0, sdEff);
            if (basinBlend > 0.001) {
              float dIn = smoothstep(0.0, eSoft * 0.9, max(0.0, -sdEff));
              float seaH = uSeaShiftNorm
                - (0.0025 + pStr * sizeRelief * (0.15 * dIn + 0.24 * inland)) * (0.80 + 0.40 * localHillN);
              float bankH = mix(uSeaShiftNorm, max(uSeaShiftNorm, elev), smoothstep(0.0, eSoft * 1.0, max(0.0, sdEff)));
              float targetSea = sdEff <= 0.0 ? seaH : bankH;
              elev = min(elev, mix(elev, targetSea, basinBlend));
            }
          } else if (modeCode < 3.5) {
            float mBlend = 1.0 - smoothstep(-eSoft * 0.15, eSoft * 0.95, sdEff);
            if (mBlend > 0.001) {
              float polyRidge = 1.0 - sqrt(localCoastN * localCoastN + 0.04);
              float peaks = polyRidge * polyRidge;
              float mScale = clamp(pow(bRad / 0.025, 0.35), 0.12, 1.0);
              float mGain = pStr * mScale * mBlend * (0.28 + 0.72 * inland) * (0.36 + 0.96 * peaks);
              elev = max(elev, uSeaShiftNorm + 0.04 * mScale * mBlend) + mGain + microHillScaled * mBlend * 1.5;
            }
          } else {
            float fBlend = 1.0 - smoothstep(-eSoft * 0.15, eSoft * 0.85, sdEff);
            elev = mix(elev, pTarget + microHillScaled * 0.35, fBlend * 0.92);
          }
        }
        eIdx++;
      }
    }

    // Analytical Darwinian Coral Atolls & Barrier Reefs
    if (uAtollCount > 0) {
      for (int i = 0; i < 64; i++) {
        if (i >= uAtollCount) break;
        vec4 a0 = texelFetch(uAtollsTex, ivec2(i, 0), 0);
        vec3 center = a0.xyz;
        float outerR = a0.w;

        vec3 dVec = relLocal - center;
        float bound = outerR * 2.15;
        if (abs(dVec.x) > bound || abs(dVec.y) > bound || abs(dVec.z) > bound) continue;
        float dist = length(dVec);
        if (dist >= bound) continue;

        vec4 a1 = texelFetch(uAtollsTex, ivec2(i, 1), 0);
        vec4 a2 = texelFetch(uAtollsTex, ivec2(i, 2), 0);
        float rimW = max(1e-5, a1.x);
        float lagoonDepth = a1.y;
        float rimH = a1.z;
        float peakH = a1.w;
        float passAngle = a2.x;
        float aSeed = a2.y;

        // Planet-fixed azimuth around atoll center so reef passes & motus never rotate on camera orbit!
        vec3 dWorldAtoll = dVec.x * uBasisEast + dVec.y * uBasisNorth + dVec.z * uBasisUp;
        float pHorizA = length(p.xz);
        vec3 pEastA = pHorizA > 1e-4 ? vec3(-p.z / pHorizA, 0.0, p.x / pHorizA) : vec3(1.0, 0.0, 0.0);
        vec3 pNorthA = normalize(cross(pEastA, p));
        float ang = atan(dot(dWorldAtoll, pNorthA), dot(dWorldAtoll, pEastA));
        float warp = 1.0
          + 0.14 * sin(ang * 2.0 + aSeed)
          + 0.08 * cos(ang * 3.0 - aSeed * 1.7)
          + 0.05 * sin(ang * 5.0 + aSeed * 0.6);
        float rEff = outerR * warp;

        float p1 = abs(sin((ang - passAngle) * 0.5));
        float p2 = abs(sin((ang - passAngle - 2.35) * 0.5));
        float passCut = smoothstep(0.06, 0.16, p1) * smoothstep(0.05, 0.13, p2);
        float motuVar = 0.85 + 0.30 * sin(ang * 7.0 + aSeed * 2.1) * cos(ang * 4.0 - aSeed);

        float outerMask = 1.0 - smoothstep(rEff * 1.04, rEff * 1.65, dist);
        float rimDist = abs(dist - rEff);
        float rimGauss = exp(-pow(rimDist / rimW, 2.0));

        float atollElev = uSeaShiftNorm - lagoonDepth;
        atollElev += rimGauss * (rimH * passCut * motuVar + lagoonDepth * (0.45 + 0.55 * passCut));
        if (peakH > 0.001 && dist < rEff * 0.55) {
          float cone = exp(-pow(dist / (rEff * 0.24), 2.0));
          atollElev = max(atollElev, uSeaShiftNorm - lagoonDepth + peakH * cone);
        }

        elev = mix(elev, atollElev, outerMask);
      }
    }

    fragColor = vec4(elev - uSeaShiftNorm, baseElev, stress, tect.a);
  }
`;

// =============================================================================
// PASS 2: SURFACE SHADING, BIOMES, BEACHES, TREES, RIVERS, CURRENTS & STYLES
// Reads Pass 1's 1:1 RGBA32F elevation buffer -> ZERO evaluateElevation code!
// =============================================================================
export const PLANET_SURFACE_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  in vec2 vUv;
  layout(location = 0) out vec4 fragColor;

  uniform vec2 uResolution;
  uniform float uAspect;
  uniform float uTanHalfFov;
  uniform float uTime;

  uniform vec3 uBasisEast;
  uniform vec3 uBasisNorth;
  uniform vec3 uBasisUp;
  uniform float uAltNorm;
  uniform int uProjectionMode;
  uniform float uFocusLat;
  uniform float uFocusLon;
  uniform float uFlatZoomRad;

  uniform float uRadiusKm;
  uniform float uMaxReliefKm;
  uniform float uSeaShiftNorm;
  uniform vec3 uSeedOffset;
  uniform float uAxialTiltDeg;
  uniform float uSolarFlux;
  uniform float uGreenhouse;
  uniform float uMoisture;

  uniform vec3 uMicroPhaseA;
  uniform vec3 uMicroPhaseB;
  uniform vec3 uMicroPhaseC;
  uniform vec3 uMicroPhaseD;

  // Pass 1 elevation buffer (1:1 native screen resolution RGBA32F Nearest)
  uniform sampler2D uElevTex;

  uniform sampler2D uTectonicTex;
  uniform vec2 uTectonicSize;
  uniform sampler2D uPlateColorTex;
  uniform sampler2D uBoundaryTex;

  uniform sampler2D uRiversTex;
  uniform int uRiverCount;

  uniform sampler2D uCurrentsTex;
  uniform vec2 uCurrentsSize;

  uniform vec3 uHotspotRel[12];
  uniform int uHotspotCount;

  uniform int uLayerMode;
  uniform int uStylePreset;
  uniform float uShowAtlas;
  uniform float uShowTemp;
  uniform float uShowPrecip;
  uniform float uShowCurrents;
  uniform float uShowPlatesTint;
  uniform float uShowStress;
  uniform float uShowRivers;
  uniform float uShowContours;
  uniform float uShowGraticule;
  uniform float uShowPlates;
  uniform float uShowHotspots;
  uniform float uShowHillshade;

  uniform vec3 uCursorRel;
  uniform float uCursorActive;
  uniform float uBrushRadiusRad;
  uniform int uBrushToolCode;

  ${SHARED_NOISE_GLSL}

  float sampleTectonicElevBilinear(vec2 uv) {
    vec2 tc = uv * uTectonicSize - 0.5;
    vec2 i0f = floor(tc);
    vec2 f = tc - i0f;
    vec2 u = f * f * (3.0 - 2.0 * f);
    int w = max(1, int(uTectonicSize.x));
    int h = max(1, int(uTectonicSize.y));
    int ix0 = int(i0f.x);
    int iy0 = int(i0f.y);
    int x0 = ((ix0 % w) + w) % w;
    int x1 = (((ix0 + 1) % w) + w) % w;
    int y0 = clamp(iy0, 0, h - 1);
    int y1 = clamp(iy0 + 1, 0, h - 1);

    float e00 = texelFetch(uTectonicTex, ivec2(x0, y0), 0).r;
    float e10 = texelFetch(uTectonicTex, ivec2(x1, y0), 0).r;
    float e01 = texelFetch(uTectonicTex, ivec2(x0, y1), 0).r;
    float e11 = texelFetch(uTectonicTex, ivec2(x1, y1), 0).r;
    return mix(mix(e00, e10, u.x), mix(e01, e11, u.x), u.y);
  }

  float sampleBoundarySmooth(vec2 uv) {
    vec2 tc = uv * uTectonicSize - 0.5;
    vec2 i0f = floor(tc);
    vec2 f = tc - i0f;
    vec2 u = f * f * (3.0 - 2.0 * f);
    int w = max(1, int(uTectonicSize.x));
    int h = max(1, int(uTectonicSize.y));
    int ix0 = int(i0f.x);
    int iy0 = int(i0f.y);
    int x0 = ((ix0 % w) + w) % w;
    int x1 = (((ix0 + 1) % w) + w) % w;
    int y0 = clamp(iy0, 0, h - 1);
    int y1 = clamp(iy0 + 1, 0, h - 1);

    float b00 = texelFetch(uBoundaryTex, ivec2(x0, y0), 0).r;
    float b10 = texelFetch(uBoundaryTex, ivec2(x1, y0), 0).r;
    float b01 = texelFetch(uBoundaryTex, ivec2(x0, y1), 0).r;
    float b11 = texelFetch(uBoundaryTex, ivec2(x1, y1), 0).r;
    return mix(mix(b00, b10, u.x), mix(b01, b11, u.x), u.y);
  }

  vec4 sampleCurrentsSmooth(vec2 uv) {
    vec2 tc = uv * uCurrentsSize - 0.5;
    vec2 i0f = floor(tc);
    vec2 f = tc - i0f;
    vec2 u = f * f * (3.0 - 2.0 * f);
    int w = max(1, int(uCurrentsSize.x));
    int h = max(1, int(uCurrentsSize.y));
    int ix0 = int(i0f.x);
    int iy0 = int(i0f.y);
    int x0 = ((ix0 % w) + w) % w;
    int x1 = (((ix0 + 1) % w) + w) % w;
    int y0 = clamp(iy0, 0, h - 1);
    int y1 = clamp(iy0 + 1, 0, h - 1);

    vec4 c00 = texelFetch(uCurrentsTex, ivec2(x0, y0), 0);
    vec4 c10 = texelFetch(uCurrentsTex, ivec2(x1, y0), 0);
    vec4 c01 = texelFetch(uCurrentsTex, ivec2(x0, y1), 0);
    vec4 c11 = texelFetch(uCurrentsTex, ivec2(x1, y1), 0);
    return mix(mix(c00, c10, u.x), mix(c01, c11, u.x), u.y);
  }

  // Analytical dendritic & meandering river channel evaluator:
  // Returns vec4(channelMask, shoreBankMask, centerDepth, treeClearMask) with razor-sharp ~1.15px AA at every zoom!
  vec4 evaluateRiverChannel(vec3 relLocal, vec3 relWorld, float pixelRad) {
    if (uShowRivers < 0.5 || uRiverCount <= 0) return vec4(0.0);

    float minNormDist = 1e6;
    float bestWidthRad = 0.0;
    float bankNoise = 0.0;
    if (pixelRad < 0.0012) {
      bankNoise += snoise(uMicroPhaseA + relWorld * 512.0 + vec3(4.2, -7.1, 2.9)) * 0.55;
      bankNoise += snoise(uMicroPhaseB + relWorld * 4096.0 + vec3(-9.3, 5.4, -3.1)) * 0.30;
      if (pixelRad < 0.00009) {
        bankNoise += snoise(uMicroPhaseC + relWorld * 32768.0 + vec3(11.1, -6.8, 8.2)) * 0.15;
      }
    }

    for (int i = 0; i < 512; i++) {
      if (i >= uRiverCount) break;
      vec4 r0 = texelFetch(uRiversTex, ivec2(i, 0), 0);
      vec4 r1 = texelFetch(uRiversTex, ivec2(i, 1), 0);

      vec3 p0 = r0.xyz;
      vec3 p1 = r1.xyz;
      float w0 = r0.w;
      float w1 = r1.w;

      float maxW = max(max(w0, w1), pixelRad * 2.0) * 2.6;
      if (
        relLocal.x < min(p0.x, p1.x) - maxW || relLocal.x > max(p0.x, p1.x) + maxW ||
        relLocal.y < min(p0.y, p1.y) - maxW || relLocal.y > max(p0.y, p1.y) + maxW
      ) {
        continue;
      }

      vec3 ab = p1 - p0;
      float abLenSq = dot(ab, ab);
      float tSeg = abLenSq > 1e-16 ? clamp(dot(relLocal - p0, ab) / abLenSq, 0.0, 1.0) : 0.0;
      vec3 closest = p0 + ab * tSeg;
      float wHere = mix(w0, w1, tSeg);
      float wobbleRad = bankNoise * min(wHere * 0.22, 0.00020);
      float dist = max(0.0, length(relLocal - closest) + wobbleRad);
      float effW = max(wHere * 0.52, pixelRad * 0.85);
      float normD = dist / max(1e-7, effW);

      if (normD < minNormDist) {
        minNormDist = normD;
        bestWidthRad = effW;
      }
    }

    if (minNormDist > 2.2) return vec4(0.0);
    float pxNorm = pixelRad / max(1e-7, bestWidthRad);
    float aa = clamp(pxNorm * 1.15, 0.0012, 0.42);
    float channelMask = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, minNormDist);
    float centerDepth = clamp(1.0 - minNormDist, 0.0, 1.0);

    // Physically proportional narrow alluvial sand/gravel riverbank (fades cleanly at macro orbit zoom)
    float maxBankNorm = min(0.16, 0.000038 / max(1e-7, bestWidthRad));
    float shoreEdge = 1.0 + maxBankNorm * (0.45 + 0.55 * clamp(0.5 + 0.5 * bankNoise, 0.0, 1.0));
    float shoreZoomFade = smoothstep(0.32, 0.045, pxNorm);
    float shoreBankMask = (1.0 - smoothstep(shoreEdge - aa * 1.3, shoreEdge + aa * 1.5, minNormDist)) * (1.0 - channelMask) * shoreZoomFade;

    // Smooth riparian forest clearing right up to the outer bank margin so trees never sit under or inside rivers
    float clearPad = min(0.22, 0.000032 / max(1e-7, bestWidthRad));
    float treeClearMask = 1.0 - smoothstep(shoreEdge * 0.97, shoreEdge + clearPad + aa, minNormDist);
    return vec4(channelMask, shoreBankMask, centerDepth, treeClearMask);
  }

  vec4 sampleCurrentArrowGrid(vec2 eqUv, float rows, float pixelRad, float timeSec) {
    float iy = floor(eqUv.y * rows);
    float fy = fract(eqUv.y * rows) - 0.5;
    float cellLat = (0.5 - (iy + 0.5) / rows) * PI;
    float cLat = max(0.18, cos(cellLat));
    float cols = max(6.0, floor(rows * 2.0 * cLat + 0.5));
    float ix = floor(eqUv.x * cols);
    float fx = fract(eqUv.x * cols) - 0.5;

    vec2 cellUv = vec2((ix + 0.5) / cols, clamp((iy + 0.5) / rows, 0.008, 0.992));
    vec4 curr = sampleCurrentsSmooth(cellUv);
    vec2 vel = curr.xy;
    float spd = curr.z;
    float thermal = curr.w;
    float vLen = length(vel);
    if (vLen < 0.025 || spd < 0.06) return vec4(0.0);

    vec2 dir = vel / vLen;
    vec2 perp = vec2(-dir.y, dir.x);
    vec2 q = vec2(fx, -fy);

    float cellEnv = smoothstep(0.47, 0.27, length(q));
    if (cellEnv <= 0.001) return vec4(0.0);

    float rawAlong = dot(q, dir);
    float across = abs(dot(q, perp));
    float cellHash = fract(sin(dot(vec2(ix, iy), vec2(127.1, 311.7))) * 43758.5453);

    float glide = timeSec * (0.28 + 0.38 * spd);
    float along = fract(rawAlong - glide + cellHash + 0.5) - 0.5;

    float dShaft = max(abs(along + 0.075) - 0.145, across - 0.032);
    float dSide = (across - max(0.0, 0.26 - along) * 0.64) * 0.84;
    float dTip = along - 0.26;
    float dBack = (0.01 + across * 0.38) - along;
    float dArrow = min(dShaft, max(max(dSide, dTip), dBack));

    float aa = clamp(pixelRad * rows * 0.48, 0.014, 0.07);
    float fillMask = (1.0 - smoothstep(-aa * 0.3, aa, dArrow)) * cellEnv;
    float haloMask = (1.0 - smoothstep(aa * 0.3, aa * 2.5, dArrow)) * cellEnv;
    if (haloMask <= 0.002) return vec4(0.0);

    vec3 coldArrow = vec3(0.36, 0.90, 1.00);
    vec3 neutralArrow = vec3(0.76, 0.96, 0.94);
    vec3 warmArrow = vec3(1.00, 0.56, 0.24);
    vec3 aCol = thermal >= 0.0
      ? mix(neutralArrow, warmArrow, smoothstep(0.0, 0.80, thermal))
      : mix(neutralArrow, coldArrow, smoothstep(0.0, 0.80, -thermal));

    float strength = smoothstep(0.06, 0.32, spd);
    vec3 finalCol = mix(vec3(0.02, 0.07, 0.14), aCol, clamp(fillMask / max(0.001, haloMask), 0.0, 1.0));
    float alpha = max(fillMask * 0.95, haloMask * 0.58) * strength;
    return vec4(finalCol, alpha);
  }

  // Multi-Scale World-Locked Procedural Forest Canopy Engine (2 active LOD calls instead of 5!)
  vec4 sampleTreeCellTier(
    vec3 Q,
    vec3 p,
    vec3 tU,
    vec3 tV,
    vec3 lightTan,
    float density,
    float coniferMix,
    float cellsPerPx
  ) {
    vec3 i0 = floor(Q - 0.5);
    float bestCrown = 0.0;
    float bestHeight = -1.0;
    float bestLight = 0.65;
    float bestTone = 0.5;
    float maxShadow = 0.0;

    float aa = clamp(cellsPerPx * 0.90, 0.03, 0.24);
    float shadowShift = 0.22 - 0.04 * coniferMix;

    for (int dz = 0; dz <= 1; dz++) {
      for (int dy = 0; dy <= 1; dy++) {
        for (int dx = 0; dx <= 1; dx++) {
          vec3 cell = i0 + vec3(float(dx), float(dy), float(dz));
          vec3 cm = mod(cell, 289.0);
          float spawn = hash31(cm + vec3(19.3, 47.1, 11.7));
          if (spawn > density) continue;

          vec3 rnd = hash33(cm);
          vec3 ctr = cell + 0.14 + 0.72 * rnd;
          vec3 dv = Q - ctr;
          float hOff = dot(dv, p);
          if (abs(hOff) > 0.60) continue;

          vec3 dTan = dv - p * hOff;
          float treeR = (0.29 + 0.21 * rnd.x) * (1.0 - 0.12 * coniferMix);

          vec3 dShad = dTan + lightTan * (shadowShift * (0.75 + 0.5 * rnd.z));
          float rShad = length(dShad);
          float sh = (1.0 - smoothstep(treeR * 0.80 - aa, treeR * 1.12 + aa, rShad)) * 0.54;
          maxShadow = max(maxShadow, sh);

          vec2 xy = vec2(dot(dTan, tU), dot(dTan, tV));
          float r = length(xy);
          if (r > treeR * 1.24 + aa) continue;

          float ang = atan(xy.y, xy.x);
          float broadleaf = 1.0 + 0.09 * sin(ang * 5.0 + rnd.y * 6.283) + 0.05 * cos(ang * 8.0 - rnd.z * 6.283);
          float conifer = 1.0 + 0.19 * cos(ang * 7.0 + rnd.y * 6.283) + 0.07 * sin(ang * 13.0 + rnd.x * 6.283);
          float effR = treeR * mix(broadleaf, conifer, coniferMix);

          float cMask = 1.0 - smoothstep(effR - aa, effR + aa, r);
          if (cMask > 0.01) {
            float treeH = rnd.z + spawn * 0.25;
            if (treeH > bestHeight || cMask > bestCrown + 0.25) {
              float radial = clamp(r / max(0.05, effR), 0.0, 1.0);
              float sunProj = dot(dTan, lightTan) / max(0.05, effR);
              float dome = clamp(0.58 + 0.44 * sunProj + 0.30 * (1.0 - radial * radial), 0.18, 1.24);
              float leafMottle = 0.94 + 0.12 * sin(ang * 4.0 + radial * 7.0 + rnd.x * 12.0);
              bestCrown = max(bestCrown, cMask);
              bestHeight = treeH;
              bestLight = dome * leafMottle;
              bestTone = rnd.y;
            }
          }
        }
      }
    }
    return vec4(bestCrown, maxShadow, bestLight, bestTone);
  }

  vec3 applyProceduralForestTrees(
    vec3 landColor,
    vec3 p,
    vec3 relWorld,
    float pixelRad,
    float viewSpanKm,
    float elevKm,
    float effTempC,
    float effPrecipMm,
    float physicalSlope,
    float beachMask,
    float snowCover,
    int stylePreset
  ) {
    if (stylePreset == 5 || elevKm <= 0.002 || snowCover > 0.55 || beachMask > 0.55) {
      return landColor;
    }

    float warmthGate = smoothstep(1.2, 6.2, effTempC);
    float cliffGate = 1.0 - smoothstep(0.065, 0.155, physicalSlope);
    float shoreGate = (1.0 - smoothstep(0.15, 0.65, beachMask)) * smoothstep(0.002, 0.018, elevKm);
    float snowGate = 1.0 - smoothstep(0.12, 0.52, snowCover);

    float rainForestW = smoothstep(17.0, 23.0, effTempC) * smoothstep(1250.0, 2100.0, effPrecipMm);
    float tempForestW = smoothstep(6.0, 13.0, effTempC) * (1.0 - smoothstep(18.0, 24.0, effTempC)) * smoothstep(580.0, 1250.0, effPrecipMm);
    float taigaW = (1.0 - smoothstep(5.5, 11.5, effTempC)) * smoothstep(1.5, 5.5, effTempC) * smoothstep(300.0, 720.0, effPrecipMm);
    float savannaTreeW = smoothstep(12.0, 21.0, effTempC) * smoothstep(260.0, 620.0, effPrecipMm) * (1.0 - smoothstep(750.0, 1250.0, effPrecipMm));

    float gladeNoise = 0.5 + 0.5 * snoise(p * 42.0 + uSeedOffset * 1.1 + vec3(13.2, -7.4, 5.1));
    float microGlade = pixelRad < 0.0012
      ? 0.5 + 0.5 * snoise(uMicroPhaseA + relWorld * 512.0 + vec3(-4.1, 9.7, 2.3))
      : 0.5;
    float patchMod = mix(0.62, 1.15, gladeNoise * 0.65 + microGlade * 0.35);

    float rawDensity = max(
      max(rainForestW * 0.94, tempForestW * 0.84),
      max(taigaW * 0.74, savannaTreeW * 0.26)
    );
    float density = clamp(rawDensity * patchMod * warmthGate * cliffGate * shoreGate * snowGate, 0.0, 0.96);
    if (density < 0.04) return landColor;

    float coniferMix = clamp(taigaW * 0.95 + smoothstep(10.0, 4.0, effTempC) * 0.55 + smoothstep(1.2, 2.6, elevKm) * 0.45, 0.0, 1.0);

    vec3 canopyA = vec3(0.13, 0.32, 0.17);
    vec3 canopyB = vec3(0.27, 0.44, 0.21);
    if (rainForestW > 0.35) {
      canopyA = vec3(0.07, 0.26, 0.14);
      canopyB = vec3(0.15, 0.39, 0.18);
    } else if (coniferMix > 0.52) {
      canopyA = vec3(0.10, 0.22, 0.17);
      canopyB = vec3(0.17, 0.30, 0.22);
    } else if (savannaTreeW > 0.35 && tempForestW < 0.3) {
      canopyA = vec3(0.26, 0.37, 0.17);
      canopyB = vec3(0.36, 0.46, 0.22);
    }

    if (stylePreset == 1) {
      canopyA = mix(landColor * 0.76, vec3(0.28, 0.54, 0.35), 0.58);
      canopyB = mix(landColor * 0.88, vec3(0.42, 0.67, 0.44), 0.55);
    } else if (stylePreset == 2) {
      canopyA = mix(vec3(0.09, 0.42, 0.25), vec3(0.10, 0.34, 0.24), coniferMix);
      canopyB = mix(vec3(0.25, 0.66, 0.31), vec3(0.19, 0.50, 0.31), coniferMix);
    } else if (stylePreset == 3) {
      canopyA = mix(vec3(0.18, 0.29, 0.18), vec3(0.15, 0.24, 0.19), coniferMix);
      canopyB = mix(vec3(0.29, 0.40, 0.24), vec3(0.23, 0.33, 0.24), coniferMix);
    } else if (stylePreset == 4) {
      canopyA = vec3(0.34, 0.36, 0.24);
      canopyB = vec3(0.50, 0.52, 0.36);
    }

    float orbitGrain = snoise(p * 115.0 + uSeedOffset * 1.4) * 0.5 + 0.5;
    float orbitW = smoothstep(550.0, 2600.0, viewSpanKm);
    vec3 outCol = mix(landColor, mix(canopyA, canopyB, orbitGrain), density * 0.24 * orbitW);
    if (viewSpanKm > 2800.0) return outCol;

    vec3 upRef = abs(p.y) < 0.92 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 tU = normalize(cross(upRef, p));
    vec3 tV = cross(p, tU);
    vec3 sunWorld = normalize(uBasisEast * -0.58 + uBasisNorth * 0.66 + uBasisUp * 0.48);
    vec3 lightTan = sunWorld - p * dot(sunWorld, p);
    float ltLen = length(lightTan);
    lightTan = ltLen > 0.001 ? lightTan / ltLen : tU;

    // Seamless 5-tier cascade evaluated via ONLY 2 active LOD slots (60% smaller shader!)
    float wT1 = smoothstep(2800.0, 950.0, viewSpanKm) * smoothstep(130.0, 380.0, viewSpanKm);
    float wT2 = smoothstep(520.0, 160.0, viewSpanKm) * smoothstep(14.0, 52.0, viewSpanKm);
    float wT3 = smoothstep(82.0, 22.0, viewSpanKm) * smoothstep(1.8, 7.5, viewSpanKm);
    float wT4 = smoothstep(16.0, 3.2, viewSpanKm);
    float wT5 = smoothstep(4.2, 0.75, viewSpanKm);

    vec3 qA = vec3(0.0);
    float scaleA = 4096.0;
    float wA = 0.0;
    float dA = density;

    vec3 qB = vec3(0.0);
    float scaleB = 32768.0;
    float wB = 0.0;
    float dB = density;

    if (viewSpanKm > 130.0) {
      qA = uMicroPhaseB + relWorld * 4096.0;
      scaleA = 4096.0;
      wA = wT1 * 0.76;
      dA = density * 0.88;
      qB = uMicroPhaseC + relWorld * 32768.0;
      scaleB = 32768.0;
      wB = wT2 * 0.84;
      dB = density * 0.92;
    } else if (viewSpanKm > 14.0) {
      qA = uMicroPhaseC + relWorld * 32768.0;
      scaleA = 32768.0;
      wA = wT2 * 0.84;
      dA = density * 0.92;
      qB = uMicroPhaseC * 4.0 + relWorld * 131072.0;
      scaleB = 131072.0;
      wB = wT3 * 0.88;
      dB = density * 0.96;
    } else if (viewSpanKm > 4.2) {
      qA = uMicroPhaseC * 4.0 + relWorld * 131072.0;
      scaleA = 131072.0;
      wA = wT3 * 0.88;
      dA = density * 0.96;
      qB = uMicroPhaseD + relWorld * 262144.0;
      scaleB = 262144.0;
      wB = wT4 * 0.94;
      dB = min(0.95, density * 1.02);
    } else {
      qA = uMicroPhaseD + relWorld * 262144.0;
      scaleA = 262144.0;
      wA = wT4 * 0.94;
      dA = min(0.95, density * 1.02);
      qB = uMicroPhaseD * 2.0 + relWorld * 524288.0 + vec3(11.7, -6.3, 4.9);
      scaleB = 524288.0;
      wB = wT5 * 0.96;
      dB = min(0.96, density * 1.05);
    }

    float shadowAcc = 0.0;
    float crownAcc = 0.0;
    vec3 treeColorAcc = canopyA;
    float treeWeightAcc = 0.0;

    if (wA > 0.02) {
      vec4 rA = sampleTreeCellTier(qA, p, tU, tV, lightTan, dA, coniferMix, pixelRad * scaleA);
      vec3 cA = mix(canopyA, canopyB, rA.w) * (stylePreset == 1 ? (0.87 + 0.23 * rA.z) : rA.z);
      float w = rA.x * wA;
      shadowAcc = max(shadowAcc, rA.y * wA * 0.85);
      treeColorAcc = cA;
      treeWeightAcc = w;
      crownAcc = w;
    }

    if (wB > 0.02) {
      vec4 rB = sampleTreeCellTier(qB, p, tU, tV, lightTan, dB, coniferMix, pixelRad * scaleB);
      vec3 cB = mix(canopyA * 0.94, canopyB * 1.04, rB.w) * (stylePreset == 1 ? (0.87 + 0.24 * rB.z) : rB.z);
      float w = rB.x * wB;
      shadowAcc = max(shadowAcc, rB.y * wB * 0.88);
      treeColorAcc = mix(treeColorAcc, cB, w / max(0.001, treeWeightAcc + w));
      crownAcc = max(crownAcc, w);
    }

    float floorDark = density * smoothstep(240.0, 12.0, viewSpanKm) * 0.22;
    vec3 floorCol = outCol * (1.0 - floorDark);
    float shadowStrength = stylePreset == 1 ? 0.22 : (stylePreset == 4 ? 0.34 : 0.48);
    floorCol *= 1.0 - shadowAcc * shadowStrength;

    float finalAlpha = clamp(crownAcc * (stylePreset == 4 ? 0.72 : 0.94), 0.0, 0.96);
    if (stylePreset == 2) {
      treeColorAcc = mix(treeColorAcc * 0.84, min(vec3(1.0), treeColorAcc * 1.12), smoothstep(0.45, 0.55, crownAcc));
    }
    return mix(floorCol, treeColorAcc, finalAlpha);
  }

  // Context-Aware Coastal Geomorphology & Matte Natural Zoom-Revealed Beaches
  vec4 evaluateCoastalShore(
    vec3 landColor,
    vec3 p,
    vec3 relWorld,
    float elevKm,
    float tempC,
    float precipMm,
    float macroSlope,
    float viewSpanKm,
    float stress,
    int stylePreset
  ) {
    if (elevKm < 0.0 || elevKm > 0.14 || stylePreset == 5) {
      return vec4(landColor, 0.0);
    }

    float zoomReveal = smoothstep(1850.0, 240.0, viewSpanKm);
    float atollBoost = smoothstep(0.055, 0.0, elevKm) * smoothstep(20.0, 25.0, tempC) * smoothstep(0.022, 0.005, macroSlope);
    float vis = max(zoomReveal, atollBoost * 0.72);
    if (vis < 0.01) return vec4(landColor, 0.0);

    float coastGeo = snoise(p * 28.0 + uSeedOffset * 1.2 + vec3(4.1, -6.8, 2.3));
    float coastDetail = snoise(p * 88.0 - uSeedOffset * 0.6);
    float microSand = viewSpanKm < 24.0
      ? snoise(uMicroPhaseD + relWorld * 262144.0) * 0.60 + snoise(uMicroPhaseC + relWorld * 32768.0) * 0.40
      : 0.0;

    float slopePinch = mix(1.0, 0.42, smoothstep(0.012, 0.048, macroSlope));
    float baseTopKm = mix(0.013, 0.048, smoothstep(16.0, 1250.0, viewSpanKm));
    float beachTopKm = clamp(
      baseTopKm * (0.72 + 0.56 * (0.5 + 0.5 * coastGeo) + 0.12 * coastDetail) * slopePinch,
      0.005,
      0.068
    );

    float shoreBand = (1.0 - smoothstep(beachTopKm * 0.52, beachTopKm * 1.12, elevKm)) * vis;
    if (shoreBand < 0.01) return vec4(landColor, 0.0);

    float beachPos = clamp(elevKm / max(0.003, beachTopKm), 0.0, 1.0);
    float rockyHeadland = clamp(
      smoothstep(0.020, 0.048, macroSlope) + smoothstep(-0.22, -0.58, coastGeo) * 0.72,
      0.0,
      1.0
    );
    float coldCoast = smoothstep(6.5, 0.5, tempC);
    float polarIceCoast = smoothstep(-3.0, -9.0, tempC);
    float mangroveMarsh = smoothstep(0.014, 0.004, macroSlope)
      * smoothstep(1380.0, 2150.0, precipMm)
      * smoothstep(15.0, 22.0, tempC)
      * smoothstep(0.08, 0.48, coastGeo);

    float tropicalCoral = smoothstep(20.0, 26.5, tempC);
    float volcanicBlackSand = smoothstep(0.34, 0.70, stress) * smoothstep(0.12, -0.28, coastGeo);
    vec3 drySand = mix(vec3(0.83, 0.75, 0.57), vec3(0.90, 0.85, 0.72), tropicalCoral);
    drySand = mix(drySand, vec3(0.28, 0.27, 0.26), volcanicBlackSand * 0.78);
    vec3 wetSand = drySand * vec3(0.77, 0.73, 0.67);
    vec3 sandCol = mix(wetSand, drySand, smoothstep(0.12, 0.42, beachPos));
    sandCol *= 0.975 + 0.05 * microSand;

    vec3 shingleCol = mix(vec3(0.37, 0.38, 0.39), vec3(0.51, 0.50, 0.48), smoothstep(0.15, 0.65, beachPos));
    vec3 cliffRockCol = mix(vec3(0.26, 0.27, 0.29), vec3(0.39, 0.37, 0.35), 0.5 + 0.5 * coastDetail);
    vec3 marshCol = mix(vec3(0.29, 0.27, 0.21), vec3(0.19, 0.33, 0.20), smoothstep(0.20, 0.65, beachPos));
    vec3 iceShoreCol = vec3(0.83, 0.88, 0.92);

    if (stylePreset == 1) {
      sandCol = mix(vec3(0.86, 0.81, 0.66), vec3(0.93, 0.89, 0.75), smoothstep(0.15, 0.5, beachPos));
    } else if (stylePreset == 2) {
      sandCol = mix(vec3(0.86, 0.78, 0.56), vec3(0.96, 0.90, 0.70), smoothstep(0.15, 0.5, beachPos));
    } else if (stylePreset == 4) {
      sandCol = mix(vec3(0.78, 0.70, 0.54), vec3(0.87, 0.80, 0.64), smoothstep(0.15, 0.5, beachPos));
    }

    vec3 shoreCol = sandCol;
    shoreCol = mix(shoreCol, marshCol, mangroveMarsh * 0.88);
    shoreCol = mix(shoreCol, shingleCol, coldCoast * 0.90);
    shoreCol = mix(shoreCol, iceShoreCol, polarIceCoast * 0.92);
    shoreCol = mix(shoreCol, cliffRockCol, rockyHeadland * 0.92);

    float effectiveBlend = shoreBand * mix(0.94, 0.64, rockyHeadland);
    return vec4(mix(landColor, shoreCol, effectiveBlend), clamp(shoreBand * (1.0 - mangroveMarsh * 0.65), 0.0, 1.0));
  }

  vec3 oceanColor(float elevKm, float maxRelief, float viewSpanKm) {
    float depthFrac = clamp(-elevKm / (maxRelief * 0.72), 0.0, 1.0);
    vec3 c = mix(vec3(0.18, 0.57, 0.70), vec3(0.11, 0.37, 0.56), smoothstep(0.0, 0.08, depthFrac));
    c = mix(c, vec3(0.07, 0.23, 0.41), smoothstep(0.06, 0.26, depthFrac));
    c = mix(c, vec3(0.04, 0.12, 0.24), smoothstep(0.24, 0.62, depthFrac));
    c = mix(c, vec3(0.02, 0.06, 0.14), smoothstep(0.60, 0.98, depthFrac));

    if (viewSpanKm < 90.0 && -elevKm < 0.045) {
      float closeW = smoothstep(90.0, 6.0, viewSpanKm);
      float shallowGlow = (1.0 - smoothstep(0.0, 0.022, -elevKm)) * closeW;
      float surfWash = (1.0 - smoothstep(0.0003, 0.0028, -elevKm)) * closeW;
      c = mix(c, vec3(0.25, 0.67, 0.75), shallowGlow * 0.38);
      c = mix(c, vec3(0.84, 0.92, 0.95), surfWash * 0.42);
    }
    return c;
  }

  vec4 terrainBiomeColor(
    float elevKm,
    float effTempC,
    float effPrecipMm,
    float maxRelief,
    float physicalSlope,
    float slopeMag,
    float diff,
    float ecoVar,
    float viewSpanKm,
    float ridgeProm,
    float valleyCavity
  ) {
    if (elevKm < 0.0) {
      return vec4(oceanColor(elevKm, maxRelief, viewSpanKm), 0.0);
    }

    float eFrac = clamp(elevKm / maxRelief, 0.0, 1.0);

    vec3 desert = mix(vec3(0.76, 0.66, 0.47), vec3(0.81, 0.72, 0.54), ecoVar);
    vec3 semiArid = mix(vec3(0.66, 0.62, 0.41), vec3(0.72, 0.67, 0.45), ecoVar);
    vec3 savanna = mix(vec3(0.54, 0.59, 0.34), vec3(0.61, 0.64, 0.37), ecoVar);
    vec3 tropForest = mix(vec3(0.16, 0.38, 0.21), vec3(0.21, 0.43, 0.24), ecoVar);
    vec3 rainForest = mix(vec3(0.09, 0.29, 0.17), vec3(0.14, 0.35, 0.21), ecoVar);

    vec3 tempDesert = mix(vec3(0.69, 0.63, 0.48), vec3(0.74, 0.68, 0.52), ecoVar);
    vec3 grassland = mix(vec3(0.45, 0.57, 0.32), vec3(0.54, 0.62, 0.36), ecoVar);
    vec3 tempForest = mix(vec3(0.18, 0.39, 0.22), vec3(0.25, 0.45, 0.26), ecoVar);
    vec3 boreal = mix(vec3(0.14, 0.28, 0.20), vec3(0.20, 0.34, 0.24), ecoVar);
    vec3 tundra = mix(vec3(0.47, 0.50, 0.42), vec3(0.56, 0.55, 0.46), ecoVar);

    vec3 warmCol = mix(desert, semiArid, smoothstep(140.0, 380.0, effPrecipMm));
    warmCol = mix(warmCol, savanna, smoothstep(320.0, 680.0, effPrecipMm));
    warmCol = mix(warmCol, tropForest, smoothstep(640.0, 1420.0, effPrecipMm));
    warmCol = mix(warmCol, rainForest, smoothstep(1380.0, 2350.0, effPrecipMm));

    vec3 midCol = mix(tempDesert, grassland, smoothstep(190.0, 620.0, effPrecipMm));
    midCol = mix(midCol, tempForest, smoothstep(600.0, 1320.0, effPrecipMm));

    vec3 coldCol = mix(tundra, boreal, smoothstep(1.2, 8.2, effTempC) * smoothstep(230.0, 620.0, effPrecipMm));

    vec3 land = mix(coldCol, midCol, smoothstep(4.5, 13.5, effTempC));
    land = mix(land, warmCol, smoothstep(15.5, 24.5, effTempC));

    // Lush deep conifer/montane forest tongues pushing up wet alpine valleys (Alps & Himalayas!)
    float wetMountain = smoothstep(420.0, 1150.0, effPrecipMm);
    vec3 montanePine = mix(vec3(0.08, 0.22, 0.13), vec3(0.14, 0.30, 0.17), ecoVar);
    float valleyForestMask = valleyCavity * wetMountain * smoothstep(0.0, 7.0, effTempC) * (1.0 - smoothstep(0.28, 0.46, eFrac));
    land = mix(land, montanePine, valleyForestMask * 0.72);

    // Arid rain-shadow dissected plateau / scree ochre-tan tone (Tibet, Ladakh, Altiplano!)
    float aridPlateau = (1.0 - wetMountain) * smoothstep(0.16, 0.40, eFrac);
    vec3 screeOchre = mix(vec3(0.59, 0.51, 0.39), vec3(0.68, 0.60, 0.47), ecoVar);
    land = mix(land, screeOchre, aridPlateau * 0.55);

    vec3 alpineMeadow = mix(vec3(0.38, 0.44, 0.30), vec3(0.49, 0.47, 0.36), ecoVar);
    float subAlpine = smoothstep(0.16, 0.32, eFrac) * (1.0 - smoothstep(0.38, 0.54, eFrac)) * wetMountain;
    land = mix(land, alpineMeadow, subAlpine * 0.38);

    float cliffFactor = clamp(
      smoothstep(0.028, 0.095, physicalSlope) * 0.66 + smoothstep(0.22, 0.62, slopeMag) * 0.52,
      0.0,
      1.0
    );
    // Wet mountains expose cool charcoal-slate/granite arêtes; dry ranges expose warm sandstone/brown slate!
    vec3 wetGranite = mix(vec3(0.44, 0.44, 0.43), vec3(0.54, 0.52, 0.49), ecoVar);
    vec3 dryCordilleraRock = mix(vec3(0.56, 0.48, 0.39), vec3(0.45, 0.39, 0.33), ecoVar);
    vec3 rockBase = mix(dryCordilleraRock, wetGranite, wetMountain);
    vec3 alpineRock = mix(
      rockBase,
      vec3(0.17, 0.19, 0.21),
      clamp(cliffFactor * 0.74 + smoothstep(0.66, 0.18, diff) * 0.46, 0.0, 1.0)
    );

    float rockMask = clamp(
      smoothstep(0.20, 0.44, eFrac) * (0.42 + 0.68 * cliffFactor + 0.22 * ridgeProm) * (1.0 - valleyForestMask * 0.65)
      + smoothstep(0.042, 0.115, physicalSlope) * smoothstep(0.06, 0.22, eFrac) * 0.88,
      0.0,
      1.0
    );
    land = mix(land, alpineRock, rockMask);

    // Realistic moisture-dependent snowline + branching dendritic ridge-crest snow skeletons!
    float precipSnowShiftC = mix(-5.2, 2.4, smoothstep(260.0, 1400.0, effPrecipMm));
    float polarSnow = smoothstep(-5.0, -13.5, effTempC) * (1.0 - cliffFactor * 0.34);
    float crestHold = mix(0.28, 1.24, ridgeProm);
    float alpineSnow = smoothstep(precipSnowShiftC + 1.8, precipSnowShiftC - 4.6, effTempC)
      * smoothstep(0.19, 0.44, eFrac)
      * crestHold
      * (1.0 - cliffFactor * 0.68)
      * (1.0 - valleyCavity * 0.52);
    float snowCover = clamp(max(polarSnow, alpineSnow), 0.0, 1.0);
    vec3 snowCol = mix(vec3(0.73, 0.82, 0.92), vec3(0.96, 0.98, 1.00), smoothstep(0.20, 0.78, diff));
    land = mix(land, snowCol, snowCover);

    // Natural alpine valley cavity ambient occlusion (carved valleys pop deeply beneath bright snow ridges!)
    land *= 1.0 - valleyCavity * 0.26;

    return vec4(land, snowCover);
  }

  vec4 flatVectorColor(
    float elevKm,
    float effTempC,
    float effPrecipMm,
    float maxRelief,
    float gradKmPerPx,
    float physicalSlope,
    float slopeMag,
    float diff,
    float ecoVar
  ) {
    if (elevKm < 0.0) {
      float d = -elevKm / max(0.5, maxRelief);
      float aa = max(0.002, (gradKmPerPx / max(0.5, maxRelief)) * 1.4);
      vec3 c = mix(vec3(0.56, 0.81, 0.90), vec3(0.42, 0.72, 0.85), smoothstep(0.03 - aa, 0.03 + aa, d));
      c = mix(c, vec3(0.29, 0.59, 0.77), smoothstep(0.14 - aa, 0.14 + aa, d));
      c = mix(c, vec3(0.20, 0.46, 0.67), smoothstep(0.38 - aa, 0.38 + aa, d));
      return vec4(c, 0.0);
    }

    float eFrac = clamp(elevKm / maxRelief, 0.0, 1.0);
    float aa = max(0.003, (gradKmPerPx / max(0.5, maxRelief)) * 1.6);

    vec3 land = mix(vec3(0.91, 0.85, 0.70), vec3(0.77, 0.86, 0.66), smoothstep(230.0, 560.0, effPrecipMm));
    land = mix(land, vec3(0.59, 0.77, 0.57), smoothstep(720.0, 1240.0, effPrecipMm));
    land = mix(land, vec3(0.45, 0.69, 0.50), smoothstep(1520.0, 2150.0, effPrecipMm));
    land = mix(vec3(0.79, 0.83, 0.78), land, smoothstep(2.0, 9.0, effTempC));
    land *= 0.97 + 0.06 * ecoVar;

    float cliffFactor = clamp(smoothstep(0.032, 0.10, physicalSlope) * 0.65 + smoothstep(0.24, 0.62, slopeMag) * 0.50, 0.0, 1.0);
    float ridgeSun = smoothstep(0.44, 0.56, diff);
    vec3 alpineRockDark = vec3(0.44, 0.43, 0.42);
    vec3 rockTone = mix(alpineRockDark, vec3(0.66, 0.63, 0.59), ridgeSun);

    land = mix(land, vec3(0.76, 0.73, 0.64), smoothstep(0.18 - aa, 0.18 + aa, eFrac) * 0.58);
    land = mix(land, rockTone, smoothstep(0.32 - aa, 0.32 + aa, eFrac) * (0.62 + 0.32 * cliffFactor));
    land = mix(land, alpineRockDark, cliffFactor * smoothstep(0.14, 0.30, eFrac) * 0.52);

    float polarSnow = smoothstep(-5.0, -12.0, effTempC) * (1.0 - cliffFactor * 0.25);
    float alpineSnow = smoothstep(0.46 - aa, 0.52 + aa, eFrac) * smoothstep(1.0, -4.5, effTempC) * (1.0 - cliffFactor * 0.80);
    float snowCover = clamp(max(polarSnow, alpineSnow), 0.0, 1.0);
    land = mix(land, mix(vec3(0.83, 0.88, 0.93), vec3(0.95, 0.97, 0.99), ridgeSun), snowCover);
    return vec4(land, snowCover);
  }

  vec4 animeStyleColor(
    float elevKm,
    float effTempC,
    float effPrecipMm,
    float maxRelief,
    float gradKmPerPx,
    float physicalSlope,
    float slopeMag,
    float diff,
    float viewSpanKm
  ) {
    if (elevKm < 0.0) {
      float depth = -elevKm;
      float dFrac = clamp(depth / (maxRelief * 0.55), 0.0, 1.0);
      vec3 c = mix(vec3(0.25, 0.85, 0.84), vec3(0.14, 0.62, 0.86), smoothstep(0.01, 0.09, dFrac));
      c = mix(c, vec3(0.10, 0.36, 0.72), smoothstep(0.10, 0.34, dFrac));
      c = mix(c, vec3(0.08, 0.21, 0.50), smoothstep(0.36, 0.82, dFrac));

      float distPx = depth / max(1e-6, gradKmPerPx);
      float foamInner = 1.0 - smoothstep(1.8, 3.8, distPx);
      float foamWave1 = 1.0 - smoothstep(0.6, 1.7, abs(distPx - 8.0));
      float foamWave2 = 1.0 - smoothstep(0.5, 1.5, abs(distPx - 16.5));
      float fadeFar = smoothstep(14000.0, 600.0, viewSpanKm);
      c = mix(c, vec3(0.88, 0.98, 0.99), foamInner * 0.72);
      c = mix(c, vec3(0.75, 0.96, 0.98), (foamWave1 * 0.55 + foamWave2 * 0.28) * (0.35 + 0.65 * fadeFar));
      return vec4(c, 0.0);
    }

    float eFrac = clamp(elevKm / maxRelief, 0.0, 1.0);
    vec3 land = mix(vec3(0.95, 0.83, 0.56), vec3(0.45, 0.79, 0.36), smoothstep(200.0, 580.0, effPrecipMm));
    land = mix(land, vec3(0.19, 0.64, 0.37), smoothstep(680.0, 1280.0, effPrecipMm));
    land = mix(land, vec3(0.12, 0.49, 0.35), smoothstep(1500.0, 2250.0, effPrecipMm));
    land = mix(vec3(0.78, 0.88, 0.92), land, smoothstep(1.0, 9.5, effTempC));

    float cliffFactor = clamp(smoothstep(0.032, 0.10, physicalSlope) * 0.65 + smoothstep(0.24, 0.62, slopeMag) * 0.48, 0.0, 1.0);
    land = mix(land, mix(vec3(0.56, 0.49, 0.45), vec3(0.34, 0.32, 0.36), cliffFactor * 0.7), smoothstep(0.24, 0.44, eFrac) * (0.55 + 0.45 * cliffFactor));
    float polarSnow = smoothstep(-5.0, -13.0, effTempC) * (1.0 - cliffFactor * 0.30);
    float alpineSnow = smoothstep(0.42, 0.58, eFrac) * smoothstep(1.5, -4.5, effTempC) * (1.0 - cliffFactor * 0.82);
    float snowCover = clamp(max(polarSnow, alpineSnow), 0.0, 1.0);
    land = mix(land, vec3(0.97, 0.98, 1.00), snowCover);

    float celShadow = smoothstep(0.38, 0.42, diff);
    float celLight = smoothstep(0.74, 0.78, diff);
    vec3 cel = mix(land * vec3(0.74, 0.78, 0.92), land * vec3(1.00, 1.01, 0.99), celShadow);
    cel = mix(cel, min(vec3(1.0), land * vec3(1.12, 1.10, 1.00) + vec3(0.04, 0.03, 0.0)), celLight * 0.75);
    return vec4(cel, snowCover);
  }

  vec4 strategyStyleColor(
    float elevKm,
    float effTempC,
    float effPrecipMm,
    float maxRelief,
    float gradKmPerPx,
    float physicalSlope,
    float diff,
    float slopeMag,
    float paperGrain
  ) {
    if (elevKm < 0.0) {
      float depth = -elevKm;
      float dFrac = clamp(depth / (maxRelief * 0.65), 0.0, 1.0);
      vec3 c = mix(vec3(0.32, 0.50, 0.58), vec3(0.21, 0.35, 0.45), smoothstep(0.0, 0.14, dFrac));
      c = mix(c, vec3(0.14, 0.24, 0.34), smoothstep(0.18, 0.72, dFrac));
      float distPx = depth / max(1e-6, gradKmPerPx);
      float r1 = 1.0 - smoothstep(0.5, 1.5, abs(distPx - 6.0));
      float r2 = 1.0 - smoothstep(0.5, 1.5, abs(distPx - 13.0));
      c = mix(c, vec3(0.45, 0.62, 0.70), r1 * 0.24 + r2 * 0.12) * (0.96 + 0.08 * paperGrain);
      return vec4(c, 0.0);
    }

    float eFrac = clamp(elevKm / maxRelief, 0.0, 1.0);
    vec3 land = mix(vec3(0.75, 0.67, 0.49), vec3(0.67, 0.67, 0.45), smoothstep(190.0, 560.0, effPrecipMm));
    land = mix(land, vec3(0.44, 0.54, 0.35), smoothstep(620.0, 1280.0, effPrecipMm));
    land = mix(land, vec3(0.30, 0.41, 0.29), smoothstep(1450.0, 2250.0, effPrecipMm));
    land = mix(vec3(0.63, 0.63, 0.55), land, smoothstep(3.0, 11.5, effTempC));

    float cliffFactor = clamp(smoothstep(0.032, 0.10, physicalSlope) * 0.65 + smoothstep(0.24, 0.64, slopeMag) * 0.48, 0.0, 1.0);
    land = mix(land, mix(vec3(0.50, 0.44, 0.38), vec3(0.31, 0.28, 0.25), cliffFactor * 0.75), smoothstep(0.24, 0.48, eFrac) * (0.55 + 0.45 * cliffFactor));
    float snowCover = clamp(max(smoothstep(-5.0, -13.0, effTempC) * (1.0 - cliffFactor * 0.30), smoothstep(0.44, 0.62, eFrac) * smoothstep(1.0, -4.5, effTempC) * (1.0 - cliffFactor * 0.84)), 0.0, 1.0);
    land = mix(land, vec3(0.87, 0.89, 0.90), snowCover);

    land *= (0.76 + 0.38 * diff) * (0.95 + 0.10 * paperGrain);
    land = mix(land, vec3(0.23, 0.19, 0.16), smoothstep(0.22, 0.78, slopeMag) * 0.34);
    return vec4(land, snowCover);
  }

  vec4 medievalStyleColor(
    float elevKm,
    float effTempC,
    float effPrecipMm,
    float maxRelief,
    float gradKmPerPx,
    float physicalSlope,
    float diff,
    float slopeMag,
    float paperGrain,
    vec2 screenPx
  ) {
    vec3 inkSepia = vec3(0.18, 0.12, 0.08);
    vec3 vellumBase = vec3(0.87, 0.79, 0.64) * (0.93 + 0.14 * paperGrain);

    if (elevKm < 0.0) {
      float depth = -elevKm;
      float dFrac = clamp(depth / (maxRelief * 0.65), 0.0, 1.0);
      vec3 c = mix(vec3(0.78, 0.77, 0.69), vec3(0.68, 0.70, 0.65), smoothstep(0.0, 0.20, dFrac));
      c = mix(c, vec3(0.58, 0.62, 0.59), smoothstep(0.22, 0.78, dFrac)) * (0.94 + 0.12 * paperGrain);

      float distPx = depth / max(1e-6, gradKmPerPx);
      float w1 = 1.0 - smoothstep(0.45, 1.35, abs(distPx - 5.5));
      float w2 = 1.0 - smoothstep(0.45, 1.35, abs(distPx - 11.5));
      float w3 = 1.0 - smoothstep(0.45, 1.35, abs(distPx - 18.0));
      float w4 = 1.0 - smoothstep(0.45, 1.35, abs(distPx - 25.0));
      c = mix(c, inkSepia, w1 * 0.52 + w2 * 0.36 + w3 * 0.22 + w4 * 0.12);
      return vec4(c, 0.0);
    }

    float eFrac = clamp(elevKm / maxRelief, 0.0, 1.0);
    vec3 land = mix(vec3(0.89, 0.80, 0.61), vec3(0.81, 0.78, 0.60), smoothstep(240.0, 680.0, effPrecipMm));
    land = mix(land, vec3(0.71, 0.72, 0.55), smoothstep(800.0, 1650.0, effPrecipMm));
    float cliffFactor = clamp(smoothstep(0.032, 0.10, physicalSlope) * 0.65 + smoothstep(0.24, 0.64, slopeMag) * 0.45, 0.0, 1.0);
    land = mix(land, vec3(0.66, 0.56, 0.42), smoothstep(0.22, 0.48, eFrac));
    float snowCover = clamp(max(smoothstep(-6.0, -14.0, effTempC), smoothstep(0.48, 0.68, eFrac) * smoothstep(1.0, -4.0, effTempC)) * (1.0 - cliffFactor * 0.72), 0.0, 1.0);
    land = mix(land, vec3(0.92, 0.89, 0.81), snowCover);
    land = mix(vellumBase, land, 0.72) * (0.94 + 0.12 * paperGrain);

    float distCoastPx = elevKm / max(1e-6, gradKmPerPx);
    land = mix(land, vec3(0.58, 0.46, 0.30), (1.0 - smoothstep(0.0, 14.0, distCoastPx)) * 0.16);

    float hatchLine1 = 1.0 - smoothstep(0.14, 0.30, abs(fract((screenPx.x + screenPx.y) * 0.22) - 0.5));
    float hatchLine2 = 1.0 - smoothstep(0.14, 0.30, abs(fract((screenPx.x - screenPx.y) * 0.22) - 0.5));
    float steepness = smoothstep(0.15, 0.60, slopeMag) * smoothstep(0.06, 0.22, eFrac);
    float inkMask = clamp(hatchLine1 * steepness * smoothstep(0.68, 0.25, diff) * 0.62 + hatchLine2 * steepness * smoothstep(0.45, 0.15, diff) * 0.40, 0.0, 0.80);
    land = mix(land, inkSepia, inkMask);

    return vec4(land, snowCover);
  }

  vec3 blueprintStyleColor(float elevKm, float maxRelief, float gradKmPerPx, float slopeMag, float viewSpanKm, vec2 screenPx) {
    vec3 cyanLine = vec3(0.46, 0.88, 0.99);
    if (elevKm < 0.0) {
      float depth = -elevKm;
      vec3 c = mix(vec3(0.07, 0.16, 0.29), vec3(0.03, 0.08, 0.17), smoothstep(0.0, 0.75, clamp(depth / (maxRelief * 0.7), 0.0, 1.0)));
      float bathyStep = viewSpanKm < 30.0 ? 0.05 : (viewSpanKm < 400.0 ? 0.25 : 1.0);
      float bd = abs(fract(depth / bathyStep + 0.5) - 0.5);
      float bLine = 1.0 - smoothstep(0.35, 1.25, (bd * bathyStep) / max(1e-6, gradKmPerPx));
      return mix(c, vec3(0.18, 0.45, 0.68), bLine * 0.32);
    }

    float eFrac = clamp(elevKm / maxRelief, 0.0, 1.0);
    vec3 land = mix(vec3(0.09, 0.22, 0.38), vec3(0.18, 0.38, 0.58), smoothstep(0.0, 0.72, eFrac));
    float stepKm = 0.5;
    if (viewSpanKm < 1.2) stepKm = 0.005;
    else if (viewSpanKm < 8.0) stepKm = 0.02;
    else if (viewSpanKm < 60.0) stepKm = 0.05;
    else if (viewSpanKm < 400.0) stepKm = 0.2;

    float cd = abs(fract(elevKm / stepKm + 0.5) - 0.5);
    float cLine = 1.0 - smoothstep(0.35, 1.25, (cd * stepKm) / max(1e-6, gradKmPerPx));
    land = mix(land, cyanLine, cLine * 0.40);
    float hLine = 1.0 - smoothstep(0.12, 0.26, abs(fract((screenPx.x + screenPx.y) * 0.20) - 0.5));
    return mix(land, cyanLine, hLine * smoothstep(0.28, 0.78, slopeMag) * 0.26);
  }

  vec3 atlasHypsometricColor(float elevKm, float maxRelief) {
    if (elevKm < 0.0) {
      float d = clamp(-elevKm / (maxRelief * 0.7), 0.0, 1.0);
      vec3 c = mix(vec3(0.42, 0.69, 0.78), vec3(0.18, 0.46, 0.64), smoothstep(0.0, 0.14, d));
      c = mix(c, vec3(0.09, 0.27, 0.47), smoothstep(0.14, 0.55, d));
      return mix(c, vec3(0.04, 0.13, 0.27), smoothstep(0.55, 1.0, d));
    }
    float e = clamp(elevKm / maxRelief, 0.0, 1.0);
    vec3 c = mix(vec3(0.45, 0.62, 0.44), vec3(0.76, 0.77, 0.53), smoothstep(0.0, 0.12, e));
    c = mix(c, vec3(0.84, 0.67, 0.42), smoothstep(0.12, 0.28, e));
    c = mix(c, vec3(0.67, 0.43, 0.28), smoothstep(0.28, 0.48, e));
    c = mix(c, vec3(0.55, 0.47, 0.44), smoothstep(0.48, 0.68, e));
    return mix(c, vec3(0.95, 0.96, 0.98), smoothstep(0.68, 0.85, e));
  }

  vec3 temperatureColor(float tempC) {
    float t = clamp((tempC + 40.0) / 82.0, 0.0, 1.0);
    vec3 c = mix(vec3(0.14, 0.18, 0.48), vec3(0.16, 0.55, 0.82), smoothstep(0.0, 0.34, t));
    c = mix(c, vec3(0.22, 0.74, 0.60), smoothstep(0.34, 0.54, t));
    c = mix(c, vec3(0.88, 0.78, 0.28), smoothstep(0.54, 0.73, t));
    c = mix(c, vec3(0.89, 0.38, 0.16), smoothstep(0.73, 0.88, t));
    return mix(c, vec3(0.64, 0.09, 0.16), smoothstep(0.88, 1.0, t));
  }

  vec3 precipitationColor(float precipNorm, float elevKm) {
    float p = clamp(precipNorm * uMoisture, 0.0, 1.0);
    vec3 c = mix(vec3(0.74, 0.59, 0.34), vec3(0.68, 0.75, 0.48), smoothstep(0.0, 0.25, p));
    c = mix(c, vec3(0.22, 0.65, 0.62), smoothstep(0.25, 0.52, p));
    c = mix(c, vec3(0.10, 0.42, 0.68), smoothstep(0.52, 0.78, p));
    c = mix(c, vec3(0.09, 0.21, 0.52), smoothstep(0.78, 1.0, p));
    if (elevKm < 0.0) c *= 0.62;
    return c;
  }

  void main() {
    vec2 ndc = vUv * 2.0 - 1.0;
    vec2 screenPx = gl_FragCoord.xy;

    ivec2 elevMax = textureSize(uElevTex, 0) - ivec2(1);
    ivec2 elevPx = clamp(ivec2(gl_FragCoord.xy), ivec2(0), elevMax);
    vec4 cData = texelFetch(uElevTex, elevPx, 0);

    vec3 p = vec3(0.0);
    vec3 relLocal = vec3(0.0);
    vec3 relWorld = vec3(0.0);
    vec2 eqUv = vec2(0.0);
    float pixelRad = 0.002;
    float limbNdotV = 1.0;

    if (uProjectionMode == 0) {
      float h = max(1e-6, uAltNorm);
      vec3 D = normalize(vec3(ndc.x * uAspect * uTanHalfFov, ndc.y * uTanHalfFov, -1.0));
      float b = -D.z * (1.0 + h);
      float c = h * (2.0 + h);
      float disc = b * b - c;

      if (disc < 0.0 || cData.r < -500.0) {
        vec3 bg = uStylePreset == 4
          ? vec3(0.062, 0.050, 0.040)
          : (uStylePreset == 5 ? vec3(0.018, 0.038, 0.072) : vec3(0.025, 0.035, 0.058));

        vec3 starDir = normalize(uBasisEast * D.x + uBasisNorth * D.y - uBasisUp * D.z);
        vec3 starCell = floor(starDir * 240.0);
        float sh = hash31(starCell);
        if (sh > 0.9945 && uStylePreset != 4) {
          bg += vec3(0.75, 0.85, 1.0) * smoothstep(0.9945, 0.9998, sh) * 0.72;
        }

        float missDist = sqrt(max(1.0, 1.0 + c - b * b));
        float atmo = exp(-(missDist - 1.0) / 0.026);
        vec3 atmoColor = vec3(0.18, 0.64, 0.92);
        if (uStylePreset == 1) atmoColor = vec3(0.45, 0.76, 0.90);
        else if (uStylePreset == 2) atmoColor = vec3(0.32, 0.82, 0.98);
        else if (uStylePreset == 3) atmoColor = vec3(0.42, 0.62, 0.72);
        else if (uStylePreset == 4) atmoColor = vec3(0.68, 0.56, 0.36);
        else if (uStylePreset == 5) atmoColor = vec3(0.28, 0.78, 0.98);
        bg += atmoColor * atmo * (uStylePreset == 1 ? 0.30 : 0.52);

        fragColor = vec4(bg, 1.0);
        return;
      }

      float t = c / (b + sqrt(disc));
      relLocal = vec3(t * D.x, t * D.y, h + t * D.z);
      relWorld = uBasisEast * relLocal.x + uBasisNorth * relLocal.y + uBasisUp * relLocal.z;
      p = normalize(uBasisUp + relWorld);
      eqUv = unitToEquirectUv(p);
      pixelRad = (t * 2.0 * uTanHalfFov) / max(1.0, uResolution.y);
      limbNdotV = max(0.0, dot(normalize(vec3(relLocal.x, relLocal.y, 1.0 + relLocal.z)), -D));
    } else {
      float dLon = ndc.x * uAspect * uFlatZoomRad;
      float dLat = ndc.y * uFlatZoomRad;
      float lat = uFocusLat + dLat;
      if (abs(lat) > PI * 0.5 || cData.r < -500.0) {
        vec3 frameBg = uStylePreset == 4
          ? vec3(0.12, 0.10, 0.08)
          : (uStylePreset == 5 ? vec3(0.02, 0.05, 0.10) : vec3(0.032, 0.044, 0.068));
        float borderLine = smoothstep(0.008, 0.0, abs(abs(lat) - PI * 0.5) / max(0.001, uFlatZoomRad));
        fragColor = vec4(mix(frameBg, vec3(0.24, 0.34, 0.46), borderLine * 0.6), 1.0);
        return;
      }
      float lon = uFocusLon + dLon;
      float cosLat = cos(lat);
      p = vec3(cosLat * cos(lon), sin(lat), cosLat * sin(lon));
      eqUv = vec2(fract(lon / TWO_PI + 0.5), 0.5 - lat / PI);

      float cosF = cos(uFocusLat);
      float sinF = sin(uFocusLat);
      float oneMinusCosDLon = 2.0 * sin(dLon * 0.5) * sin(dLon * 0.5);
      float oneMinusCosDLat = 2.0 * sin(dLat * 0.5) * sin(dLat * 0.5);
      relLocal = vec3(
        cosLat * sin(dLon),
        sin(dLat) + sinF * cosLat * oneMinusCosDLon,
        -oneMinusCosDLat - cosF * cosLat * oneMinusCosDLon
      );
      relWorld = uBasisEast * relLocal.x + uBasisNorth * relLocal.y + uBasisUp * relLocal.z;
      pixelRad = (2.0 * uFlatZoomRad) / max(1.0, uResolution.y);
      limbNdotV = 1.0;
    }

    float elevNorm = cData.r;
    float baseTectElev = cData.g;
    float stress = cData.b;
    float precipNorm = cData.a;
    float elevKm = elevNorm * uMaxReliefKm;

    // Heightmap grayscale export mode
    if (uLayerMode == 7) {
      fragColor = vec4(vec3(clamp(elevNorm * 0.5 + 0.5, 0.0, 1.0)), 1.0);
      return;
    }

    // Exact 1:1 native-pixel central-difference gradient via integer texelFetch!
    float eR = texelFetch(uElevTex, min(elevPx + ivec2(1, 0), elevMax), 0).r;
    float eL = texelFetch(uElevTex, max(elevPx - ivec2(1, 0), ivec2(0)), 0).r;
    float eU = texelFetch(uElevTex, min(elevPx + ivec2(0, 1), elevMax), 0).r;
    float eD = texelFetch(uElevTex, max(elevPx - ivec2(0, 1), ivec2(0)), 0).r;

    float deX = (eR > -500.0 && eL > -500.0) ? ((eR - eL) * 0.5)
              : ((eR > -500.0) ? (eR - elevNorm) : ((eL > -500.0) ? (elevNorm - eL) : 0.0));
    float deY = (eU > -500.0 && eD > -500.0) ? ((eU - eD) * 0.5)
              : ((eU > -500.0) ? (eU - elevNorm) : ((eD > -500.0) ? (elevNorm - eD) : 0.0));

    float stepRad = (uProjectionMode == 0) ? (pixelRad / max(0.18, limbNdotV)) : pixelRad;
    float dEdx = deX / max(1e-6, stepRad);
    float dEdy = deY / max(1e-6, stepRad);
    float gradNorm = length(vec2(dEdx, dEdy));
    float gradKmPerPx = length(vec2(deX, deY)) * uMaxReliefKm;
    float physicalSlope = gradNorm * uMaxReliefKm / max(100.0, uRadiusKm);

    float mountainReliefBoost = 1.0 + 0.52 * smoothstep(0.10, 0.34, elevNorm);
    float reliefExag = mix(0.017, 0.0046, smoothstep(0.004, 0.000015, pixelRad)) * mountainReliefBoost;
    float oceanReliefDamp = elevKm < 0.0 ? mix(0.08, 0.30, smoothstep(0.0, 0.45, -elevKm)) : 1.0;
    vec3 surfN = normalize(vec3(-dEdx * reliefExag * oceanReliefDamp, -dEdy * reliefExag * oceanReliefDamp, 1.0));
    vec3 lightDir = normalize(vec3(-0.58, 0.66, 0.48));
    float diff = max(0.0, dot(surfN, lightDir));
    float slopeMag = clamp(gradNorm * reliefExag * 1.45, 0.0, 1.0);
    float viewSpanKm = pixelRad * uRadiusKm * uResolution.y;

    // Alpine local prominence & valley cavity depth (exact zero-cost ridge vs valley classifier!)
    float baseAboveSea = baseTectElev - uSeaShiftNorm;
    float localProm = elevNorm - baseAboveSea;
    float ridgeProm = smoothstep(-0.025, 0.115, localProm);
    float valleyCavity = smoothstep(0.025, -0.115, localProm) * smoothstep(0.08, 0.28, baseAboveSea);

    float paperGrain = 0.5;
    if (uStylePreset == 3 || uStylePreset == 4) {
      float g1 = snoise(vec3(screenPx * 0.055, 1.7));
      float g2 = snoise(vec3(screenPx * 0.19, 4.3));
      paperGrain = clamp(0.5 + g1 * 0.32 + g2 * 0.18, 0.0, 1.0);
    }

    float latRad = asin(clamp(p.y, -1.0, 1.0));
    float lonRad = atan(p.z, p.x);
    float cosLat = cos(latRad);
    float tiltFactor = 1.0 + (uAxialTiltDeg - 23.4) * 0.004;
    float baseTemp = -26.0
      + 57.0 * pow(max(0.0, cosLat), 0.78 * tiltFactor) * uSolarFlux
      + (uGreenhouse - 1.0) * 18.0;
    float tempC = baseTemp - max(0.0, elevKm) * 6.4;

    float ecoVar = 0.5;
    float effTempC = tempC;
    float rawPrecipMm = clamp(precipNorm * 2650.0 * uMoisture, 20.0, 4200.0);
    float effPrecipMm = rawPrecipMm;
    if (elevKm >= 0.0) {
      float ecoMacro = fbmSimplex4(p * 10.5 + vec3(4.7, -9.2, 6.1) + uSeedOffset * 0.5);
      float ecoMed = snoise(p * 34.0 - uSeedOffset * 0.8 + vec3(-3.3, 8.1, 2.9));
      float ecoFine = pixelRad < 0.0012
        ? snoise(uMicroPhaseA + relWorld * 512.0 + vec3(9.4, -2.1, 5.6))
        : 0.0;
      ecoVar = clamp(0.5 + ecoMacro * 0.34 + ecoMed * 0.16 + ecoFine * 0.08, 0.0, 1.0);
      effTempC = tempC + ecoMacro * 1.9 + ecoMed * 0.75 + (diff - 0.5) * 1.4;
      effPrecipMm = clamp(
        rawPrecipMm * (1.0 + ecoMacro * 0.24 + ecoMed * 0.11 + ecoFine * 0.06 + valleyCavity * 0.26),
        15.0,
        4400.0
      );
    }

    vec3 color = vec3(0.0);
    float snowCover = 0.0;
    bool applyGenericHillshade = (uShowHillshade > 0.5) && (uStylePreset != 1);

    // 1. Base cartographic style
    if (uStylePreset == 0) {
      vec4 baseRes = terrainBiomeColor(
        elevKm,
        effTempC,
        effPrecipMm,
        uMaxReliefKm,
        physicalSlope,
        slopeMag,
        diff,
        ecoVar,
        viewSpanKm,
        ridgeProm,
        valleyCavity
      );
      color = baseRes.rgb;
      snowCover = baseRes.a;
    } else if (uStylePreset == 1) {
      vec4 baseRes = flatVectorColor(elevKm, effTempC, effPrecipMm, uMaxReliefKm, gradKmPerPx, physicalSlope, slopeMag, diff, ecoVar);
      color = baseRes.rgb;
      snowCover = baseRes.a;
      applyGenericHillshade = false;
    } else if (uStylePreset == 2) {
      vec4 baseRes = animeStyleColor(elevKm, effTempC, effPrecipMm, uMaxReliefKm, gradKmPerPx, physicalSlope, slopeMag, diff, viewSpanKm);
      color = baseRes.rgb;
      snowCover = baseRes.a;
      applyGenericHillshade = false;
    } else if (uStylePreset == 3) {
      vec4 baseRes = strategyStyleColor(elevKm, effTempC, effPrecipMm, uMaxReliefKm, gradKmPerPx, physicalSlope, diff, slopeMag, paperGrain);
      color = baseRes.rgb;
      snowCover = baseRes.a;
      applyGenericHillshade = false;
    } else if (uStylePreset == 4) {
      vec4 baseRes = medievalStyleColor(elevKm, effTempC, effPrecipMm, uMaxReliefKm, gradKmPerPx, physicalSlope, diff, slopeMag, paperGrain, screenPx);
      color = baseRes.rgb;
      snowCover = baseRes.a;
      applyGenericHillshade = false;
    } else {
      color = blueprintStyleColor(elevKm, uMaxReliefKm, gradKmPerPx, slopeMag, viewSpanKm, screenPx);
      applyGenericHillshade = false;
    }

    // 1b. Context-Aware Zoom-Revealed Coastal Beaches (smooth ~9km macro coastal slope -> matte sand!)
    float beachMask = 0.0;
    float macroCoastalSlope = physicalSlope;
    if (uShowAtlas < 0.5 && elevKm >= 0.0 && elevKm < 0.14) {
      float cosLatGrad = max(0.08, cosLat);
      float epsM = max(pixelRad * 1.25, 0.0014);
      vec2 uvEM = vec2(fract(eqUv.x + epsM / (TWO_PI * cosLatGrad)), eqUv.y);
      vec2 uvNM = vec2(eqUv.x, clamp(eqUv.y - epsM / PI, 0.0005, 0.9995));
      float tEM = sampleTectonicElevBilinear(uvEM);
      float tNM = sampleTectonicElevBilinear(uvNM);
      float tGrad = length(vec2((tEM - baseTectElev) / epsM, (tNM - baseTectElev) / epsM));
      macroCoastalSlope = tGrad * uMaxReliefKm / max(100.0, uRadiusKm);

      vec4 shoreRes = evaluateCoastalShore(
        color,
        p,
        relWorld,
        elevKm,
        effTempC,
        effPrecipMm,
        macroCoastalSlope,
        viewSpanKm,
        stress,
        uStylePreset
      );
      color = shoreRes.rgb;
      beachMask = shoreRes.a;
    }

    // 2. Optional Hypsometric Atlas Overlay
    if (uShowAtlas > 0.5) {
      color = mix(color, atlasHypsometricColor(elevKm, uMaxReliefKm), 0.90);
      applyGenericHillshade = (uShowHillshade > 0.5);
    }

    // Hillshade (with calm matte shading on gentle sandy beaches)
    if (applyGenericHillshade) {
      float beachCalm = beachMask * (1.0 - smoothstep(0.020, 0.048, macroCoastalSlope));
      float effDiff = mix(diff, 0.62, beachCalm * 0.82);
      color *= 0.64 + 0.46 * effDiff;
    }

    // 2a. Pre-evaluate analytical river channel BEFORE forest canopy so trees naturally stop at crisp riverbanks
    vec4 rivData = vec4(0.0);
    if (uShowRivers > 0.5 && uRiverCount > 0 && elevKm > -0.015) {
      rivData = evaluateRiverChannel(relLocal, relWorld, pixelRad);
      // Matte natural alluvial sand/gravel/silt riverbank margin when zoomed in
      if (rivData.y > 0.005 && uShowAtlas < 0.5 && uStylePreset != 5) {
        float landFadeBank = smoothstep(-0.012, 0.010, elevKm);
        float pebbleGrain = pixelRad < 0.00018
          ? snoise(uMicroPhaseC + relWorld * 32768.0 + vec3(5.3, -2.7, 9.1)) * 0.08
          : 0.0;
        vec3 siltBank = vec3(0.45, 0.41, 0.33);
        vec3 sandBank = vec3(0.68, 0.61, 0.48);
        vec3 gravelBank = vec3(0.44, 0.45, 0.44);
        float aridBank = 1.0 - smoothstep(280.0, 920.0, effPrecipMm);
        float mtnBank = smoothstep(0.045, 0.14, physicalSlope) + smoothstep(1.6, 3.2, elevKm) * 0.5;
        vec3 bankCol = mix(siltBank, sandBank, clamp(aridBank * 0.75 + 0.25, 0.0, 1.0));
        bankCol = mix(bankCol, gravelBank, clamp(mtnBank, 0.0, 1.0));
        bankCol = clamp(bankCol + pebbleGrain, 0.0, 1.0);
        if (uStylePreset == 1) bankCol = vec3(0.76, 0.73, 0.62);
        else if (uStylePreset == 4) bankCol = vec3(0.68, 0.59, 0.44);
        if (applyGenericHillshade) {
          bankCol *= 0.78 + 0.24 * mix(diff, 0.62, 0.65);
        }
        color = mix(color, bankCol, rivData.y * 0.82 * landFadeBank);
      }
    }

    // 2b. Multi-Scale Procedural Forest Canopy Trees (naturally cleared along beaches & riverbanks!)
    if (uShowAtlas < 0.5 && elevKm > 0.002) {
      float forestClearMask = max(beachMask, rivData.w);
      vec3 forested = applyProceduralForestTrees(
        color,
        p,
        relWorld,
        pixelRad,
        viewSpanKm,
        elevKm,
        effTempC,
        effPrecipMm,
        physicalSlope,
        forestClearMask,
        snowCover,
        uStylePreset
      );
      if (applyGenericHillshade) {
        forested = mix(forested, forested * (0.78 + 0.30 * diff), 0.45);
      }
      color = forested;
    }

    // 3. Optional Tectonic Plates Tint Overlay
    if (uShowPlatesTint > 0.5) {
      vec3 plateCol = textureLod(uPlateColorTex, eqUv, 0.0).rgb;
      float pAlpha = elevKm >= 0.0 ? 0.56 : 0.42;
      color = mix(color, plateCol * (elevKm >= 0.0 ? 1.0 : 0.65), pAlpha);
    }

    // 4. Optional Temperature Overlay
    if (uShowTemp > 0.5) {
      color = mix(color, temperatureColor(tempC), elevKm >= 0.0 ? 0.62 : 0.48);
      float iso = abs(fract(tempC / 10.0 + 0.5) - 0.5);
      color = mix(color, vec3(0.95, 0.98, 1.0), smoothstep(0.032, 0.0, iso) * 0.34);
    }

    // 5. Optional Precipitation Overlay (land only)
    if (uShowPrecip > 0.5 && elevKm >= 0.0) {
      color = mix(color, precipitationColor(precipNorm, elevKm), 0.68);
    }

    // 6. Optional Tectonic Stress Overlay
    if (uShowStress > 0.5) {
      vec3 conv = mix(vec3(0.95, 0.60, 0.16), vec3(0.96, 0.22, 0.22), smoothstep(0.30, 0.82, stress));
      vec3 div = vec3(0.14, 0.80, 0.94);
      if (stress > 0.04) {
        color = mix(color, conv, smoothstep(0.04, 0.72, stress) * 0.78);
      } else if (stress < -0.04) {
        color = mix(color, div, smoothstep(0.04, 0.72, -stress) * 0.74);
      }
    }

    // 7. Optional Ocean Currents Overlay (STRICTLY OCEAN ONLY — 2 active arrow LODs!)
    if (uShowCurrents > 0.5 && elevKm < 0.0) {
      vec4 curr = sampleCurrentsSmooth(eqUv);
      vec2 vel = curr.xy;
      float spd = curr.z;
      float thermal = curr.w;

      vec3 deepSeaTint = mix(vec3(0.03, 0.09, 0.17), vec3(0.05, 0.14, 0.24), clamp(-elevKm / (uMaxReliefKm * 0.45), 0.0, 1.0));
      vec3 currCol = thermal >= 0.0
        ? mix(vec3(0.42, 0.86, 0.82), vec3(0.98, 0.44, 0.20), smoothstep(0.0, 0.85, thermal))
        : mix(vec3(0.42, 0.86, 0.82), vec3(0.18, 0.76, 0.98), smoothstep(0.0, 0.85, -thermal));

      color = mix(color, deepSeaTint, 0.36);

      float vLen = length(vel);
      float ribbon = 0.0;
      if (vLen > 0.02) {
        float stepScale = mix(0.0085, 0.0010, smoothstep(0.005, 0.00015, pixelRad));
        float licSum = snoise(p * 40.0 + vec3(2.1, -1.4, 3.7));
        float licW = 1.0;

        vec2 fwdUv = eqUv;
        vec2 bwdUv = eqUv;
        for (int s = 1; s <= 3; s++) {
          float w = 1.0 - float(s) / 4.0;
          vec4 scF = sampleCurrentsSmooth(fwdUv);
          float slF = length(scF.xy);
          if (slF > 0.015) {
            vec2 sDir = scF.xy / slF;
            float tapLat = (0.5 - fwdUv.y) * PI;
            vec2 sUvDir = vec2(sDir.x / (TWO_PI * max(0.16, cos(tapLat))), -sDir.y / PI);
            fwdUv = vec2(fract(fwdUv.x + sUvDir.x * stepScale), clamp(fwdUv.y + sUvDir.y * stepScale, 0.006, 0.994));
            float lonT = (fwdUv.x - 0.5) * TWO_PI;
            float latT = (0.5 - fwdUv.y) * PI;
            vec3 tapP = vec3(cos(latT) * cos(lonT), sin(latT), cos(latT) * sin(lonT));
            licSum += snoise(tapP * 40.0 + vec3(2.1, -1.4, 3.7)) * w;
            licW += w;
          }
          vec4 scB = sampleCurrentsSmooth(bwdUv);
          float slB = length(scB.xy);
          if (slB > 0.015) {
            vec2 sDir = scB.xy / slB;
            float tapLat = (0.5 - bwdUv.y) * PI;
            vec2 sUvDir = vec2(sDir.x / (TWO_PI * max(0.16, cos(tapLat))), -sDir.y / PI);
            bwdUv = vec2(fract(bwdUv.x - sUvDir.x * stepScale), clamp(bwdUv.y - sUvDir.y * stepScale, 0.006, 0.994));
            float lonT = (bwdUv.x - 0.5) * TWO_PI;
            float latT = (0.5 - bwdUv.y) * PI;
            vec3 tapP = vec3(cos(latT) * cos(lonT), sin(latT), cos(latT) * sin(lonT));
            licSum += snoise(tapP * 40.0 + vec3(2.1, -1.4, 3.7)) * w;
            licW += w;
          }
        }

        float licVal = (licSum / max(0.001, licW)) * 0.5 + 0.5;
        ribbon = smoothstep(0.50, 0.78, licVal) * smoothstep(0.04, 0.34, spd);
      }

      color = mix(color, currCol * 0.55, smoothstep(0.05, 0.65, spd) * 0.24);
      color = mix(color, currCol * 1.05, clamp(ribbon * 0.52, 0.0, 0.58));

      float wCoarse = smoothstep(0.0005, 0.0018, pixelRad);
      float wMed = smoothstep(0.0024, 0.0007, pixelRad) * smoothstep(0.00014, 0.00045, pixelRad);
      float wFine = smoothstep(0.00055, 0.00016, pixelRad);

      float rowsA = pixelRad > 0.00055 ? 28.0 : 82.0;
      float weightA = pixelRad > 0.00055 ? wCoarse : wMed;
      float rowsB = pixelRad > 0.00055 ? 82.0 : 220.0;
      float weightB = pixelRad > 0.00055 ? wMed : wFine;

      if (weightA > 0.02) {
        vec4 arrA = sampleCurrentArrowGrid(eqUv, rowsA, pixelRad, uTime);
        color = mix(color, arrA.rgb, arrA.a * weightA);
      }
      if (weightB > 0.02) {
        vec4 arrB = sampleCurrentArrowGrid(eqUv, rowsB, pixelRad, uTime);
        color = mix(color, arrB.rgb, arrB.a * weightB);
      }
    }

    // Razor-sharp SVG-like anti-aliased cartographic coastline stroke
    float coastDistPx = abs(elevKm) / max(1e-6, gradKmPerPx);
    float strokeHalfW = 1.25;
    vec3 strokeCol = vec3(0.04, 0.09, 0.15);
    float strokeAlpha = 0.55;
    if (uShowAtlas < 0.5) {
      if (uStylePreset == 1) {
        strokeHalfW = 1.15;
        strokeCol = vec3(0.18, 0.36, 0.49);
        strokeAlpha = 0.72;
      } else if (uStylePreset == 2) {
        strokeHalfW = 1.45;
        strokeCol = vec3(0.07, 0.15, 0.28);
        strokeAlpha = 0.85;
      } else if (uStylePreset == 3) {
        strokeHalfW = 1.45;
        strokeCol = vec3(0.11, 0.13, 0.14);
        strokeAlpha = 0.88;
      } else if (uStylePreset == 4) {
        strokeHalfW = 1.65;
        strokeCol = vec3(0.18, 0.12, 0.08);
        strokeAlpha = 0.94;
      } else if (uStylePreset == 5) {
        strokeHalfW = 1.55;
        strokeCol = vec3(0.56, 0.93, 1.00);
        strokeAlpha = 0.94;
      }
    }
    float coastStroke = 1.0 - smoothstep(strokeHalfW * 0.4, strokeHalfW, coastDistPx);
    color = mix(color, strokeCol, coastStroke * strokeAlpha);

    // Analytical Dendritic & Meandering River Water (crisp ~1.15px edge, depth-graded water, zero blurry halo!)
    if (rivData.x > 0.005) {
      float landFade = smoothstep(-0.015, 0.010, elevKm);
      float depthMix = smoothstep(0.0, 0.68, rivData.z);
      float ripple = pixelRad < 0.00018
        ? (snoise(uMicroPhaseB + relWorld * 4096.0 + vec3(2.4, 8.7, -5.1)) * 0.60 +
           snoise(uMicroPhaseC + relWorld * 32768.0 + vec3(-6.2, 3.1, 4.8)) * 0.40) * 0.032
        : 0.0;

      vec3 shallowWater = vec3(0.15, 0.42, 0.52);
      vec3 deepWater = vec3(0.07, 0.25, 0.43);
      if (uShowAtlas < 0.5) {
        if (uStylePreset == 1) {
          shallowWater = vec3(0.42, 0.74, 0.87);
          deepWater = vec3(0.32, 0.65, 0.81);
        } else if (uStylePreset == 2) {
          shallowWater = vec3(0.24, 0.80, 0.96);
          deepWater = vec3(0.13, 0.64, 0.88);
        } else if (uStylePreset == 3) {
          shallowWater = vec3(0.26, 0.45, 0.54);
          deepWater = vec3(0.18, 0.34, 0.44);
        } else if (uStylePreset == 4) {
          shallowWater = vec3(0.50, 0.55, 0.51);
          deepWater = vec3(0.39, 0.45, 0.43);
        } else if (uStylePreset == 5) {
          shallowWater = vec3(0.48, 0.92, 1.00);
          deepWater = vec3(0.34, 0.82, 0.98);
        }
      }

      vec3 riverCol = clamp(mix(shallowWater, deepWater, depthMix) + ripple, 0.0, 1.0);
      // Crisp hairline wet-edge contrast right on the 1px waterline (never a wide blur!)
      float wetEdge = smoothstep(0.18, 0.0, rivData.z) * rivData.x * smoothstep(0.00035, 0.00004, pixelRad);
      riverCol = mix(riverCol, riverCol * 0.74, wetEdge * 0.38);
      color = mix(color, riverCol, rivData.x * landFade);
    }

    // Dynamic Multi-Scale Vector-Sharp Topographic Contour Lines
    if (uShowContours > 0.5 && elevKm > 0.0) {
      float intervalKm = 1.0;
      if (viewSpanKm < 0.8) intervalKm = 0.002;
      else if (viewSpanKm < 2.5) intervalKm = 0.005;
      else if (viewSpanKm < 8.0) intervalKm = 0.01;
      else if (viewSpanKm < 25.0) intervalKm = 0.025;
      else if (viewSpanKm < 80.0) intervalKm = 0.05;
      else if (viewSpanKm < 280.0) intervalKm = 0.1;
      else if (viewSpanKm < 900.0) intervalKm = 0.25;
      else if (viewSpanKm < 2800.0) intervalKm = 0.5;

      float distToLine = abs(fract(elevKm / intervalKm + 0.5) - 0.5);
      float minorLine = 1.0 - smoothstep(0.35, 1.15, (distToLine * intervalKm) / max(1e-6, gradKmPerPx));
      float idxDist = abs(fract(elevKm / (intervalKm * 5.0) + 0.5) - 0.5);
      float majorLine = 1.0 - smoothstep(0.55, 1.45, (idxDist * intervalKm * 5.0) / max(1e-6, gradKmPerPx));

      vec3 contourCol = uStylePreset == 5
        ? vec3(0.62, 0.94, 1.0)
        : (uStylePreset == 4 ? vec3(0.26, 0.18, 0.11) : vec3(0.07, 0.10, 0.13));
      color = mix(color, contourCol, minorLine * 0.24 + majorLine * 0.30);
    }

    // Plate boundary fault lines
    if (uShowPlates > 0.5 || uShowPlatesTint > 0.5) {
      float bMask = sampleBoundarySmooth(eqUv);
      if (bMask > 0.12) {
        vec3 bCol = stress >= 0.0 ? vec3(0.98, 0.42, 0.24) : vec3(0.22, 0.85, 0.96);
        color = mix(color, bCol, smoothstep(0.18, 0.72, bMask) * (uShowPlates > 0.5 ? 0.80 : 0.45));
      }
    }

    // Mantle Plume Hotspot Pins
    if (uShowHotspots > 0.5 && uHotspotCount > 0) {
      float markerR = pixelRad * 6.5;
      for (int i = 0; i < 12; i++) {
        if (i >= uHotspotCount) break;
        float hd = length(relLocal - uHotspotRel[i]);
        if (hd < markerR * 1.6) {
          float ring = 1.0 - smoothstep(pixelRad * 0.7, pixelRad * 1.6, abs(hd - markerR));
          float core = 1.0 - smoothstep(pixelRad * 1.8, pixelRad * 2.8, hd);
          color = mix(color, vec3(0.98, 0.56, 0.18), max(ring * 0.92, core * 0.90));
        }
      }
    }

    // Analytic Adaptive Lat/Lon Graticule Grid
    if (uShowGraticule > 0.5) {
      float viewDeg = (pixelRad * uResolution.y) * (180.0 / PI);
      float gridStepDeg = 15.0;
      if (viewDeg < 0.04) gridStepDeg = 0.005;
      else if (viewDeg < 0.12) gridStepDeg = 0.01;
      else if (viewDeg < 0.45) gridStepDeg = 0.05;
      else if (viewDeg < 1.8) gridStepDeg = 0.25;
      else if (viewDeg < 6.0) gridStepDeg = 1.0;
      else if (viewDeg < 25.0) gridStepDeg = 5.0;

      float latDeg = latRad * (180.0 / PI);
      float lonDeg = lonRad * (180.0 / PI);
      float degPerPx = pixelRad * (180.0 / PI);

      float gLat = abs(fract(latDeg / gridStepDeg + 0.5) - 0.5);
      float gLon = abs(fract(lonDeg / gridStepDeg + 0.5) - 0.5);
      float wLat = clamp((degPerPx / gridStepDeg) * 1.25, 0.002, 0.25);
      float wLon = clamp((degPerPx / max(0.12, cosLat) / gridStepDeg) * 1.25, 0.002, 0.25);

      float lineLat = 1.0 - smoothstep(0.0, wLat, gLat);
      float lineLon = 1.0 - smoothstep(0.0, wLon, gLon);
      float eqLine = 1.0 - smoothstep(0.0, degPerPx * 1.5, abs(latDeg));

      vec3 gridCol = uStylePreset == 4 ? vec3(0.28, 0.19, 0.12) : vec3(0.84, 0.92, 1.0);
      color = mix(color, gridCol, max(lineLat, lineLon) * 0.22 + eqLine * 0.18);
    }

    // Subtle spherical atmospheric rim lighting (Globe mode only)
    if (uProjectionMode == 0) {
      float fresnel = pow(max(0.0, 1.0 - limbNdotV), 3.2);
      float altFade = smoothstep(0.02, 0.25, uAltNorm);
      if (uStylePreset == 1) {
        color *= mix(1.0, 0.92 + 0.08 * pow(max(0.0, limbNdotV), 0.4), altFade);
        color = mix(color, vec3(0.55, 0.80, 0.92), fresnel * 0.18 * altFade);
      } else if (uStylePreset == 4) {
        color *= mix(1.0, 0.76 + 0.26 * pow(max(0.0, limbNdotV), 0.5), altFade);
        color = mix(color, vec3(0.56, 0.44, 0.28), fresnel * 0.34 * altFade);
      } else if (uStylePreset == 5) {
        color = mix(color, vec3(0.36, 0.84, 1.0), fresnel * 0.44 * altFade);
      } else {
        color *= mix(1.0, 0.84 + 0.18 * pow(max(0.0, limbNdotV), 0.45), altFade);
        vec3 rimCol = uStylePreset == 2 ? vec3(0.42, 0.84, 1.0) : vec3(0.32, 0.68, 0.94);
        color = mix(color, rimCol, fresnel * 0.38 * altFade);
      }
    }

    // Live Geodesic Brush Ring Cursor
    if (uCursorActive > 0.5 && uBrushToolCode > 0) {
      float cd = length(relLocal - uCursorRel);
      float ringW = pixelRad * 1.75;
      float outerRing = 1.0 - smoothstep(ringW * 0.35, ringW, abs(cd - uBrushRadiusRad));
      float centerDot = 1.0 - smoothstep(pixelRad * 1.2, pixelRad * 2.4, cd);
      vec3 ringCol = (uBrushToolCode == 2 || uBrushToolCode == 5)
        ? vec3(0.96, 0.46, 0.34)
        : vec3(0.22, 0.86, 0.96);
      color = mix(color, ringCol, outerRing * 0.95 + centerDot * 0.90);
      if (cd < uBrushRadiusRad) {
        color = mix(color, ringCol, 0.06);
      }
    }

    fragColor = vec4(color, 1.0);
  }
`;

// =============================================================================
// PASS 3 (ON-DEMAND OVERLAY): HABITABILITY LAYER + ZOOMED-IN URBAN FOOTPRINTS
// Ultra-light (~150 lines, 3 samplers, zero noise/rivers/trees) so Pass 2 stays
// well within ANGLE/D3D11 shader compilation limits on every GPU!
// =============================================================================
export const PLANET_CIV_OVERLAY_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  in vec2 vUv;
  layout(location = 0) out vec4 fragColor;

  uniform vec2 uResolution;
  uniform float uAspect;
  uniform float uTanHalfFov;

  uniform vec3 uBasisEast;
  uniform vec3 uBasisNorth;
  uniform vec3 uBasisUp;
  uniform float uAltNorm;
  uniform int uProjectionMode;
  uniform float uFocusLat;
  uniform float uFocusLon;
  uniform float uFlatZoomRad;

  uniform float uRadiusKm;
  uniform float uMaxReliefKm;
  uniform float uAxialTiltDeg;
  uniform float uSolarFlux;
  uniform float uGreenhouse;
  uniform float uMoisture;

  uniform int uStylePreset;
  uniform float uShowAtlas;

  uniform sampler2D uElevTex;
  uniform sampler2D uHabitabilityTex;
  uniform vec2 uHabitabilitySize;
  uniform float uShowHabitability;

  uniform sampler2D uCitiesTex;
  uniform int uCityCount;
  uniform float uShowCities;

  const float PI = 3.14159265358979323846;
  const float TWO_PI = 6.28318530717958647692;

  vec2 unitToEquirectUv(vec3 p) {
    float lon = atan(p.z, p.x);
    float lat = asin(clamp(p.y, -1.0, 1.0));
    return vec2(fract(lon / TWO_PI + 0.5), clamp(0.5 - lat / PI, 0.0005, 0.9995));
  }

  vec4 sampleHabitabilitySmooth(vec2 uv) {
    vec2 tc = uv * uHabitabilitySize - 0.5;
    vec2 i0f = floor(tc);
    vec2 f = tc - i0f;
    vec2 u = f * f * (3.0 - 2.0 * f);
    int w = max(1, int(uHabitabilitySize.x));
    int h = max(1, int(uHabitabilitySize.y));
    int ix0 = int(i0f.x);
    int iy0 = int(i0f.y);
    int x0 = ((ix0 % w) + w) % w;
    int x1 = (((ix0 + 1) % w) + w) % w;
    int y0 = clamp(iy0, 0, h - 1);
    int y1 = clamp(iy0 + 1, 0, h - 1);

    vec4 h00 = texelFetch(uHabitabilityTex, ivec2(x0, y0), 0);
    vec4 h10 = texelFetch(uHabitabilityTex, ivec2(x1, y0), 0);
    vec4 h01 = texelFetch(uHabitabilityTex, ivec2(x0, y1), 0);
    vec4 h11 = texelFetch(uHabitabilityTex, ivec2(x1, y1), 0);
    return mix(mix(h00, h10, u.x), mix(h01, h11, u.x), u.y);
  }

  vec3 habitabilityColor(float hab, float harbor) {
    vec3 c0 = vec3(0.09, 0.12, 0.17);
    vec3 c1 = vec3(0.49, 0.39, 0.25);
    vec3 c2 = vec3(0.32, 0.56, 0.34);
    vec3 c3 = vec3(0.11, 0.78, 0.62);
    vec3 col = mix(c0, c1, smoothstep(0.02, 0.28, hab));
    col = mix(col, c2, smoothstep(0.28, 0.58, hab));
    col = mix(col, c3, smoothstep(0.58, 0.90, hab));
    float harborGlow = smoothstep(0.52, 0.90, harbor) * smoothstep(0.25, 0.60, hab);
    col = mix(col, vec3(0.22, 0.92, 0.96), harborGlow * 0.35);
    return col;
  }

  vec4 evaluateProceduralCityFootprint(
    vec3 p,
    vec3 relWorld,
    float elevKm,
    float physicalSlope,
    float tempC,
    float precipMm,
    float pixelRad,
    float viewSpanKm,
    float diff
  ) {
    if (uShowCities < 0.5 || uCityCount <= 0 || uShowAtlas > 0.5 || viewSpanKm > 820.0 || uStylePreset == 5) {
      return vec4(0.0);
    }

    int bestIdx = -1;
    float bestNormD = 2.65;
    vec4 bestRow0 = vec4(0.0);

    for (int i = 0; i < 32; i++) {
      if (i >= uCityCount) break;
      vec4 row0 = texelFetch(uCitiesTex, ivec2(i, 0), 0);
      float uRadCheck = max(0.00004, row0.w);
      float nd = length(relWorld - row0.xyz) / uRadCheck;
      if (nd < bestNormD) {
        bestNormD = nd;
        bestIdx = i;
        bestRow0 = row0;
      }
    }

    if (bestIdx < 0) return vec4(0.0);

    vec3 cRel = bestRow0.xyz;
    float uRad = max(0.00004, bestRow0.w);
    vec4 row1 = texelFetch(uCitiesTex, ivec2(bestIdx, 1), 0);
    vec4 row2 = texelFetch(uCitiesTex, ivec2(bestIdx, 2), 0);

    float isPort = row1.w;
    float tierCode = row2.x;
    float seedAng = row2.y;
    float eraCode = row2.z;
    float densFac = row2.w;

    vec3 dW = relWorld - cRel;
    vec3 upRef = abs(p.y) < 0.92 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 tE = normalize(cross(upRef, p));
    vec3 tN = cross(p, tE);

    vec2 rawUv = vec2(dot(dW, tE), dot(dW, tN)) / uRad;
    float ca = cos(seedAng);
    float sa = sin(seedAng);
    vec2 uvC = vec2(rawUv.x * ca - rawUv.y * sa, rawUv.x * sa + rawUv.y * ca);
    float rRaw = length(uvC);
    float ang = atan(uvC.y, uvC.x);

    float lobe =
      1.0
      + 0.16 * sin(ang * 3.0 + seedAng * 2.1)
      + 0.10 * cos(ang * 5.0 - seedAng * 1.4)
      + 0.06 * sin(ang * 7.0 + seedAng * 3.7);
    float rEff = rRaw / max(0.55, lobe);

    float bestAlpha = 0.0;
    vec3 bestCol = vec3(0.0);

    // 1. Coastal Port Piers & Breakwaters
    if (isPort > 0.5 && elevKm <= 0.015 && elevKm > -0.22) {
      vec3 dH = relWorld - row1.xyz;
      float distH = length(dH);
      float harborRad = max(uRad * 0.45, 0.00018);
      if (distH < harborRad * 1.35) {
        vec3 toWater = row1.xyz - cRel;
        vec3 pierRaw = toWater - p * dot(toWater, p);
        float pierLen = length(pierRaw);
        vec3 pierE = pierLen > 1e-6 ? pierRaw / pierLen : tE;
        vec3 pierN = cross(p, pierE);
        vec2 hUv = vec2(dot(dH, pierE), dot(dH, pierN)) / harborRad;
        float pierZoom = smoothstep(180.0, 14.0, viewSpanKm);
        float dockZone = (1.0 - smoothstep(0.55, 1.05, length(hUv))) * pierZoom;
        float finger = smoothstep(0.32, 0.16, abs(fract(hUv.y * 4.5 + 0.5) - 0.5))
          * smoothstep(0.68, 0.52, abs(hUv.x))
          * smoothstep(-0.35, -0.05, hUv.x);
        float quayWall = smoothstep(0.14, 0.04, abs(hUv.x + 0.08)) * smoothstep(0.85, 0.65, abs(hUv.y));
        float pierMask = max(finger * 0.85, quayWall) * dockZone;
        if (pierMask > 0.02) {
          vec3 stoneQuay = eraCode < 1.5 ? vec3(0.54, 0.49, 0.41) : vec3(0.50, 0.53, 0.56);
          bestAlpha = pierMask * 0.92;
          bestCol = stoneQuay * (0.76 + 0.28 * diff);
        }
      }
    }

    if (elevKm < 0.002) return vec4(bestCol, bestAlpha);

    float slopeOk = 1.0 - smoothstep(0.055, 0.125, physicalSlope);
    if (slopeOk < 0.01) return vec4(bestCol, bestAlpha);

    // 2. Patchwork Rural Farmland & Pasture Belt
    float arableGate =
      smoothstep(1.5, 6.5, tempC) *
      smoothstep(220.0, 560.0, precipMm) *
      (1.0 - smoothstep(0.032, 0.072, physicalSlope));
    float farmRing =
      smoothstep(0.76, 1.04, rEff) *
      (1.0 - smoothstep(1.55, 2.25, rEff)) *
      arableGate *
      smoothstep(340.0, 28.0, viewSpanKm);

    if (farmRing > 0.015) {
      vec2 fGrid = uvC * (4.2 + tierCode * 0.8);
      vec2 fCell = floor(fGrid);
      vec2 fFrac = fract(fGrid);
      float fHash = fract(sin(dot(fCell + vec2(seedAng * 17.0, -seedAng * 11.0), vec2(127.1, 311.7))) * 43758.5453);
      float hedge = smoothstep(0.03, 0.08, min(min(fFrac.x, 1.0 - fFrac.x), min(fFrac.y, 1.0 - fFrac.y)));
      vec3 cropA = vec3(0.46, 0.52, 0.27);
      vec3 cropB = vec3(0.62, 0.55, 0.32);
      vec3 cropC = vec3(0.41, 0.36, 0.25);
      vec3 fCol = fHash < 0.42 ? cropA : (fHash < 0.78 ? cropB : cropC);
      fCol = mix(vec3(0.20, 0.28, 0.16), fCol, hedge);
      if (uStylePreset == 4) fCol = mix(fCol, vec3(0.66, 0.59, 0.42), 0.55);
      float fAlpha = farmRing * 0.78;
      if (fAlpha > bestAlpha) {
        bestAlpha = fAlpha;
        bestCol = fCol * (0.76 + 0.28 * diff);
      }
    }

    // 3. Built-Up Urban Footprint, Radial Arterials, Street Blocks & Era Roofs
    float urbanEnv = (1.0 - smoothstep(0.58, 1.05, rEff)) * slopeOk;
    if (urbanEnv <= 0.01) return vec4(bestCol, bestAlpha);

    float coreDensity = 1.0 - smoothstep(0.0, 0.62, rEff);
    float blockScale = mix(6.5, 16.0, clamp((tierCode - 1.0) / 4.0, 0.0, 1.0));
    vec2 gridWarp = eraCode < 1.5
      ? vec2(sin(uvC.y * 5.2 + seedAng) * 0.14, cos(uvC.x * 5.2 - seedAng) * 0.14)
      : vec2(0.0);
    vec2 sCoord = (uvC + gridWarp) * blockScale;
    vec2 sCell = floor(sCoord);
    vec2 sFrac = fract(sCoord);
    float bHash = fract(sin(dot(sCell + vec2(seedAng * 23.0, seedAng * 7.0), vec2(127.1, 311.7))) * 43758.5453);

    float pxInBlocks = (pixelRad / uRad) * blockScale;
    float streetAA = clamp(pxInBlocks * 1.15, 0.02, 0.28);
    float streetW = mix(0.11, 0.16, clamp(eraCode / 3.0, 0.0, 1.0));
    float dStreet = min(min(sFrac.x, 1.0 - sFrac.x), min(sFrac.y, 1.0 - sFrac.y));
    float blockFill = smoothstep(streetW - streetAA, streetW + streetAA, dStreet);

    float spokeAngle = abs(fract((ang / TWO_PI) * (4.0 + floor(tierCode)) + 0.5) - 0.5);
    float spokeRoad = 1.0 - smoothstep(0.015, 0.045, spokeAngle * max(0.25, rRaw));
    float ringRoad = 1.0 - smoothstep(0.012, 0.045, abs(rEff - 0.52));

    float detailFade = smoothstep(240.0, 14.0, viewSpanKm);
    float roofFade = smoothstep(32.0, 3.0, viewSpanKm);
    vec2 rFrac = fract(sCoord * 2.0);
    float roofLot = smoothstep(0.08, 0.18, min(min(rFrac.x, 1.0 - rFrac.x), min(rFrac.y, 1.0 - rFrac.y)));
    float buildMask = blockFill * (1.0 - max(spokeRoad * 0.85, ringRoad * 0.65));

    vec3 roadCol = vec3(0.46, 0.42, 0.35);
    vec3 roofA = vec3(0.68, 0.43, 0.31);
    vec3 roofB = vec3(0.64, 0.58, 0.47);
    vec3 coreCol = vec3(0.74, 0.54, 0.38);

    if (eraCode > 0.5 && eraCode < 1.5) {
      roadCol = vec3(0.40, 0.39, 0.36);
      roofA = vec3(0.62, 0.37, 0.28);
      roofB = vec3(0.50, 0.48, 0.45);
      coreCol = vec3(0.66, 0.48, 0.36);
    } else if (eraCode >= 1.5 && eraCode < 2.5) {
      roadCol = vec3(0.30, 0.31, 0.33);
      roofA = vec3(0.52, 0.36, 0.31);
      roofB = vec3(0.42, 0.44, 0.47);
      coreCol = vec3(0.49, 0.44, 0.42);
    } else if (eraCode >= 2.5) {
      roadCol = vec3(0.24, 0.26, 0.29);
      roofA = vec3(0.56, 0.58, 0.60);
      roofB = vec3(0.45, 0.47, 0.50);
      coreCol = vec3(0.66, 0.69, 0.72);
    }

    float occupancy = smoothstep(0.18, 0.85, coreDensity * 0.75 + (1.0 - bHash) * 0.48 + densFac * 0.25);
    vec3 roofCol = mix(roofA, roofB, bHash);
    roofCol = mix(roofCol, coreCol, coreDensity * 0.55);
    roofCol *= mix(1.0, 0.82 + 0.28 * roofLot, roofFade);

    vec3 macroUrban = mix(roofA, coreCol, coreDensity * 0.6);
    vec3 detailedUrban = mix(roadCol, roofCol, buildMask * occupancy);
    vec3 cityCol = mix(macroUrban, detailedUrban, detailFade);

    if (uStylePreset == 1) {
      cityCol = mix(vec3(0.76, 0.72, 0.66), vec3(0.56, 0.54, 0.52), detailFade * (1.0 - buildMask));
    } else if (uStylePreset == 4) {
      cityCol = mix(vec3(0.64, 0.52, 0.39), vec3(0.38, 0.29, 0.20), detailFade * (1.0 - buildMask));
    }

    cityCol *= 0.74 + 0.32 * diff;
    float zoomAppear = smoothstep(780.0, 90.0, viewSpanKm);
    float finalAlpha = urbanEnv * zoomAppear * mix(0.62, 0.96, detailFade);

    if (finalAlpha > bestAlpha) {
      bestAlpha = finalAlpha;
      bestCol = cityCol;
    }

    return vec4(bestCol, bestAlpha);
  }

  void main() {
    vec2 ndc = vUv * 2.0 - 1.0;

    ivec2 elevMax = textureSize(uElevTex, 0) - ivec2(1);
    ivec2 elevPx = clamp(ivec2(gl_FragCoord.xy), ivec2(0), elevMax);
    vec4 cData = texelFetch(uElevTex, elevPx, 0);
    if (cData.r < -500.0) discard;

    vec3 p = vec3(0.0);
    vec3 relWorld = vec3(0.0);
    vec2 eqUv = vec2(0.0);
    float pixelRad = 0.002;
    float limbNdotV = 1.0;

    if (uProjectionMode == 0) {
      float h = max(1e-6, uAltNorm);
      vec3 D = normalize(vec3(ndc.x * uAspect * uTanHalfFov, ndc.y * uTanHalfFov, -1.0));
      float b = -D.z * (1.0 + h);
      float c = h * (2.0 + h);
      float disc = b * b - c;
      if (disc < 0.0) discard;

      float t = c / (b + sqrt(disc));
      vec3 relLocal = vec3(t * D.x, t * D.y, h + t * D.z);
      relWorld = uBasisEast * relLocal.x + uBasisNorth * relLocal.y + uBasisUp * relLocal.z;
      p = normalize(uBasisUp + relWorld);
      eqUv = unitToEquirectUv(p);
      pixelRad = (t * 2.0 * uTanHalfFov) / max(1.0, uResolution.y);
      limbNdotV = max(0.0, dot(normalize(vec3(relLocal.x, relLocal.y, 1.0 + relLocal.z)), -D));
    } else {
      float dLon = ndc.x * uAspect * uFlatZoomRad;
      float dLat = ndc.y * uFlatZoomRad;
      float lat = uFocusLat + dLat;
      if (abs(lat) > PI * 0.5) discard;

      float lon = uFocusLon + dLon;
      float cosLat = cos(lat);
      p = vec3(cosLat * cos(lon), sin(lat), cosLat * sin(lon));
      eqUv = vec2(fract(lon / TWO_PI + 0.5), 0.5 - lat / PI);

      float cosF = cos(uFocusLat);
      float sinF = sin(uFocusLat);
      float oneMinusCosDLon = 2.0 * sin(dLon * 0.5) * sin(dLon * 0.5);
      float oneMinusCosDLat = 2.0 * sin(dLat * 0.5) * sin(dLat * 0.5);
      vec3 relLocal = vec3(
        cosLat * sin(dLon),
        sin(dLat) + sinF * cosLat * oneMinusCosDLon,
        -oneMinusCosDLat - cosF * cosLat * oneMinusCosDLon
      );
      relWorld = uBasisEast * relLocal.x + uBasisNorth * relLocal.y + uBasisUp * relLocal.z;
      pixelRad = (2.0 * uFlatZoomRad) / max(1.0, uResolution.y);
    }

    float elevNorm = cData.r;
    float precipNorm = cData.a;
    float elevKm = elevNorm * uMaxReliefKm;

    float eR = texelFetch(uElevTex, min(elevPx + ivec2(1, 0), elevMax), 0).r;
    float eL = texelFetch(uElevTex, max(elevPx - ivec2(1, 0), ivec2(0)), 0).r;
    float eU = texelFetch(uElevTex, min(elevPx + ivec2(0, 1), elevMax), 0).r;
    float eD = texelFetch(uElevTex, max(elevPx - ivec2(0, 1), ivec2(0)), 0).r;

    float deX = (eR > -500.0 && eL > -500.0) ? ((eR - eL) * 0.5)
              : ((eR > -500.0) ? (eR - elevNorm) : ((eL > -500.0) ? (elevNorm - eL) : 0.0));
    float deY = (eU > -500.0 && eD > -500.0) ? ((eU - eD) * 0.5)
              : ((eU > -500.0) ? (eU - elevNorm) : ((eD > -500.0) ? (elevNorm - eD) : 0.0));

    float stepRad = (uProjectionMode == 0) ? (pixelRad / max(0.18, limbNdotV)) : pixelRad;
    float dEdx = deX / max(1e-6, stepRad);
    float dEdy = deY / max(1e-6, stepRad);
    float gradNorm = length(vec2(dEdx, dEdy));
    float physicalSlope = gradNorm * uMaxReliefKm / max(100.0, uRadiusKm);

    float mountainReliefBoost = 1.0 + 0.52 * smoothstep(0.10, 0.34, elevNorm);
    float reliefExag = mix(0.017, 0.0046, smoothstep(0.004, 0.000015, pixelRad)) * mountainReliefBoost;
    float oceanReliefDamp = elevKm < 0.0 ? mix(0.08, 0.30, smoothstep(0.0, 0.45, -elevKm)) : 1.0;
    vec3 surfN = normalize(vec3(-dEdx * reliefExag * oceanReliefDamp, -dEdy * reliefExag * oceanReliefDamp, 1.0));
    vec3 lightDir = normalize(vec3(-0.58, 0.66, 0.48));
    float diff = max(0.0, dot(surfN, lightDir));
    float viewSpanKm = pixelRad * uRadiusKm * uResolution.y;

    float latRad = asin(clamp(p.y, -1.0, 1.0));
    float cosLat = cos(latRad);
    float tiltFactor = 1.0 + (uAxialTiltDeg - 23.4) * 0.004;
    float tempC = -26.0
      + 57.0 * pow(max(0.0, cosLat), 0.78 * tiltFactor) * uSolarFlux
      + (uGreenhouse - 1.0) * 18.0
      - max(0.0, elevKm) * 6.4;
    float precipMm = clamp(precipNorm * 2650.0 * uMoisture, 20.0, 4200.0);

    vec4 outOverlay = evaluateProceduralCityFootprint(
      p,
      relWorld,
      elevKm,
      physicalSlope,
      tempC,
      precipMm,
      pixelRad,
      viewSpanKm,
      diff
    );

    if (uShowHabitability > 0.5 && elevKm >= 0.0) {
      vec4 habSample = sampleHabitabilitySmooth(eqUv);
      vec3 habCol = habitabilityColor(habSample.r, habSample.g) * (0.78 + 0.28 * diff);
      float habA = 0.74;
      float combA = habA + outOverlay.a * (1.0 - habA);
      vec3 combCol = (habCol * habA + outOverlay.rgb * outOverlay.a * (1.0 - habA)) / max(0.0001, combA);
      outOverlay = vec4(combCol, combA);
    }

    if (outOverlay.a < 0.004) discard;
    fragColor = outOverlay;
  }
`;

