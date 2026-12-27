// Phase 4.16F: jot OS Hardware-Accelerated WebGL2 GPU Rendering Engine
// - Universal Multi-Pass HDR Post-FX Compositor (Bright-pass + Dual-pass Separable Gaussian Bloom + ACES Filmic)
// - Native HiDPI 3D WebGL2 Lit Mesh & Volumetric Atmosphere Renderer for Starfighter HD (magic 41602)
// - Native HiDPI 2.5D Glossy Beveled PBR/SDF Arcade Renderer + Particle/Shockwave FX for Breakout (magic 41401)
// Zero CDN, zero external shaders/textures, strict CSP compliant, graceful Canvas 2D fallback.
'use strict';

(() => {
  // ---- Minimal Mat4 Math (column-major Float32Array, zero GC) -------------------------------------------------
  function mat4Perspective(out, fovy, aspect, near, far) {
    const f = 1.0 / Math.tan(fovy * 0.5), nf = 1 / (near - far);
    out[0] = f / aspect; out[1] = 0; out[2] = 0; out[3] = 0;
    out[4] = 0; out[5] = f; out[6] = 0; out[7] = 0;
    out[8] = 0; out[9] = 0; out[10] = (far + near) * nf; out[11] = -1;
    out[12] = 0; out[13] = 0; out[14] = (2 * far * near) * nf; out[15] = 0;
    return out;
  }

  function mat4TRS(out, tx, ty, tz, rx, ry, rz, sx, sy, sz) {
    const cx = Math.cos(rx), sxr = Math.sin(rx);
    const cy = Math.cos(ry), syr = Math.sin(ry);
    const cz = Math.cos(rz), szr = Math.sin(rz);
    // R = Rz * Ry * Rx
    const m00 = cz * cy, m01 = cz * syr * sxr - szr * cx, m02 = cz * syr * cx + szr * sxr;
    const m10 = szr * cy, m11 = szr * syr * sxr + cz * cx, m12 = szr * syr * cx - cz * sxr;
    const m20 = -syr, m21 = cy * sxr, m22 = cy * cx;
    out[0] = m00 * sx; out[1] = m10 * sx; out[2] = m20 * sx; out[3] = 0;
    out[4] = m01 * sy; out[5] = m11 * sy; out[6] = m21 * sy; out[7] = 0;
    out[8] = m02 * sz; out[9] = m12 * sz; out[10] = m22 * sz; out[11] = 0;
    out[12] = tx; out[13] = ty; out[14] = tz; out[15] = 1;
    return out;
  }

  // ---- Procedural 3D Mesh Builder (pos.xyz, normal.xyz, color.rgb, emissive) ----------------------------------
  function createMeshBuilder() {
    const verts = []; // stride 10 floats: x,y,z, nx,ny,nz, r,g,b, em
    const pushTri = (a, b, c, col, em = 0) => {
      const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
      const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
      let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      const len = Math.hypot(nx, ny, nz) || 1;
      nx /= len; ny /= len; nz /= len;
      for (const p of [a, b, c]) verts.push(p[0], p[1], p[2], nx, ny, nz, col[0], col[1], col[2], em);
    };
    const pushQuad = (a, b, c, d, col, em = 0) => { pushTri(a, b, c, col, em); pushTri(a, c, d, col, em); };
    const pushBox = (cx, cy, cz, hx, hy, hz, col, em = 0) => {
      const p000 = [cx - hx, cy - hy, cz - hz], p100 = [cx + hx, cy - hy, cz - hz];
      const p010 = [cx - hx, cy + hy, cz - hz], p110 = [cx + hx, cy + hy, cz - hz];
      const p001 = [cx - hx, cy - hy, cz + hz], p101 = [cx + hx, cy - hy, cz + hz];
      const p011 = [cx - hx, cy + hy, cz + hz], p111 = [cx + hx, cy + hy, cz + hz];
      pushQuad(p001, p101, p111, p011, col, em); // +Z
      pushQuad(p100, p000, p010, p110, col, em); // -Z
      pushQuad(p011, p111, p110, p010, col, em); // +Y
      pushQuad(p000, p100, p101, p001, col, em); // -Y
      pushQuad(p101, p100, p110, p111, col, em); // +X
      pushQuad(p000, p001, p011, p010, col, em); // -X
    };
    const pushCone = (cx, cy, cz, r, lenZ, segs, col, em = 0) => {
      const tip = [cx, cy, cz + lenZ];
      for (let i = 0; i < segs; i++) {
        const a0 = (i / segs) * Math.PI * 2, a1 = ((i + 1) / segs) * Math.PI * 2;
        const p0 = [cx + Math.cos(a0) * r, cy + Math.sin(a0) * r, cz];
        const p1 = [cx + Math.cos(a1) * r, cy + Math.sin(a1) * r, cz];
        pushTri(p0, p1, tip, col, em);
      }
    };
    const pushOcta = (cx, cy, cz, rx, ry, rz, col, em = 0) => {
      const t = [cx, cy + ry, cz], b = [cx, cy - ry, cz];
      const ring = [[cx + rx, cy, cz], [cx, cy, cz + rz], [cx - rx, cy, cz], [cx, cy, cz - rz]];
      for (let i = 0; i < 4; i++) {
        const n = (i + 1) & 3;
        pushTri(ring[i], ring[n], t, col, em);
        pushTri(ring[n], ring[i], b, col, em);
      }
    };
    return { pushTri, pushQuad, pushBox, pushCone, pushOcta, build: () => new Float32Array(verts) };
  }

  function buildPlayerShipMesh() {
    const m = createMeshBuilder();
    const hullHi = [0.84, 0.90, 0.98], hullMid = [0.46, 0.56, 0.72], hullDark = [0.22, 0.28, 0.39];
    const accent = [0.96, 0.65, 0.25], canopy = [0.22, 0.92, 0.98], glow = [0.35, 0.95, 1.0];
    // Nose cone pointing -Z (away from camera into space)
    const nose = [0, 0.02, -1.65];
    const mTL = [-0.26, 0.22, -0.35], mTR = [0.26, 0.22, -0.35];
    const mBL = [-0.30, -0.14, -0.35], mBR = [0.30, -0.14, -0.35];
    m.pushTri(nose, mTL, mTR, hullHi, 0.05);
    m.pushTri(nose, mTR, mBR, hullMid, 0);
    m.pushTri(nose, mBR, mBL, hullDark, 0);
    m.pushTri(nose, mBL, mTL, hullMid, 0);
    // Mid fuselage
    const rTL = [-0.34, 0.24, 0.78], rTR = [0.34, 0.24, 0.78];
    const rBL = [-0.38, -0.16, 0.78], rBR = [0.38, -0.16, 0.78];
    m.pushQuad(mTL, rTL, rTR, mTR, hullHi, 0.04);
    m.pushQuad(mTR, rTR, rBR, mBR, hullMid, 0);
    m.pushQuad(mBL, mBR, rBR, rBL, hullDark, 0);
    m.pushQuad(mTL, mBL, rBL, rTL, hullMid, 0);
    m.pushQuad(rTL, rBL, rBR, rTR, hullDark, 0);
    // Glowing Glass Cockpit Canopy
    const cF = [0, 0.24, -0.82], cTop = [0, 0.44, -0.08], cBack = [0, 0.28, 0.42];
    const cL = [-0.20, 0.23, -0.12], cR = [0.20, 0.23, -0.12];
    m.pushTri(cF, cL, cTop, canopy, 0.65);
    m.pushTri(cF, cTop, cR, canopy, 0.65);
    m.pushTri(cTop, cL, cBack, canopy, 0.55);
    m.pushTri(cTop, cBack, cR, canopy, 0.55);
    // Swept Delta Wings (Left & Right) + Wingtip Laser Cannons + Amber Stripes
    for (const s of [-1, 1]) {
      const rootF = [s * 0.28, 0.02, -0.45], rootB = [s * 0.36, 0.02, 0.74];
      const tipF = [s * 1.62, -0.10, 0.52], tipB = [s * 1.48, -0.10, 0.88];
      const rootFB = [s * 0.28, -0.06, -0.45], rootBB = [s * 0.36, -0.06, 0.74];
      if (s > 0) {
        m.pushQuad(rootF, rootB, tipB, tipF, hullMid, 0.05);
        m.pushQuad(rootFB, tipF, tipB, rootBB, hullDark, 0);
      } else {
        m.pushQuad(rootF, tipF, tipB, rootB, hullMid, 0.05);
        m.pushQuad(rootFB, rootBB, tipB, tipF, hullDark, 0);
      }
      // Accent wing stripe
      m.pushBox(s * 0.92, 0.01, 0.42, 0.28, 0.035, 0.14, accent, 0.45);
      // Wingtip cannon pods
      m.pushBox(s * 1.56, -0.08, 0.50, 0.06, 0.06, 0.44, glow, 0.85);
      // Angled twin tail stabilizers
      const fB0 = [s * 0.32, 0.20, 0.18], fB1 = [s * 0.34, 0.20, 0.78];
      const fT0 = [s * 0.54, 0.68, 0.52], fT1 = [s * 0.56, 0.68, 0.84];
      if (s > 0) { m.pushQuad(fB0, fB1, fT1, fT0, accent, 0.25); m.pushQuad(fB0, fT0, fT1, fB1, hullMid, 0.1); }
      else { m.pushQuad(fB0, fT0, fT1, fB1, accent, 0.25); m.pushQuad(fB0, fB1, fT1, fT0, hullMid, 0.1); }
      // Twin Engine Nacelles
      m.pushBox(s * 0.24, 0.02, 0.82, 0.13, 0.12, 0.16, hullDark, 0);
      m.pushBox(s * 0.24, 0.02, 0.95, 0.09, 0.08, 0.05, glow, 1.8);
    }
    return m.build();
  }

  function buildFlameMesh() {
    const m = createMeshBuilder();
    m.pushCone(-0.24, 0.02, 0.96, 0.10, 0.85, 8, [0.35, 0.92, 1.0], 2.2);
    m.pushCone(0.24, 0.02, 0.96, 0.10, 0.85, 8, [0.35, 0.92, 1.0], 2.2);
    m.pushCone(-0.24, 0.02, 0.96, 0.05, 0.52, 6, [1.0, 0.96, 0.85], 3.0);
    m.pushCone(0.24, 0.02, 0.96, 0.05, 0.52, 6, [1.0, 0.96, 0.85], 3.0);
    return m.build();
  }

  function buildInterceptorMesh() {
    const m = createMeshBuilder();
    const body = [0.24, 0.16, 0.28], wing = [0.85, 0.20, 0.34], core = [1.0, 0.32, 0.44];
    m.pushOcta(0, 0, 0, 0.45, 0.28, 0.95, body, 0.05);
    m.pushOcta(0, 0.04, 0.15, 0.22, 0.18, 0.30, core, 2.0);
    for (const s of [-1, 1]) {
      m.pushBox(s * 0.85, 0.0, 0.08, 0.55, 0.04, 0.38, wing, 0.35);
      m.pushBox(s * 1.32, 0.0, 0.0, 0.08, 0.36, 0.55, body, 0.1);
      m.pushBox(s * 1.32, 0.0, 0.52, 0.05, 0.26, 0.06, core, 1.6);
    }
    return m.build();
  }

  function buildCruiserMesh() {
    const m = createMeshBuilder();
    const armor = [0.26, 0.22, 0.32], trim = [0.98, 0.56, 0.18], core = [1.0, 0.78, 0.28];
    m.pushBox(0, 0, 0, 0.72, 0.36, 0.95, armor, 0.06);
    m.pushBox(0, 0.36, -0.1, 0.42, 0.16, 0.50, trim, 0.25);
    m.pushOcta(0, 0.05, 0.88, 0.36, 0.26, 0.28, core, 2.2);
    for (const s of [-1, 1]) {
      m.pushBox(s * 1.15, 0, 0.05, 0.36, 0.22, 0.78, armor, 0.08);
      m.pushBox(s * 1.15, 0.0, 0.80, 0.24, 0.14, 0.08, trim, 1.8);
      m.pushBox(s * 0.76, 0, 0, 0.14, 0.09, 0.32, trim, 0.4);
    }
    return m.build();
  }

  function buildLaserMesh() {
    const m = createMeshBuilder();
    m.pushBox(0, 0, 0, 0.09, 0.09, 1.35, [0.35, 1.0, 0.92], 2.8);
    m.pushBox(0, 0, 0, 0.045, 0.045, 1.45, [1.0, 1.0, 1.0], 3.5);
    return m.build();
  }

  function buildSparkMesh() {
    const m = createMeshBuilder();
    m.pushOcta(0, 0, 0, 0.18, 0.18, 0.18, [1.0, 0.78, 0.32], 2.8);
    return m.build();
  }

  // ---- GLSL ES 3.00 Shaders -----------------------------------------------------------------------------------
  const QUAD_VS = `#version 300 es
  const vec2 P[4] = vec2[4](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,1));
  out vec2 vUv;
  void main() {
    vUv = P[gl_VertexID] * 0.5 + 0.5;
    gl_Position = vec4(P[gl_VertexID], 0.0, 1.0);
  }`;

  // Pass 0 for Starfighter 3D: Volumetric Nebula + Horizon Sun + 3D Perspective Synthwave Grid
  const SF_SKY_FS = `#version 300 es
  precision highp float;
  in vec2 vUv;
  out vec4 fragColor;
  uniform float uTime;
  uniform float uBoost;
  uniform float uDmg;
  uniform float uCamX;
  uniform float uCamY;
  uniform vec2 uRes;

  float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123); }
  float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
  }
  float fbm(vec2 p) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 4; i++) { v += a * noise(p); p *= 2.04; a *= 0.5; }
    return v;
  }

  void main() {
    vec2 uv = vUv;
    float aspect = uRes.x / max(1.0, uRes.y);
    float horizon = 0.44 - uCamY * 0.06;
    vec3 col = vec3(0.015, 0.02, 0.055);

    if (uv.y >= horizon) {
      // Sky dome with volumetric nebula + twinkling stars + retro-futuristic solar corona
      float sy = (uv.y - horizon) / max(0.01, 1.0 - horizon);
      vec3 skyLow = mix(vec3(0.16, 0.07, 0.24), vec3(0.08, 0.22, 0.42), uBoost);
      vec3 skyHi  = vec3(0.012, 0.018, 0.052);
      col = mix(skyLow, skyHi, pow(sy, 0.62));

      // Volumetric parallax nebula clouds
      vec2 np = vec2((uv.x - 0.5) * aspect * 2.2 + uCamX * 0.25, sy * 2.6 - uTime * 0.025);
      float n1 = fbm(np);
      float n2 = fbm(np * 1.9 + vec2(4.2, uTime * 0.015));
      col += vec3(0.28, 0.09, 0.36) * smoothstep(0.38, 0.85, n1) * (1.0 - sy * 0.55) * 0.65;
      col += vec3(0.06, 0.34, 0.48) * smoothstep(0.45, 0.88, n2) * (0.4 + 0.6 * uBoost) * 0.60;

      // Crisp procedural starfield + warp streaks when boosting
      vec2 sg = vec2(uv.x * aspect * 90.0 + uCamX * 6.0, uv.y * 90.0);
      vec2 id = floor(sg), f = fract(sg) - 0.5;
      float rnd = hash(id);
      if (rnd > 0.955) {
        float tw = 0.65 + 0.35 * sin(uTime * 3.5 + rnd * 90.0);
        float d = length(f * vec2(1.0, 1.0 / (1.0 + uBoost * 2.5)));
        float st = smoothstep(0.18, 0.02, d) * tw;
        col += mix(vec3(0.75, 0.9, 1.0), vec3(1.0, 0.84, 0.62), fract(rnd * 37.0)) * st * 1.35;
      }

      // Sunset / Exoplanet Corona on the horizon
      vec2 sunC = vec2(0.5 - uCamX * 0.08, horizon + 0.14);
      vec2 sd = vec2((uv.x - sunC.x) * aspect, uv.y - sunC.y);
      float sr = length(sd);
      float glow = exp(-sr * 4.8) * 0.72 + exp(-sr * 14.0) * 0.9;
      col += mix(vec3(1.0, 0.42, 0.26), vec3(0.28, 0.85, 1.0), uBoost * 0.55) * glow;
      if (sr < 0.135) {
        float t = clamp((uv.y - (sunC.y - 0.135)) / 0.27, 0.0, 1.0);
        vec3 sunCol = mix(vec3(1.0, 0.24, 0.42), vec3(1.0, 0.88, 0.38), t);
        float band = step(0.18, fract((uv.y - horizon) * 34.0)) + step(0.52, t);
        col = mix(col, sunCol * 1.45, clamp(band, 0.0, 1.0) * smoothstep(0.135, 0.128, sr));
      }
    } else {
      // True 3D perspective neon cyber-terrain below horizon with reflections & fog
      float depth = 0.26 / max(0.012, horizon - uv.y);
      float gx = (uv.x - 0.5) * aspect * depth * 1.45 + uCamX * 1.8;
      float gz = depth * 1.1 + uTime * (2.6 + uBoost * 3.8);
      vec2 cell = abs(fract(vec2(gx, gz) - 0.5) - 0.5) / max(vec2(0.015), fwidth(vec2(gx, gz)) * 1.1);
      float line = 1.0 - min(min(cell.x, cell.y), 1.0);
      float fog = exp(-depth * 0.15);
      vec3 floorCol = vec3(0.025, 0.02, 0.065);
      vec3 gridCol = mix(vec3(0.22, 0.86, 0.95), vec3(0.95, 0.32, 0.72), clamp(abs(gx) * 0.08, 0.0, 1.0));
      // Sun reflection path down the center
      float refl = exp(-abs(uv.x - (0.5 - uCamX * 0.08)) * 9.0) * (1.0 - fog * 0.5);
      col = floorCol + gridCol * line * fog * (1.15 + uBoost * 0.65) + vec3(1.0, 0.46, 0.34) * refl * 0.28;
    }

    // Horizon atmospheric bloom line
    float hLine = exp(-abs(uv.y - horizon) * 42.0);
    col += mix(vec3(1.0, 0.54, 0.32), vec3(0.28, 0.95, 0.95), uBoost) * hLine * 0.85;
    // Damage red vignette pulse
    if (uDmg > 0.01) {
      float vig = smoothstep(0.28, 0.82, length((uv - 0.5) * vec2(1.2, 1.0)));
      col = mix(col, vec3(1.0, 0.12, 0.18), vig * uDmg * 0.65);
    }
    fragColor = vec4(col, 1.0);
  }`;

  // Pass 1 for Starfighter 3D: Lit 3D Mesh Shader (Blinn-Phong + Fresnel Rim + Emissive + Point Light)
  const MESH_VS = `#version 300 es
  layout(location=0) in vec3 aPos;
  layout(location=1) in vec3 aNorm;
  layout(location=2) in vec3 aCol;
  layout(location=3) in float aEm;
  uniform mat4 uProj;
  uniform mat4 uModel;
  out vec3 vWorldPos;
  out vec3 vNormal;
  out vec3 vCol;
  out float vEm;
  void main() {
    vec4 wp = uModel * vec4(aPos, 1.0);
    vWorldPos = wp.xyz;
    vNormal = normalize(mat3(uModel) * aNorm);
    vCol = aCol;
    vEm = aEm;
    gl_Position = uProj * wp;
  }`;

  const MESH_FS = `#version 300 es
  precision highp float;
  in vec3 vWorldPos;
  in vec3 vNormal;
  in vec3 vCol;
  in float vEm;
  uniform vec3 uTint;
  uniform float uEmBoost;
  uniform vec3 uLightPos;
  uniform vec3 uLightCol;
  out vec4 fragColor;
  void main() {
    vec3 N = normalize(vNormal);
    vec3 V = normalize(-vWorldPos);
    vec3 L = normalize(vec3(0.45, 0.72, 0.52));
    vec3 H = normalize(L + V);
    float diff = max(dot(N, L), 0.0);
    float spec = pow(max(dot(N, H), 0.0), 36.0);
    float fres = pow(1.0 - max(dot(N, V), 0.0), 3.0);
    // Dynamic point light from lasers / explosions
    vec3 Lp = uLightPos - vWorldPos;
    float d2 = dot(Lp, Lp) + 1.5;
    float pDiff = max(dot(N, normalize(Lp)), 0.0) * (2.6 / d2);
    vec3 base = vCol * uTint;
    vec3 col = base * (0.24 + 0.85 * diff) + vec3(0.9, 0.96, 1.0) * spec * 0.65;
    col += uLightCol * base * pDiff;
    col += vec3(0.32, 0.84, 1.0) * fres * 0.48;
    col += base * (vEm + uEmBoost);
    fragColor = vec4(col, 1.0);
  }`;

  // Universal Wasm Framebuffer Upload + Color Enhancement Shader (Pass 0 for 2D apps)
  const FB_COPY_FS = `#version 300 es
  precision highp float;
  in vec2 vUv;
  out vec4 fragColor;
  uniform sampler2D uTex;
  void main() {
    vec2 uv = vec2(vUv.x, 1.0 - vUv.y);
    vec3 c = texture(uTex, uv).rgb;
    fragColor = vec4(c, 1.0);
  }`;

  // HDR Bright-Pass Extraction Shader
  const BRIGHT_FS = `#version 300 es
  precision highp float;
  in vec2 vUv;
  out vec4 fragColor;
  uniform sampler2D uTex;
  uniform float uThreshold;
  void main() {
    vec3 c = texture(uTex, vUv).rgb;
    float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float k = smoothstep(uThreshold, uThreshold + 0.45, lum);
    fragColor = vec4(c * k, 1.0);
  }`;

  // 9-tap Separable Gaussian Blur Shader
  const BLUR_FS = `#version 300 es
  precision highp float;
  in vec2 vUv;
  out vec4 fragColor;
  uniform sampler2D uTex;
  uniform vec2 uDir;
  void main() {
    vec3 sum = texture(uTex, vUv).rgb * 0.227027;
    sum += (texture(uTex, vUv + uDir * 1.384615).rgb + texture(uTex, vUv - uDir * 1.384615).rgb) * 0.316216;
    sum += (texture(uTex, vUv + uDir * 3.230769).rgb + texture(uTex, vUv - uDir * 3.230769).rgb) * 0.070270;
    fragColor = vec4(sum, 1.0);
  }`;

  // Final ACES Filmic Tone-Mapping + HDR Bloom Composite + Subtle Vignette
  const COMP_FS = `#version 300 es
  precision highp float;
  in vec2 vUv;
  out vec4 fragColor;
  uniform sampler2D uScene;
  uniform sampler2D uBloom;
  uniform float uBloomAmt;
  uniform float uVignette;
  uniform float uAudioPulse;
  vec3 aces(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
  }
  void main() {
    vec3 s = texture(uScene, vUv).rgb;
    vec3 b = texture(uBloom, vUv).rgb;
    vec3 hdr = s + b * (uBloomAmt + uAudioPulse * 0.18);
    vec3 mapped = aces(hdr * 1.06);
    float d = length((vUv - 0.5) * vec2(1.15, 1.0));
    mapped *= 1.0 - smoothstep(0.45, 1.05, d) * uVignette;
    fragColor = vec4(mapped, 1.0);
  }`;

  // Dedicated 2.5D Glossy PBR/SDF Breakout Arena Shader (runs at full HiDPI on GPU!)
  const BREAKOUT_FS = `#version 300 es
  precision highp float;
  in vec2 vUv;
  out vec4 fragColor;
  uniform float uTime;
  uniform vec2 uBall;      // normalized 0..1 (top-left origin)
  uniform float uPadX;     // normalized 0..1
  uniform float uPadW;
  uniform float uImpact;   // 0..1 flash
  uniform vec4 uBricks[40];// xy=center, z=alive, w=rowIdx
  uniform vec4 uTrail[12]; // xy=pos, z=alpha, w=0

  float sdRoundBox(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + r;
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
  }

  vec3 rowColor(float r) {
    if (r < 0.5) return vec3(1.0, 0.24, 0.44);
    if (r < 1.5) return vec3(1.0, 0.58, 0.18);
    if (r < 2.5) return vec3(0.98, 0.86, 0.22);
    if (r < 3.5) return vec3(0.24, 0.90, 0.58);
    return vec3(0.24, 0.68, 1.0);
  }

  void main() {
    vec2 p = vec2(vUv.x, 1.0 - vUv.y); // 0..1 top-left
    // Deep arena gradient + cyber perspective grid
    vec3 col = mix(vec3(0.025, 0.036, 0.072), vec3(0.055, 0.075, 0.135), 1.0 - p.y);
    vec2 g = abs(fract(p * vec2(16.0, 16.0) - 0.5) - 0.5) / max(vec2(0.01), fwidth(p * 16.0));
    float gLine = 1.0 - min(min(g.x, g.y), 1.0);
    col += vec3(0.08, 0.18, 0.30) * gLine * 0.22;

    // Dynamic point light from the plasma ball illuminating the arena
    float bDist = length(p - uBall);
    col += vec3(0.32, 0.88, 1.0) * exp(-bDist * 6.5) * 0.36;

    // Arena glowing border frame
    float bdr = sdRoundBox(p - vec2(0.5, 0.535), vec2(0.486, 0.445), 0.012);
    float bdrGlow = exp(-abs(bdr) * 140.0);
    col += mix(vec3(0.25, 0.56, 0.90), vec3(0.42, 0.96, 0.88), uImpact) * bdrGlow * (0.65 + uImpact * 0.85);

    // 40 Beveled Glossy Neon Bricks (SDF anti-aliased!)
    for (int i = 0; i < 40; i++) {
      if (uBricks[i].z < 0.5) continue;
      vec2 bp = p - uBricks[i].xy;
      float d = sdRoundBox(bp, vec2(0.051, 0.021), 0.006);
      if (d < 0.015) {
        vec3 bc = rowColor(uBricks[i].w);
        // Drop shadow & neon outer halo
        float halo = exp(-max(d, 0.0) * 95.0);
        col += bc * halo * 0.32;
        if (d < 0.002) {
          float aa = smoothstep(0.002, -0.002, d);
          float topBevel = smoothstep(0.018, -0.018, bp.y);
          float spec = pow(max(0.0, 1.0 - length((bp - vec2(-0.012, -0.008)) * vec2(18.0, 42.0))), 2.5);
          float ballLit = exp(-length(p - uBall) * 7.5) * 0.55;
          vec3 surf = bc * (0.48 + 0.62 * topBevel + ballLit) + vec3(1.0) * spec * 0.45;
          // Crisp bright rim bevel
          float rim = smoothstep(-0.006, 0.0, d);
          surf += bc * rim * 0.55;
          col = mix(col, surf, aa);
        }
      }
    }

    // Chrome & Energy-Core Paddle
    vec2 padC = vec2(uPadX + uPadW * 0.5, 0.935);
    vec2 pp = p - padC;
    float dp = sdRoundBox(pp, vec2(uPadW * 0.5, 0.016), 0.010);
    col += vec3(0.28, 0.92, 0.86) * exp(-max(dp, 0.0) * 65.0) * (0.45 + uImpact * 0.5);
    if (dp < 0.002) {
      float aa = smoothstep(0.002, -0.002, dp);
      float metal = 0.55 + 0.45 * smoothstep(0.014, -0.014, pp.y);
      float cap = smoothstep(uPadW * 0.34, uPadW * 0.48, abs(pp.x));
      vec3 pCol = mix(vec3(0.75, 0.88, 0.98) * metal, vec3(0.28, 0.96, 0.88) * 1.4, cap);
      pCol += vec3(0.45, 0.95, 1.0) * exp(-abs(pp.y) * 180.0) * 0.45;
      col = mix(col, pCol, aa);
    }

    // Luminous Ball Comet Trail
    for (int i = 0; i < 12; i++) {
      float a = uTrail[i].z;
      if (a <= 0.01) continue;
      float td = length(p - uTrail[i].xy);
      float r = 0.015 * a;
      col += vec3(0.32, 0.86, 1.0) * exp(-td / max(0.003, r)) * a * 0.48;
    }

    // Plasma Energy Ball
    float core = smoothstep(0.019, 0.013, bDist);
    float halo = exp(-bDist * 48.0);
    col += vec3(0.38, 0.94, 1.0) * halo * 1.45;
    col = mix(col, vec3(1.4, 1.45, 1.55), core);

    fragColor = vec4(col, 1.0);
  }`;

  // ---- WebGL2 Helpers -----------------------------------------------------------------------------------------
  function compileShader(gl, type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error('GLSL compile error: ' + log);
    }
    return sh;
  }

  function createProgram(gl, vsSrc, fsSrc) {
    const p = gl.createProgram();
    const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
    gl.attachShader(p, vs); gl.attachShader(p, fs);
    gl.linkProgram(p);
    gl.deleteShader(vs); gl.deleteShader(fs);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(p);
      gl.deleteProgram(p);
      throw new Error('GLSL link error: ' + log);
    }
    return p;
  }

  function createFbo(gl, w, h, withDepth = false) {
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    let rbo = null;
    if (withDepth) {
      rbo = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, rbo);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, rbo);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { fbo, tex, rbo, w, h };
  }

  function destroyFbo(gl, f) {
    if (!f) return;
    if (f.tex) gl.deleteTexture(f.tex);
    if (f.rbo) gl.deleteRenderbuffer(f.rbo);
    if (f.fbo) gl.deleteFramebuffer(f.fbo);
  }

  function uploadMesh(gl, data) {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    const stride = 10 * 4;
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, stride, 24);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 1, gl.FLOAT, false, stride, 36);
    gl.bindVertexArray(null);
    return { vao, vbo, count: data.length / 10 };
  }

  // ---- Per-Window GPU Renderer Instance -----------------------------------------------------------------------
  function createGpuRenderer(glCanvas, hudCanvas) {
    const gl = glCanvas.getContext('webgl2', { alpha: false, antialias: true, powerPreference: 'high-performance', preserveDrawingBuffer: false });
    if (!gl) return null;
    const hudCtx = hudCanvas ? hudCanvas.getContext('2d') : null;

    let progSky, progMesh, progFb, progBright, progBlur, progComp, progBreakout;
    try {
      progSky = createProgram(gl, QUAD_VS, SF_SKY_FS);
      progMesh = createProgram(gl, MESH_VS, MESH_FS);
      progFb = createProgram(gl, QUAD_VS, FB_COPY_FS);
      progBright = createProgram(gl, QUAD_VS, BRIGHT_FS);
      progBlur = createProgram(gl, QUAD_VS, BLUR_FS);
      progComp = createProgram(gl, QUAD_VS, COMP_FS);
      progBreakout = createProgram(gl, QUAD_VS, BREAKOUT_FS);
    } catch (e) {
      console.warn('[jotGpuGfx] Shader init failed, falling back to Canvas 2D:', e.message);
      return null;
    }

    const emptyVao = gl.createVertexArray();
    // Pre-resolve every uniform location once (zero Map/WeakMap lookups in the 60 Hz draw loop)
    const uSky = {
      uTime: gl.getUniformLocation(progSky, 'uTime'), uBoost: gl.getUniformLocation(progSky, 'uBoost'),
      uDmg: gl.getUniformLocation(progSky, 'uDmg'), uCamX: gl.getUniformLocation(progSky, 'uCamX'),
      uCamY: gl.getUniformLocation(progSky, 'uCamY'), uRes: gl.getUniformLocation(progSky, 'uRes'),
    };
    const uMesh = {
      uProj: gl.getUniformLocation(progMesh, 'uProj'), uModel: gl.getUniformLocation(progMesh, 'uModel'),
      uTint: gl.getUniformLocation(progMesh, 'uTint'), uEmBoost: gl.getUniformLocation(progMesh, 'uEmBoost'),
      uLightPos: gl.getUniformLocation(progMesh, 'uLightPos'), uLightCol: gl.getUniformLocation(progMesh, 'uLightCol'),
    };
    const uFb = { uTex: gl.getUniformLocation(progFb, 'uTex') };
    const uBright = { uTex: gl.getUniformLocation(progBright, 'uTex'), uThreshold: gl.getUniformLocation(progBright, 'uThreshold') };
    const uBlur = { uTex: gl.getUniformLocation(progBlur, 'uTex'), uDir: gl.getUniformLocation(progBlur, 'uDir') };
    const uComp = {
      uScene: gl.getUniformLocation(progComp, 'uScene'), uBloom: gl.getUniformLocation(progComp, 'uBloom'),
      uBloomAmt: gl.getUniformLocation(progComp, 'uBloomAmt'), uVignette: gl.getUniformLocation(progComp, 'uVignette'),
      uAudioPulse: gl.getUniformLocation(progComp, 'uAudioPulse'),
    };
    const uBo = {
      uTime: gl.getUniformLocation(progBreakout, 'uTime'), uBall: gl.getUniformLocation(progBreakout, 'uBall'),
      uPadX: gl.getUniformLocation(progBreakout, 'uPadX'), uPadW: gl.getUniformLocation(progBreakout, 'uPadW'),
      uImpact: gl.getUniformLocation(progBreakout, 'uImpact'), uBricks: gl.getUniformLocation(progBreakout, 'uBricks[0]'),
      uTrail: gl.getUniformLocation(progBreakout, 'uTrail[0]'),
    };
    const meshes = {
      ship: uploadMesh(gl, buildPlayerShipMesh()),
      flame: uploadMesh(gl, buildFlameMesh()),
      interceptor: uploadMesh(gl, buildInterceptorMesh()),
      cruiser: uploadMesh(gl, buildCruiserMesh()),
      laser: uploadMesh(gl, buildLaserMesh()),
      spark: uploadMesh(gl, buildSparkMesh()),
    };

    const fbTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, fbTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    let fbTexW = 0, fbTexH = 0, fbTexPixel = -1, hudDirty = true;

    let sceneFbo = null, bloomA = null, bloomB = null;
    let curW = 0, curH = 0, cssW = 0, cssH = 0;
    let resizeObs = null;
    if (typeof ResizeObserver === 'function') {
      resizeObs = new ResizeObserver(entries => {
        for (const e of entries) {
          if (e.contentRect) { cssW = e.contentRect.width; cssH = e.contentRect.height; }
        }
      });
      resizeObs.observe(glCanvas);
    }
    const proj = new Float32Array(16), model = new Float32Array(16);
    // Reusable zero-GC buffers for 60 Hz renders
    const TINT_WHITE = new Float32Array([1, 1, 1]);
    const TINT_DMG = new Float32Array([1.4, 0.55, 0.55]);
    const TINT_BOOST = new Float32Array([0.88, 1.08, 1.25]);
    const TINT_SPARK_HI = new Float32Array([1.0, 0.92, 0.45]);
    const TINT_SPARK_LO = new Float32Array([1.0, 0.36, 0.18]);
    const TINT_FLAME_B = new Float32Array([0.45, 0.98, 1.0]);
    const TINT_FLAME_N = new Float32Array([1.0, 0.65, 0.28]);
    const lPos = new Float32Array(3), lCol = new Float32Array(3);
    const lockedTargets = [];
    const brickArr = new Float32Array(40 * 4);
    const trailArr = new Float32Array(12 * 4);
    const ROW_COLS = [[255, 76, 118], [255, 152, 54], [250, 222, 68], [64, 228, 148], [64, 178, 255]];

    // Smooth visual FX state (client-side interpolation + particle bursts + trails, zero mutation to Wasm State!)
    const fx = {
      prevShipX: 320, roll: 0, shake: 0,
      prevBricks: new Uint8Array(40), bricksInit: false,
      boTrail: Array.from({ length: 12 }, () => [0.5, 0.75, 0]),
      boImpact: 0, prevLives: 3, prevScore: 0,
      particles: [], // { x, y, vx, vy, r, g, b, life, maxLife, sz }
      popups: [],    // { x, y, txt, life }
      rings: [],     // { x, y, r, maxR, life, col }
    };

    function ensureSize(targetW, targetH) {
      const w = Math.max(256, Math.min(1280, Math.round(targetW)));
      const h = Math.max(256, Math.min(800, Math.round(targetH)));
      if (w === curW && h === curH && sceneFbo) return;
      curW = w; curH = h;
      glCanvas.width = w; glCanvas.height = h;
      if (hudCanvas) { hudCanvas.width = w; hudCanvas.height = h; }
      destroyFbo(gl, sceneFbo); destroyFbo(gl, bloomA); destroyFbo(gl, bloomB);
      sceneFbo = createFbo(gl, w, h, true);
      const bw = Math.max(128, w >> 1), bh = Math.max(128, h >> 1);
      bloomA = createFbo(gl, bw, bh, false);
      bloomB = createFbo(gl, bw, bh, false);
    }

    function runPostBloomComposite(threshold, bloomAmt, vignette, audioPulse = 0) {
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.BLEND);
      gl.bindVertexArray(emptyVao);

      // 1. Bright-pass into bloomA
      gl.bindFramebuffer(gl.FRAMEBUFFER, bloomA.fbo);
      gl.viewport(0, 0, bloomA.w, bloomA.h);
      gl.useProgram(progBright);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, sceneFbo.tex);
      gl.uniform1i(uBright.uTex, 0);
      gl.uniform1f(uBright.uThreshold, threshold);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      // 2. Horizontal Gaussian blur -> bloomB
      gl.bindFramebuffer(gl.FRAMEBUFFER, bloomB.fbo);
      gl.viewport(0, 0, bloomB.w, bloomB.h);
      gl.useProgram(progBlur);
      gl.bindTexture(gl.TEXTURE_2D, bloomA.tex);
      gl.uniform1i(uBlur.uTex, 0);
      gl.uniform2f(uBlur.uDir, 1.8 / bloomA.w, 0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      // 3. Vertical Gaussian blur -> bloomA
      gl.bindFramebuffer(gl.FRAMEBUFFER, bloomA.fbo);
      gl.viewport(0, 0, bloomA.w, bloomA.h);
      gl.bindTexture(gl.TEXTURE_2D, bloomB.tex);
      gl.uniform2f(uBlur.uDir, 0, 1.8 / bloomA.h);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      // 4. Final ACES Filmic Composite to screen
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, curW, curH);
      gl.useProgram(progComp);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, sceneFbo.tex);
      gl.uniform1i(uComp.uScene, 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, bloomA.tex);
      gl.uniform1i(uComp.uBloom, 1);
      gl.uniform1f(uComp.uBloomAmt, bloomAmt);
      gl.uniform1f(uComp.uVignette, vignette);
      gl.uniform1f(uComp.uAudioPulse, audioPulse);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    function drawMesh(mesh, mMat, tint, emBoost, lightPos, lightCol) {
      gl.bindVertexArray(mesh.vao);
      gl.uniformMatrix4fv(uMesh.uModel, false, mMat);
      gl.uniform3fv(uMesh.uTint, tint);
      gl.uniform1f(uMesh.uEmBoost, emBoost);
      gl.uniform3fv(uMesh.uLightPos, lightPos);
      gl.uniform3fv(uMesh.uLightCol, lightCol);
      gl.drawArrays(gl.TRIANGLES, 0, mesh.count);
    }

    function renderStarfighter3D(stU64, nowSec) {
      const sx = Number(stU64[1]) || 320;
      const sy = Number(stU64[2]) || 276;
      const hp = Math.min(100, Number(stU64[3]) || 0);
      const boostGauge = Math.min(100, Number(stU64[4]) || 0);
      const score = Number(stU64[5]) || 0;
      const wave = Number(stU64[6]) || 1;
      const dmg = Number(stU64[7]) || 0;
      const boosting = Number(stU64[8]) !== 0 ? 1.0 : 0.0;

      // Smooth bank roll & impact camera shake
      const vx = sx - fx.prevShipX;
      fx.prevShipX = sx;
      fx.roll = fx.roll * 0.82 + Math.max(-0.55, Math.min(0.55, -vx * 0.065)) * 0.18;
      if (dmg > 0) fx.shake = Math.max(fx.shake, 0.25);
      if (score > fx.prevScore) fx.shake = Math.max(fx.shake, 0.14);
      fx.prevScore = score;
      fx.shake *= 0.84;

      const camX = ((sx - 320) / 320) * 1.15 + (Math.random() - 0.5) * fx.shake;
      const camY = ((180 - sy) / 180) * 0.45 + (Math.random() - 0.5) * fx.shake;

      gl.bindFramebuffer(gl.FRAMEBUFFER, sceneFbo.fbo);
      gl.viewport(0, 0, curW, curH);
      gl.clearColor(0.01, 0.02, 0.05, 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      // Pass 0: Volumetric Space Nebula + Exoplanet Sun + 3D Perspective Grid
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.BLEND);
      gl.useProgram(progSky);
      gl.bindVertexArray(emptyVao);
      gl.uniform1f(uSky.uTime, nowSec);
      gl.uniform1f(uSky.uBoost, boosting);
      gl.uniform1f(uSky.uDmg, Math.min(1, dmg / 10));
      gl.uniform1f(uSky.uCamX, camX);
      gl.uniform1f(uSky.uCamY, camY);
      gl.uniform2f(uSky.uRes, curW, curH);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      // Pass 1: Real 3D Lit Vertex Meshes (Depth-buffered Blinn-Phong + Fresnel)
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.useProgram(progMesh);
      mat4Perspective(proj, (52 + boosting * 9) * Math.PI / 180, curW / curH, 0.2, 120.0);
      gl.uniformMatrix4fv(uMesh.uProj, false, proj);

      // Compute dynamic point light from active lasers/explosions
      lPos[0] = 0; lPos[1] = 1.5; lPos[2] = -6.0;
      lCol[0] = 0.3; lCol[1] = 0.95; lCol[2] = 1.0;
      const shipWX = ((sx - 320) / 320) * 4.6;
      const shipWY = ((200 - sy) / 180) * 2.5 - 0.55;
      const shipWZ = -6.8 + boosting * 0.4;

      // Lasers (State[128 + l*4 + 0..3])
      for (let l = 0; l < 6; l++) {
        const b = 128 + l * 4;
        if (Number(stU64[b]) === 0) continue;
        const lx = ((Number(stU64[b + 1]) - 320) / 320) * 5.2;
        const ly = ((180 - Number(stU64[b + 2])) / 180) * 2.4 - 0.25;
        const lz = -7.0 - (Number(stU64[b + 3]) / 320) * 42.0;
        lPos[0] = lx; lPos[1] = ly; lPos[2] = lz;
        lCol[0] = 0.4; lCol[1] = 1.0; lCol[2] = 0.95;
        mat4TRS(model, lx, ly, lz, 0, 0, 0, 1.0, 1.0, 1.6);
        drawMesh(meshes.laser, model, TINT_WHITE, 0.4, lPos, lCol);
      }

      // 3D Enemy Squadrons (State[64 + e*8 + 0..4])
      lockedTargets.length = 0;
      const tanHalfFov = Math.tan(26 * Math.PI / 180);
      const invAspect = curW / curH;
      for (let e = 0; e < 8; e++) {
        const b = 64 + e * 8;
        if (Number(stU64[b]) === 0) continue;
        const exRaw = Number(stU64[b + 1]), eyRaw = Number(stU64[b + 2]), ezRaw = Number(stU64[b + 3]), ek = Number(stU64[b + 4]);
        const ex = ((exRaw - 320) / 320) * 6.8;
        const ey = ((170 - eyRaw) / 180) * 3.0 + 0.1;
        const ez = -7.2 - (ezRaw / 320) * 46.0;
        const wob = Math.sin(nowSec * 3.2 + e * 1.7) * 0.24;
        const mObj = ek !== 0 ? meshes.cruiser : meshes.interceptor;
        const scale = ek !== 0 ? 1.15 : 0.95;
        mat4TRS(model, ex, ey, ez, 0.12 * Math.sin(nowSec * 2 + e), Math.PI + wob * 0.6, wob, scale, scale, scale);
        drawMesh(mObj, model, TINT_WHITE, 0.0, lPos, lCol);
        // Project enemy position for tactical HUD targeting bracket
        if (Math.abs(exRaw - sx) < 52 && ezRaw < 260) {
          const sxProj = 0.5 + (ex / (-ez * tanHalfFov * invAspect)) * 0.5;
          const syProj = 0.5 - (ey / (-ez * tanHalfFov)) * 0.5;
          if (sxProj > 0.05 && sxProj < 0.95 && syProj > 0.05 && syProj < 0.95) {
            lockedTargets.push({ x: sxProj * curW, y: syProj * curH, r: Math.max(14, 340 / Math.max(10, -ez)) });
          }
        }
      }

      // 3D Spark / Explosion Particles (State[200 + p*4 + 0..3])
      for (let p = 0; p < 16; p++) {
        const b = 200 + p * 4;
        const life = Number(stU64[b]);
        if (life === 0) continue;
        const px = ((Number(stU64[b + 1]) - 320) / 320) * 5.8;
        const py = ((180 - Number(stU64[b + 2])) / 180) * 2.8;
        const pz = -13.0 - (p & 3) * 1.5;
        const sc = 0.55 + (life / 16) * 1.45;
        mat4TRS(model, px, py, pz, nowSec * 5 + p, nowSec * 4, 0, sc, sc, sc);
        drawMesh(meshes.spark, model, life > 8 ? TINT_SPARK_HI : TINT_SPARK_LO, 0.8, lPos, lCol);
      }

      // Player 3D Starfighter + Twin Plasma Thrusters
      if (hp > 0) {
        const pitch = ((260 - sy) / 180) * 0.25;
        mat4TRS(model, shipWX, shipWY, shipWZ, pitch, -fx.roll * 0.25, fx.roll, 0.92, 0.92, 0.92);
        const shipTint = dmg > 0 ? TINT_DMG : boosting > 0.5 ? TINT_BOOST : TINT_WHITE;
        drawMesh(meshes.ship, model, shipTint, boosting * 0.18, lPos, lCol);
        // Additive Thruster Plumes
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
        const fPulse = (0.75 + 0.35 * Math.sin(nowSec * 38.0)) * (1.0 + boosting * 0.95);
        mat4TRS(model, shipWX, shipWY, shipWZ, pitch, -fx.roll * 0.25, fx.roll, 0.92, 0.92, 0.92 * fPulse);
        drawMesh(meshes.flame, model, boosting > 0.5 ? TINT_FLAME_B : TINT_FLAME_N, 1.2, lPos, lCol);
        gl.disable(gl.BLEND);
      }

      // Pass 2: HDR Multi-Pass Bloom + ACES Filmic Composite
      runPostBloomComposite(0.58, 0.68 + boosting * 0.25, 0.36, 0);

      // Pass 3: Crisp HiDPI Tactical Cockpit HUD (2D vector overlay)
      if (hudCtx) {
        hudDirty = true;
        const ctx = hudCtx;
        ctx.clearRect(0, 0, curW, curH);
        const pad = 14, sc = Math.max(0.85, curW / 720);

        // Tactical Lock-on Brackets around aligned enemies
        ctx.strokeStyle = 'rgba(72, 224, 200, 0.85)';
        ctx.lineWidth = 1.6;
        for (let ti = 0; ti < lockedTargets.length; ti++) {
          const t = lockedTargets[ti], r = t.r, len = r * 0.42;
          ctx.beginPath();
          ctx.moveTo(t.x - r, t.y - r + len); ctx.lineTo(t.x - r, t.y - r); ctx.lineTo(t.x - r + len, t.y - r);
          ctx.moveTo(t.x + r - len, t.y - r); ctx.lineTo(t.x + r, t.y - r); ctx.lineTo(t.x + r, t.y - r + len);
          ctx.moveTo(t.x - r, t.y + r - len); ctx.lineTo(t.x - r, t.y + r); ctx.lineTo(t.x - r + len, t.y + r);
          ctx.moveTo(t.x + r - len, t.y + r); ctx.lineTo(t.x + r, t.y + r); ctx.lineTo(t.x + r, t.y + r - len);
          ctx.stroke();
        }

        // Top Left Glass HUD Pill (SCORE + WAVE)
        ctx.fillStyle = 'rgba(8, 13, 24, 0.62)';
        ctx.strokeStyle = 'rgba(110, 210, 240, 0.32)';
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.roundRect(pad, pad, 198 * sc, 42 * sc, 6); ctx.fill(); ctx.stroke();
        ctx.font = `700 ${Math.round(10 * sc)}px ui-monospace, monospace`;
        ctx.fillStyle = '#8aa4c4';
        ctx.fillText('SCORE', pad + 10 * sc, pad + 14 * sc);
        ctx.fillText('WAVE', pad + 132 * sc, pad + 14 * sc);
        ctx.font = `700 ${Math.round(17 * sc)}px ui-monospace, monospace`;
        ctx.fillStyle = '#f4f9ff';
        ctx.fillText(String(score).padStart(6, '0'), pad + 10 * sc, pad + 33 * sc);
        ctx.fillStyle = '#f0a848';
        ctx.fillText('W' + wave, pad + 132 * sc, pad + 33 * sc);

        // Top Right Glass HUD Pill (SHIELD + BOOST bars)
        const rw = 190 * sc, rx = curW - rw - pad;
        ctx.fillStyle = 'rgba(8, 13, 24, 0.62)';
        ctx.beginPath(); ctx.roundRect(rx, pad, rw, 42 * sc, 6); ctx.fill(); ctx.stroke();
        const drawBar = (label, val, yOff, c1) => {
          ctx.font = `700 ${Math.round(9.5 * sc)}px ui-monospace, monospace`;
          ctx.fillStyle = '#9bb2cc';
          ctx.fillText(label, rx + 10 * sc, pad + yOff * sc);
          const bx = rx + 58 * sc, bw = 120 * sc, bh = 7 * sc;
          ctx.fillStyle = 'rgba(255,255,255,0.09)';
          ctx.fillRect(bx, pad + (yOff - 7) * sc, bw, bh);
          ctx.fillStyle = c1;
          ctx.fillRect(bx, pad + (yOff - 7) * sc, bw * (val / 100), bh);
        };
        drawBar('SHIELD', hp, 16, hp > 30 ? '#48e4c4' : '#ff5a6c');
        drawBar('BOOST', boostGauge, 33, '#f5ba52');

        if (hp === 0) {
          ctx.fillStyle = 'rgba(6, 9, 18, 0.74)';
          ctx.fillRect(0, 0, curW, curH);
          ctx.textAlign = 'center';
          ctx.font = `800 ${Math.round(30 * sc)}px system-ui, sans-serif`;
          ctx.fillStyle = '#ff6478';
          ctx.fillText('MISSION FAILED', curW * 0.5, curH * 0.46);
          ctx.font = `600 ${Math.round(14 * sc)}px ui-monospace, monospace`;
          ctx.fillStyle = '#dce8f8';
          ctx.fillText('FINAL SCORE: ' + score + ' · PRESS SPACE / ENTER TO LAUNCH', curW * 0.5, curH * 0.55);
          ctx.textAlign = 'left';
        }
      }
    }

    function renderBreakoutGpu(stU64, nowSec) {
      const padX = (Number(stU64[1]) || 108) / 256;
      const bx = (Number(stU64[2]) || 2048) / 4096;
      const by = (Number(stU64[3]) || 3100) / 4096;
      const score = Number(stU64[6]) || 0;
      const lives = Number(stU64[7]) || 0;
      const rem = Number(stU64[8]) || 0;

      // Update ball comet trail
      for (let i = fx.boTrail.length - 1; i > 0; i--) {
        fx.boTrail[i][0] = fx.boTrail[i - 1][0];
        fx.boTrail[i][1] = fx.boTrail[i - 1][1];
        fx.boTrail[i][2] = (1.0 - i / fx.boTrail.length) * 0.92;
      }
      fx.boTrail[0][0] = bx; fx.boTrail[0][1] = by; fx.boTrail[0][2] = 1.0;

      // Pack 40 bricks & spawn GPU shatter particles on brick destruction (zero per-frame TypedArray allocs)
      for (let r = 0; r < 5; r++) {
        for (let c = 0; c < 8; c++) {
          const i = r * 8 + c;
          const alive = Number(stU64[16 + i]) !== 0 ? 1 : 0;
          const cx = (8 + c * 30 + 14) / 256;
          const cy = (36 + r * 14 + 6) / 256;
          brickArr[i * 4 + 0] = cx;
          brickArr[i * 4 + 1] = cy;
          brickArr[i * 4 + 2] = alive;
          brickArr[i * 4 + 3] = r;
          if (fx.bricksInit && fx.prevBricks[i] === 1 && alive === 0) {
            fx.boImpact = 1.0;
            const col = ROW_COLS[r];
            fx.rings.push({ x: cx, y: cy, r: 0.01, maxR: 0.13, life: 1.0, col: `rgb(${col[0]},${col[1]},${col[2]})` });
            fx.popups.push({ x: cx, y: cy, txt: '+' + ((5 - r) * 10), life: 1.0 });
            for (let k = 0; k < 14; k++) {
              const ang = (k / 14) * Math.PI * 2 + Math.random() * 0.4;
              const spd = 0.004 + Math.random() * 0.012;
              fx.particles.push({ x: cx, y: cy, vx: Math.cos(ang) * spd, vy: Math.sin(ang) * spd, r: col[0], g: col[1], b: col[2], life: 1.0, sz: 2 + Math.random() * 3.5 });
            }
          }
          fx.prevBricks[i] = alive;
        }
      }
      fx.bricksInit = true;
      if (Number(stU64[9]) >= 4) fx.boImpact = Math.max(fx.boImpact, 0.7);
      fx.boImpact *= 0.88;

      for (let i = 0; i < 12; i++) {
        trailArr[i * 4 + 0] = fx.boTrail[i][0];
        trailArr[i * 4 + 1] = fx.boTrail[i][1];
        trailArr[i * 4 + 2] = fx.boTrail[i][2];
      }

      gl.bindFramebuffer(gl.FRAMEBUFFER, sceneFbo.fbo);
      gl.viewport(0, 0, curW, curH);
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.BLEND);
      gl.useProgram(progBreakout);
      gl.bindVertexArray(emptyVao);
      gl.uniform1f(uBo.uTime, nowSec);
      gl.uniform2f(uBo.uBall, bx, by);
      gl.uniform1f(uBo.uPadX, padX);
      gl.uniform1f(uBo.uPadW, 42 / 256);
      gl.uniform1f(uBo.uImpact, fx.boImpact);
      gl.uniform4fv(uBo.uBricks, brickArr);
      gl.uniform4fv(uBo.uTrail, trailArr);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      runPostBloomComposite(0.55, 0.72, 0.28, 0);

      // Crisp HiDPI HUD + Shatter Particles + Shockwave Rings + Score Popups
      if (hudCtx) {
        hudDirty = true;
        const ctx = hudCtx;
        ctx.clearRect(0, 0, curW, curH);
        const sc = curW / 380;

        // Top glass HUD bar
        ctx.fillStyle = 'rgba(10, 15, 28, 0.76)';
        ctx.fillRect(0, 0, curW, Math.round(30 * sc));
        ctx.strokeStyle = 'rgba(72, 212, 186, 0.35)';
        ctx.beginPath(); ctx.moveTo(0, Math.round(30 * sc)); ctx.lineTo(curW, Math.round(30 * sc)); ctx.stroke();
        ctx.font = `700 ${Math.round(13 * sc)}px ui-monospace, monospace`;
        ctx.fillStyle = '#eaf4ff';
        ctx.fillText('SCORE ' + String(score).padStart(5, '0'), 12 * sc, 20 * sc);
        ctx.fillStyle = '#ff5e7a';
        ctx.textAlign = 'right';
        ctx.fillText('♥'.repeat(Math.max(0, Math.min(5, lives))), curW - 12 * sc, 20 * sc);
        ctx.textAlign = 'left';

        // Expanding shockwave rings
        for (let i = fx.rings.length - 1; i >= 0; i--) {
          const rg = fx.rings[i];
          rg.r += (rg.maxR - rg.r) * 0.22;
          rg.life -= 0.055;
          if (rg.life <= 0) { fx.rings.splice(i, 1); continue; }
          ctx.save();
          ctx.globalAlpha = rg.life * 0.75;
          ctx.strokeStyle = rg.col;
          ctx.lineWidth = 2.2 * sc;
          ctx.beginPath();
          ctx.arc(rg.x * curW, rg.y * curH, rg.r * curW, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }
        // Brick shatter particles
        for (let i = fx.particles.length - 1; i >= 0; i--) {
          const pt = fx.particles[i];
          pt.x += pt.vx; pt.y += pt.vy; pt.vy += 0.00045; pt.life -= 0.036;
          if (pt.life <= 0) { fx.particles.splice(i, 1); continue; }
          ctx.fillStyle = `rgba(${pt.r},${pt.g},${pt.b},${pt.life.toFixed(2)})`;
          ctx.fillRect(pt.x * curW - pt.sz * 0.5, pt.y * curH - pt.sz * 0.5, pt.sz * sc, pt.sz * sc);
        }
        // Floating score popups
        for (let i = fx.popups.length - 1; i >= 0; i--) {
          const pp = fx.popups[i];
          pp.y -= 0.004; pp.life -= 0.03;
          if (pp.life <= 0) { fx.popups.splice(i, 1); continue; }
          ctx.save();
          ctx.globalAlpha = pp.life;
          ctx.font = `700 ${Math.round(12 * sc)}px ui-monospace, monospace`;
          ctx.fillStyle = '#ffe580';
          ctx.textAlign = 'center';
          ctx.fillText(pp.txt, pp.x * curW, pp.y * curH);
          ctx.restore();
        }
        if (lives === 0 || rem === 0) {
          ctx.fillStyle = 'rgba(6, 9, 18, 0.72)';
          ctx.fillRect(0, 0, curW, curH);
          ctx.textAlign = 'center';
          ctx.font = `800 ${Math.round(24 * sc)}px system-ui, sans-serif`;
          ctx.fillStyle = rem === 0 ? '#62e8b0' : '#ff6478';
          ctx.fillText(rem === 0 ? 'STAGE CLEAR!' : 'GAME OVER', curW * 0.5, curH * 0.48);
          ctx.font = `600 ${Math.round(12 * sc)}px ui-monospace, monospace`;
          ctx.fillStyle = '#dce8f8';
          ctx.fillText('PRESS SPACE TO PLAY AGAIN', curW * 0.5, curH * 0.56);
          ctx.textAlign = 'left';
        }
      }
    }

    function renderUniversalFbHdr(fbU8, fbW, fbH, audioPulse = 0) {
      gl.bindTexture(gl.TEXTURE_2D, fbTex);
      const isPixel = fbW <= 256 ? 1 : 0;
      if (fbTexPixel !== isPixel) {
        fbTexPixel = isPixel;
        const filt = isPixel ? gl.NEAREST : gl.LINEAR;
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filt);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filt);
      }
      if (fbTexW !== fbW || fbTexH !== fbH) {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, fbW, fbH, 0, gl.RGBA, gl.UNSIGNED_BYTE, fbU8);
        fbTexW = fbW; fbTexH = fbH;
      } else {
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, fbW, fbH, gl.RGBA, gl.UNSIGNED_BYTE, fbU8);
      }

      gl.bindFramebuffer(gl.FRAMEBUFFER, sceneFbo.fbo);
      gl.viewport(0, 0, curW, curH);
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.BLEND);
      gl.useProgram(progFb);
      gl.bindVertexArray(emptyVao);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, fbTex);
      gl.uniform1i(uFb.uTex, 0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      runPostBloomComposite(0.62, 0.42, 0.18, audioPulse);
      if (hudCtx && hudDirty) { hudCtx.clearRect(0, 0, curW, curH); hudDirty = false; }
    }

    return {
      api: 'WebGL2 HDR',
      render(slot, nowMs, audioPeak = 0) {
        if (!slot || !slot.fbU8) return;
        let rw = cssW, rh = cssH;
        if (!rw || !rh) {
          const rect = glCanvas.getBoundingClientRect();
          rw = cssW = rect.width; rh = cssH = rect.height;
        }
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        const stU64 = slot.stU64;
        const magic = stU64 ? Number(stU64[0]) : 0;

        if (magic === 41602) {
          ensureSize(Math.max(640, (rw || 640) * dpr), Math.max(360, (rh || 360) * dpr));
          renderStarfighter3D(stU64, nowMs * 0.001);
          return '3D GPU';
        }
        if (magic === 41401) {
          const s = Math.max(420, Math.min(720, Math.round(Math.min(rw || 380, rh || 380) * dpr)));
          ensureSize(s, s);
          renderBreakoutGpu(stU64, nowMs * 0.001);
          return '2.5D GPU';
        }
        const tw = Math.max(slot.w, Math.round((rw || slot.w) * dpr));
        const th = Math.max(slot.h, Math.round((rh || slot.h) * dpr));
        ensureSize(tw, th);
        renderUniversalFbHdr(slot.fbU8, slot.w, slot.h, audioPeak / 100);
        return 'HDR GPU';
      },
      destroy() {
        if (resizeObs) { resizeObs.disconnect(); resizeObs = null; }
        destroyFbo(gl, sceneFbo); destroyFbo(gl, bloomA); destroyFbo(gl, bloomB);
        gl.deleteTexture(fbTex);
        gl.deleteVertexArray(emptyVao);
        for (const k of Object.keys(meshes)) { gl.deleteVertexArray(meshes[k].vao); gl.deleteBuffer(meshes[k].vbo); }
        for (const p of [progSky, progMesh, progFb, progBright, progBlur, progComp, progBreakout]) gl.deleteProgram(p);
      },
    };
  }

  window.jotGpuGfx = { createGpuRenderer };
})();
