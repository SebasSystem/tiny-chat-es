/* Tiny Chat orb (ES module, three.js vendored in /vendor/three via the import map).
 *
 * A sphere made of thousands of tiny glowing particles: dense on the shell, much brighter at the
 * silhouette (fresnel-like rim, white-hot on the top/bottom arcs), with a fuzzy halo of sparks that
 * drift outward. Particles circulate along a smooth flow field (every particle orbits its own axis,
 * and the axis varies smoothly over the sphere, so neighbours move together like currents); a
 * subset is drawn as short comet streaks whose tail is the same particle a fraction of a second
 * earlier. At the center a wireframe crystal (irregular bipyramid) glows with thick soft edges.
 *
 * Everything moves on the GPU: positions are a closed-form function of (seed, time) evaluated in the
 * vertex shaders, so the CPU only updates a few uniforms and two group rotations per frame.
 *
 * Glow without a bloom pass, the canvas stays transparent. Dark theme: particles, streaks and
 * crystal edges use premultiplied additive blending plus a soft blue halo. Light theme: additive
 * light vanishes on a light page, so every material switches to premultiplied normal (alpha)
 * blending and the shaders take their light branch (uLight = 1): luminous electric-blue particles
 * (#5cc8ff .. #2ea0ff) with a soft blue glow falloff, a few that sparkle in brief cyan-blue pulses
 * (never white), crystal edges with a blue glow, all over a wide blue glow halo drawn straight over
 * the light panel (normal blending, so the glow reads on white).
 *
 * Fallback: if the module, the import map or WebGL fails, the .webgl class is never added to
 * #orbWrap and the CSS orb stays visible. prefers-reduced-motion renders one still frame. The loop
 * pauses while the canvas is off screen or the tab is hidden.
 */
import {
  AdditiveBlending, BufferAttribute, BufferGeometry, DoubleSide, Group, LineSegments, Mesh, NormalBlending,
  PerspectiveCamera, PlaneGeometry, Points, Scene, ShaderMaterial, Vector2, Vector3, WebGLRenderer,
} from "three";

const canvas = document.getElementById("orbCanvas");
const wrap = document.getElementById("orbWrap");

// ------------------------------------------------------------------------------------- tunables

const DOT_COUNT = 14000; // shell + halo + a few inner particles
const STREAK_COUNT = 2200; // comet streaks (2 vertices each)
const FOV = 30;
const CAMERA_Z = 5.6;
const STILL_TIME = 7.3; // time used for the reduced-motion still frame

// light: 0 = additive glow palette, 1 = normal-blended sky-blue palette. dots/streaks: draw ranges.
const THEMES = {
  dark: { light: 0, haloA: 0.55, haloColor: [0.22, 0.5, 1.0], fill: 0.25, glowFall: 7, gain: 1.0, dots: DOT_COUNT,
    streaks: STREAK_COUNT, edgeWidth: 3.4, glint: 1.0 },
  light: { light: 1, haloA: 0.62, haloColor: [0.36, 0.76, 1.0], fill: 0.42, glowFall: 3.6, gain: 1.15, dots: 10000, streaks: 520,
    edgeWidth: 2.6, glint: 0.9 },
};

// ------------------------------------------------------------------------------------- shaders

// Shared flow field: particle with seed direction d orbits axis k(d) at angular speed w(d).
const FLOW = `
  uniform float uTime;
  uniform float uLight;
  vec3 rotAxis(vec3 p, vec3 k, float a) {
    float c = cos(a), s = sin(a);
    return p * c + cross(k, p) * s + k * dot(k, p) * (1.0 - c);
  }
  vec3 flowAxis(vec3 d) {
    vec3 w = vec3(sin(d.y * 3.1 + d.z * 1.7), sin(d.z * 2.7 + 1.3 + d.x * 2.0), sin(d.x * 3.3 - 0.6 + d.y * 1.4));
    return normalize(vec3(0.24, 0.95, 0.18) + 0.42 * w);
  }
  float flowSpeed(vec3 d) {
    return 0.24 + 0.16 * sin(dot(d, vec3(2.3, -1.7, 1.1)) * 2.0 + 0.4);
  }
  vec3 flowPos(vec3 d, float speedMul, float t) {
    return rotAxis(d, flowAxis(d), flowSpeed(d) * speedMul * t);
  }
  // Rim factor + view-space normal for a point p (object space) on a sphere centred at the origin.
  float rimOf(vec3 mvPos, out vec3 n) {
    vec3 c = (modelViewMatrix * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
    n = normalize(mvPos - c);
    float facing = abs(dot(n, normalize(-mvPos)));
    return pow(1.0 - facing, mix(2.2, 3.4, uLight)); // thinner rim on the light theme
  }
`;

const DOT_VERT = `
  ${FLOW}
  attribute vec4 aSeed; // xyz unit direction, w random in [0,1)
  attribute vec2 aShell; // x radius, y kind: 0 shell, 1 halo spark, 2 inner
  uniform float uScale;
  varying vec3 vColor;
  varying float vI;
  varying float vSpark;
  void main() {
    vec3 d = flowPos(aSeed.xyz, 1.0, uTime);
    float r = aShell.x;
    float bright;
    vec3 n;
    if (aShell.y > 1.5) { // inner dust: slow, dim
      r *= 1.0 + 0.04 * sin(uTime * 0.7 + aSeed.w * 30.0);
      bright = 0.22;
    } else if (aShell.y > 0.5) { // halo spark drifting outward, fading as it goes
      float life = fract(aSeed.w * 7.31 + uTime * (0.035 + 0.04 * aSeed.w));
      r = 1.02 + pow(life, 1.4) * 0.42 + (r - 1.0);
      bright = 0.75 * (1.0 - life) * (1.0 - life) * smoothstep(0.0, 0.08, life);
    } else {
      bright = 1.0;
    }
    vec4 mv = modelViewMatrix * vec4(d * r, 1.0);
    float rim = rimOf(mv.xyz, n);
    float back = step(0.0, -n.z); // far hemisphere
    float hot = 0.0;
    if (aShell.y < 0.5) {
      hot = rim * smoothstep(0.35, 0.95, abs(n.y)) ;
      bright *= mix(0.11 + 2.6 * rim + 0.9 * hot, 0.42 + 1.1 * rim, uLight) * mix(1.0, 0.6, back * (1.0 - rim));
    }
    float twinkle = 0.75 + 0.25 * sin(uTime * (1.5 + aSeed.w * 2.0) + aSeed.w * 40.0);
    // Light theme sparkle: ~8% of the particles flash in brief blue pulses.
    float sparkOn = step(0.92, fract(aSeed.w * 53.1)) * uLight;
    float spark = sparkOn * pow(max(0.0, sin(uTime * (1.3 + 2.1 * fract(aSeed.w * 7.7)) + aSeed.w * 80.0)), 18.0);
    vSpark = spark;
    vI = bright * twinkle * (1.0 + 1.6 * spark);
    vec3 ice = mix(vec3(0.30, 0.58, 1.0), vec3(0.42, 0.88, 1.0), fract(aSeed.w * 13.7));
    vColor = mix(ice, vec3(0.95, 0.98, 1.0), clamp(rim * 0.55 + hot * 0.9, 0.0, 1.0));
    // Light theme: luminous electric blues (#5cc8ff .. #2ea0ff), saturated at the rim, sparkles shift
    // to a bright cyan-blue; never white (white vanishes on the light page).
    vec3 sky = mix(vec3(0.36, 0.78, 1.0), vec3(0.18, 0.63, 1.0), fract(aSeed.w * 13.7));
    vec3 lightCol = mix(sky, vec3(0.13, 0.6, 1.0), rim * 0.6);
    lightCol = mix(lightCol, vec3(0.3, 0.86, 1.0), spark);
    vColor = mix(vColor, lightCol, uLight);
    float size = mix(0.013 + 0.012 * fract(aSeed.w * 91.3), 0.017 + 0.012 * fract(aSeed.w * 91.3), uLight);
    size *= 1.0 + 1.4 * spark; // glow sprite grows while it sparkles
    gl_PointSize = max(size * (1.0 + mix(0.6, 0.5, uLight) * rim) * uScale / -mv.z, 1.0);
    gl_Position = projectionMatrix * mv;
  }
`;
const DOT_FRAG = `
  uniform float uGain;
  uniform float uLight;
  varying vec3 vColor;
  varying float vI;
  varying float vSpark;
  void main() {
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float d = dot(c, c);
    if (d > 1.0) discard;
    // Light: a bright core plus a soft blue glow skirt (the glow must be drawn, it cannot be added).
    float lightFall = exp(-d * 9.0) + exp(-d * 2.2) * (0.32 + 0.3 * vSpark);
    float fall = mix(exp(-d * 6.0), lightFall, uLight) * (1.0 - d);
    float a = clamp(vI * uGain * fall, 0.0, mix(1.0, 0.92, uLight));
    gl_FragColor = vec4(vColor * a, a); // premultiplied (additive on dark, normal on light)
  }
`;

const STREAK_VERT = `
  ${FLOW}
  attribute vec4 aSeed; // xyz unit direction, w random
  attribute vec2 aStreak; // x radius, y 0 = head / 1 = tail
  varying vec3 vColor;
  varying float vI;
  void main() {
    float speed = 1.5 + 0.9 * fract(aSeed.w * 17.3);
    float len = 0.22 + 0.2 * fract(aSeed.w * 5.9); // seconds of trail
    vec3 d = flowPos(aSeed.xyz, speed, uTime - aStreak.y * len);
    vec4 mv = modelViewMatrix * vec4(d * aStreak.x, 1.0);
    vec3 n;
    float rim = rimOf(mv.xyz, n);
    // Streaks fade in and out over a slow cycle so currents come and go.
    float cycle = 0.5 + 0.5 * sin(uTime * (0.25 + 0.2 * aSeed.w) + aSeed.w * 50.0);
    float back = step(0.0, -n.z);
    vI = (1.0 - aStreak.y) * mix(0.35 + 1.9 * rim, 0.4 + 0.8 * rim, uLight)
      * smoothstep(mix(0.45, 0.6, uLight), 0.95, cycle) * mix(1.0, 0.45, back * (1.0 - rim));
    vColor = mix(vec3(0.45, 0.85, 1.0), vec3(1.0), clamp(rim * 0.7 + (1.0 - aStreak.y) * 0.25, 0.0, 1.0));
    vColor = mix(vColor, mix(vec3(0.2, 0.66, 1.0), vec3(0.32, 0.82, 1.0), rim), uLight);
    gl_Position = projectionMatrix * mv;
  }
`;
const STREAK_FRAG = `
  uniform float uGain;
  varying vec3 vColor;
  varying float vI;
  void main() {
    float a = clamp(vI * uGain, 0.0, 1.0);
    gl_FragColor = vec4(vColor * a, a);
  }
`;

// Crystal edges: each edge is a screen-space ribbon (quad) with a soft cross profile.
const EDGE_VERT = `
  attribute vec3 aA;
  attribute vec3 aB;
  attribute vec2 aCorner; // x 0 at A / 1 at B, y side -1 / +1
  uniform vec2 uRes; // drawing-buffer size in pixels
  uniform float uWidth; // half width in pixels
  varying float vSide;
  varying float vDepth;
  void main() {
    vec4 ca = projectionMatrix * modelViewMatrix * vec4(aA, 1.0);
    vec4 cb = projectionMatrix * modelViewMatrix * vec4(aB, 1.0);
    vec2 sa = ca.xy / ca.w * uRes * 0.5;
    vec2 sb = cb.xy / cb.w * uRes * 0.5;
    vec2 dir = sb - sa;
    dir = length(dir) > 1e-4 ? normalize(dir) : vec2(1.0, 0.0);
    vec2 nrm = vec2(-dir.y, dir.x);
    vec4 c = mix(ca, cb, aCorner.x);
    vec2 off = nrm * aCorner.y * uWidth + dir * (aCorner.x * 2.0 - 1.0) * uWidth * 0.6;
    c.xy += off / (uRes * 0.5) * c.w;
    vSide = aCorner.y;
    vDepth = clamp((c.w - ${(CAMERA_Z - 0.5).toFixed(2)}) / 1.0, 0.0, 1.0);
    gl_Position = c;
  }
`;
const EDGE_FRAG = `
  uniform float uPulse;
  uniform float uLight;
  varying float vSide;
  varying float vDepth;
  void main() {
    float d = vSide * vSide;
    float core = exp(-d * mix(55.0, 22.0, uLight));
    float glow = exp(-d * mix(4.0, 2.6, uLight)) * mix(0.45, 0.38, uLight);
    float a = clamp((core + glow) * uPulse * mix(1.0, 0.55, vDepth), 0.0, mix(1.0, 0.9, uLight));
    vec3 col = mix(mix(vec3(0.45, 0.85, 1.0), vec3(1.0), core), mix(vec3(0.36, 0.78, 1.0), vec3(0.12, 0.58, 1.0), core), uLight);
    gl_FragColor = vec4(col * a, a);
  }
`;

// Soft round sprites (crystal vertices and the inner core glow), sized in world units.
const SPRITE_VERT = `
  attribute float aSize;
  uniform float uScale;
  uniform float uSizeMul;
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = aSize * uSizeMul * uScale / -mv.z;
    gl_Position = projectionMatrix * mv;
  }
`;
const SPRITE_FRAG = `
  uniform vec3 uColor;
  uniform vec3 uColorLight;
  uniform float uGain;
  uniform float uSharp;
  uniform float uLight;
  void main() {
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float d = dot(c, c);
    if (d > 1.0) discard;
    float a = clamp(uGain * (exp(-d * uSharp) + exp(-d * 3.0) * 0.25) * (1.0 - d), 0.0, 1.0);
    vec3 col = mix(mix(uColor, vec3(1.0), exp(-d * uSharp)), uColorLight, uLight);
    gl_FragColor = vec4(col * a, a);
  }
`;

// Backdrop plane (camera facing, not rotated): soft halo around the sphere (blue glow on dark, light
// blue on light), drawn straight over the page. Premultiplied normal blending.
const BACK_VERT = `
  varying vec2 vUv;
  void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }
`;
const BACK_FRAG = `
  uniform float uExtent;
  uniform float uHaloA;
  uniform vec3 uHaloColor;
  uniform float uFill; // inner tint level
  uniform float uGlowFall; // outer glow decay (wider on light)
  varying vec2 vUv;
  void main() {
    float r = length(vUv - 0.5) * uExtent; // world units from the center
    // Halo: glow hugging the silhouette, a faint fill inside.
    float h = r > 1.0 ? exp(-(r - 1.0) * uGlowFall) : uFill + (1.0 - uFill) * pow(r, 6.0);
    float a = uHaloA * h * (1.0 - smoothstep(1.3, uExtent * 0.5, r));
    gl_FragColor = vec4(uHaloColor * a, a);
  }
`;

// ------------------------------------------------------------------------------------- helpers

/** Small seeded PRNG so the layout is the same on every load. */
function mulberry32(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function themeName() {
  return document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
}

function randomDir(rand, out, o) {
  const u = rand() * 2 - 1;
  const th = rand() * Math.PI * 2;
  const s = Math.sqrt(1 - u * u);
  out[o] = s * Math.cos(th); out[o + 1] = u; out[o + 2] = s * Math.sin(th);
}

function gauss(rand) {
  return Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
}

/** Irregular elongated bipyramid: two apexes and a jittered ring of six. Returns vertices + edges. */
function buildCrystal(rand) {
  const verts = [[0.05, 1.0, 0.04], [-0.06, -0.82, -0.03]];
  const ring = 6;
  for (let i = 0; i < ring; i++) {
    const a = (i / ring) * Math.PI * 2 + (rand() - 0.5) * 0.45;
    const r = 0.34 + rand() * 0.16;
    verts.push([Math.cos(a) * r, 0.1 + (rand() - 0.5) * 0.16, Math.sin(a) * r]);
  }
  const edges = [];
  for (let i = 0; i < ring; i++) {
    const v = 2 + i;
    edges.push([0, v], [1, v], [v, 2 + ((i + 1) % ring)]);
  }
  return { verts, edges };
}

// ------------------------------------------------------------------------------------- scene

function init() {
  const renderer = new WebGLRenderer({ canvas, alpha: true, premultipliedAlpha: true, antialias: false,
    powerPreference: "low-power" }); // throws without WebGL -> CSS orb fallback
  renderer.setClearColor(0x000000, 0);

  const scene = new Scene();
  const camera = new PerspectiveCamera(FOV, 1, 0.1, 20);
  camera.position.set(0, 0, CAMERA_Z);

  const rand = mulberry32(20261204);
  const shared = { uTime: { value: 0 }, uScale: { value: 1 }, uGain: { value: 1 }, uLight: { value: 0 } };
  const additive = { transparent: true, depthWrite: false, depthTest: false, blending: AdditiveBlending,
    premultipliedAlpha: true };
  const disposables = [];
  const track = (...o) => { disposables.push(...o); return o[0]; };

  // Backdrop (halo).
  const EXTENT = 3.4;
  const backMat = track(new ShaderMaterial({ transparent: true, depthWrite: false, depthTest: false,
    blending: NormalBlending, premultipliedAlpha: true, vertexShader: BACK_VERT, fragmentShader: BACK_FRAG,
    uniforms: { uExtent: { value: EXTENT }, uHaloA: { value: 0 }, uHaloColor: { value: new Vector3() },
      uFill: { value: 0.25 }, uGlowFall: { value: 7 } } }));
  const backdrop = new Mesh(track(new PlaneGeometry(EXTENT, EXTENT)), backMat);
  backdrop.renderOrder = 0;

  // Dots: 86% on the shell (slightly fuzzy), 8% halo sparks, 6% inner dust.
  const dotSeed = new Float32Array(DOT_COUNT * 4);
  const dotShell = new Float32Array(DOT_COUNT * 2);
  for (let i = 0; i < DOT_COUNT; i++) {
    randomDir(rand, dotSeed, i * 4);
    dotSeed[i * 4 + 3] = rand();
    const k = rand();
    if (k < 0.86) { dotShell[i * 2] = 1 + gauss(rand) * 0.012; dotShell[i * 2 + 1] = 0; }
    else if (k < 0.94) { dotShell[i * 2] = 1 + rand() * 0.05; dotShell[i * 2 + 1] = 1; }
    else { dotShell[i * 2] = 0.35 + rand() * 0.55; dotShell[i * 2 + 1] = 2; }
  }
  const dotGeo = track(new BufferGeometry());
  dotGeo.setAttribute("position", new BufferAttribute(new Float32Array(DOT_COUNT * 3), 3)); // unused
  dotGeo.setAttribute("aSeed", new BufferAttribute(dotSeed, 4));
  dotGeo.setAttribute("aShell", new BufferAttribute(dotShell, 2));
  const dotMat = track(new ShaderMaterial({ ...additive, vertexShader: DOT_VERT, fragmentShader: DOT_FRAG,
    uniforms: shared }));
  const dots = new Points(dotGeo, dotMat);
  dots.frustumCulled = false;

  // Streaks: head and tail vertices share the seed; the shader evaluates the tail earlier in time.
  const stSeed = new Float32Array(STREAK_COUNT * 2 * 4);
  const stInfo = new Float32Array(STREAK_COUNT * 2 * 2);
  const tmp = new Float32Array(3);
  for (let i = 0; i < STREAK_COUNT; i++) {
    randomDir(rand, tmp, 0);
    const w = rand();
    const r = rand() < 0.85 ? 1 + gauss(rand) * 0.01 : 0.6 + rand() * 0.35;
    for (let e = 0; e < 2; e++) {
      const v = i * 2 + e;
      stSeed.set([tmp[0], tmp[1], tmp[2], w], v * 4);
      stInfo[v * 2] = r; stInfo[v * 2 + 1] = e;
    }
  }
  const stGeo = track(new BufferGeometry());
  stGeo.setAttribute("position", new BufferAttribute(new Float32Array(STREAK_COUNT * 2 * 3), 3)); // unused
  stGeo.setAttribute("aSeed", new BufferAttribute(stSeed, 4));
  stGeo.setAttribute("aStreak", new BufferAttribute(stInfo, 2));
  const stMat = track(new ShaderMaterial({ ...additive, vertexShader: STREAK_VERT,
    fragmentShader: STREAK_FRAG, uniforms: shared }));
  const streaks = new LineSegments(stGeo, stMat);
  streaks.frustumCulled = false;

  const sphere = new Group();
  sphere.add(dots, streaks);

  // Crystal: ribbons for edges, sprites at the vertices, one soft core glow.
  const { verts, edges } = buildCrystal(rand);
  const eA = new Float32Array(edges.length * 4 * 3);
  const eB = new Float32Array(edges.length * 4 * 3);
  const eC = new Float32Array(edges.length * 4 * 2);
  const eIdx = [];
  edges.forEach(([a, b], i) => {
    const corners = [[0, -1], [0, 1], [1, -1], [1, 1]];
    corners.forEach((c, j) => {
      const v = i * 4 + j;
      eA.set(verts[a], v * 3); eB.set(verts[b], v * 3); eC.set(c, v * 2);
    });
    const o = i * 4;
    eIdx.push(o, o + 1, o + 2, o + 2, o + 1, o + 3);
  });
  const edgeGeo = track(new BufferGeometry());
  edgeGeo.setAttribute("position", new BufferAttribute(eA.slice(), 3)); // for bounds only
  edgeGeo.setAttribute("aA", new BufferAttribute(eA, 3));
  edgeGeo.setAttribute("aB", new BufferAttribute(eB, 3));
  edgeGeo.setAttribute("aCorner", new BufferAttribute(eC, 2));
  edgeGeo.setIndex(eIdx);
  const edgeMat = track(new ShaderMaterial({ ...additive, side: DoubleSide, vertexShader: EDGE_VERT, fragmentShader: EDGE_FRAG,
    uniforms: { uRes: { value: new Vector2(1, 1) }, uWidth: { value: 5 }, uPulse: { value: 1 },
      uLight: shared.uLight } }));
  const edgeMesh = new Mesh(edgeGeo, edgeMat);
  edgeMesh.frustumCulled = false;

  const vGeo = track(new BufferGeometry());
  vGeo.setAttribute("position", new BufferAttribute(new Float32Array(verts.flat()), 3));
  vGeo.setAttribute("aSize", new BufferAttribute(new Float32Array(verts.map(() => 0.16)), 1));
  const vMat = track(new ShaderMaterial({ ...additive, vertexShader: SPRITE_VERT, fragmentShader: SPRITE_FRAG,
    uniforms: { uScale: shared.uScale, uColor: { value: new Vector3(0.5, 0.88, 1.0) }, uGain: { value: 0.9 },
      uSharp: { value: 26 }, uColorLight: { value: new Vector3(0.16, 0.64, 1.0) }, uLight: shared.uLight,
      uSizeMul: { value: 1 } } }));
  const vertSprites = new Points(vGeo, vMat);

  const coreGeo = track(new BufferGeometry());
  coreGeo.setAttribute("position", new BufferAttribute(new Float32Array(3), 3));
  coreGeo.setAttribute("aSize", new BufferAttribute(new Float32Array([1.5]), 1));
  const coreMat = track(new ShaderMaterial({ ...additive, vertexShader: SPRITE_VERT, fragmentShader: SPRITE_FRAG,
    uniforms: { uScale: shared.uScale, uColor: { value: new Vector3(0.2, 0.55, 1.0) }, uGain: { value: 0.22 },
      uSharp: { value: 7 }, uColorLight: { value: new Vector3(0.3, 0.74, 1.0) }, uLight: shared.uLight,
      uSizeMul: { value: 1 } } }));
  const core = new Points(coreGeo, coreMat);

  const crystal = new Group();
  crystal.add(edgeMesh, vertSprites);
  crystal.scale.setScalar(0.56);

  const body = new Group();
  body.add(core, crystal, sphere);
  scene.add(backdrop, body);
  const themed = [dotMat, stMat, edgeMat, vMat, coreMat]; // blending follows the theme
  let theme = THEMES.dark;

  // ----------------------------------------------------------------------------------- theme/size

  function applyTheme() {
    const th = THEMES[themeName()];
    const light = th.light > 0.5;
    theme = th;
    backMat.uniforms.uHaloA.value = th.haloA;
    backMat.uniforms.uHaloColor.value.fromArray(th.haloColor);
    backMat.uniforms.uFill.value = th.fill;
    backMat.uniforms.uGlowFall.value = th.glowFall;
    shared.uGain.value = th.gain;
    shared.uLight.value = th.light;
    themed.forEach((m) => { m.blending = light ? NormalBlending : AdditiveBlending; });
    dotGeo.setDrawRange(0, th.dots);
    stGeo.setDrawRange(0, th.streaks * 2);
    vMat.uniforms.uSizeMul.value = light ? 0.6 : 1;
    coreMat.uniforms.uGain.value = light ? 0.2 : 0.22;
  }

  function resize() {
    const w = Math.max(1, canvas.clientWidth);
    const h = Math.max(1, canvas.clientHeight);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      renderer.setPixelRatio(dpr);
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    }
    // World-size -> pixel scale for point sprites (drawing-buffer pixels at distance 1).
    shared.uScale.value = canvas.height / (2 * Math.tan((FOV * Math.PI) / 360));
    edgeMat.uniforms.uRes.value.set(canvas.width, canvas.height);
    edgeMat.uniforms.uWidth.value = theme.edgeWidth * dpr * Math.max(canvas.clientHeight / 210, 0.6);
  }

  // ----------------------------------------------------------------------------------- loop

  const reducedMotion = window.matchMedia ? window.matchMedia("(prefers-reduced-motion: reduce)") : null;
  let simTime = 0;
  let lastNow = 0;
  let rafId = 0;
  let onScreen = true;
  let alive = true;

  function draw(t) {
    shared.uTime.value = t;
    sphere.rotation.set(0.32, t * 0.07, 0.12);
    crystal.rotation.set(0.25 + 0.18 * Math.sin(t * 0.23), t * -0.31, 0.2 * Math.sin(t * 0.17));
    edgeMat.uniforms.uPulse.value = 0.85 + 0.2 * Math.sin(t * 1.4);
    vMat.uniforms.uGain.value = (0.75 + 0.2 * Math.sin(t * 1.4)) * theme.glint;
    resize();
    renderer.render(scene, camera);
  }

  function animating() {
    return alive && onScreen && !document.hidden && !(reducedMotion && reducedMotion.matches);
  }

  function frame(now) {
    rafId = 0;
    const dt = lastNow ? Math.min((now - lastNow) / 1000, 0.05) : 0.016; // no jump after a pause
    lastNow = now;
    simTime += dt;
    draw(simTime);
    if (animating()) rafId = requestAnimationFrame(frame);
  }

  function update() {
    if (!alive) return;
    if (animating()) {
      if (!rafId) { lastNow = 0; rafId = requestAnimationFrame(frame); }
      return;
    }
    if (rafId) cancelAnimationFrame(rafId);
    rafId = 0;
    if (onScreen && !document.hidden && reducedMotion && reducedMotion.matches) draw(STILL_TIME);
  }

  function dispose() {
    alive = false;
    if (rafId) cancelAnimationFrame(rafId);
    rafId = 0;
    disposables.forEach((o) => o.dispose());
    renderer.dispose();
  }

  applyTheme();
  if ("IntersectionObserver" in window) {
    new IntersectionObserver((entries) => {
      onScreen = entries[entries.length - 1].isIntersecting;
      update();
    }).observe(canvas);
  }
  document.addEventListener("visibilitychange", update);
  if (reducedMotion && reducedMotion.addEventListener) reducedMotion.addEventListener("change", update);
  new MutationObserver(() => {
    applyTheme();
    if (!animating() && alive && onScreen && !document.hidden) {
      draw(reducedMotion && reducedMotion.matches ? STILL_TIME : simTime); // refresh a paused frame
    }
  }).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  canvas.addEventListener("webglcontextlost", (e) => {
    e.preventDefault();
    wrap.classList.remove("webgl"); // show the CSS orb again
    dispose();
  });

  simTime = 3; // start mid-flow so streaks are already spread out
  draw(simTime);
  wrap.classList.add("webgl");
  wrap.dataset.renderer = "three"; // lets tests/screenshots tell three.js from the CSS fallback
  update();
}

if (canvas && wrap) {
  try {
    init();
  } catch (err) {
    console.warn("orb disabled (CSS fallback):", err && err.message ? err.message : err);
    wrap.classList.remove("webgl");
  }
}
