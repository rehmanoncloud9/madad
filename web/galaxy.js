import * as THREE from 'three';
import { OrbitControls } from './vendor/jsm/controls/OrbitControls.js';
import { EffectComposer } from './vendor/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from './vendor/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from './vendor/jsm/postprocessing/UnrealBloomPass.js';
import { OutputPass } from './vendor/jsm/postprocessing/OutputPass.js';

let still = false; try { still = localStorage.getItem('madad.calm') === 'true'; } catch { /* keep the default */ }
export const calm = still || matchMedia('(prefers-reduced-motion: reduce)').matches;
export const ease = t => t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
const out = t => 1 - Math.pow(1 - t, 4);
// Nebula light for the explore view; memory colours replace it in Remember.
const HUES = ['#86aef5', '#f2bd86', '#a999ee', '#74cdc1', '#ee9aa0', '#dfcd94',
  '#92c6ee', '#cd9fd9', '#9bd3a4', '#eea67c', '#8497ee'];

const VERT = `
attribute vec3 chaos, tint; attribute float seed, hit, mute; attribute vec4 mem; // s, age, s2, age2
uniform float uMorph, uDay, uMem, uPlan, uTime, uPx, uFocus, uDim; attribute float course;
varying vec3 vC; varying float vA;
// FSRS-4.5 forgetting curve: R = (1 + 19/81 * t / S) ^ -0.5
float recall(float s, float age){ return s < .01 ? -1. : pow(1. + .2345679 * max(age + uDay, 0.) / s, -.5); }
vec3 heat(float r){ // a cooling star: blue-white, white, amber, ember
  vec3 c = mix(vec3(.42,.06,.02), vec3(1.,.34,.07), smoothstep(.30,.62,r));
  c = mix(c, vec3(1.,.80,.48), smoothstep(.62,.80,r));
  c = mix(c, vec3(.93,.95,1.), smoothstep(.78,.90,r));
  return mix(c, vec3(.60,.76,1.), smoothstep(.90,.99,r)); }
void main(){
  float m = clamp(uMorph * 1.6 - seed * .6, 0., 1.); m = m * m * (3. - 2. * m);
  vec3 p = mix(chaos, position, m);
  float swirl = (1. - m) * uTime * .012; float c = cos(swirl), s = sin(swirl);
  p.xz = mat2(c, -s, s, c) * p.xz;
  p += .22 * sin(uTime * .5 + seed * vec3(40., 71., 97.));
  float a = recall(mem.x, mem.y), b = recall(mem.z, mem.w);
  float r = mix(a < 0. ? 0. : a, b < 0. ? 0. : b, uPlan);
  float known = mix(step(0., a), step(0., b), uPlan);
  vec3 mc = mix(vec3(.10,.13,.20), heat(r), known);
  float ml = mix(.22, .18 + 1.25 * smoothstep(.35, .95, r), known);
  float off = step(-.5, uFocus) * step(.5, abs(course - uFocus));
  float tw = .82 + .18 * sin(uTime * (1. + seed * 2.) + seed * 60.);
  vec3 wild = mix(vec3(1., .80, .56), vec3(.56, .70, 1.), smoothstep(4., 105., length(chaos.xz)));
  vC = mix(mix(wild, tint, m), mc, uMem);
  vA = mix(.62 + seed * .4 + .5 * pow(seed, 14.), ml * .62, uMem) * tw * (1. - .9 * off) * (1. - .93 * mute) * (1. - .72 * uDim * (1. - hit));
  vC = mix(vC, vec3(1.), hit * .85); vA = mix(vA, 1.0 + .25 * sin(uTime * 3.), hit);
  vec4 mv = modelViewMatrix * vec4(p, 1.);
  gl_Position = projectionMatrix * mv;
  gl_PointSize = clamp(uPx * (.85 + .8 * seed + 3.2 * pow(seed, 16.) + hit * 3.4) * 235. / -mv.z, 1.5 * uPx, 30. * uPx);
}`;
const FRAG = `
varying vec3 vC; varying float vA;
void main(){ float d = length(gl_PointCoord - .5) * 2.; if (d > 1.) discard;
  float k = exp(-d * d * 34.), g = .34 * exp(-d * d * 5.) + .95 * k; gl_FragColor = vec4(mix(vC, vec3(1.), k * .55) * vA * g, 1.); }`;

export class Galaxy {
  constructor(el, meta, buffer) {
    this.meta = meta; this.el = el; this.tweens = new Set(); this.labels = []; this.cards = [];
    this.r = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' });
    this.r.toneMapping = THREE.ACESFilmicToneMapping; this.r.toneMappingExposure = 1.05;
    el.append(this.r.domElement);
    this.scene = new THREE.Scene();
    this.cam = new THREE.PerspectiveCamera(48, 1, .1, 2000);
    this.cam.position.set(58, 88, 150);
    this.ctl = new OrbitControls(this.cam, this.r.domElement);
    Object.assign(this.ctl, { enableDamping: true, dampingFactor: .06, autoRotate: !calm, autoRotateSpeed: .22, minDistance: 6, maxDistance: 900, enablePan: false });
    this.scene.add(new THREE.HemisphereLight(0xbfd4ff, 0x0a0d14, 1.6));
    const key = new THREE.DirectionalLight(0xffffff, 2.2); key.position.set(60, 120, 90); this.scene.add(key);
    this.#stars(buffer); this.#heavens(); this.#nebulae(); this.#links();
    this.ctl.target.set(-34, -22, 10); this.ctl.autoRotate = false;
    this.composer = new EffectComposer(this.r);
    this.composer.addPass(new RenderPass(this.scene, this.cam));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(512, 512), .48, .62, .16);
    this.composer.addPass(this.bloom); this.composer.addPass(new OutputPass());
    this.last = performance.now(); this.slow = 0; this.scale = Math.min(devicePixelRatio, 1.5);
    this.#resize(); addEventListener('resize', () => this.#resize());
    this.#pick(); this.r.setAnimationLoop(() => this.#frame());
  }

  // Every passage you have, before it is sorted: one turning galaxy.
  #spiral(i) {
    const g = () => (Math.random() + Math.random() + Math.random() + Math.random() - 2) / 2, t = Math.pow(Math.random(), .72), R = 1 + t * 138, bulge = Math.exp(-R / 16);
    if (Math.random() < .2) { const r = 30 * Math.pow(Math.random(), 1.6), a = Math.random() * 6.283; return [r * Math.cos(a), g() * 9 * Math.exp(-r / 14), r * Math.sin(a)]; }
    const a = (i % 2) * Math.PI + (i % 5 === 0 ? 1.2 : 0) + Math.log(1 + R / 9) * 2.15, w = 3 + R * .12; return [Math.cos(a) * R + g() * w, g() * (1.6 + 9 * bulge), Math.sin(a) * R + g() * w];
  }
  #stars(buffer) {
    const n = this.meta.stars, v = new DataView(buffer);
    const pos = new Float32Array(n * 3), chaos = new Float32Array(n * 3), tint = new Float32Array(n * 3);
    const seed = new Float32Array(n), course = new Float32Array(n); this.cons = new Uint16Array(n);
    const col = new THREE.Color();
    this.meta.courses.forEach((c, ci) => {
      for (let i = c.offset; i < c.offset + c.count; i++) {
        for (let k = 0; k < 3; k++) pos[i * 3 + k] = v.getFloat32(i * 14 + k * 4, true);
        this.cons[i] = v.getUint16(i * 14 + 12, true);
        col.set(HUES[(c.hue ?? ci) % HUES.length]).lerp(new THREE.Color('#fff'), (this.cons[i] % 5) * .07);
        col.toArray(tint, i * 3); course[i] = ci; seed[i] = Math.random();
        chaos.set(this.#spiral(i), i * 3);
      }
    });
    this.pos = pos;
    const g = new THREE.BufferGeometry(), add = (k, a, s) => g.setAttribute(k, new THREE.BufferAttribute(a, s));
    add('position', pos, 3); add('chaos', chaos, 3); add('tint', tint, 3); add('seed', seed, 1); add('course', course, 1);
    add('hit', new Float32Array(n), 1); add('mute', new Float32Array(n), 1); add('mem', new Float32Array(n * 4), 4);
    this.u = Object.fromEntries(Object.entries({ uMorph: 0, uDay: 0, uMem: 0, uPlan: 0, uTime: 0, uPx: 1, uFocus: -1, uDim: 0 }).map(([k, x]) => [k, { value: x }]));
    this.points = new THREE.Points(g, new THREE.ShaderMaterial({ uniforms: this.u, vertexShader: VERT, fragmentShader: FRAG, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true }));
    this.points.frustumCulled = false; this.scene.add(this.points);
  }

  // The Milky Way behind everything: drawn once into a picture, then only shown.
  #heavens() {
    const rt = new THREE.WebGLRenderTarget(2048, 1024, { type: THREE.HalfFloatType, depthBuffer: false });
    const mat = new THREE.ShaderMaterial({ depthTest: false, vertexShader: 'varying vec2 v; void main(){ v = uv; gl_Position = vec4(position.xy, 0., 1.); }', fragmentShader: `
      varying vec2 v;
      float h(vec3 p){ p = fract(p * .3183 + .1); p *= 17.; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
      float n(vec3 x){ vec3 i = floor(x), f = fract(x); f = f*f*(3.-2.*f);
        return mix(mix(mix(h(i),h(i+vec3(1,0,0)),f.x),mix(h(i+vec3(0,1,0)),h(i+vec3(1,1,0)),f.x),f.y),mix(mix(h(i+vec3(0,0,1)),h(i+vec3(1,0,1)),f.x),mix(h(i+vec3(0,1,1)),h(i+vec3(1,1,1)),f.x),f.y),f.z); }
      float f(vec3 p){ float a = .5, s = 0.; for (int i = 0; i < 6; i++){ s += a * n(p); p = p * 2.03 + 7.1; a *= .5; } return s; }
      void main(){ float a = (v.x - .5) * 6.28318, b = (v.y - .5) * 3.14159; vec3 d = vec3(cos(b)*cos(a), sin(b), cos(b)*sin(a));
        float w = f(d * 2.4 + 3.), q = dot(d, normalize(vec3(.42, .78, -.46))) + (w - .5) * .34;
        float band = exp(-q * q * 9.), lane = smoothstep(.40, .66, f(d * 5.2 + 11.)) * exp(-q * q * 60.);
        float glow = band * (.35 + 1.1 * pow(f(d * 4.1 + 20.), 1.6)) * (1. - .78 * lane);
        vec3 c = mix(vec3(.020, .031, .070), vec3(.088, .066, .062), smoothstep(.25, .8, glow * (0.55 + .7 * f(d * 1.7))));
        vec3 o = vec3(.0016, .0024, .0058) + c * glow * .8;
        o += (h(d * 913.) - .5) * .0016; gl_FragColor = vec4(max(o, 0.), 1.); }` });
    const sc = new THREE.Scene(); sc.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), mat)); const tm = this.r.toneMapping; this.r.toneMapping = THREE.NoToneMapping;
    this.r.setRenderTarget(rt); this.r.render(sc, new THREE.Camera()); this.r.setRenderTarget(null); this.r.toneMapping = tm; mat.dispose();
    this.dome = new THREE.Mesh(new THREE.SphereGeometry(1100, 64, 32), new THREE.MeshBasicMaterial({ map: rt.texture, side: THREE.BackSide, depthWrite: false })); this.dome.renderOrder = -2; this.scene.add(this.dome);
    // Dust for the opening only; it blows away when the stars find their places.
    const D = 14000, dp = new Float32Array(D * 3), dc = new Float32Array(D * 3), warm = new THREE.Color('#ffd2a0'), cold = new THREE.Color('#8fb0ff'), dk = new THREE.Color();
    for (let i = 0; i < D; i++) { const s = this.#spiral(i); dp.set(s, i * 3); dk.copy(warm).lerp(cold, Math.min(1, Math.hypot(s[0], s[2]) / 80)).multiplyScalar(.1 + .3 * Math.random()).toArray(dc, i * 3); }
    const dg = new THREE.BufferGeometry(); dg.setAttribute('position', new THREE.BufferAttribute(dp, 3)); dg.setAttribute('color', new THREE.BufferAttribute(dc, 3));
    this.dust = new THREE.Points(dg, new THREE.PointsMaterial({ map: this.#glowMap(), size: 2.6, vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false })); this.dust.frustumCulled = false; this.scene.add(this.dust);
    this.core = new THREE.Sprite(new THREE.SpriteMaterial({ map: this.#glowMap(), color: 0xffcf98, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false })); this.core.scale.setScalar(62); this.scene.add(this.core);
    const N = 2600, p = new Float32Array(N * 3), c = new Float32Array(N * 3), col = new THREE.Color();
    for (let i = 0; i < N; i++) { const u = Math.random() * 2 - 1, a = Math.random() * 6.283, R = 520 + Math.random() * 420, q = Math.sqrt(1 - u * u); p.set([R * q * Math.cos(a), R * u, R * q * Math.sin(a)], i * 3); col.set(Math.random() < .18 ? '#ffd9b0' : '#cfdfff').multiplyScalar(.1 + .9 * Math.pow(Math.random(), 4)); col.toArray(c, i * 3); }
    const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(p, 3)); geo.setAttribute('color', new THREE.BufferAttribute(c, 3));
    this.far = new THREE.Points(geo, new THREE.PointsMaterial({ map: this.#glowMap(), size: 3.4, vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false })); this.far.frustumCulled = false; this.scene.add(this.far);
  }
  // Each topic's own cloud of light, as wide as the notes it holds. It is data:
  // in Remember it cools and goes out with the topic.
  #nebulae() {
    const N = 256, hash = (x, y, k) => { const s = Math.sin(x * 127.1 + y * 311.7 + k * 74.7) * 43758.5453; return s - Math.floor(s); };
    const noise = (x, y, k) => { const X = Math.floor(x), Y = Math.floor(y), u = x - X, v = y - Y, a = u * u * (3 - 2 * u), b = v * v * (3 - 2 * v); return (hash(X, Y, k) * (1 - a) + hash(X + 1, Y, k) * a) * (1 - b) + (hash(X, Y + 1, k) * (1 - a) + hash(X + 1, Y + 1, k) * a) * b; };
    const fbm = (x, y, k) => { let s = 0, a = .5; for (let o = 0; o < 5; o++) { s += a * noise(x, y, k + o); x *= 2.07; y *= 2.07; a *= .5; } return s; };
    const maps = [1, 2, 3].map(k => { const c = document.createElement('canvas'); c.width = c.height = N; const x = c.getContext('2d'), im = x.createImageData(N, N);
      for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) { const u = i / N * 2 - 1, v = j / N * 2 - 1, d = Math.hypot(u, v), wx = fbm(u * 2 + 9, v * 2, k * 10), wy = fbm(u * 2, v * 2 + 5, k * 10 + 50), f = fbm(u * 2.4 + wx * 2.2, v * 2.4 + wy * 2.2, k * 20), fall = Math.max(0, 1 - d), o = Math.pow(fall, 1.5) * Math.pow(Math.max(0, f * 1.75 - .42), 1.7) * 2.1, q = (j * N + i) * 4; im.data[q] = im.data[q + 1] = im.data[q + 2] = 255 * Math.min(1, o); im.data[q + 3] = 255; }
      x.putImageData(im, 0, 0); return new THREE.CanvasTexture(c); });
    this.clouds = this.meta.constellations.map((k, i) => { const ci = this.meta.courses.findIndex(c => c.id === k.course), base = new THREE.Color(HUES[(this.meta.courses[ci]?.hue ?? ci) % HUES.length]);
      const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: maps[i % 3], color: base.clone(), rotation: i * 1.7, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false })); s.position.set(...k.pos); s.scale.setScalar(16 + Math.sqrt(k.size) * 1.1); s.renderOrder = -1; this.scene.add(s); return { s, ci, base, id: k.id }; });
    this.mem = [[], []];
  }
  #shade(T) {
    const U = this.u, m = U.uMem.value, plan = U.uPlan.value, day = U.uDay.value, focus = U.uFocus.value, lit = U.uMorph.value * (1 - .8 * U.uDim.value), tmp = this.tmp ||= new THREE.Color();
    const R = e => !e || e.s < .01 ? -1 : Math.pow(1 + .2345679 * Math.max(0, e.age + day) / e.s, -.5);
    for (const c of this.clouds) {
      const a = R(this.mem[0][c.id]), b = this.mem[1][c.id] ? R(this.mem[1][c.id]) : a, r = Math.max(0, a) + (Math.max(0, b) - Math.max(0, a)) * plan, w = r > .9 ? '#9cc4ff' : r > .8 ? '#eef3ff' : r > .62 ? '#ffcc7a' : '#ff6a26';
      c.s.material.color.copy(c.base).lerp(tmp.set(w), m); c.s.material.opacity = lit * (focus >= 0 && focus !== c.ci || this.alone && !this.alone.has(c.ci) ? .12 : 1) * (.1 * (1 - m) + m * .2 * Math.max(0, r - .25)) * (1 + .05 * Math.sin(T * .5 + c.id));
    }
    const wild = Math.max(0, 1 - 1.5 * U.uMorph.value); this.dust.visible = this.core.visible = wild > 0; this.dust.material.opacity = wild; this.core.material.opacity = wild * .5; this.dust.rotation.y = -T * .012;
    this.dome.material.color.setScalar((1 - .5 * U.uDim.value) * (1 - .55 * m)); this.far.material.opacity = .9 * (1 - .5 * U.uDim.value);
  }
  #glowMap() {
    if (this.glow) return this.glow; const c = document.createElement('canvas'); c.width = c.height = 128; const x = c.getContext('2d'), g = x.createRadialGradient(64, 64, 0, 64, 64, 64);
    g.addColorStop(0, 'rgba(255,255,255,1)'); g.addColorStop(.12, 'rgba(255,255,255,.55)'); g.addColorStop(.4, 'rgba(255,255,255,.12)'); g.addColorStop(1, 'rgba(255,255,255,0)'); x.fillStyle = g; x.fillRect(0, 0, 128, 128); return this.glow = new THREE.CanvasTexture(c);
  }

  #links() {
    this.linkGeo = new THREE.BufferGeometry();
    this.linkMat = new THREE.LineBasicMaterial({ color: 0xdfeaff, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false });
    const l = new THREE.Line(this.linkGeo, this.linkMat); l.frustumCulled = false; this.scene.add(l);
  }

  #resize() {
    const w = innerWidth, h = innerHeight;
    this.cam.aspect = w / h; this.cam.updateProjectionMatrix();
    this.r.setPixelRatio(this.scale); this.r.setSize(w, h);
    this.composer.setPixelRatio(this.scale); this.composer.setSize(w, h);
    this.u.uPx.value = this.scale; this.shift(this.shiftX || 0, 0);
  }
  // Slide the sky sideways so a panel never covers what matters.
  shift(x, ms = 700) { const a = this.shiftX || 0; this.tween(ms, t => { this.shiftX = a + (x - a) * t; this.cam.setViewOffset(innerWidth, innerHeight, this.shiftX, 0, innerWidth, innerHeight); }); }

  tween(ms, step, fn = ease) {
    if (calm || ms <= 0) { step(1); return Promise.resolve(); }
    return new Promise(done => this.tweens.add({ t0: performance.now(), ms, step, fn, done }));
  }
  to(name, value, ms = 900) { const a = this.u[name].value; this.gen = this.gen || {}; const id = this.gen[name] = (this.gen[name] || 0) + 1;
    return this.tween(ms, t => { if (this.gen[name] === id) this.u[name].value = a + (value - a) * t; }); }

  fly(target, dist, ms = 1700, dir) {
    const id = this.flight = (this.flight || 0) + 1;
    const p0 = this.cam.position.clone(), t0 = this.ctl.target.clone(), t1 = new THREE.Vector3(...target);
    const d = (dir ? new THREE.Vector3(...dir) : p0.clone().sub(t0)); if (!dir) { d.y = Math.max(d.y, d.length() * .22); } d.normalize();
    const p1 = t1.clone().addScaledVector(d, dist * Math.max(1, 1.6 / this.cam.aspect));
    return this.tween(ms, t => { if (this.flight !== id) return; this.cam.position.lerpVectors(p0, p1, t); this.ctl.target.lerpVectors(t0, t1, t); });
  }
  home(ms = 1800) { this.to('uFocus', -1, 0); this.focused = null; return this.fly(this.#middle(), this.#far() * (document.body.classList.contains('side') ? 1.32 * Math.max(1, .71 / (1 - 420 / Math.max(760, innerWidth))) : 1), ms, [.22, .56, 1]); }
  // Close enough that two courses fill the sky as well as eight.
  #far() { const C = this.#shown(), w = k => Math.max(...C.map(c => c.pos[k] + c.radius)) - Math.min(...C.map(c => c.pos[k] - c.radius)); return C.length ? Math.min(this.meta.arranged ? 520 : 182, Math.max(64, 1.15 * Math.max(w(0), w(2)))) : 182; }
  // A little below the middle of the courses, so none sits under the dock.
  #middle() { const C = this.#shown(); if (!C.length) return [0, 0, 0]; const m = k => { const v = C.map(c => c.pos[k]); return (Math.min(...v) + Math.max(...v)) / 2; }; return [m(0), m(1) * .4 - this.#far() * .055, m(2) + 4]; }
  // One semester: its courses stay lit, the others go dim.
  #shown() { const C = this.meta.courses; return this.alone ? C.filter((c, i) => this.alone.has(i)) : C; }
  only(ids) {
    if (!ids && !this.alone) return; this.alone = ids ? new Set(ids.map(id => this.meta.courses.findIndex(c => c.id === id))) : null;
    const m = this.points.geometry.attributes.mute, q = this.points.geometry.attributes.course.array; for (let i = 0; i < q.length; i++) m.array[i] = this.alone && !this.alone.has(q[i]) ? 1 : 0; m.needsUpdate = true;
  }
  async intro() {
    this.fly(this.#middle(), this.#far(), calm ? 0 : 4200, [.22, .56, 1]);
    await this.to('uMorph', 1, 4200); this.open = true; this.ctl.autoRotate = !calm;
  }
  focusCourse(id) {
    const i = this.meta.courses.findIndex(c => c.id === id); if (i < 0) return this.home();
    const c = this.meta.courses[i]; this.to('uFocus', i, 0); this.focused = id;
    return this.fly(c.pos, c.radius * 3.6);
  }
  starAt(i) { return [0, 1, 2].map(k => this.pos[i * 3 + k]); }

  setHits(list) {
    const a = this.points.geometry.attributes.hit; a.array.fill(0); list.forEach(i => a.array[i] = 1); a.needsUpdate = true;
  }
  clearHits() { this.dropLabels('new'); this.setHits([]); this.to('uDim', 0, 500); this.tween(400, t => this.linkMat.opacity = Math.min(this.linkMat.opacity, 1 - t)); }
  // Join the passages behind an answer into a constellation.
  async constellate(stars) {
    if (!stars.length) return;
    this.to('uFocus', -1, 0); this.focused = null; this.setHits(stars); this.to('uDim', 1, 900);
    const P = stars.map(i => new THREE.Vector3(...this.starAt(i)));
    const left = P.slice(1), path = [P[0]];
    while (left.length) { const last = path.at(-1); left.sort((x, y) => x.distanceTo(last) - y.distanceTo(last)); path.push(left.shift()); }
    const main = P.slice(0, 4), mid = main.reduce((s, p) => s.add(p), new THREE.Vector3()).divideScalar(main.length);
    const spread = Math.max(...main.map(p => p.distanceTo(mid)));
    this.linkMat.opacity = 0;
    await this.fly(mid.toArray(), Math.max(22, spread * 3.4), 2100);
    const pts = path.length > 1 ? new THREE.CatmullRomCurve3(path, false, 'centripetal', .1).getPoints(240) : path;
    this.linkGeo.dispose(); this.linkGeo.setFromPoints(pts); this.linkGeo.setDrawRange(0, 0); this.linkMat.opacity = 1;
    this.tween(1500, t => this.linkGeo.setDrawRange(0, Math.floor(t * pts.length)));
  }

  // New notes fall into the sky, one star at a time, and stay lit.
  async arrive(stars, names = []) {
    if (!stars.length) return;
    const P = stars.map(i => new THREE.Vector3(...this.starAt(i))), few = P.slice(0, 24), mid = few.reduce((s, p) => s.clone().add(p), new THREE.Vector3()).divideScalar(few.length);
    this.to('uFocus', -1, 0); this.focused = null; this.clearHits(); this.to('uDim', 1, 900);
    await this.fly(mid.toArray(), Math.max(26, Math.max(...few.map(p => p.distanceTo(mid))) * 3.2), calm ? 0 : 1600);
    const seen = [], up = new THREE.Vector3(26, 40, 0).applyQuaternion(this.cam.quaternion);
    await Promise.all(few.map(async (p, i) => {
      if (!calm) {
        await new Promise(r => setTimeout(r, i * 160));
        const m = new THREE.Sprite(new THREE.SpriteMaterial({ map: this.#glowMap(), blending: THREE.AdditiveBlending, depthWrite: false })), tail = new THREE.Line(new THREE.BufferGeometry().setFromPoints([p, p]), new THREE.LineBasicMaterial({ color: 0xdfeaff, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false })), from = p.clone().add(up);
        this.scene.add(m, tail);
        await this.tween(900, t => { const q = t * t; m.position.lerpVectors(from, p, q); m.scale.setScalar(5); tail.geometry.setFromPoints([m.position, m.position.clone().lerp(from, .22)]); tail.material.opacity = .8 * (1 - t * .3); });
        this.scene.remove(m, tail); m.material.dispose(); tail.geometry.dispose(); tail.material.dispose(); this.#flash(p, .3);
      }
      seen.push(stars[i]); this.setHits(seen);
    }));
    this.setHits(stars); this.dropLabels('new');
    names.slice(0, 6).forEach(([i, text]) => { const at = this.starAt(i); at[1] += 1.4; this.addLabel(text, at, 'new', () => this.onStar?.(i)); });
  }

  // A course as one line of light, from its first lecture to its last.
  trail(stars) {
    if (stars.length < 2) return;
    this.setHits(stars); this.to('uDim', .75, 900); this.linkMat.opacity = 0;
    const pts = new THREE.CatmullRomCurve3(stars.map(i => new THREE.Vector3(...this.starAt(i))), false, 'centripetal', .4).getPoints(stars.length * 24);
    this.linkGeo.dispose(); this.linkGeo.setFromPoints(pts); this.linkGeo.setDrawRange(0, 0); this.linkMat.opacity = 1;
    this.tween(4200, t => this.linkGeo.setDrawRange(0, Math.floor(t * pts.length)));
  }

  // slot 0 is now, slot 1 is after following the plan.
  setMemory(list, slot = 0) {
    const s = [], a = []; list.forEach(m => { s[m.id] = m.s; a[m.id] = m.age; });
    this.mem[slot] = []; list.forEach(m => { this.mem[slot][m.id] = m; });
    const M = this.points.geometry.attributes.mem, o = slot * 2;
    for (let i = 0; i < this.cons.length; i++) { const c = this.cons[i]; if (s[c] !== undefined) { M.array[i * 4 + o] = s[c]; M.array[i * 4 + o + 1] = a[c]; } else if (slot) { M.array[i * 4 + 2] = M.array[i * 4]; M.array[i * 4 + 3] = M.array[i * 4 + 1]; } }
    M.needsUpdate = true;
  }

  // --- files as 3D cards ---
  clearCards() { if (this.bloom) this.tween(500, t => this.bloom.strength += (.48 - this.bloom.strength) * t); this.cards.forEach(c => { this.scene.remove(c); c.material.forEach(m => { m.map?.dispose(); m.dispose(); }); }); this.cards = []; }
  scatter(items) {
    this.clearCards();
    this.bloom.strength = .2; const geo = this.cardGeo ||= new THREE.BoxGeometry(14.5, 18.5, .7);
    items.slice(0, 60).forEach((it, i) => {
      const cv = document.createElement('canvas'); cv.width = 256; cv.height = 326; const x = cv.getContext('2d');
      const bg = x.createLinearGradient(0, 0, 256, 326); bg.addColorStop(0, '#f2f6fd'); bg.addColorStop(1, '#b7c6e0'); x.fillStyle = bg; x.fillRect(0, 0, 256, 326);
      x.fillStyle = '#0a1020'; x.font = '600 54px "Segoe UI Variable Display","Segoe UI",sans-serif'; x.fillText((it.name.split('.').pop() || '').toUpperCase().slice(0, 4), 22, 70);
      x.font = '500 30px "Segoe UI",sans-serif'; x.fillStyle = '#33415c';
      let line = '', y = 196; for (const ch of it.name.replace(/\.[^.]+$/, '').slice(0, 48)) { if (x.measureText(line + ch).width > 212) { x.fillText(line, 22, y); y += 38; line = ''; } line += ch; } x.fillText(line, 22, y);
      const map = new THREE.CanvasTexture(cv); map.colorSpace = THREE.SRGBColorSpace;
      const edge = new THREE.MeshStandardMaterial({ color: 0x8ea3c6, roughness: .3, metalness: .6 }), face = new THREE.MeshStandardMaterial({ map, color: 0x7f8794, roughness: .5, metalness: 0 });
      const mesh = new THREE.Mesh(geo, [edge, edge, edge, edge, face, face]);
      const a = i * 2.4, R = 12 + Math.sqrt(i) * 13;
      mesh.userData = { it, spin: [Math.random() - .5, Math.random() - .5, Math.random() - .5], base: new THREE.Vector3(Math.cos(a) * R, 34 + Math.sin(i * 1.9) * 24, Math.sin(a) * R + 20) };
      mesh.position.copy(mesh.userData.base).multiplyScalar(5); mesh.scale.setScalar(.01);
      this.scene.add(mesh); this.cards.push(mesh);
      const from = mesh.position.clone(); setTimeout(() => this.tween(1400, t => { mesh.position.lerpVectors(from, mesh.userData.base, t); mesh.scale.setScalar(Math.max(.01, t)); }, out), calm ? 0 : i * 45);
    });
    return this.fly([0, 14, 0], 235, 1800, [.1, .38, 1]);
  }
  async sortCards(onEach) {
    const jobs = this.cards.map(async (mesh, i) => {
      await new Promise(r => setTimeout(r, calm ? 0 : i * 190));
      const u = mesh.userData, c = this.meta.courses.find(x => x.id === u.it.course); onEach?.(u.it);
      if (u.it.action !== 'file' || !c) { u.wait = true; return; }
      u.flying = true;
      const a = mesh.position.clone(), b = new THREE.Vector3(...c.pos), mid = a.clone().lerp(b, .5).add(new THREE.Vector3(0, 46, 0)), curve = new THREE.QuadraticBezierCurve3(a, mid, b);
      await this.tween(1500, t => { curve.getPoint(t, mesh.position); mesh.rotation.x += .07; mesh.rotation.y += .1; mesh.scale.setScalar(Math.max(.01, 1 - Math.pow(t, 3))); });
      mesh.visible = false; this.#flash(b);
    });
    await Promise.all(jobs);
  }
  #flash(at, big = 1) {
    const m = new THREE.Sprite(new THREE.SpriteMaterial({ map: this.#glowMap(), blending: THREE.AdditiveBlending, depthWrite: false }));
    m.position.copy(at); this.scene.add(m);
    this.tween(900, t => { m.scale.setScalar((8 + t * 42) * big); m.material.opacity = 1 - t; }, out).then(() => { this.scene.remove(m); m.material.dispose(); });
  }

  #pick() {
    let x, y; const el = this.r.domElement;
    el.addEventListener('pointerdown', e => { x = e.clientX; y = e.clientY; this.flight = (this.flight || 0) + 1; this.ctl.autoRotate = false; });
    el.addEventListener('pointerup', e => {
      if (!this.open || Math.hypot(e.clientX - x, e.clientY - y) > 5) return;
      const m = new THREE.Matrix4().multiplyMatrices(this.cam.projectionMatrix, this.cam.matrixWorldInverse), v = new THREE.Vector3(); let best = 14 * 14, hit = -1;
      for (let i = 0; i < this.cons.length; i++) {
        v.fromArray(this.pos, i * 3).applyMatrix4(m); if (v.z > 1) continue;
        const dx = (v.x * .5 + .5) * innerWidth - e.clientX, dy = (-v.y * .5 + .5) * innerHeight - e.clientY, d = dx * dx + dy * dy;
        if (d < best) { best = d; hit = i; }
      }
      if (hit >= 0) this.onStar?.(hit); else if (e.button === 0) this.onEmpty?.();
    });
  }

  addLabel(text, at, cls, onClick, first) {
    const b = document.createElement(onClick ? 'button' : 'div'); b.className = 'label ' + cls; b.textContent = text; b.tabIndex = -1;
    if (onClick) b.onclick = onClick; this.el.append(b); const l = { b, at: new THREE.Vector3(...at), cls }; first ? this.labels.unshift(l) : this.labels.push(l); if (cls === 'course') l.ci = this.labels.filter(x => x.cls === 'course').length - 1; return l;
  }
  renameLabel(id, text) { const c = this.meta?.courses?.findIndex?.(x => x.id === id); const l = this.labels.filter(l => l.cls === 'course')[c ?? -1]; if (l) { l.b.textContent = text; l.w = 0; } }
  dropLabels(cls) { this.labels = this.labels.filter(l => l.cls !== cls || l.b.remove()); }

  // Stop drawing while something covers the sky.
  // A slow laptop: no glow, one pixel per pixel.
  light(on) { if (on === !this.bloom.enabled) return; this.clouds.forEach(c => { c.s.visible = !on; }); this.bloom.enabled = !on; this.scale = on ? 1 : Math.min(devicePixelRatio, 1.5); this.r.setPixelRatio(this.scale); this.composer.setPixelRatio(this.scale); }
  rest() { this.r.setAnimationLoop(null); }
  wake() { this.r.setAnimationLoop(() => this.#frame()); }

  #frame() {
    const now = performance.now(), dt = Math.min((now - this.last) / 1000, .1); this.last = now; this.u.uTime.value += calm ? 0 : dt;
    for (const w of this.tweens) { const t = Math.min(1, (now - w.t0) / w.ms); w.step(w.fn(t)); if (t >= 1) { this.tweens.delete(w); w.done(); } }
    this.ctl.update();
    const T = this.u.uTime.value; this.#shade(T); this.dome.position.copy(this.cam.position);
    this.cards.forEach((c, i) => { const u = c.userData; if (u.flying) return; c.rotation.x = Math.sin(T * .6 + i) * .35 * (1 + u.spin[0]); c.rotation.y = Math.sin(T * .45 + i * 2) * .6; c.rotation.z = u.spin[2] * .6; if (c.scale.x > .98) c.position.y = u.base.y + Math.sin(T + i) * 1.6; });
    // Names never sit on one another: the bigger course or topic keeps its place, the other waits.
    const v = this.lv ||= new THREE.Vector3(), taken = [], away = this.meta.arranged && !this.alone && this.labels.filter(l => l.cls === 'term').length > 3 && this.cam.position.distanceTo(this.ctl.target) > 300;
    for (const l of this.labels) {
      v.copy(l.at).project(this.cam); let show = this.open && v.z < 1 && Math.abs(v.x) < 1.02 && v.y < .98 && v.y > (document.body.classList.contains('timed') ? -.52 : -.74) && (l.cls !== 'course' || !this.focused && !away && !(this.alone && !this.alone.has(l.ci))) && (l.cls !== 'term' || !this.focused && !this.alone) && !this.hideLabels;
      if (show) {
        if (!l.w) { l.w = l.b.offsetWidth; l.h = l.b.offsetHeight; }
        const x = (v.x * .5 + .5) * innerWidth, y = (-v.y * .5 + .5) * innerHeight; let at = null;
        for (const dy of l.dy ? [l.dy, 0, -24, 24] : [0, -24, 24]) { const q = [x - l.w / 2 - 4, y + dy - l.h / 2, x + l.w / 2 + 4, y + dy + l.h / 2]; if (!taken.some(t => q[0] < t[2] && q[2] > t[0] && q[1] < t[3] && q[3] > t[1])) { at = q; l.dy = dy; break; } }
        if (at) { taken.push(at); l.b.style.transform = `translate(-50%,-50%) translate(${x.toFixed(1)}px,${(y + l.dy).toFixed(1)}px)`; } else show = false;
      }
      l.b.style.opacity = show ? 1 : 0; l.b.style.pointerEvents = show ? 'auto' : 'none';
    }
    this.composer.render();
    // Keep it smooth on integrated graphics: trade pixels for frames.
    this.slow = document.hidden ? 0 : dt > .034 ? this.slow + 1 : Math.max(0, this.slow - 1);
    if (this.slow > 70 && this.scale > .7) { this.scale = Math.max(.7, this.scale * .8); this.slow = 0; this.#resize(); }
  }
}
