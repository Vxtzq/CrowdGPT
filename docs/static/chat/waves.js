/* The symbol on the chat page and its waves. Blue and yellow close into green while the model is sure
   of its next word, and come apart when it hesitates. Without WebGL 2 the page shows the plain symbol. */
{
const N = 18
const VS = `#version 300 es
in vec2 a;void main(){gl_Position=vec4(a,0.,1.);}`
const FS = `#version 300 es
precision highp float;
uniform vec2 R;uniform float D,T,sep,melt,fill,wob,ang,night,calm,fade;uniform vec3 core;uniform vec4 P[${N}];uniform vec4 col;uniform vec3 cB,cY,cG;
out vec4 o;
float hr(vec2 p){p=abs(p);return max(p.y/28.,(28.*p.x+16.*p.y)/728.);}
vec4 grid(vec2 p){p=p.yx;vec2 r=vec2(1.,1.7320508),h=r*.5,a=mod(p,r)-h,b=mod(p-h,r)-h;vec2 g=dot(a,a)<dot(b,b)?a:b;return vec4(g.yx,(p-g).yx);}
float hd(vec2 g){g=abs(g.yx);return max(dot(g,vec2(.5,.8660254)),g.x);}
float hash(vec2 p){p=fract(p*vec2(123.34,345.45)+.137);p+=dot(p,p+34.345);return fract(p.x*p.y);}
void over(inout vec4 c,vec3 k,float a){c=vec4(k*a+c.rgb*(1.-a),a+c.a*(1.-a));}
void main(){
  vec2 f=vec2(gl_FragCoord.x,R.y*D-gl_FragCoord.y)/D;
  vec2 dir=vec2(cos(ang),sin(ang));float off=12.+sep*17.*(1.-.55*calm);
  vec4 c=vec4(0.);
  /* field of cells, lit where a wavefront passes */
  float pitch=20.;vec4 g=grid(f/pitch);vec2 m=g.zw*pitch;
  vec2 sb=m-core.xy+dir*off*core.z,sy=m-core.xy-dir*off*core.z;
  float rb=hr(sb)*28.,ry=hr(sy)*28.,b=0.,y=0.;
  for(int i=0;i<${N};i++){vec4 q=P[i];if(q.y<=0.)continue;
    float fr=q.x*q.w,w=20.+fr*.055,k=q.y*exp(-fr/620.);
    float xb=(rb-fr)/w,xy=(ry-fr)/w;
    if(q.z<.5)b+=k*exp(-xb*xb);if(q.z>-.5)y+=k*exp(-xy*xy);}
  float s=max(b,y),both=min(b,y);
  float near=smoothstep(28.*core.z*1.15,28.*core.z*2.3,hr(m-core.xy)*28.);
  vec2 in0=smoothstep(-50.,30.,m-col.xy)*smoothstep(-50.,30.,col.zw-m);float quiet=mix(1.,.13,in0.x*in0.y);
  float e=clamp(s,0.,1.)*near;
  vec3 k=(cB*(b-both)+cY*(y-both)+cG*both*1.7)/max(.0001,b-both+y-both+both*1.7);
  float rad=.055+.40*smoothstep(0.,1.,e);
  float cell=1.-smoothstep(rad-.75/(pitch*D),rad+.75/(pitch*D),hd(g.xy));
  over(c,mix(mix(vec3(.38,.5,.45),vec3(.5,.62,.56),night),k,smoothstep(.0,.10,e)),cell*mix(.20*near,mix(.62,.80,night),smoothstep(0.,.5,e))*quiet);
  /* the core */
  vec2 p=(f-core.xy)/core.z;
  if(dot(p,p)<16000.){
    float cu=4.7,aa=.8/(core.z*D);vec4 h=grid(p/cu);vec2 mc=h.zw*cu;
    float a=atan(p.y,p.x),rip=wob*.045*(sin(a*3.+T*2.6)+.7*sin(a*5.-T*3.4));
    float hb=hr(p+dir*off)+rip,hy=hr(p-dir*off)-rip,hg=hr(p/(1.-sep*.30))+rip*.4;
    float ae=aa/24.;
    float B=1.-smoothstep(1.-ae,1.+ae,hb),Y=1.-smoothstep(1.-ae,1.+ae,hy),G=1.-smoothstep(1.-ae,1.+ae,hg);
    vec4 q=vec4(0.);over(q,cB,B);over(q,cY,Y);over(q,cG,G);
    float wave=.5+.5*sin(hr(mc)*7.-T*5.2+hash(floor(h.zw*4.+.5)*.25)*.9);
    float size=.5-melt*(.03+.30*wave)-(1.-step(1.,fill))*.05;
    float cov=1.-smoothstep(size-aa/cu,size+aa/cu,hd(h.xy));
    cov=mix(1.,cov,smoothstep(0.,.12,melt+(1.-fill)*4.));
    float when=(1.-(mc.y+28.)/56.)*.72+hash(floor(h.zw*4.+.5)*.25+3.)*.28;
    float have=mix(.13,1.,smoothstep(when-.03,when+.03,fill*1.07-.03));
    over(c,q.rgb/max(q.a,.001),q.a*cov*have);
  }
  o=c*fade;
}`
const UNIFORMS = ['R', 'D', 'T', 'sep', 'melt', 'fill', 'wob', 'ang', 'night', 'calm', 'fade', 'core', 'P', 'col', 'cB', 'cY', 'cG']
const LIGHT = [[0, 160, 220], [255, 214, 0], [0, 134, 0]], DARK = [[47, 169, 224], [242, 204, 12], [46, 158, 74]]
const TURN = 2 * Math.PI

function program(gl) {
  const pr = gl.createProgram()
  for (const [type, src] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, FS]]) {
    const sh = gl.createShader(type)
    gl.shaderSource(sh, src); gl.compileShader(sh)
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh))
    gl.attachShader(pr, sh)
  }
  gl.linkProgram(pr)
  if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(pr))
  gl.useProgram(pr)
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer())
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW)
  const a = gl.getAttribLocation(pr, 'a')
  gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, 2, gl.FLOAT, false, 0, 0)
  return Object.fromEntries(UNIFORMS.map(n => [n, gl.getUniformLocation(pr, n)]))
}

/* stage holds the canvas, hero and dock are the two places the symbol can sit,
   quiet() returns the element whose text the waves should stay faint behind. */
function create({ stage, canvas, hero, dock, quiet, temperature }) {
  const still = matchMedia('(prefers-reduced-motion:reduce)'), dark = matchMedia('(prefers-color-scheme:dark)')
  const S = { x: 0, y: 0, z: 1, vx: 0, vy: 0, vz: 0, sep: 0, melt: 0, wob: 0, ang: 0, fill: 1, calm: 0, fade: 1 }
  const want = { sep: 0, melt: 0, wob: 0, spin: 0, fill: 1, docked: false, calm: false, off: false }
  const zone = [0, 0, 0, 0]
  let gl = null, U = null, pulses = [], running = false, visible = true, last = 0, drawn = 0, clock = 0, nextIdle = 1.2, side = 1, zoned = false
  let mouse = null, settle = false, lastHero = null

  const fail = (why) => { console.warn('Chat waves are off:', why); gl = null; canvas.hidden = true; stage.classList.add('no-waves') }
  try {
    gl = canvas.getContext('webgl2', { alpha: true, premultipliedAlpha: true, antialias: false, powerPreference: 'low-power' })
    if (!gl) throw new Error('no WebGL 2')
    U = program(gl)
  } catch (e) { fail(e.message) }
  canvas.addEventListener('webglcontextlost', () => fail('context lost'))

  const isDark = () => document.documentElement.dataset.theme ? document.documentElement.dataset.theme === 'dark' : dark.matches
  const held = () => still.matches || want.calm
  function target(box) {
    const r = hero.getBoundingClientRect()
    if (!want.docked && r.width > 0 && r.height > 0) {
      lastHero = { x: r.left - box.left + r.width / 2, y: r.top - box.top + r.height / 2, z: r.width / 76 }
      return lastHero
    }
    if (lastHero) return lastHero
    const d = dock.getBoundingClientRect()
    return { x: d.left - box.left + d.width / 2, y: d.top - box.top + d.height / 2, z: Math.min(d.width / 88, d.height / 65) }
  }
  function spring(k, to, dt, stiff, damp) { const v = 'v' + k; S[v] += ((to - S[k]) * stiff - S[v] * damp) * dt; S[k] += S[v] * dt }
  function kick() { if (gl && visible && !want.off && !running && !document.hidden) { running = true; last = 0; requestAnimationFrame(frame) } }

  /* where -1 sends the blue wave, 1 the yellow one, 0 both at once */
  function pulse(strength, where = 0, speed = 330) {
    if (!gl || held()) return
    pulses.push({ t: clock, k: strength, s: where, v: speed })
    if (pulses.length > N) pulses.shift()
    kick()
  }
  function burst(k = 1, speed = 420) { pulse(k, -1, speed); setTimeout(() => pulse(k, 1, speed), 140) }
  function tick(k = .3, speed = 300) { side = -side; pulse(k, side, speed) }

  function frame(now) {
    if (!gl || !visible || want.off || document.hidden) { running = false; return }
    const active = want.melt || want.sep || want.spin || want.fill < 1 || pulses.length || mouse || S.melt > .01 || Math.abs(S.vx) + Math.abs(S.vy) > 1 || Math.abs(S.fade - (want.docked ? 0 : 1)) > .002
    if (!held() && now - drawn < (active ? 0 : 48)) { requestAnimationFrame(frame); return }
    const dt = last ? Math.min(.05, (now - last) / 1000) : .016
    last = now; drawn = now; clock += dt
    const box = stage.getBoundingClientRect(), t = target(box)
    if (settle) { Object.assign(S, t, { vx: 0, vy: 0, vz: 0, sep: 0, melt: 0, wob: 0, ang: 0, fill: 1, calm: want.docked ? 1 : 0, fade: want.docked ? 0 : 1 }); settle = false }   // nothing was drawn for a while, so start from where the symbol belongs
    if (held()) Object.assign(S, t, { sep: 0, melt: 0, wob: 0, ang: 0, fill: want.fill, calm: want.docked ? 1 : 0, fade: want.docked ? 0 : 1 })
    else {
      for (let i = 0; i < 4; i++) { spring('x', t.x, dt / 4, 84, 15.5); spring('y', t.y, dt / 4, 30, 10.5); spring('z', t.z, dt / 4, 58, 14) }
      const e = 1 - Math.exp(-dt * 6)
      let lean = .05 + .05 * Math.sin(clock * 1.1)
      if (mouse && !want.docked) lean += .55 * Math.exp(-Math.hypot(mouse.x - box.left - S.x, mouse.y - box.top - S.y) / 210)
      S.sep += (Math.max(want.sep, lean) - S.sep) * e
      S.melt += (want.melt - S.melt) * e
      S.fill += (want.fill - S.fill) * (1 - Math.exp(-dt * 9))
      if (want.fill === 1 && S.fill > .995) S.fill = 1
      S.wob += (want.wob + temperature() * .16 - S.wob) * e
      S.calm += ((want.docked ? 1 : 0) - S.calm) * e
      const fadeTo = want.docked ? 0 : 1
      S.fade += (fadeTo - S.fade) * (1 - Math.exp(-dt * 5))
      if (Math.abs(S.fade - fadeTo) < .002) S.fade = fadeTo
      if (want.spin) S.ang += dt * want.spin
      else S.ang += (Math.round(S.ang / TURN) * TURN - S.ang) * (1 - Math.exp(-dt * 5))
      if (!want.docked && want.fill === 1 && clock > nextIdle) { burst(.42, 230); nextIdle = clock + 3.6 }
    }
    pulses = pulses.filter(p => (clock - p.t) * p.v < 2300)
    draw(box)
    if (held()) { running = false; return }
    requestAnimationFrame(frame)
  }
  function draw(box) {
    const D = Math.min(devicePixelRatio || 1, 1.5), W = Math.max(1, Math.round(box.width * D)), H = Math.max(1, Math.round(box.height * D))
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H }
    gl.viewport(0, 0, W, H); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT)
    const night = isDark(), colours = night ? DARK : LIGHT
    gl.uniform2f(U.R, W / D, H / D); gl.uniform1f(U.D, D); gl.uniform1f(U.T, clock); gl.uniform1f(U.night, night ? 1 : 0)
    for (const k of ['sep', 'melt', 'fill', 'wob', 'ang', 'calm', 'fade']) gl.uniform1f(U[k], S[k])
    gl.uniform3f(U.core, S.x, S.y, Math.max(.05, S.z))
    ;['cB', 'cY', 'cG'].forEach((k, i) => gl.uniform3f(U[k], ...colours[i].map(v => v / 255)))
    const q = quiet(), to = [q.left - box.left, q.top - box.top, q.right - box.left, q.bottom - box.top]
    for (let i = 0; i < 4; i++) zone[i] += (to[i] - zone[i]) * (zoned ? .12 : 1)
    zoned = true
    gl.uniform4f(U.col, ...zone)
    const a = new Float32Array(N * 4)
    pulses.forEach((p, i) => a.set([clock - p.t, p.k, p.s, p.v], i * 4))
    gl.uniform4fv(U.P, a)
    gl.drawArrays(gl.TRIANGLES, 0, 3)
  }

  function set(values) {
    Object.assign(want, values)
    if (held()) {
      pulses = []
      if (!('calm' in values) && !('docked' in values) && want.fill > S.fill && want.fill - S.fill < .02) return
    }
    kick()
  }
  const rest = () => { settle = want.off || settle; stage.classList.remove('is-working'); set({ sep: 0, melt: 0, wob: 0, spin: 0, fill: 1, calm: false, off: false }) }
  /* The model needs the device to itself. calm draws single frames, only when the symbol has filled a bit more.
     off draws nothing at all, and the page shows the plain symbol in its place. */
  const calm = (on) => { if (want.calm !== on) set({ calm: on }) }
  const off = () => { stage.classList.add('is-working'); set({ calm: true, off: true, sep: 0, melt: 0, wob: 0, spin: 0 }) }
  addEventListener('pointermove', e => {
    const r = hero.getBoundingClientRect()
    const near = e.pointerType === 'mouse' && !want.docked && Math.hypot(e.clientX - r.left - r.width / 2, e.clientY - r.top - r.height / 2) < 420
    mouse = near ? { x: e.clientX, y: e.clientY } : null
  }, { passive: true })
  document.documentElement.addEventListener('pointerleave', () => { mouse = null })
  addEventListener('resize', kick)
  document.addEventListener('visibilitychange', kick)
  still.addEventListener('change', kick); dark.addEventListener('change', kick)
  new MutationObserver(kick).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] })
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; kick() }).observe(stage)
  if (gl) {
    Object.assign(S, target(stage.getBoundingClientRect())); S.z *= .6
    kick(); setTimeout(() => burst(.9), 350)
  }
  return { set, rest, calm, off, pulse, burst, tick, kick }
}
window.CrowdGPTWaves = { create }
}
