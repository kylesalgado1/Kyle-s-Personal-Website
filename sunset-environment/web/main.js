// Lavender sunset environment viewer.
// - Loads sunset-environment.glb (meshopt-compressed, WebP textures).
// - Lights the scene from its own sky dome (PMREM), like Blender's world light.
// - Display matches Blender's "Standard" view transform (plain sRGB, no tone curve).
// - Plays the looping wind clips (morph targets) baked into the GLB.
// - Subtle look-around: the pointer (or a drag on touch screens) turns the
//   camera a few degrees; limits keep the view inside the modelled area.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';

const params = new URLSearchParams(location.search);
const MODEL = params.get('model') || '../sunset-environment.glb';
const DEBUG = params.has('debug');
const status = document.getElementById('status');

// Haze identical to Blender's "Aerial haze" (mixed in linear light by camera
// distance). Stock three.js Fog uses a smoothstep on view depth and mixes after
// sRGB encoding, which is much weaker at these distances.
THREE.ShaderChunk.fog_pars_vertex = /* glsl */`
#ifdef USE_FOG
	varying float vFogDepth;
	varying float vFogHeight;
#endif
`;
THREE.ShaderChunk.fog_vertex = /* glsl */`
#ifdef USE_FOG
	vFogDepth = length( mvPosition.xyz );
	vFogHeight = ( modelMatrix * vec4( transformed, 1.0 ) ).y;   // world height (Blender Z)
#endif
`;
THREE.ShaderChunk.fog_pars_fragment = /* glsl */`
#ifdef USE_FOG
	uniform vec3 fogColor;
	varying float vFogDepth;
	varying float vFogHeight;
	#ifdef FOG_EXP2
		uniform float fogDensity;
	#else
		uniform float fogNear;
		uniform float fogFar;
	#endif
#endif
`;
// v3 GLBs: haze = max * (1 - exp(-(d - near) / scale)); fogNear = near, fogFar = scale.
// v4 GLBs (haze_hscale): times g(z) = (1 - exp(-u)) / u, u = max(z - z0, 0) / hscale, the mean
// density along the ray of a haze layer that thins with height (valley haze, clearer hilltops).
// (v2 GLBs without haze_scale: linear fog between fogNear and fogFar.)
function hazeFragment(hazeMax, hscale, z0 = 0) {
  let factor = hazeMax === undefined
    ? 'clamp( ( vFogDepth - fogNear ) / ( fogFar - fogNear ), 0.0, 1.0 )'
    : `${hazeMax.toFixed(5)} * ( 1.0 - exp( - max( vFogDepth - fogNear, 0.0 ) / fogFar ) )`;
  if (hazeMax !== undefined && hscale) {
    factor += ` * hazeHeight( max( ( vFogHeight - ${z0.toFixed(3)} ) / ${hscale.toFixed(3)}, 1e-3 ) )`;
  }
  return /* glsl */`
#ifdef USE_FOG
	#define hazeHeight( u ) ( ( 1.0 - exp( - ( u ) ) ) / ( u ) )
	float fogFactor = ${factor};
	// the fragment colour and three.js's fogColor uniform are both in the pass's output space:
	// sRGB on screen, linear in a render target (the lens path)
	bool fogOutLinear = linearToOutputTexel( vec4( 0.5 ) ).r < 0.6;
	vec3 fogLinearScene = fogOutLinear ? gl_FragColor.rgb : sRGBTransferEOTF( vec4( gl_FragColor.rgb, 1.0 ) ).rgb;
	vec3 fogLinearColor = fogOutLinear ? fogColor : sRGBTransferEOTF( vec4( fogColor, 1.0 ) ).rgb;
	vec3 fogMixed = mix( fogLinearScene, fogLinearColor, fogFactor );
	gl_FragColor.rgb = fogOutLinear ? fogMixed : sRGBTransferOETF( vec4( fogMixed, 1.0 ) ).rgb;
#endif
`;
}
THREE.ShaderChunk.fog_fragment = hazeFragment();

// ------------------------------------------------------------------ lens (v4)
// The same phone-camera look as Blender's compositor (src/post.py), in linear light after the haze:
// optical softness (a small binomial-like blur, before everything else), lateral chromatic aberration, veiling glare (a 4.5% mix with a wide Gaussian blur of the frame),
// vignette, and photon-like grain (animated here, static in the Blender stills). The numbers ship
// in the sky dome's extras (lens_*). ?nolens renders straight to the screen.
const FS_VERT = /* glsl */`
  varying vec2 vUv;
  void main() { vUv = uv; gl_Position = vec4( position.xy, 0.0, 1.0 ); }`;
const BLUR_FRAG = /* glsl */`
  uniform sampler2D src; uniform vec2 texel; uniform vec2 dir; uniform float sigma;
  varying vec2 vUv;
  void main() {
    vec3 acc = texture2D( src, vUv ).rgb; float wsum = 1.0;
    for ( int i = 1; i <= 48; i ++ ) {
      float x = float( i );
      if ( x > 3.0 * sigma ) break;
      float w = exp( - 0.5 * x * x / ( sigma * sigma ) );
      acc += w * ( texture2D( src, vUv + dir * texel * x ).rgb + texture2D( src, vUv - dir * texel * x ).rgb );
      wsum += 2.0 * w;
    }
    gl_FragColor = vec4( acc / wsum, 1.0 );
  }`;
const LENS_FRAG = /* glsl */`
  uniform sampler2D tScene, tVeil; uniform vec2 res;
  uniform float ca, veil, vignette, grain, chroma, seed;
  uniform vec2 softTap;     // x: side weight w, y: tap offset t (device px) of the 3-tap bilinear softness kernel
  varying vec2 vUv;
  float hash( vec3 p ) { p = fract( p * 0.1031 ); p += dot( p, p.zyx + 31.32 ); return fract( ( p.x + p.y ) * p.z ); }
  // separable 3x3 bilinear taps: weights (w, 1 - 2w, w) at offsets (-t, 0, +t) per axis
  vec3 soft( vec2 uv ) {
    if ( softTap.x <= 0.0 ) return texture2D( tScene, uv ).rgb;
    vec2 o = softTap.y / res;
    vec3 wv = vec3( softTap.x, 1.0 - 2.0 * softTap.x, softTap.x );
    vec3 acc = vec3( 0.0 );
    for ( int j = 0; j < 3; j ++ ) for ( int i = 0; i < 3; i ++ )
      acc += wv[ i ] * wv[ j ] * texture2D( tScene, uv + vec2( float( i - 1 ), float( j - 1 ) ) * o ).rgb;
    return acc;
  }
  void main() {
    vec2 c = vUv - 0.5;
    vec3 col = vec3( soft( 0.5 + c / ( 1.0 + ca ) ).r, soft( vUv ).g, soft( 0.5 + c / ( 1.0 - ca ) ).b );
    col = mix( col, texture2D( tVeil, vUv ).rgb, veil );
    float asp = res.y / res.x;
    vec2 u = vec2( 2.0 * c.x, 2.0 * c.y * asp );
    col *= 1.0 - vignette * dot( u, u ) / ( 1.0 + asp * asp );
    float amp = grain * sqrt( max( dot( col, vec3( 0.2126, 0.7152, 0.0722 ) ), 0.0 ) );
    vec3 q = vec3( gl_FragCoord.xy, seed );
    float nl = 2.0 * hash( q ) - 1.0;
    vec3 nc = 2.0 * vec3( hash( q + 17.0 ), hash( q + 41.0 ), hash( q + 73.0 ) ) - 1.0;
    gl_FragColor = vec4( col + amp * ( nl + chroma * nc ), 1.0 );
    #include <colorspace_fragment>
  }`;

// Softness: Blender mixes a 3x3 binomial blur ([1 2 1] / 4 per axis, variance 0.5 px^2) in at min(s, 1)
// and a second pass at s - 1, i.e. variance 0.5 s px^2 per axis. Here: 3 bilinear taps per axis,
// weights (w, 1 - 2w, w) at offsets (-t, 0, +t), whose variance is 2 w (t^2 + f (1 - f)), f = frac(t)
// (bilinear filtering spreads a tap). It is matched to 0.5 s dpr^2 (same softness in CSS px on HiDPI
// screens); at s = 1, dpr = 1: w = 0.25, t = 1, exactly Blender's kernel. w <= 0.3 keeps it single-peaked.
function softKernel(s, dpr) {
  if (!(s > 0)) return new THREE.Vector2(0, 0);
  const w = Math.min(0.25 * s, 0.3);
  const target = (0.5 * s * dpr * dpr) / (2 * w);
  const g = (t) => { const f = t - Math.floor(t); return t * t + f * (1 - f); };
  let lo = 0, hi = 4;
  for (let k = 0; k < 40; k++) { const m = 0.5 * (lo + hi); if (g(m) < target) lo = m; else hi = m; }
  return new THREE.Vector2(w, 0.5 * (lo + hi));
}

function makeLens(ud) {
  const p = {
    soften: ud.lens_soften ?? 0,
    ca: ud.lens_ca ?? 0, veil: ud.lens_veil ?? 0, radius: ud.lens_veil_radius ?? 0.03,
    vignette: ud.lens_vignette ?? 0, grain: ud.lens_grain ?? 0, chroma: ud.lens_grain_chroma ?? 0,
  };
  const floatOk = renderer.extensions.has('EXT_color_buffer_float');
  // scene: MSAA (alpha-to-coverage foliage), 8-bit sRGB storage like the screen
  const sceneRT = new THREE.WebGLRenderTarget(1, 1, { samples: 4, colorSpace: THREE.SRGBColorSpace });
  const blurOpts = { type: floatOk ? THREE.HalfFloatType : THREE.UnsignedByteType, depthBuffer: false };
  const blurA = new THREE.WebGLRenderTarget(1, 1, blurOpts);
  const blurB = new THREE.WebGLRenderTarget(1, 1, blurOpts);
  const quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2));
  quad.frustumCulled = false;
  const fsScene = new THREE.Scene(); fsScene.add(quad);
  const blurMat = new THREE.ShaderMaterial({
    uniforms: { src: { value: null }, texel: { value: new THREE.Vector2() }, dir: { value: new THREE.Vector2() }, sigma: { value: 1 } },
    vertexShader: FS_VERT, fragmentShader: BLUR_FRAG, depthTest: false, depthWrite: false,
  });
  const lensMat = new THREE.ShaderMaterial({
    uniforms: {
      tScene: { value: sceneRT.texture }, tVeil: { value: blurB.texture }, res: { value: new THREE.Vector2() },
      ca: { value: p.ca }, veil: { value: p.veil }, vignette: { value: p.vignette },
      grain: { value: p.grain }, chroma: { value: p.chroma }, seed: { value: 0 },
      softTap: { value: new THREE.Vector2() },
    },
    vertexShader: FS_VERT, fragmentShader: LENS_FRAG, depthTest: false, depthWrite: false,
  });
  const size = new THREE.Vector2();
  // screenDpr: the display's pixel ratio (for the canvas-upscale compensation); capture() passes 1
  function resize(screenDpr = window.devicePixelRatio || 1) {
    renderer.getDrawingBufferSize(size);
    sceneRT.setSize(size.x, size.y);
    const qw = Math.max(1, Math.round(size.x / 4)), qh = Math.max(1, Math.round(size.y / 4));
    blurA.setSize(qw, qh); blurB.setSize(qw, qh);
    lensMat.uniforms.res.value.copy(size);
    // Blender: Gaussian of radius VEIL_RADIUS * width (sigma = radius / 3), here at quarter resolution
    blurMat.uniforms.sigma.value = Math.max(0.5, (p.radius * size.x) / 3 / 4);
    // when the browser upscales the canvas (devicePixelRatio above the 1.5 cap), that upscale already
    // softens: scale the strength down by the ratio
    const pr = renderer.getPixelRatio();
    lensMat.uniforms.softTap.value.copy(softKernel(p.soften * Math.min(1, pr / screenDpr), pr));
  }
  function pass(mat, target) {
    quad.material = mat;
    renderer.setRenderTarget(target);
    renderer.render(fsScene, quadCam);
  }
  let frame = 0;
  function render(sceneToDraw, cam) {
    renderer.setRenderTarget(sceneRT);
    renderer.render(sceneToDraw, cam);
    const u = blurMat.uniforms;
    u.texel.value.set(1 / blurA.width, 1 / blurA.height);
    u.src.value = sceneRT.texture; u.dir.value.set(1, 0); pass(blurMat, blurA);   // downsample + blur x
    u.src.value = blurA.texture; u.dir.value.set(0, 1); pass(blurMat, blurB);     // blur y
    lensMat.uniforms.seed.value = (frame++ % 997) + 0.5;
    pass(lensMat, null);
  }
  resize();
  return { render, resize, params: p, uniforms: lensMat.uniforms, targets: { sceneRT, blurA, blurB } };
}

// Look-around limits (degrees) around the authored hero camera.
const LOOK = { yaw: 14, pitch: 4.5, ease: 2.2 };

const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.info.autoReset = false;   // the ?debug counter covers the whole frame (scene + lens passes)
renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5)); // 1.5 keeps alpha-card foliage cheap on laptops
renderer.setSize(innerWidth, innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NoToneMapping; // = Blender "Standard" view transform (plain sRGB)
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
let camera = new THREE.PerspectiveCamera(36, innerWidth / innerHeight, 0.3, 15000);
const clock = new THREE.Clock();
let mixer = null;
let lens = null;      // v4 lens post (built once the GLB's extras are known)
let baseQuat = new THREE.Quaternion();
const look = { x: 0, y: 0, tx: 0, ty: 0 };

function setStatus(text) { if (status) status.textContent = text; }

const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
loader.load(MODEL, (gltf) => {
  scene.add(gltf.scene);
  let dome = null;
  gltf.scene.traverse((o) => {
    if (!o.isMesh) return;
    const label = `${o.name} ${o.parent?.name || ''}`;
    if (/sky[_ ]dome/i.test(label)) {
      dome = o;
      o.material.depthWrite = false;
      o.material.fog = false;
      o.renderOrder = -1;
      o.frustumCulled = false;
    } else if (/sky[_ ]detail/i.test(label)) {
      // v4: high-resolution sky patch over the viewable band, drawn just after the dome
      o.material.depthWrite = false;
      o.material.fog = false;
      o.renderOrder = -0.5;
      o.frustumCulled = false;
      if (o.material.map) o.material.map.anisotropy = Math.min(4, renderer.capabilities.getMaxAnisotropy());
    } else {
      o.frustumCulled = true;
      // alpha-tested foliage/cover: keep crisp, anti-aliased cut-outs
      if (o.material.alphaTest > 0) {
        o.material.alphaToCoverage = true;
        // Mipmapped alpha erodes thin cards at a distance (see-through crowns, thinned
        // straw); a lower cut-off keeps the coverage Cycles shows.
        if (o.material.name === 'Foliage') o.material.alphaTest = 0.32;
        if (o.material.name === 'Ground cover') o.material.alphaTest = 0.3;
      }
      // Ground seen at grazing angles (lot, road, field) smears without anisotropic filtering.
      for (const key of ['map', 'normalMap']) {
        const tex = o.material[key];
        if (tex) tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
      }
    }
  });
  if (dome) {
    // Image-based lighting from the dome itself (works with its custom UV mapping).
    // Lighting-only version of the sky, identical to Blender's world: the per-channel
    // "Light balance" gain, and the Earth's-shadow band behind the viewer (the visible
    // dome mirrors the sunset side, but the real sky opposite the afterglow is cool).
    const skyScene = new THREE.Scene();
    const ud = dome.userData;
    const v3 = (a, d) => new THREE.Vector3(...(a || d));
    const es = ud.earth_shadow || [[0.26, 0.29, 0.44], [0.45, 0.42, 0.52]];
    const domeMat = new THREE.ShaderMaterial({
      side: THREE.DoubleSide,
      uniforms: {
        map: { value: dome.material.map },
        gain: { value: v3(ud.environment_gain, [1, 1, 1]) },
        c0: { value: v3(es[0]) }, c1: { value: v3(es[1]) },
        zenith: { value: v3(ud.zenith_gain, [1, 1, 1]) },
      },
      vertexShader: /* glsl */`
        varying vec2 vUv; varying vec3 vDir;
        void main() {
          vUv = uv;
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vDir = wp.xyz;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }`,
      fragmentShader: /* glsl */`
        uniform sampler2D map; uniform vec3 gain, c0, c1, zenith;
        varying vec2 vUv; varying vec3 vDir;
        void main() {
          vec3 d = normalize(vDir);
          float az = degrees(atan(d.x, -d.z));          // 0 = view direction (Blender +Y)
          float el = degrees(asin(clamp(d.y, -1.0, 1.0)));
          vec3 f = mix(c0, c1, smoothstep(5.0, 8.0, el));
          f = mix(f, vec3(1.0), smoothstep(18.0, 45.0, el));
          vec3 g = mix(vec3(1.0), f, smoothstep(80.0, 150.0, abs(az)));
          g *= mix(vec3(1.0), zenith, smoothstep(25.0, 60.0, el));
          gl_FragColor = vec4(texture2D(map, vUv).rgb * g * gain, 1.0);
        }`,
    });
    const domeCopy = new THREE.Mesh(dome.geometry, domeMat);
    dome.updateWorldMatrix(true, false);
    domeCopy.applyMatrix4(dome.matrixWorld);
    skyScene.add(domeCopy);
    // Lower hemisphere: the lit straw ground (lot, field, dry hills) as Cycles sees it from
    // canopies and walls. A darker mauve here made web foliage ~9 levels bluer than Cycles.
    const ground = new THREE.Mesh(new THREE.CircleGeometry(5000, 48),
      new THREE.MeshBasicMaterial({ color: new THREE.Color().setRGB(ud.ground_srgb?.[0] ?? 0.34, ud.ground_srgb?.[1] ?? 0.26, ud.ground_srgb?.[2] ?? 0.2, THREE.SRGBColorSpace) }));
    ground.rotation.x = -Math.PI / 2; ground.position.y = -2;
    skyScene.add(ground);
    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(skyScene, 0, 0.5, 20000).texture;
    pmrem.dispose();
  }
  // Distance haze, same numbers as Blender's "Aerial haze" compositor group.
  const hz = dome?.userData || {};
  if (hz.haze_far && !params.has('nohaze')) {
    const [r, g, b] = hz.haze_color_srgb;
    const color = new THREE.Color().setRGB(r, g, b, THREE.SRGBColorSpace);
    if (hz.haze_scale) {   // set before the first frame compiles any material
      THREE.ShaderChunk.fog_fragment = hazeFragment(hz.haze_max, hz.haze_hscale, hz.haze_z0 ?? 0);
      scene.fog = new THREE.Fog(color, hz.haze_near, hz.haze_scale);
    } else {
      scene.fog = new THREE.Fog(color, hz.haze_near, hz.haze_far);
    }
  }
  if (hz.environment_intensity) scene.environmentIntensity = hz.environment_intensity;
  if (hz.lens_veil !== undefined && !params.has('nolens')) lens = makeLens(hz);
  if (gltf.cameras.length) {
    camera = gltf.cameras[0];
    camera.near = 0.3; camera.far = 15000;
  }
  camera.updateMatrixWorld();
  camera.getWorldQuaternion(baseQuat);
  // detach the camera from its glTF parent so we can steer it freely
  const pos = camera.getWorldPosition(new THREE.Vector3());
  scene.add(camera);
  camera.position.copy(pos);
  camera.quaternion.copy(baseQuat);

  if (gltf.animations.length) {
    mixer = new THREE.AnimationMixer(gltf.scene);
    for (const clip of gltf.animations) mixer.clipAction(clip).play();
  }
  onResize();
  setStatus(DEBUG ? 'loaded' : '');
  if (params.has('capture')) capture();
  window.__viewer = { THREE, scene, renderer, gltf, get camera() { return camera; }, mixer, get lens() { return lens; } };
}, (e) => {
  if (e.total) setStatus(`Loading… ${Math.round((e.loaded / e.total) * 100)}%`);
}, (err) => { setStatus('Load error: ' + err.message); console.error(err); });

// Dev: ?capture renders the hero view at 1920x1080, pixel ratio 1, wind at t = 0, and POSTs the PNG
// to the dev server (npm run serve), which saves it as previews/browser-threejs.png.
function capture() {
  renderer.setPixelRatio(1);
  renderer.setSize(1920, 1080, false);
  camera.aspect = 16 / 9; camera.fov = camera.userData.baseFov ?? camera.fov; camera.updateProjectionMatrix();
  lens?.resize(1);   // a 1:1 PNG: no display upscale to compensate for
  mixer?.setTime(0);
  camera.quaternion.copy(baseQuat);
  if (lens) lens.render(scene, camera); else renderer.render(scene, camera);
  renderer.domElement.toBlob((blob) => fetch('/__capture', { method: 'POST', body: blob })
    .then((r) => setStatus(r.ok ? 'captured previews/browser-threejs.png' : 'capture failed')), 'image/png');
}

// ---------------------------------------------------------------- look-around
addEventListener('pointermove', (e) => {
  if (e.pointerType === 'touch') return;
  look.tx = (e.clientX / innerWidth) * 2 - 1;
  look.ty = (e.clientY / innerHeight) * 2 - 1;
});
let drag = null;
addEventListener('pointerdown', (e) => { if (e.pointerType === 'touch') drag = { x: e.clientX, y: e.clientY, tx: look.tx, ty: look.ty }; });
addEventListener('pointerup', () => { drag = null; });
addEventListener('pointermove', (e) => {
  if (!drag) return;
  look.tx = THREE.MathUtils.clamp(drag.tx - (e.clientX - drag.x) / (innerWidth * 0.5), -1, 1);
  look.ty = THREE.MathUtils.clamp(drag.ty - (e.clientY - drag.y) / (innerHeight * 0.5), -1, 1);
});

const qYaw = new THREE.Quaternion(), qPitch = new THREE.Quaternion();
const UP = new THREE.Vector3(0, 1, 0), RIGHT = new THREE.Vector3(1, 0, 0);
function steer(dt) {
  const k = 1 - Math.exp(-LOOK.ease * dt);
  look.x += (look.tx - look.x) * k;
  look.y += (look.ty - look.y) * k;
  qYaw.setFromAxisAngle(UP, THREE.MathUtils.degToRad(-look.x * LOOK.yaw));
  qPitch.setFromAxisAngle(RIGHT, THREE.MathUtils.degToRad(-look.y * LOOK.pitch));
  camera.quaternion.copy(qYaw).multiply(baseQuat).multiply(qPitch);
}

function onResize() {
  camera.aspect = innerWidth / innerHeight;
  // keep the horizontal framing on narrow (portrait) screens
  const authoredAspect = 16 / 9;
  if (camera.userData.baseFov === undefined) camera.userData.baseFov = camera.fov;
  const base = camera.userData.baseFov;
  if (camera.aspect < authoredAspect) {
    const hfov = 2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(base) / 2) * authoredAspect);
    camera.fov = Math.min(THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(hfov / 2) / camera.aspect)), 70);
  } else {
    camera.fov = base;
  }
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
  lens?.resize();
}
addEventListener('resize', onResize);

let frames = 0, acc = 0;
renderer.setAnimationLoop(() => {
  const dt = Math.min(clock.getDelta(), 0.1);
  mixer?.update(dt);
  steer(dt);
  renderer.info.reset();
  if (lens) lens.render(scene, camera); else renderer.render(scene, camera);
  if (DEBUG) {
    frames++; acc += dt;
    if (acc > 1) {
      const i = renderer.info.render;
      setStatus(`${Math.round(frames / acc)} fps · ${renderer.info.render.calls} draws · ${(i.triangles / 1000).toFixed(0)}k tris`);
      frames = 0; acc = 0;
    }
  }
});
