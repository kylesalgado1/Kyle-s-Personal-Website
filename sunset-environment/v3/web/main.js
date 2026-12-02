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
THREE.ShaderChunk.fog_vertex = /* glsl */`
#ifdef USE_FOG
	vFogDepth = length( mvPosition.xyz );
#endif
`;
// v3 GLBs: haze = max * (1 - exp(-(d - near) / scale)); fogNear = near, fogFar = scale.
// (v2 GLBs without haze_scale: linear fog between fogNear and fogFar.)
function hazeFragment(hazeMax) {
  const factor = hazeMax === undefined
    ? 'clamp( ( vFogDepth - fogNear ) / ( fogFar - fogNear ), 0.0, 1.0 )'
    : `${hazeMax.toFixed(5)} * ( 1.0 - exp( - max( vFogDepth - fogNear, 0.0 ) / fogFar ) )`;
  return /* glsl */`
#ifdef USE_FOG
	float fogFactor = ${factor};
	vec3 fogLinearScene = sRGBTransferEOTF( vec4( gl_FragColor.rgb, 1.0 ) ).rgb;
	vec3 fogLinearColor = sRGBTransferEOTF( vec4( fogColor, 1.0 ) ).rgb;
	gl_FragColor.rgb = sRGBTransferOETF( vec4( mix( fogLinearScene, fogLinearColor, fogFactor ), 1.0 ) ).rgb;
#endif
`;
}
THREE.ShaderChunk.fog_fragment = hazeFragment();

// Look-around limits (degrees) around the authored hero camera.
const LOOK = { yaw: 14, pitch: 4.5, ease: 2.2 };

const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5)); // 1.5 keeps alpha-card foliage cheap on laptops
renderer.setSize(innerWidth, innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NoToneMapping; // = Blender "Standard" view transform (plain sRGB)
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
let camera = new THREE.PerspectiveCamera(36, innerWidth / innerHeight, 0.3, 15000);
const clock = new THREE.Clock();
let mixer = null;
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
      THREE.ShaderChunk.fog_fragment = hazeFragment(hz.haze_max);
      scene.fog = new THREE.Fog(color, hz.haze_near, hz.haze_scale);
    } else {
      scene.fog = new THREE.Fog(color, hz.haze_near, hz.haze_far);
    }
  }
  if (hz.environment_intensity) scene.environmentIntensity = hz.environment_intensity;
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
  window.__viewer = { THREE, scene, renderer, gltf, get camera() { return camera; }, mixer };
}, (e) => {
  if (e.total) setStatus(`Loading… ${Math.round((e.loaded / e.total) * 100)}%`);
}, (err) => { setStatus('Load error: ' + err.message); console.error(err); });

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
}
addEventListener('resize', onResize);

let frames = 0, acc = 0;
renderer.setAnimationLoop(() => {
  const dt = Math.min(clock.getDelta(), 0.1);
  mixer?.update(dt);
  steer(dt);
  renderer.render(scene, camera);
  if (DEBUG) {
    frames++; acc += dt;
    if (acc > 1) {
      const i = renderer.info.render;
      setStatus(`${Math.round(frames / acc)} fps · ${renderer.info.render.calls} draws · ${(i.triangles / 1000).toFixed(0)}k tris`);
      frames = 0; acc = 0;
    }
  }
});
