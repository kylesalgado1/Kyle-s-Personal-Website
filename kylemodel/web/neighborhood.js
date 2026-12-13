import * as THREE from 'three';
import { MOON_DIRECTION } from './sunset.js';
import { neighborhoodLights } from './neighborhood_lights.js';

// The export bakes crevices into vertex colours, but the ground grid is several
// metres wide under the first houses. Project their footprints and planted
// stems into a small world-space map once. Log depth gives the lot centimetre
// detail and the far end of the subdivision metre detail in the same lookup.
const WIDTH = 512, HEIGHT = 768;
const row = d => (Math.log2(d) - 1) * HEIGHT / 8;  // 2..512 m along -Z

function contactMap(root, key) {
  // R and G store the same contacts with penumbrae pointing away from
  // the sun and moon respectively. Both share one filtered texture fetch.
  const mask = new Uint8Array(WIDTH * HEIGHT * 2);
  const depths = Float32Array.from({ length: HEIGHT }, (_, i) => 2 ** (1 + (i + 0.5) * 8 / HEIGHT));
  function projector(light, stretch, channel) {
    const len = Math.hypot(light.x, light.z) || 1;
    const sx = -light.x / len, sd = light.z / len;  // away from the light in (x, -z)
    // Axis bounds and decay of a half ellipse stretched along the shadow.
    const decay = 1 - 1 / (stretch * stretch);
    const reach = component => Math.sqrt(1 + (stretch * stretch - 1) * Math.max(0, component) ** 2);
    const left = reach(-sx), right = reach(sx), near = reach(-sd), far = reach(sd);

    // Maximum coverage keeps overlapping leaf cards from stacking into black
    // blobs. The short, cooler penumbra falls off more gently away from the light.
    function project(x, d, radius, strength) {
      if (d < 4 || d > 440 || Math.abs(x) >= d) return;
      // Skip coincident stems and duplicate vertices along wall seams.
      const centre = Math.floor(row(d)) * WIDTH + Math.floor((0.5 + x * 0.5 / d) * WIDTH);
      if (mask[2 * centre + channel] >= strength * 0.88) return;
      const r = Math.max(radius, d * 0.008);
      const y0 = Math.max(1, Math.floor(row(d - r * near)));
      const y1 = Math.min(HEIGHT - 2, Math.ceil(row(d + r * far)));
      for (let y = y0; y <= y1; y++) {
        const depth = depths[y], scale = WIDTH / (2 * depth);
        const cx = x * scale + WIDTH / 2 - 0.5, rx = r * scale, dz = (depth - d) / r;
        const start = Math.max(1, Math.ceil(cx - rx * left));
        const end = Math.min(WIDTH - 2, Math.floor(cx + rx * right));
        for (let i = start; i <= end; i++) {
          const dx = (i - cx) / rx, along = Math.max(0, dx * sx + dz * sd);
          const q = dx * dx + dz * dz;
          const core = Math.max(0, 1 - q);
          const tail = Math.max(0, 1 - q + decay * along * along);
          const k = (y * WIDTH + i) * 2 + channel;
          mask[k] = Math.max(mask[k], strength * (0.6 * core * core + 0.4 * tail * tail));
        }
      }
    }
    return { project, sx, sd };
  }

  const sun = projector(key, 2.5, 0);
  const moon = projector(MOON_DIRECTION, 1.75, 1);
  function stamp(x, d, radius, strength) {
    sun.project(x, d, radius, strength);
    moon.project(x, d, radius, strength);
  }

  root.updateWorldMatrix(true, true);
  const p = new THREE.Vector3();
  root.traverse(mesh => {
    if (!mesh.isMesh || !/_(near|mid)_/.test(mesh.name)) return;
    const { attributes, morphAttributes, index } = mesh.geometry;
    const pos = attributes.position;
    const point = i => p.fromBufferAttribute(pos, i).applyMatrix4(mesh.matrixWorld);
    const name = mesh.material.name;
    if (name === 'House concrete' && index) {
      // Foundation strips and front steps. Walk their edges so the gaps between
      // corners of a long foundation receive the same contact as the ends.
      for (let j = 0; j < index.count; j++) {
        const { x, z } = point(index.getX(j));
        point(index.getX(j % 3 === 2 ? j - 2 : j + 1));
        const n = Math.max(1, Math.ceil(Math.hypot(p.x - x, p.z - z) / 1.5));
        for (let i = 0; i < n; i++) stamp(x + (p.x - x) * i / n, -z - (p.z - z) * i / n, 3, 78);
      }
      return;
    }
    const tree = mesh.name.startsWith('Trees_');
    const [a, b] = morphAttributes.position || [];
    // The two sway targets are zero at planted vertices. Sample those for
    // ground contact and a sparser subset of leaves for soft canopy shade.
    let stride, radius, strength;
    if (name === 'Bark') [stride, radius, strength] = [5, tree ? 1.9 : 0.36, 90];
    else if (name === 'Ground cover') [stride, radius, strength] = [5, 0.17, 46];
    else if (name === 'Foliage') [stride, radius, strength] = [tree ? 67 : 19, tree ? 1.8 : 0.42, 39];
    else if (name === 'Prop metal') [stride, radius, strength] = [1, 0.5, 98];
    else return;
    for (let i = 0; i < pos.count; i += stride) {
      if (name !== 'Foliage' && a && b && (a.getX(i) || b.getX(i) || a.getZ(i) || b.getZ(i))) continue;
      point(i);
      if (name === 'Prop metal' && p.y > -2) continue; // street lamp foot
      stamp(p.x, -p.z, radius, strength);
      if (name === 'Prop metal') {
        // The narrow pole loses its shadow in the diffuse sky light within
        // the width of the road. Widen and fade it away from the curb.
        for (let t = 0.25; t < 11; t += 0.25) {
          sun.project(p.x + t * sun.sx, -p.z + t * sun.sd, 0.35 + 0.055 * t, 34 * (1 - t / 11) ** 2);
        }
      }
    }
  });
  const map = new THREE.DataTexture(mask, WIDTH, HEIGHT, THREE.RGFormat);
  map.magFilter = THREE.LinearFilter;
  map.minFilter = THREE.LinearMipmapLinearFilter;
  map.generateMipmaps = true;
  map.needsUpdate = true;
  return { map, stamp };
}

// Both wind phases encode the bending amplitude in local space. Use their
// time-independent length for a gentle change of silhouette, leaving trunks
// fixed and the original wind animation intact. Distant LODs have no morphs.
const CROWNS = /* glsl */`
#ifdef USE_MORPHTARGETS
#if MORPHTARGETS_COUNT == 2
  vec3 a = getMorph( gl_VertexID, 0, 0 ).xyz;
  vec3 b = getMorph( gl_VertexID, 1, 0 ).xyz;
  float bend = sqrt( dot(a, a) + dot(b, b) ) * kmrOn;
  vec2 place = ( modelMatrix * vec4( position, 1.0 ) ).xz;
  vec2 growth = sin( mat2( 0.24, -0.33, 0.37, 0.16 ) * place );
  transformed += bend * vec3( 1.35 * growth.y, 3.4 * growth.x, 0.85 * growth.y );
  kmrDensity = 1.0 + 0.15 * growth.y * kmrOn;
#endif
#endif
`;

export function createNeighborhood(root, key, night = { value: 0 }) {
  const { map, stamp } = contactMap(root, key);
  const lights = neighborhoodLights(root, night);
  return {
    stamp, glow: lights.glow,
    patch(shader, group) {
      lights.patch(shader, group);
      if (['ground', 'road', 'curb', 'paint', 'straw'].includes(group)) {
        shader.uniforms.kmrContact = { value: map };
        shader.fragmentShader = 'uniform sampler2D kmrContact;\n' + shader.fragmentShader.replace(
          '#include <opaque_fragment>', /* glsl */`
          float depthM = max(2.0, -kmrWorld.z);
          vec2 uvContact = vec2(0.5 + 0.5 * kmrWorld.x / depthM, (log2(depthM) - 1.0) / 8.0);
          vec2 contact = texture2D(kmrContact, uvContact).rg;
          // The common footprint of both maps isolates the core under the
          // canopy, pole or foundation without either long directional tail.
          float core = min(contact.r, contact.g);
          float directedContact = mix(contact.r, contact.g, kmrNight);
          // The high sun shares the sunset azimuth but casts a shorter,
          // denser shadow. Keep the same filtered contact texture lookup.
          float highSunContact = 1.25 * mix(core, contact.r, 0.48);
          float shade = mix(directedContact, 0.75 * core, kmrOvercast)
                      + kmrClear * (highSunContact - directedContact);
          shade *= kmrOn;
          outgoingLight *= 1.0 - shade * vec3(1.0, 0.93, 0.82);
          #include <opaque_fragment>`);
      }
      if (group === 'foliage' || group === 'bark') {
        const varying = 'varying float kmrDensity;\n';
        shader.vertexShader = varying + 'uniform float kmrOn;\n' + shader.vertexShader.replace(
          '#include <morphtarget_vertex>', '#include <morphtarget_vertex>\nkmrDensity = 1.0;\n' + CROWNS);
        if (group === 'foliage') shader.fragmentShader = varying + shader.fragmentShader.replace(
          '#include <alphatest_fragment>', 'diffuseColor.a *= kmrDensity;\n#include <alphatest_fragment>');
      }
    },
  };
}
