import { MOON_LIGHT } from './sunset.js';

// The photo projection crosses two UV islands. Both the shell and the
// underlying head contain the fine hairs AND the skin in the parting. The
// albedo compensation baked there assumes deeper occlusion than the viewer
// supplies. Follow that strip in the original 2048 atlas coordinates.
function fringe(shell) {
  const path = shell ? /* glsl */`
    vec2 start = vec2(1150.0, 978.0), end = vec2(1034.0, 1124.0);
    // One isolated hole inside the projection has valid RGB but missing
    // coverage. Restore it before the hybrid hair's view-dependent cut.
    float hole = length(texel - vec2(1154.0, 982.0));
    diffuseColor.a = max(diffuseColor.a, 1.0 - smoothstep(14.0, 20.0, hole));`
    : /* glsl */`
    vec2 start = vec2(1140.0, 270.0), end = vec2(1018.0, 393.0);`;
  return /* glsl */`
  #ifdef USE_MAP
  {
    vec2 texel = vMapUv * 2048.0;
    ${path}
    vec2 axis = end - start;
    float t = saturate(dot(texel - start, axis) / dot(axis, axis));
    float distanceToPart = length(texel - start - t * axis);
    float penumbra = 1.0 - smoothstep(15.0, 75.0, distanceToPart);
    // Preserve the dark strands. Taper the contact shade toward the
    // exposed brow without sampling neighbouring hair or skin texels.
    float skin = smoothstep(0.018, 0.085, sampledDiffuseColor.r);
    float shade = penumbra * skin * (1.0 - 0.23 * t * t);
    // The narrow tip receives less skylight between the overlapping locks.
    vec3 transmission = mix(vec3(0.38, 0.54, 0.53), vec3(0.53, 0.67, 0.57), smoothstep(0.08, 0.76, t));
    diffuseColor.rgb *= mix(vec3(1.0), transmission, shade);
  }
  #endif`;
}

// A near-camera diffuse fill keeps the portrait readable as the landscape
// goes dark. The rim comes from the same moon as the land and clouds.
const NIGHT_LIGHT = /* glsl */`
  iblIrradiance *= kmPortraitGain;
  radiance *= kmPortraitGain;
  #ifdef USE_CLEARCOAT
    clearcoatRadiance *= kmPortraitGain;
  #endif
  if (kmPortraitNight > 0.0) {
    vec3 moonIrradiance = kmPortraitNight * vec3(0.35, 0.58, 0.89);
    ${MOON_LIGHT}
  }`;

export function installPortraitLight(root, { night, portraitGain, photoAtlas }) {
  const materials = new Set();
  root.traverse(o => {
    if (!o.isMesh) return;
    for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
      if (m?.isMeshStandardMaterial) materials.add(m);
    }
  });
  for (const m of materials) {
    const previous = m.onBeforeCompile;
    const key = m.customProgramCacheKey;
    const atlas = photoAtlas && (m.name === 'Skin' || m.name === 'Hair shell');
    m.onBeforeCompile = (shader, renderer) => {
      previous.call(m, shader, renderer);
      shader.uniforms.kmPortraitNight = night;
      shader.uniforms.kmPortraitGain = portraitGain;
      shader.fragmentShader = 'uniform float kmPortraitNight; uniform vec3 kmPortraitGain;\n' + shader.fragmentShader
        .replace('#include <lights_fragment_maps>', '#include <lights_fragment_maps>\n' + NIGHT_LIGHT);
      if (atlas) shader.fragmentShader = shader.fragmentShader.replace(
        '#include <map_fragment>', '#include <map_fragment>\n' + fringe(m.name === 'Hair shell'));
    };
    m.customProgramCacheKey = () => `${key.call(m)}|km-portrait-${atlas ? m.name : 'base'}`;
    m.needsUpdate = true;
  }
}
