import * as THREE from 'three';

// The GLBs batch every house in a LOD by material. Recover the individual
// panes and lamp lenses once, independently of meshoptimizer's index order.
function surfaces(mesh, visit) {
  const { index, attributes: { position, normal } } = mesh.geometry;
  if (!index || !normal) return;
  const parent = new Uint32Array(position.count);
  for (let i = 0; i < parent.length; i++) parent[i] = i;
  function root(i) {
    while (i !== parent[i]) i = parent[i] = parent[parent[i]];
    return i;
  }
  for (let i = 0; i < index.count; i += 3) {
    const a = root(index.getX(i));
    parent[root(index.getX(i + 1))] = a;
    parent[root(index.getX(i + 2))] = a;
  }
  const groups = [];
  for (let i = 0; i < position.count; i++) (groups[root(i)] ??= []).push(i);
  const bounds = new THREE.Box3(), point = new THREE.Vector3(), center = point.clone(), size = point.clone();
  for (const ids of groups) {
    if (!ids || ids.length < 3) continue;
    bounds.makeEmpty();
    for (const i of ids) bounds.expandByPoint(point.fromBufferAttribute(position, i).applyMatrix4(mesh.matrixWorld));
    const n = point.fromBufferAttribute(normal, ids[0]).transformDirection(mesh.matrixWorld);
    visit(ids, bounds.getCenter(center), bounds.getSize(size), n);
  }
}

function prepareRooms(mesh, alreadyLit) {
  const { position, uv } = mesh.geometry.attributes;
  const room = new THREE.Uint8BufferAttribute(new Uint8Array(position.count * 4), 4, true);
  mesh.geometry.setAttribute('kmrRoom', room);
  if (!uv) return;
  surfaces(mesh, (ids, p, size, n) => {
    const width = Math.hypot(size.x, size.z);
    // Solar panels and porch sconces also use glass. Only keep vertical
    // openings of window size and the original, lit porch fixtures.
    if (Math.abs(n.y) > 0.08 || width > 2.7 || width < 0.1 || size.y < 0.1) return;
    if (!alreadyLit && (width < 0.38 || size.y < 0.32)) return;
    // houses.py exports glass UVs in metres from the house's origin, with
    // V flipped in glTF. Recover a shared foundation height and orientation
    // (invariant to 90-degree turns). Some whole houses stay asleep.
    let u = 0, v = 0;
    for (const i of ids) { u += uv.getX(i); v += uv.getY(i); }
    u /= ids.length; v /= ids.length;
    const grade = p.y + v - 1;
    const facing = n.x * n.z * (n.x * n.x - n.z * n.z);
    if (!alreadyLit && Math.sin(2.6 * grade + 9 * facing) < -0.72) return;
    // Split upper / lower sashes share their horizontal centre and storey.
    const seed = Math.round(4 * p.x) * 31 + Math.round(4 * p.z) * 137 + (v < -1.7 ? 47 : 0);
    const hash = Math.sin(seed + 193) * 43758.5453;
    const pick = hash - Math.floor(hash);
    if (!alreadyLit && pick > 0.32) return;
    const power = alreadyLit ? 0.61 : 0.17 + 0.60 * (pick / 0.32) ** 1.5;
    const warmth = 0.5 + 0.5 * Math.sin(seed * 13);
    for (const i of ids) room.setXYZW(i, power, warmth,
      THREE.MathUtils.clamp(0.5 + (uv.getX(i) - u) / width, 0, 1),
      THREE.MathUtils.clamp(0.5 + (v - uv.getY(i)) / size.y, 0, 1));
  });
}

function patchRooms(shader) {
  const varying = 'varying vec4 kmrPane;\n';
  shader.vertexShader = varying + 'attribute vec4 kmrRoom;\n' + shader.vertexShader.replace(
    '#include <begin_vertex>', '#include <begin_vertex>\nkmrPane = kmrRoom;');
  shader.fragmentShader = varying + shader.fragmentShader.replace('#include <opaque_fragment>', /* glsl */`
    if (kmrOn > 0.5 && kmrNight > 0.0 && kmrPane.x > 0.0) {
      // Warm indirect light through curtains, dimmer at the jambs. Preserve
      // specular sky reflections and the existing frames in front of the glass.
      vec3 interior = mix(vec3(1.0, 0.44, 0.15), vec3(1.0, 0.70, 0.39), kmrPane.y);
      vec2 q = kmrPane.zw - vec2(0.39 + 0.22 * kmrPane.y, 0.58);
      // Fade curtain folds before they get smaller than a pixel.
      float detail = 1.0 - smoothstep(0.05, 0.2, fwidth(kmrPane.z));
      float curtain = sin(24.0 * q.x + 6.0 * kmrPane.y) * detail;
      float falloff = exp(-dot(q * vec2(1.75, 0.90), q)) * (1.0 + 0.12 * curtain);
      outgoingLight += interior * kmrNight * kmrPane.x * falloff;
    }
    #include <opaque_fragment>`);
}

// The street prop is a cobra-head fitting with its lens set slightly inside
// the housing. A single depth-tested batch represents the bright lower lip and
// the small amount of forward scatter in the nearby air. No full-screen bloom.
function lampGlow(root, lamps, night) {
  const geometry = new THREE.BufferGeometry();
  const centers = [], offsets = [];
  const toLocal = root.matrixWorld.clone().invert();
  for (const lamp of lamps) {
    const center = lamp.clone();
    center.y -= 0.026;
    center.applyMatrix4(toLocal);
    for (const [x, y] of [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]]) {
      centers.push(center.x, center.y, center.z);
      offsets.push(x, y);
    }
  }
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(centers, 3));
  geometry.setAttribute('offset', new THREE.Float32BufferAttribute(offsets, 2));
  const material = new THREE.ShaderMaterial({
    uniforms: { kmrNight: night },
    transparent: true, blending: THREE.AdditiveBlending, depthWrite: false,
    vertexShader: /* glsl */`
      attribute vec2 offset;
      varying vec2 delta;
      void main() {
        delta = offset * 1.35;
        vec4 center = modelViewMatrix * vec4(position, 1.0);
        center.xyz += vec3(delta, 0.21);
        gl_Position = projectionMatrix * center;
      }`,
    fragmentShader: /* glsl */`
      varying vec2 delta;
      uniform float kmrNight;
      void main() {
        float r2 = dot(delta, delta);
        float halo = 0.12 * exp(-14.0 * r2) + 0.024 * exp(-2.9 * r2);
        vec2 lip = vec2(max(abs(delta.x) - 0.19, 0.0), delta.y);
        float lens = exp(-dot(lip * vec2(270.0, 700.0), lip));
        vec3 light = halo * vec3(1.0, 0.68, 0.36) + lens * vec3(1.35, 1.10, 0.77);
        gl_FragColor = vec4(light * kmrNight, 1.0);
        #include <colorspace_fragment>
      }`,
  });
  material.visible = night.value > 0;
  const glow = new THREE.Mesh(geometry, material);
  glow.name = 'Streetlight scattering';
  return glow;
}

function patchStreet(shader, group, lamps, band) {
  // Extra raking reflection from the asphalt. The concrete above it is
  // light enough to need a softer response, especially at grazing angles.
  const gain = group === 'road' ? 124 : group === 'curb' ? 47 : 79;
  const specular = group === 'road' || group === 'curb' || group === 'metal' ? /* glsl */`
      vec3 halfway = normalize(L + normalize(cameraPosition - kmrWorld));
      reflected += 0.041 * pow(saturate(dot(N, halfway)), 10.0);` : '';
  shader.uniforms.kmrLamps = { value: lamps };
  shader.uniforms.kmrLampBand = { value: band };
  shader.fragmentShader = `uniform vec3 kmrLamps[${lamps.length}]; uniform vec2 kmrLampBand;\n` + shader.fragmentShader.replace(
    '#include <opaque_fragment>', /* glsl */`
    if (kmrOn > 0.5 && kmrNight > 0.0 && kmrWorld.z > kmrLampBand.x && kmrWorld.z < kmrLampBand.y) {
      vec3 N = transformNormalByInverseViewMatrix(normal, viewMatrix);
      for (int i = 0; i < ${lamps.length}; ++i) {
        vec3 d = kmrLamps[i] - kmrWorld;
        float r2 = dot(d,d);
        if (r2 > 400.0 || d.y <= 0.0) continue;
        vec3 L = d * inversesqrt(max(0.001, r2));
        // The optics throw more light toward the lane (+Z) than the lot.
        float beam = smoothstep(0.10, 0.96, dot(L, vec3(0.0, 0.81, -0.586)));
        float energy = kmrNight * beam * (1.0 - smoothstep(225.0, 400.0, r2)) * ${gain}.0 / (r2 + 4.0);
        vec3 reflected = kmrSat(diffuseColor.rgb, 0.86) * max(0.0, dot(N, L));
        ${specular}
        outgoingLight += reflected * energy * vec3(1.0, 0.75, 0.50);
        break; // poles are over 60 m apart
      }
    }
    #include <opaque_fragment>`);
}

export function neighborhoodLights(root, night) {
  const lamps = [];
  root.traverse(mesh => {
    if (!mesh.isMesh) return;
    const name = mesh.material.name;
    if (name === 'House window glass' || name === 'House window lit') prepareRooms(mesh, name === 'House window lit');
    if (name === 'Prop metal') surfaces(mesh, (_, p, size, n) => {
      // Flat, down-facing 50 cm lens. Excludes bolts, mast and curved shell.
      const span = Math.hypot(size.x, size.z);
      if (n.y < -0.999 && size.y < 0.03 && span > 0.44 && span < 0.68) lamps.push(p.clone());
    });
  });
  const glow = lamps.length ? lampGlow(root, lamps, night) : null;
  if (glow) root.add(glow);
  // Skip all local light tests on the foreground lot and distant terrain.
  const band = new THREE.Vector2(Infinity, -Infinity);
  for (const { z } of lamps) band.set(Math.min(band.x, z - 20), Math.max(band.y, z + 20));
  return {
    glow,
    patch(shader, group) {
      if (group === 'glass' || group === 'lit') patchRooms(shader);
      if (glow && ['road', 'curb', 'paint', 'metal', 'ground', 'straw', 'cover', 'rock', 'shrubs', 'shrubBark'].includes(group)) {
        patchStreet(shader, group, lamps, band);
      }
    },
  };
}
