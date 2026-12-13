import * as THREE from 'three';

// A tuft of California annual grass. The bent leaf ribbons taper independently
// of the tall seed stalks. Dark sheaths at the root give way to pale, thin tips.
function makeTuft(phone) {
  const positions = [], colors = [], normals = [], indices = [];
  const blades = phone ? 5 : 8;
  for (let i = 0; i < blades; i++) {
    const angle = i * 2.4, x = Math.cos(angle), z = Math.sin(angle);
    const stalk = i === 0 || i === 4;
    const y = stalk ? 0.3 - 0.014 * i : 0.14 + 0.045 * Math.cos(i * 3.8);
    const lean = stalk ? 0.075 : 0.085 - 0.03 * Math.sin(i);
    const width = (stalk ? 0.0022 : 0.0058) * (phone ? 1.25 : 1);
    const first = positions.length / 3;
    function vertex(t, w, light) {
      const r = 0.016 + lean * t * (0.47 + 0.53 * t);
      positions.push(r * x - w * z, y * t - 0.012, r * z + w * x);
      normals.push(0.6 * x, 0.8, 0.6 * z);
      colors.push(0.7 * light, (0.38 + 0.095 * t) * light, (0.15 + 0.064 * t) * light);
    }
    vertex(0, -width, 0.13); vertex(0, width, 0.13);
    const bend = stalk ? 0.78 : 0.57;
    vertex(bend, -width * 0.72, 0.62); vertex(bend, width * 0.72, 0.62);
    indices.push(first, first + 1, first + 2, first + 2, first + 1, first + 3);
    if (stalk) {
      // Narrow oat seed head and a drooping tip.
      vertex(0.88, -0.0042, 0.91); vertex(0.88, 0.0042, 0.91);
      indices.push(first + 2, first + 3, first + 4, first + 4, first + 3, first + 5);
    }
    const tip = positions.length / 3;
    vertex(1, 0, 0.95);
    indices.push(tip - 2, tip - 1, tip);
  }
  const g = new THREE.BufferGeometry().setIndex(indices);
  for (const [name, values] of Object.entries({ position: positions, normal: normals, color: colors })) {
    g.setAttribute(name, new THREE.Float32BufferAttribute(values, 3));
  }
  return g;
}

// Distribute by horizontal triangle area, then use barycentric heights on
// the decoded surface itself, including the small dips in the road bank.
export function plantGrass(ground, phone, stamp) {
  const { index, attributes } = ground.geometry;
  if (!index) return null;
  const roots = [];
  const a = new THREE.Vector3(), b = a.clone(), c = a.clone();
  const read = (p, i) => p.fromBufferAttribute(attributes.position, index.getX(i)).applyMatrix4(ground.matrixWorld);
  let state = 3271;
  const rand = () => ((state = (Math.imul(1664525, state) + 1013904223) >>> 0) / 4294967296);
  const smooth = THREE.MathUtils.smoothstep;
  for (let i = 0; i < index.count; i += 3) {
    read(a, i);
    if (a.z > -3.5 || a.z < -33 || Math.abs(a.x) > -a.z * 1.25) continue;
    read(b, i + 1); read(c, i + 2);
    const area = 0.5 * Math.abs((b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x));
    // Fewer, wider tufts as individual blades become subpixel. Past the
    // bank the model's existing ground-cover cards take over.
    const lod = smooth(-a.z, 7, 27);
    const count = Math.floor(area * (phone ? 18 : 32) * (1 - 0.85 * lod) + rand());
    for (let j = 0; j < count; j++) {
      let u = rand(), v = rand();
      if (u + v > 1) { u = 1 - u; v = 1 - v; }
      const x = a.x + u * (b.x - a.x) + v * (c.x - a.x);
      const z = a.z + u * (b.z - a.z) + v * (c.z - a.z);
      const patch = 0.48 * Math.sin(1.48 * x + 0.87 * z + Math.cos(z * 2.4))
        + 0.33 * Math.cos(z * 1.94 - 0.73 * x) + 0.19 * Math.sin(x * 5.3 - z * 4.7);
      const lush = smooth(patch, -0.55, 0.49);
      if (rand() > (0.04 + 0.92 * lush) * (1 - smooth(-z, 26, 31))) continue;
      const y = a.y + u * (b.y - a.y) + v * (c.y - a.y);
      // The roadside is mown lower. Let the edge wander with the patches
      // instead of drawing a bright continuous line against the asphalt.
      const mown = smooth(-z + 1.8 * Math.cos(x * 0.7), 9, 16);
      const height = (0.3 + 0.84 * rand()) * (0.53 + 0.75 * lush) * (1 - 0.56 * mown);
      roots.push(x, y, z, height, (0.6 + 0.72 * rand()) * (1 + 0.87 * lod), rand() * 6.28, 0.55 + 0.52 * rand());
      stamp(x, -z, height * 0.14, 58);
    }
  }
  if (!roots.length) return null;
  const material = new THREE.MeshStandardMaterial({ roughness: 0.91, side: THREE.DoubleSide, vertexColors: true });
  material.name = 'Wild oats';
  const mesh = new THREE.InstancedMesh(makeTuft(phone), material, roots.length / 7);
  mesh.name = 'Dry annual grass';
  const model = new THREE.Matrix4(), scale = new THREE.Vector3(), color = new THREE.Color();
  for (let i = 0; i < mesh.count; i++) {
    const j = i * 7, width = roots[j + 4], light = roots[j + 6];
    model.makeRotationY(roots[j + 5]).scale(scale.set(width, roots[j + 3], width));
    mesh.setMatrixAt(i, model.setPosition(roots[j], roots[j + 1], roots[j + 2]));
    mesh.setColorAt(i, color.setRGB(light, light, light));
  }
  return mesh;
}
