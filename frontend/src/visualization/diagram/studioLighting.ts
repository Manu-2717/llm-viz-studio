import * as THREE from 'three'
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js'
import type { AtlasBlock, ResourceRegistry } from './scene3dModels'

// Round in world units. Scaling a unit cube would stretch the fillets on wide matrices.
export function tensorGeometryCache(reg: ResourceRegistry) {
  const cache = new Map<string, THREE.BufferGeometry>()
  return ({ dx, dy, dz }: AtlasBlock) => {
    const key = [dx, dy, dz].join('/')
    let geometry = cache.get(key)
    if (!geometry) {
      const radius = Math.min(0.85, 0.22 * Math.min(dx, dy, dz))
      geometry = reg.trackGeo(new RoundedBoxGeometry(dx, dy, dz, 1, radius))
      cache.set(key, geometry)
    }
    return geometry
  }
}

const keyDirection = new THREE.Vector3(0.55, 1.1, 1).normalize()

// Only the camera and shader uniforms move. Bake a light-space depth map once per
// layout, excluding glyphs, helper geometry and the animated overlay meshes.
export function bakeStudioLight(renderer: THREE.WebGLRenderer, tensors: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>[]) {
  const scene = new THREE.Scene()
  const depth = new THREE.MeshDepthMaterial({ side: THREE.BackSide })
  const bounds = new THREE.Box3()
  const box = new THREE.Box3()
  for (const tensor of tensors) {
    const caster = new THREE.Mesh(tensor.geometry, depth)
    caster.position.copy(tensor.position)
    scene.add(caster)
    bounds.union(box.setFromObject(caster))
  }
  const center = bounds.getCenter(new THREE.Vector3())
  const radius = Math.max(1, bounds.getSize(new THREE.Vector3()).length() / 2)
  const camera = new THREE.OrthographicCamera(-radius, radius, radius, -radius, 0.1, 2 * radius + 2)
  camera.position.copy(center).addScaledVector(keyDirection, radius + 1)
  camera.lookAt(center)
  camera.updateMatrixWorld()
  const lightSpace = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse)
  const size = Math.min(renderer.capabilities.maxTextureSize, 1024)
  const target = new THREE.WebGLRenderTarget(size, size, {
    depthTexture: new THREE.DepthTexture(size, size),
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
  })
  const previous = renderer.getRenderTarget()
  try {
    renderer.setRenderTarget(target)
    renderer.render(scene, camera)
  } catch (error) {
    target.dispose()
    throw error
  } finally {
    renderer.setRenderTarget(previous)
    depth.dispose()
  }
  for (const tensor of tensors) {
    Object.assign(tensor.material.uniforms, {
      uLightSpace: { value: lightSpace },
      uKey: { value: keyDirection },
      uDepth: { value: target.depthTexture },
    })
  }
  return target
}

export const studioShader = /* glsl */ `
uniform mat4 uLightSpace;
uniform vec3 uKey;
uniform highp sampler2D uDepth;
in vec3 vWorld;

float visibility(vec3 world) {
  vec3 p = (uLightSpace * vec4(world, 1.0)).xyz * 0.5 + 0.5;
  vec2 texel = 1.0 / vec2(textureSize(uDepth, 0));
  float sum = 0.0;
  for (int i = -1; i <= 1; ++i) {
    for (int j = -1; j <= 1; ++j) {
      float z = texture(uDepth, p.xy + vec2(i,j) * texel).r;
      sum += smoothstep(-0.0009, 0.0003, z - p.z + 0.0009);
    }
  }
  return sum / 9.0;
}

// Satin coating under a broad key, a cool fill and a narrow strip reflected by the bevels.
vec3 studioLight(vec3 pigment, vec3 n) {
  vec3 view = normalize(cameraPosition - vWorld);
  float facing = max(dot(n, uKey), 0.0);
  float direct = visibility(vWorld) * facing;
  float sky = 0.5 + 0.5 * n.y;
  vec3 diffuse = pigment * (0.12 + 0.22 * sky + 1.08 * direct);
  float gloss = pow(max(dot(n, normalize(view + uKey)), 0.0), 38.0);
  vec3 reflected = reflect(-view, n);
  float strip = smoothstep(0.84, 0.99, reflected.y);
  float fresnel = pow(1.0 - clamp(dot(n, view), 0.0, 1.0), 4.0);
  return diffuse + vec3(0.80, 0.91, 1.0) * (0.31 * gloss * direct + 0.42 * strip + 0.09 * fresnel + 0.20 * pow(max(n.y, 0.0), 6.0));
}
`

// A soft silhouette on a transparent vertical backdrop anchors the floating assembly.
// Rasterize only once per layout. The backdrop never intercepts raycasts.
export function studioBackdrop(reg: ResourceRegistry, blocks: AtlasBlock[], dark: boolean) {
  const canvas = document.createElement('canvas')
  const ctx = canvas.getContext('2d')
  if (!ctx) return null
  const bounds = new THREE.Box3()
  const point = new THREE.Vector3()
  for (const b of blocks) {
    bounds.expandByPoint(point.set(b.x - b.dx / 2, b.y - b.dy / 2, b.z - b.dz / 2))
    bounds.expandByPoint(point.set(b.x + b.dx / 2, b.y + b.dy / 2, b.z + b.dz / 2))
  }
  if (bounds.isEmpty()) return null
  const center = bounds.getCenter(new THREE.Vector3())
  const size = bounds.getSize(new THREE.Vector3())
  const width = size.x + 80
  const height = size.y + 80
  const scale = Math.min(3, 1536 / Math.max(width, height))
  canvas.width = Math.ceil(width * scale)
  canvas.height = Math.ceil(height * scale)
  ctx.scale(scale, scale)
  ctx.fillStyle = dark ? '#010617' : '#193459'
  ctx.filter = `blur(${7 * scale}px)`
  // Overlapping projections should read as a single shadow, even for hundreds of layers.
  ctx.beginPath()
  for (const b of blocks) {
    if (b.render !== 'tensor' || b.ghost) continue
    ctx.rect(b.x - b.dx / 2 - center.x + width / 2, center.y - b.y - b.dy / 2 + height / 2, b.dx, b.dy)
  }
  ctx.fill()
  const map = reg.trackTex(new THREE.CanvasTexture(canvas))
  map.colorSpace = THREE.SRGBColorSpace
  const material = reg.trackMat(new THREE.MeshBasicMaterial({
    map, transparent: true, opacity: dark ? 0.34 : 0.145, depthWrite: false, toneMapped: false,
  }))
  const plane = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(width, height)), material)
  plane.position.set(center.x - 2, center.y - 12, bounds.min.z - 3)
  plane.renderOrder = -1
  return plane
}
