import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import {
  createMinecraftGeometries,
  createMinecraftMaterialPack,
  type BlockGeometries,
  type MaterialPack,
} from "../textures/mcTextures";

export interface DynamicPalette {
  foundation: string;
  wall_main: string;
  wall_variant: string;
  roof_main: string;
  roof_trim: string;
  accent: string;
  window: string;
}

export interface BuildSubscores {
  structural_static: number;
  interior_accessibility: number;
  facade_depth_silhouette: number;
  gradient_harmony: number;
  symmetry_proportion: number;
  blueprint_adherence: number;
}

export interface ScoreReport {
  total_score: number;
  grade: "S+" | "S" | "A" | "B" | "C" | "D";
  subscores: BuildSubscores;
  defects: string[];
  stats: {
    solid_voxels: number;
    floating_blocks: number;
    grounded_ratio: number;
    cantilever_violations: number;
    max_cantilever_span: number;
    com_offset: number;
    interior_walkable_cells: number;
    reachable_ratio: number;
    boxy_patches: number;
    eave_overhang_blocks: number;
    wall_entropy: number;
    vertical_gradient_corr: number;
    mirror_symmetry: number;
    palette_size: number;
    light_sources: number;
    window_blocks: number;
  };
}

export type BuildMetrics = ScoreReport;

export interface VoxelBuild {
  build_id: string;
  size: [number, number, number];
  palette: string[];
  blocks: Array<[number, number, number, number]>;
  block_count: number;
  score_report: ScoreReport;
  metrics: ScoreReport;
  episode?: number | null;
  blueprint?: {
    grid_size: [number, number, number];
    theme: string;
    concept?: string;
    tower_count: number;
    garden_density: number;
    roof_style: string;
    palette?: DynamicPalette;
    zones?: string[][];
  };
}

interface SceneViewportProps {
  build: VoxelBuild | null;
  yMin: number;
  yMax: number;
  resetCameraKey?: number;
}

type GeoKey = keyof Omit<BlockGeometries, "dispose">;

interface ParsedBlockSpec {
  geoKey: GeoKey;
  matKey: string;
  props: Record<string, string>;
}

function parseBlockState(stateStr: string): ParsedBlockSpec {
  const bracket = stateStr.indexOf("[");
  const fullId = bracket === -1 ? stateStr : stateStr.slice(0, bracket);
  const name = fullId.replace(/^minecraft:/, "");
  const props: Record<string, string> = {};
  if (bracket !== -1 && stateStr.endsWith("]")) {
    const raw = stateStr.slice(bracket + 1, -1);
    for (const pair of raw.split(",")) {
      const eq = pair.indexOf("=");
      if (eq !== -1) props[pair.slice(0, eq)] = pair.slice(eq + 1);
    }
  }

  let geoKey: GeoKey = "cube";
  let matKey = name;

  if (name.endsWith("_stairs")) {
    if (props.shape === "outer_left" || props.shape === "outer_right") geoKey = "stair_outer";
    else if (props.shape === "inner_left" || props.shape === "inner_right") geoKey = "stair_inner";
    else geoKey = "stair";
  } else if (name.endsWith("_slab")) geoKey = props.type === "double" ? "cube" : "slab";
  else if (name.endsWith("_door")) {
    geoKey = "door";
    matKey = props.half === "upper" ? "poplar_door_upper" : "poplar_door_lower";
  } else if (name.endsWith("_trapdoor")) geoKey = "trapdoor";
  else if (name === "glass_pane" || name === "iron_bars") geoKey = "pane";
  else if (name.endsWith("_fence")) geoKey = "fence";
  else if (name === "straw_bed") {
    geoKey = "bed";
    matKey = props.part === "head" ? "straw_bed_head" : "straw_bed_foot";
  } else if (name === "lantern" || name === "soul_lantern") geoKey = "lantern";
  else if (name === "campfire") geoKey = "campfire";
  else if (name === "shelf_mushroom") geoKey = "mushroom";
  else if (name === "flower_pot") geoKey = "pot";

  return { geoKey, matKey, props };
}

function isOpaqueBlock(stateStr: string): boolean {
  const id = stateStr.split("[")[0].replace(/^minecraft:/, "");
  if (
    id.endsWith("_stairs") ||
    id.endsWith("_slab") ||
    id.endsWith("_door") ||
    id.endsWith("_trapdoor") ||
    id.endsWith("_fence") ||
    id === "glass_pane" ||
    id === "iron_bars" ||
    id === "lantern" ||
    id === "soul_lantern" ||
    id === "campfire" ||
    id === "flower_pot" ||
    id === "copper_grate" ||
    id === "straw_bed" ||
    id === "shelf_mushroom" ||
    id === "red_poplar_leaves" ||
    id === "flowering_azalea_leaves"
  ) {
    return stateStr.includes("type=double");
  }
  return true;
}

const AXIS_X = new THREE.Vector3(1, 0, 0);
const AXIS_Y = new THREE.Vector3(0, 1, 0);
const AXIS_Z = new THREE.Vector3(0, 0, 1);
const _dummy = new THREE.Object3D();
const _qAux = new THREE.Quaternion();

function stairFacingYaw(facing?: string): number {
  switch (facing) {
    case "east":
      return Math.PI / 2;
    case "north":
      return Math.PI;
    case "west":
      return -Math.PI / 2;
    case "south":
    default:
      return 0;
  }
}

function frontFacingYaw(facing?: string): number {
  switch (facing) {
    case "east":
      return -Math.PI / 2;
    case "south":
      return Math.PI;
    case "west":
      return Math.PI / 2;
    case "north":
    default:
      return 0;
  }
}

function applyInstanceTransform(
  x: number,
  y: number,
  z: number,
  cx: number,
  cz: number,
  spec: ParsedBlockSpec
): void {
  _dummy.position.set(x - cx + 0.5, y + 0.5, z - cz + 0.5);
  _dummy.rotation.set(0, 0, 0);
  _dummy.quaternion.identity();
  _dummy.scale.set(1, 1, 1);

  const { geoKey, matKey, props } = spec;

  if (geoKey === "stair" || geoKey === "stair_outer" || geoKey === "stair_inner") {
    let yaw = stairFacingYaw(props.facing);
    if (props.shape === "outer_right" || props.shape === "inner_right") {
      yaw -= Math.PI / 2;
    }
    _dummy.quaternion.setFromAxisAngle(AXIS_Y, yaw);
    if (props.half === "top") {
      _qAux.setFromAxisAngle(AXIS_Z, Math.PI);
      _dummy.quaternion.multiply(_qAux);
    }
  } else if (geoKey === "slab") {
    if (props.type === "top") {
      _dummy.quaternion.setFromAxisAngle(AXIS_Z, Math.PI);
    }
  } else if (geoKey === "trapdoor") {
    if (props.open === "true") {
      const yaw = frontFacingYaw(props.facing);
      _dummy.quaternion.setFromAxisAngle(AXIS_Y, yaw);
      _qAux.setFromAxisAngle(AXIS_X, Math.PI / 2);
      _dummy.quaternion.multiply(_qAux);
    } else if (props.half === "top") {
      _dummy.quaternion.setFromAxisAngle(AXIS_Z, Math.PI);
    }
  } else if (geoKey === "door" || geoKey === "bed" || geoKey === "mushroom") {
    _dummy.quaternion.setFromAxisAngle(AXIS_Y, frontFacingYaw(props.facing));
  } else if (geoKey === "pane" || geoKey === "fence") {
    const ew = props.east === "true" || props.west === "true";
    const ns = props.north === "true" || props.south === "true";
    if (ns && !ew) {
      _dummy.quaternion.setFromAxisAngle(AXIS_Y, Math.PI / 2);
    }
  } else if (geoKey === "lantern") {
    if (props.hanging === "true") {
      _dummy.position.y += 0.14;
    } else {
      _dummy.position.y -= 0.22;
    }
  } else if (matKey === "poplar_log" || matKey === "stripped_poplar_log") {
    if (props.axis === "x") {
      _dummy.quaternion.setFromAxisAngle(AXIS_Z, Math.PI / 2);
    } else if (props.axis === "z") {
      _dummy.quaternion.setFromAxisAngle(AXIS_X, Math.PI / 2);
    }
  }

  _dummy.updateMatrix();
}

export function SceneViewport({ build, yMin, yMax, resetCameraKey }: SceneViewportProps) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const sceneRefs = useRef<{
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    renderer: THREE.WebGLRenderer;
    controls: OrbitControls;
    gridHelper: THREE.GridHelper;
    blocksGroup: THREE.Group;
    geometries: BlockGeometries;
    materials: MaterialPack;
    requestRender: () => void;
    opaqueGrid: Uint8Array | null;
    lastBuildId: string | null;
  } | null>(null);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const isSoftwareGl = (() => {
      const gl = document.createElement("canvas").getContext("webgl2");
      if (!gl) return true;
      const ext = gl.getExtension("WEBGL_debug_renderer_info");
      const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
      const gpu = String(gl.getParameter(param));
      gl.getExtension("WEBGL_lose_context")?.loseContext();
      return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
    })();

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x070b12);
    scene.fog = new THREE.FogExp2(0x070b12, 0.0075);

    const w = Math.max(container.clientWidth, 300);
    const h = Math.max(container.clientHeight, 300);
    const camera = new THREE.PerspectiveCamera(48, w / h, 0.1, 400);
    camera.position.set(28, 22, 28);

    const renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      powerPreference: "high-performance",
    });
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.setSize(w, h);
    renderer.shadowMap.enabled = !isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    container.appendChild(renderer.domElement);

    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    const envTex = pmremGenerator.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envTex;
    pmremGenerator.dispose();

    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.72);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfff7ed, 1.35);
    keyLight.position.set(32, 48, 26);
    keyLight.castShadow = !isSoftwareGl;
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.bias = -0.0005;
    keyLight.shadow.normalBias = 0.02;
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x93c5fd, 0.45);
    rimLight.position.set(-28, 20, -28);
    scene.add(rimLight);

    const gridHelper = new THREE.GridHelper(32, 32, 0x334155, 0x1e293b);
    scene.add(gridHelper);

    const blocksGroup = new THREE.Group();
    scene.add(blocksGroup);

    const maxAniso = renderer.capabilities.getMaxAnisotropy();
    const geometries = createMinecraftGeometries();
    let textureNotify = () => {};
    const materials = createMinecraftMaterialPack(maxAniso, () => textureNotify());

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.08;
    controls.maxPolarAngle = Math.PI * 0.49;

    let frameId = 0;
    let renderBusy = false;
    let renderDirty = false;
    let disposed = false;

    function afterDraw(cb: () => void) {
      const gl = renderer.getContext() as WebGL2RenderingContext;
      if (!gl || typeof gl.fenceSync !== "function") {
        frameId = window.setTimeout(cb, 80);
        return;
      }
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (disposed) return;
        const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
        if (state === gl.UNSIGNALED) {
          frameId = window.setTimeout(poll, 5);
        } else {
          if (sync) gl.deleteSync(sync);
          frameId = window.setTimeout(cb, 80);
        }
      };
      frameId = window.setTimeout(poll, 5);
    }

    function requestRender() {
      if (disposed) return;
      if (renderBusy) {
        renderDirty = true;
        return;
      }
      renderBusy = true;
      frameId = requestAnimationFrame(() => {
        if (disposed) return;
        renderDirty = false;
        const moving = controls.update();
        renderer.render(scene, camera);
        const done = () => {
          renderBusy = false;
          if (renderDirty || (moving && controls.enableDamping)) requestRender();
        };
        if (isSoftwareGl) afterDraw(done);
        else done();
      });
    }

    textureNotify = requestRender;

    if (!isSoftwareGl) {
      renderer.compile(scene, camera);
    }

    controls.addEventListener("change", requestRender);

    const onResize = () => {
      if (!container || disposed) return;
      const nw = Math.max(container.clientWidth, 100);
      const nh = Math.max(container.clientHeight, 100);
      camera.aspect = nw / nh;
      camera.updateProjectionMatrix();
      renderer.setSize(nw, nh);
      requestRender();
    };
    const ro = new ResizeObserver(onResize);
    ro.observe(container);

    const onContextLost = (e: Event) => {
      e.preventDefault();
    };
    renderer.domElement.addEventListener("webglcontextlost", onContextLost);

    sceneRefs.current = {
      scene,
      camera,
      renderer,
      controls,
      gridHelper,
      blocksGroup,
      geometries,
      materials,
      requestRender,
      opaqueGrid: null,
      lastBuildId: null,
    };

    requestRender();

    return () => {
      disposed = true;
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
      ro.disconnect();
      controls.removeEventListener("change", requestRender);
      controls.dispose();
      renderer.domElement.removeEventListener("webglcontextlost", onContextLost);
      for (const child of blocksGroup.children) {
        if (child instanceof THREE.InstancedMesh) child.dispose();
      }
      blocksGroup.clear();
      geometries.dispose();
      materials.dispose();
      envTex.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      sceneRefs.current = null;
    };
  }, []);

  useEffect(() => {
    const refs = sceneRefs.current;
    if (!refs || !build) return;

    const { scene, camera, controls, blocksGroup, geometries, materials, requestRender } = refs;
    const [W, H, L] = build.size;

    if (refs.lastBuildId !== build.build_id) {
      const isFirstBuild = refs.lastBuildId === null;
      const opaque = new Uint8Array(W * H * L);
      for (const [x, y, z, p] of build.blocks) {
        if (isOpaqueBlock(build.palette[p])) {
          opaque[x + z * W + y * W * L] = 1;
        }
      }
      refs.opaqueGrid = opaque;
      refs.lastBuildId = build.build_id;

      scene.remove(refs.gridHelper);
      refs.gridHelper.dispose();
      const dim = Math.max(W, L, 16);
      const nextGrid = new THREE.GridHelper(dim, dim, 0x334155, 0x1e293b);
      scene.add(nextGrid);
      refs.gridHelper = nextGrid;

      if (isFirstBuild) {
        controls.target.set(0, H * 0.4, 0);
        camera.position.set(W * 1.1 + 4, H * 1.1 + 8, L * 1.1 + 4);
        controls.update();
      }
    }

    for (const child of blocksGroup.children) {
      if (child instanceof THREE.InstancedMesh) {
        child.dispose();
      }
    }
    blocksGroup.clear();

    const opaqueGrid = refs.opaqueGrid;
    if (!opaqueGrid) return;

    const parsedPalette = build.palette.map((st) => parseBlockState(st));

    const isSolidAt = (x: number, y: number, z: number) => {
      if (x < 0 || x >= W || y < yMin || y > yMax || z < 0 || z >= L) return false;
      return opaqueGrid[x + z * W + y * W * L] === 1;
    };

    const groups = new Map<
      string,
      { geoKey: GeoKey; matKey: string; items: Array<{ x: number; y: number; z: number; spec: ParsedBlockSpec }> }
    >();

    for (let i = 0; i < build.blocks.length; i++) {
      const [x, y, z, p] = build.blocks[i];
      if (y < yMin || y > yMax) continue;
      if (
        isSolidAt(x + 1, y, z) &&
        isSolidAt(x - 1, y, z) &&
        isSolidAt(x, y + 1, z) &&
        isSolidAt(x, y - 1, z) &&
        isSolidAt(x, y, z + 1) &&
        isSolidAt(x, y, z - 1)
      ) {
        continue;
      }

      const spec = parsedPalette[p];
      const key = `${spec.geoKey}|${spec.matKey}`;
      let grp = groups.get(key);
      if (!grp) {
        grp = { geoKey: spec.geoKey, matKey: spec.matKey, items: [] };
        groups.set(key, grp);
      }
      grp.items.push({ x, y, z, spec });
    }

    const cx = W / 2;
    const cz = L / 2;

    for (const grp of groups.values()) {
      const geo = geometries[grp.geoKey];
      const mat = materials.getMaterial(grp.matKey);
      const mesh = new THREE.InstancedMesh(geo, mat, grp.items.length);
      const isTransparent = grp.matKey === "glass_pane";
      mesh.castShadow = !isTransparent;
      mesh.receiveShadow = !isTransparent;

      for (let i = 0; i < grp.items.length; i++) {
        const { x, y, z, spec } = grp.items[i];
        applyInstanceTransform(x, y, z, cx, cz, spec);
        mesh.setMatrixAt(i, _dummy.matrix);
      }
      mesh.instanceMatrix.needsUpdate = true;
      mesh.computeBoundingSphere();
      blocksGroup.add(mesh);
    }

    requestRender();
  }, [build, yMin, yMax]);

  useEffect(() => {
    const refs = sceneRefs.current;
    if (!refs || !build || !resetCameraKey) return;
    const [W, H, L] = build.size;
    refs.controls.target.set(0, H * 0.4, 0);
    refs.camera.position.set(W * 1.1 + 4, H * 1.1 + 8, L * 1.1 + 4);
    refs.controls.update();
    refs.requestRender();
  }, [resetCameraKey]);

  return <div ref={mountRef} className="w-full h-full min-h-[320px]" />;
}
