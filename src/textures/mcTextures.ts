import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

const TEX_BASE = "/mc-assets/textures/block/";

export interface MaterialPack {
  getMaterial(visualKey: string): THREE.Material | THREE.Material[];
  dispose(): void;
}

function makeCanvas(w = 16, h = 16): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!;
  ctx.imageSmoothingEnabled = false;
  return [c, ctx];
}

function configureTex(tex: THREE.Texture, maxAniso: number): THREE.Texture {
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.NearestFilter;
  tex.generateMipmaps = false;
  tex.anisotropy = Math.min(4, maxAniso);
  tex.needsUpdate = true;
  return tex;
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = (e) => reject(e);
    img.src = src;
  });
}

function tintCanvasMultiply(ctx: CanvasRenderingContext2D, w: number, h: number, rMul: number, gMul: number, bMul: number) {
  const imgData = ctx.getImageData(0, 0, w, h);
  const d = imgData.data;
  for (let i = 0; i < d.length; i += 4) {
    d[i] = Math.round(d[i] * rMul);
    d[i + 1] = Math.round(d[i + 1] * gMul);
    d[i + 2] = Math.round(d[i + 2] * bMul);
  }
  ctx.putImageData(imgData, 0, 0);
}

export function createMinecraftMaterialPack(maxAniso: number, onTextureReady?: () => void): MaterialPack {
  const textures: THREE.Texture[] = [];
  const materials: THREE.Material[] = [];
  const texCache = new Map<string, THREE.Texture>();
  const matCache = new Map<string, THREE.Material | THREE.Material[]>();

  const loadTex = (
    cacheKey: string,
    painter: (onReady: (canvas: HTMLCanvasElement) => void) => void
  ): THREE.Texture => {
    const existing = texCache.get(cacheKey);
    if (existing) return existing;

    const [fallbackCanvas, fCtx] = makeCanvas(16, 16);
    fCtx.fillStyle = "#7b8088";
    fCtx.fillRect(0, 0, 16, 16);
    const tex = configureTex(new THREE.CanvasTexture(fallbackCanvas), maxAniso);
    textures.push(tex);
    texCache.set(cacheKey, tex);

    painter((readyCanvas) => {
      tex.image = readyCanvas;
      tex.needsUpdate = true;
      onTextureReady?.();
    });
    return tex;
  };

  const assetTex = (filename: string, cropTopSquare = false): THREE.Texture =>
    loadTex(`asset:${filename}:${cropTopSquare ? "crop" : "full"}`, (done) => {
      loadImage(`${TEX_BASE}${filename}`)
        .then((img) => {
          const w = img.naturalWidth || 16;
          const h = cropTopSquare ? w : img.naturalHeight || 16;
          const [c, ctx] = makeCanvas(w, h);
          ctx.drawImage(img, 0, 0, w, h, 0, 0, w, h);
          done(c);
        })
        .catch(() => {
          // keep fallback if missing
        });
    });

  const grassTopTex = (): THREE.Texture =>
    loadTex("special:grass_top", (done) => {
      loadImage(`${TEX_BASE}grass_block_top.png`)
        .then((img) => {
          const [c, ctx] = makeCanvas(16, 16);
          ctx.drawImage(img, 0, 0, 16, 16);
          // Plains grass biome tint (#7cbd4d)
          tintCanvasMultiply(ctx, 16, 16, 0.486, 0.741, 0.302);
          done(c);
        })
        .catch(() => {});
    });

  const grassSideTex = (): THREE.Texture =>
    loadTex("special:grass_side", (done) => {
      Promise.all([
        loadImage(`${TEX_BASE}grass_block_side.png`),
        loadImage(`${TEX_BASE}grass_block_side_overlay.png`),
      ])
        .then(([base, overlay]) => {
          const [c, ctx] = makeCanvas(16, 16);
          ctx.drawImage(base, 0, 0, 16, 16);
          const [ovC, ovCtx] = makeCanvas(16, 16);
          ovCtx.drawImage(overlay, 0, 0, 16, 16);
          tintCanvasMultiply(ovCtx, 16, 16, 0.486, 0.741, 0.302);
          ctx.drawImage(ovC, 0, 0);
          done(c);
        })
        .catch(() => {});
    });

  const bedPartTex = (part: "head" | "foot"): THREE.Texture =>
    loadTex(`special:straw_bed:${part}`, (done) => {
      loadImage(`${TEX_BASE}straw_bed.png`)
        .then((img) => {
          const [c, ctx] = makeCanvas(16, 16);
          // Standard Minecraft 64x64 bed texture atlas: top of head is (6,6,16,16), foot is (6,28,16,16)
          const sy = part === "head" ? 6 : 28;
          ctx.drawImage(img, 6, sy, 16, 16, 0, 0, 16, 16);
          done(c);
        })
        .catch(() => {});
    });

  const makeMat = (
    tex: THREE.Texture,
    opts: {
      roughness?: number;
      metalness?: number;
      transparent?: boolean;
      opacity?: number;
      alphaTest?: number;
      emissive?: number;
      emissiveIntensity?: number;
      side?: THREE.Side;
    } = {}
  ) => {
    const m = new THREE.MeshStandardMaterial({
      map: tex,
      roughness: opts.roughness ?? 0.85,
      metalness: opts.metalness ?? 0.04,
      transparent: opts.transparent ?? false,
      opacity: opts.opacity ?? 1,
      alphaTest: opts.alphaTest ?? 0,
      emissive: opts.emissive !== undefined ? new THREE.Color(opts.emissive) : new THREE.Color(0x000000),
      emissiveIntensity: opts.emissiveIntensity ?? 0,
      side: opts.side ?? THREE.FrontSide,
    });
    materials.push(m);
    return m;
  };

  const build = (key: string): THREE.Material | THREE.Material[] => {
    switch (key) {
      case "poplar_planks":
      case "poplar_stairs":
      case "poplar_slab":
        return makeMat(assetTex("poplar_planks.png"), { roughness: 0.8 });
      case "spruce_planks":
      case "spruce_stairs":
        return makeMat(assetTex("spruce_planks.png"), { roughness: 0.82 });
      case "dark_oak_planks":
      case "dark_oak_stairs":
        return makeMat(assetTex("dark_oak_planks.png"), { roughness: 0.84 });
      case "poplar_door_lower":
        return makeMat(assetTex("poplar_door_bottom.png"), { roughness: 0.78, alphaTest: 0.4, side: THREE.DoubleSide });
      case "poplar_door_upper":
        return makeMat(assetTex("poplar_door_top.png"), { roughness: 0.78, alphaTest: 0.4, side: THREE.DoubleSide });
      case "poplar_trapdoor":
        return makeMat(assetTex("poplar_trapdoor.png"), { roughness: 0.8, alphaTest: 0.4, side: THREE.DoubleSide });
      case "spruce_trapdoor":
        return makeMat(assetTex("spruce_trapdoor.png"), { roughness: 0.8, alphaTest: 0.4, side: THREE.DoubleSide });
      case "dark_oak_trapdoor":
        return makeMat(assetTex("dark_oak_trapdoor.png"), { roughness: 0.8, alphaTest: 0.4, side: THREE.DoubleSide });
      case "poplar_log": {
        const side = makeMat(assetTex("poplar_log.png"), { roughness: 0.88 });
        const end = makeMat(assetTex("poplar_log_top.png"), { roughness: 0.85 });
        return [side, side, end, end, side, side];
      }
      case "stripped_poplar_log": {
        const side = makeMat(assetTex("stripped_poplar_log.png"), { roughness: 0.78 });
        const end = makeMat(assetTex("stripped_poplar_log_top.png"), { roughness: 0.82 });
        return [side, side, end, end, side, side];
      }
      case "spruce_log": {
        const side = makeMat(assetTex("spruce_log.png"), { roughness: 0.88 });
        const end = makeMat(assetTex("spruce_log_top.png"), { roughness: 0.85 });
        return [side, side, end, end, side, side];
      }
      case "dark_oak_log": {
        const side = makeMat(assetTex("dark_oak_log.png"), { roughness: 0.88 });
        const end = makeMat(assetTex("dark_oak_log_top.png"), { roughness: 0.85 });
        return [side, side, end, end, side, side];
      }
      case "basalt": {
        const side = makeMat(assetTex("basalt_side.png"), { roughness: 0.9 });
        const end = makeMat(assetTex("basalt_top.png"), { roughness: 0.88 });
        return [side, side, end, end, side, side];
      }
      case "stone_bricks":
        return makeMat(assetTex("stone_bricks.png"), { roughness: 0.88 });
      case "mossy_stone_bricks":
        return makeMat(assetTex("mossy_stone_bricks.png"), { roughness: 0.9 });
      case "cracked_stone_bricks":
        return makeMat(assetTex("cracked_stone_bricks.png"), { roughness: 0.9 });
      case "cobblestone":
        return makeMat(assetTex("cobblestone.png"), { roughness: 0.92 });
      case "tuff_bricks":
        return makeMat(assetTex("tuff_bricks.png"), { roughness: 0.88 });
      case "chiseled_tuff_bricks": {
        const side = makeMat(assetTex("chiseled_tuff_bricks.png"), { roughness: 0.86 });
        const top = makeMat(assetTex("chiseled_tuff_bricks_top.png"), { roughness: 0.86 });
        return [side, side, top, top, side, side];
      }
      case "packed_ice":
        return makeMat(assetTex("packed_ice.png"), { roughness: 0.35, metalness: 0.08 });
      case "blue_ice":
        return makeMat(assetTex("blue_ice.png"), { roughness: 0.25, metalness: 0.12 });
      case "snow_block":
        return makeMat(assetTex("snow.png"), { roughness: 0.92 });
      case "quartz_bricks":
      case "quartz_stairs":
        return makeMat(assetTex("quartz_bricks.png"), { roughness: 0.55 });
      case "chiseled_quartz_block": {
        const side = makeMat(assetTex("chiseled_quartz_block.png"), { roughness: 0.55 });
        const top = makeMat(assetTex("chiseled_quartz_block_top.png"), { roughness: 0.55 });
        return [side, side, top, top, side, side];
      }
      case "sea_lantern":
        return makeMat(assetTex("sea_lantern.png", true), {
          roughness: 0.3,
          emissive: 0x7dd3fc,
          emissiveIntensity: 0.65,
        });
      case "polished_blackstone_bricks":
      case "polished_blackstone_brick_stairs":
        return makeMat(assetTex("polished_blackstone_bricks.png"), { roughness: 0.78 });
      case "cracked_polished_blackstone_bricks":
        return makeMat(assetTex("cracked_polished_blackstone_bricks.png"), { roughness: 0.85 });
      case "deepslate_bricks":
      case "deepslate_brick_stairs":
        return makeMat(assetTex("deepslate_bricks.png"), { roughness: 0.86 });
      case "deepslate_tiles":
        return makeMat(assetTex("deepslate_tiles.png"), { roughness: 0.84 });
      case "magma_block":
        return makeMat(assetTex("magma.png", true), {
          roughness: 0.7,
          emissive: 0xff6b1a,
          emissiveIntensity: 0.75,
        });
      case "obsidian":
        return makeMat(assetTex("obsidian.png"), { roughness: 0.6, metalness: 0.18 });
      case "crying_obsidian":
        return makeMat(assetTex("crying_obsidian.png"), {
          roughness: 0.55,
          emissive: 0x9333ea,
          emissiveIntensity: 0.45,
        });
      case "prismarine_bricks":
      case "prismarine_brick_stairs":
        return makeMat(assetTex("prismarine_bricks.png"), { roughness: 0.65 });
      case "dark_prismarine":
        return makeMat(assetTex("dark_prismarine.png"), { roughness: 0.7 });
      case "amethyst_block":
        return makeMat(assetTex("amethyst_block.png"), {
          roughness: 0.25,
          metalness: 0.2,
          emissive: 0x9333ea,
          emissiveIntensity: 0.25,
        });
      case "glowstone":
        return makeMat(assetTex("glowstone.png"), {
          roughness: 0.5,
          emissive: 0xffc145,
          emissiveIntensity: 0.85,
        });
      case "copper_block":
        return makeMat(assetTex("copper_block.png"), { roughness: 0.35, metalness: 0.65 });
      case "cut_copper":
        return makeMat(assetTex("cut_copper.png"), { roughness: 0.38, metalness: 0.6 });
      case "oxidized_copper":
        return makeMat(assetTex("oxidized_copper.png"), { roughness: 0.55, metalness: 0.4 });
      case "copper_grate":
        return makeMat(assetTex("copper_grate.png"), {
          roughness: 0.4,
          metalness: 0.55,
          alphaTest: 0.4,
          side: THREE.DoubleSide,
        });
      case "iron_bars":
        return makeMat(assetTex("iron_bars.png"), {
          roughness: 0.35,
          metalness: 0.75,
          alphaTest: 0.4,
          side: THREE.DoubleSide,
        });
      case "white_wool":
      case "white_wool_stairs":
        return makeMat(assetTex("white_wool.png"), { roughness: 0.96 });
      case "gray_concrete":
      case "gray_concrete_stairs":
        return makeMat(assetTex("gray_concrete.png"), { roughness: 0.85 });
      case "red_poplar_leaves":
        return makeMat(assetTex("red_poplar_leaves.png"), {
          roughness: 0.88,
          alphaTest: 0.4,
          side: THREE.DoubleSide,
        });
      case "flowering_azalea_leaves":
        return makeMat(assetTex("flowering_azalea_leaves.png"), {
          roughness: 0.88,
          alphaTest: 0.4,
          side: THREE.DoubleSide,
        });
      case "glass_pane":
        return makeMat(assetTex("glass.png"), {
          roughness: 0.12,
          metalness: 0.08,
          transparent: true,
          opacity: 0.72,
          alphaTest: 0.04,
          side: THREE.DoubleSide,
        });
      case "bookshelf": {
        const side = makeMat(assetTex("bookshelf.png"), { roughness: 0.82 });
        const top = makeMat(assetTex("oak_planks.png"), { roughness: 0.82 });
        return [side, side, top, top, side, side];
      }
      case "oak_planks":
      case "oak_fence":
        return makeMat(assetTex("oak_planks.png"), { roughness: 0.82 });
      case "grass_block": {
        const side = makeMat(grassSideTex(), { roughness: 0.9 });
        const top = makeMat(grassTopTex(), { roughness: 0.92 });
        const bot = makeMat(assetTex("dirt.png"), { roughness: 0.95 });
        return [side, side, top, bot, side, side];
      }
      case "dirt":
        return makeMat(assetTex("dirt.png"), { roughness: 0.95 });
      case "moss_block":
        return makeMat(assetTex("moss_block.png"), { roughness: 0.94 });
      case "lantern":
        return makeMat(assetTex("lantern.png", true), {
          roughness: 0.4,
          metalness: 0.45,
          emissive: 0xffa726,
          emissiveIntensity: 0.65,
          alphaTest: 0.3,
          side: THREE.DoubleSide,
        });
      case "soul_lantern":
        return makeMat(assetTex("soul_lantern.png", true), {
          roughness: 0.4,
          metalness: 0.45,
          emissive: 0x38bdf8,
          emissiveIntensity: 0.75,
          alphaTest: 0.3,
          side: THREE.DoubleSide,
        });
      case "straw_bed_head": {
        const top = makeMat(bedPartTex("head"), { roughness: 0.9 });
        const side = makeMat(assetTex("poplar_planks.png"), { roughness: 0.85 });
        return [side, side, top, side, side, side];
      }
      case "straw_bed_foot": {
        const top = makeMat(bedPartTex("foot"), { roughness: 0.9 });
        const side = makeMat(assetTex("poplar_planks.png"), { roughness: 0.85 });
        return [side, side, top, side, side, side];
      }
      case "shelf_mushroom":
        return makeMat(assetTex("shelf_mushroom_stage1.png"), {
          roughness: 0.85,
          alphaTest: 0.35,
          side: THREE.DoubleSide,
        });
      case "campfire": {
        const logs = makeMat(assetTex("campfire_log_lit.png", true), {
          roughness: 0.78,
          emissive: 0xff5722,
          emissiveIntensity: 0.28,
        });
        const flame = makeMat(assetTex("campfire_fire.png", true), {
          roughness: 0.4,
          emissive: 0xff9800,
          emissiveIntensity: 0.95,
          alphaTest: 0.35,
          side: THREE.DoubleSide,
        });
        return [logs, flame];
      }
      case "flower_pot":
        return makeMat(assetTex("flower_pot.png"), {
          roughness: 0.88,
          alphaTest: 0.2,
          side: THREE.DoubleSide,
        });
      default:
        return makeMat(assetTex("stone_bricks.png"), { roughness: 0.88 });
    }
  };

  return {
    getMaterial(visualKey: string) {
      let hit = matCache.get(visualKey);
      if (!hit) {
        hit = build(visualKey);
        matCache.set(visualKey, hit);
      }
      return hit;
    },
    dispose() {
      textures.forEach((t) => t.dispose());
      materials.forEach((m) => m.dispose());
      texCache.clear();
      matCache.clear();
    },
  };
}

export interface BlockGeometries {
  cube: THREE.BufferGeometry;
  stair: THREE.BufferGeometry;
  stair_outer: THREE.BufferGeometry;
  stair_inner: THREE.BufferGeometry;
  slab: THREE.BufferGeometry;
  door: THREE.BufferGeometry;
  trapdoor: THREE.BufferGeometry;
  pane: THREE.BufferGeometry;
  fence: THREE.BufferGeometry;
  bed: THREE.BufferGeometry;
  lantern: THREE.BufferGeometry;
  campfire: THREE.BufferGeometry;
  mushroom: THREE.BufferGeometry;
  pot: THREE.BufferGeometry;
  dispose(): void;
}

function safeMerge(parts: THREE.BufferGeometry[], useGroups = false): THREE.BufferGeometry {
  const allIndexed = parts.every((g) => g.index !== null);
  const normalized = allIndexed
    ? parts
    : parts.map((g) => (g.index !== null ? g.toNonIndexed() : g));
  const merged = mergeGeometries(normalized, useGroups);
  for (const g of normalized) {
    if (!parts.includes(g)) g.dispose();
  }
  if (!merged) {
    throw new Error("Failed to merge block geometries");
  }
  return merged;
}

export function createMinecraftGeometries(): BlockGeometries {
  const cube = new THREE.BoxGeometry(1, 1, 1);

  // Straight stair: high step at +Z
  const s1 = new THREE.BoxGeometry(1, 0.5, 1);
  s1.translate(0, -0.25, 0);
  const s2 = new THREE.BoxGeometry(1, 0.5, 0.5);
  s2.translate(0, 0.25, 0.25);
  const stair = safeMerge([s1, s2]);
  s1.dispose();
  s2.dispose();

  // Outer-left corner stair (facing=south): raised corner quadrant at (+X, +Z)
  const so1 = new THREE.BoxGeometry(1, 0.5, 1);
  so1.translate(0, -0.25, 0);
  const so2 = new THREE.BoxGeometry(0.5, 0.5, 0.5);
  so2.translate(0.25, 0.25, 0.25);
  const stair_outer = safeMerge([so1, so2]);
  so1.dispose();
  so2.dispose();

  // Inner-left corner stair (facing=south): full +Z step + (+X, -Z) step
  const si1 = new THREE.BoxGeometry(1, 0.5, 1);
  si1.translate(0, -0.25, 0);
  const si2 = new THREE.BoxGeometry(1, 0.5, 0.5);
  si2.translate(0, 0.25, 0.25);
  const si3 = new THREE.BoxGeometry(0.5, 0.5, 0.5);
  si3.translate(0.25, 0.25, -0.25);
  const stair_inner = safeMerge([si1, si2, si3]);
  si1.dispose();
  si2.dispose();
  si3.dispose();

  const slab = new THREE.BoxGeometry(1, 0.5, 1);
  slab.translate(0, -0.25, 0);

  const door = new THREE.BoxGeometry(1, 1, 0.18);
  door.translate(0, 0, -0.41);

  const trapdoor = new THREE.BoxGeometry(1, 0.18, 1);
  trapdoor.translate(0, -0.41, 0);

  const pane = new THREE.BoxGeometry(1, 1, 0.14);

  const fPost = new THREE.BoxGeometry(0.26, 1, 0.26);
  const fRail1 = new THREE.BoxGeometry(1, 0.16, 0.14);
  fRail1.translate(0, 0.25, 0);
  const fRail2 = new THREE.BoxGeometry(1, 0.16, 0.14);
  fRail2.translate(0, -0.1, 0);
  const fence = safeMerge([fPost, fRail1, fRail2]);
  fPost.dispose();
  fRail1.dispose();
  fRail2.dispose();

  const bed = new THREE.BoxGeometry(1, 0.56, 1);
  bed.translate(0, -0.22, 0);

  const lBody = new THREE.BoxGeometry(0.38, 0.45, 0.38);
  lBody.translate(0, -0.05, 0);
  const lTop = new THREE.BoxGeometry(0.24, 0.16, 0.24);
  lTop.translate(0, 0.25, 0);
  const lantern = safeMerge([lBody, lTop]);
  lBody.dispose();
  lTop.dispose();

  // Campfire: group 0 = logs, group 1 = crossed flame cards
  const c1 = new THREE.BoxGeometry(0.92, 0.22, 0.24);
  c1.translate(0, -0.39, 0.22);
  const c2 = new THREE.BoxGeometry(0.92, 0.22, 0.24);
  c2.translate(0, -0.39, -0.22);
  const c3 = new THREE.BoxGeometry(0.24, 0.22, 0.92);
  c3.translate(0.22, -0.23, 0);
  const c4 = new THREE.BoxGeometry(0.24, 0.22, 0.92);
  c4.translate(-0.22, -0.23, 0);
  const logsMerged = safeMerge([c1, c2, c3, c4]);
  c1.dispose();
  c2.dispose();
  c3.dispose();
  c4.dispose();

  const f1 = new THREE.PlaneGeometry(0.75, 0.72);
  f1.rotateY(Math.PI / 4);
  f1.translate(0, 0.06, 0);
  const f2 = new THREE.PlaneGeometry(0.75, 0.72);
  f2.rotateY(-Math.PI / 4);
  f2.translate(0, 0.06, 0);
  const flameMerged = safeMerge([f1, f2]);
  f1.dispose();
  f2.dispose();

  const campfire = safeMerge([logsMerged, flameMerged], true);
  logsMerged.dispose();
  flameMerged.dispose();

  const m1 = new THREE.BoxGeometry(0.62, 0.14, 0.38);
  m1.translate(-0.08, 0.12, 0.31);
  const m2 = new THREE.BoxGeometry(0.46, 0.12, 0.3);
  m2.translate(0.16, -0.15, 0.35);
  const mushroom = safeMerge([m1, m2]);
  m1.dispose();
  m2.dispose();

  const pot = new THREE.BoxGeometry(0.38, 0.38, 0.38);
  pot.translate(0, -0.31, 0);

  return {
    cube,
    stair,
    stair_outer,
    stair_inner,
    slab,
    door,
    trapdoor,
    pane,
    fence,
    bed,
    lantern,
    campfire,
    mushroom,
    pot,
    dispose() {
      cube.dispose();
      stair.dispose();
      stair_outer.dispose();
      stair_inner.dispose();
      slab.dispose();
      door.dispose();
      trapdoor.dispose();
      pane.dispose();
      fence.dispose();
      bed.dispose();
      lantern.dispose();
      campfire.dispose();
      mushroom.dispose();
      pot.dispose();
    },
  };
}
