import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";

export type ThemeName = string;
export type RoofStyle = "gabled" | "hipped" | "flat_battlement" | "spire";
export type ZoneType = "main_hall" | "tower" | "courtyard" | "garden";

export interface DynamicPalette {
  foundation: string;
  wall_main: string;
  wall_variant: string;
  roof_main: string;
  roof_trim: string;
  accent: string;
  window: string;
}

export interface Blueprint {
  grid_size: [number, number, number];
  theme: string;
  concept?: string;
  tower_count: number;
  garden_density: number;
  roof_style: RoofStyle;
  seed: number | null;
  description: string;
  palette?: DynamicPalette;
  zones?: ZoneType[][];
}

const MC_DATA_VERSION = Number(process.env.MC_DATA_VERSION || 5023);
const FACES = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"] as const;
type Face = (typeof FACES)[number];

const OPPOSITE_FACE: Record<Face, Face> = {
  "+X": "-X",
  "-X": "+X",
  "+Y": "-Y",
  "-Y": "+Y",
  "+Z": "-Z",
  "-Z": "+Z",
};

const DIRS = ["north", "east", "south", "west"] as const;

function rotateBlockState(stateStr: string, rot: number): string {
  if (rot === 0 || !stateStr.includes("[")) return stateStr;
  const idx = stateStr.indexOf("[");
  const name = stateStr.slice(0, idx);
  const propsRaw = stateStr.slice(idx + 1, -1);
  const props: Record<string, string> = {};
  for (const part of propsRaw.split(",")) {
    const [k, v] = part.split("=");
    if (k && v) props[k] = v;
  }
  const steps = rot / 90;
  if (props.facing && (DIRS as readonly string[]).includes(props.facing)) {
    const i = DIRS.indexOf(props.facing as (typeof DIRS)[number]);
    props.facing = DIRS[(i + steps) % 4];
  }
  if (props.axis && (rot === 90 || rot === 270)) {
    if (props.axis === "x") props.axis = "z";
    else if (props.axis === "z") props.axis = "x";
  }
  const hasConn = DIRS.some((d) => d in props);
  if (hasConn) {
    const oldConn: Record<string, string> = {};
    for (const d of DIRS) {
      if (d in props) oldConn[d] = props[d];
    }
    for (const [d, v] of Object.entries(oldConn)) {
      const i = DIRS.indexOf(d as (typeof DIRS)[number]);
      props[DIRS[(i + steps) % 4]] = v;
    }
  }
  const sorted = Object.keys(props)
    .sort()
    .map((k) => `${k}=${props[k]}`)
    .join(",");
  return `${name}[${sorted}]`;
}

function rotateSocketLabel(label: string, rot: number): string {
  const at = label.indexOf("@");
  if (at === -1) return label;
  const prefix = label.slice(0, at);
  const ang = Number(label.slice(at + 1));
  return `${prefix}@${(ang + rot) % 360}`;
}

function rotateSockets(s: Record<Face, string>, rot: number): Record<Face, string> {
  if (rot === 0) return { ...s };
  if (rot === 90) {
    return {
      "+X": s["-Z"],
      "+Z": s["+X"],
      "-X": s["+Z"],
      "-Z": s["-X"],
      "+Y": rotateSocketLabel(s["+Y"], 90),
      "-Y": rotateSocketLabel(s["-Y"], 90),
    };
  }
  if (rot === 180) {
    return {
      "+X": s["-X"],
      "+Z": s["-Z"],
      "-X": s["+X"],
      "-Z": s["+Z"],
      "+Y": rotateSocketLabel(s["+Y"], 180),
      "-Y": rotateSocketLabel(s["-Y"], 180),
    };
  }
  return {
    "+X": s["+Z"],
    "+Z": s["-X"],
    "-X": s["-Z"],
    "-Z": s["+X"],
    "+Y": rotateSocketLabel(s["+Y"], 270),
    "-Y": rotateSocketLabel(s["-Y"], 270),
  };
}

const SYM_SOCKETS = new Set(["air", "ground", "int", "int_v", "roof_in", "tower_v", "garden"]);

function socketsCompatible(a: string, b: string): boolean {
  if ((a === "wall_e" && b === "wall_eF") || (a === "wall_eF" && b === "wall_e")) return true;
  if ((a === "roof_e" && b === "roof_eF") || (a === "roof_eF" && b === "roof_e")) return true;
  if (a === b && SYM_SOCKETS.has(a)) return true;
  if ((a === "air" && b === "garden") || (a === "garden" && b === "air")) return true;
  if ((a === "air" && b === "roof_in") || (a === "roof_in" && b === "air")) return true;
  if (a.includes("@") && b.includes("@")) {
    const [pa, ra] = a.split("@");
    const [pb, rb] = b.split("@");
    if (ra === rb) {
      const pair = [pa, pb].sort().join("+");
      return (
        pair === "wall_base+wall_top" ||
        pair === "roof_mount+wall_top" ||
        pair === "corner_base+corner_top" ||
        pair === "corner_top+roof_corner_mount"
      );
    }
  }
  return false;
}

const AIR = "minecraft:air";
const POPLAR_LOG_Y = "minecraft:poplar_log[axis=y]";
const POPLAR_LOG_X = "minecraft:poplar_log[axis=x]";
const STRIPPED_POPLAR_Y = "minecraft:stripped_poplar_log[axis=y]";
const POPLAR_PLANKS = "minecraft:poplar_planks";
const POPLAR_SLAB_BOT = "minecraft:poplar_slab[type=bottom,waterlogged=false]";
const STONE_BRICKS = "minecraft:stone_bricks";
const MOSSY_BRICKS = "minecraft:mossy_stone_bricks";
const CRACKED_BRICKS = "minecraft:cracked_stone_bricks";
const TUFF_CHISELED = "minecraft:chiseled_tuff_bricks";
const TUFF_BRICKS = "minecraft:tuff_bricks";
const COPPER_GRATE = "minecraft:copper_grate[waterlogged=false]";
const COPPER_BLOCK = "minecraft:copper_block";
const CUT_COPPER = "minecraft:cut_copper";
const OXIDIZED_COPPER = "minecraft:oxidized_copper";
const WHITE_WOOL = "minecraft:white_wool";
const GRAY_CONCRETE = "minecraft:gray_concrete";
const BOOKSHELF = "minecraft:bookshelf";
const LANTERN_HANG = "minecraft:lantern[hanging=true,waterlogged=false]";
const LANTERN_STAND = "minecraft:lantern[hanging=false,waterlogged=false]";
const CAMPFIRE_LIT = "minecraft:campfire[facing=south,lit=true,signal_fire=false,waterlogged=false]";
const RED_LEAVES = "minecraft:red_poplar_leaves[distance=1,persistent=true,waterlogged=false]";
const SHELF_MUSHROOM_N = "minecraft:shelf_mushroom[facing=north]";
const SHELF_MUSHROOM_E = "minecraft:shelf_mushroom[facing=east]";
const MOSS_BLOCK = "minecraft:moss_block";
const GRASS_BLOCK = "minecraft:grass_block[snowy=false]";
const FLOWER_POT = "minecraft:flower_pot";
const GLASS_PANE_EW = "minecraft:glass_pane[east=true,north=false,south=false,waterlogged=false,west=true]";
const GLASS_PANE_NS = "minecraft:glass_pane[east=false,north=true,south=true,waterlogged=false,west=false]";
const OAK_FENCE_EW = "minecraft:oak_fence[east=true,north=false,south=false,waterlogged=false,west=true]";

function makeGrid(): string[] {
  return new Array<string>(125).fill(AIR);
}

function gIdx(x: number, y: number, z: number): number {
  return x * 25 + y * 5 + z;
}

function fillFloor(g: string[], y: number, blk: string): void {
  for (let x = 0; x < 5; x++) {
    for (let z = 0; z < 5; z++) {
      g[gIdx(x, y, z)] = blk;
    }
  }
}

interface BaseModule {
  name: string;
  blocks: string[];
  sockets: Record<Face, string>;
  weight: number;
  tags: string[];
}

export interface ModuleVariant {
  actionId: number;
  baseName: string;
  rotation: number;
  blocks: string[];
  sockets: Record<Face, string>;
  weight: number;
  tags: Set<string>;
}

function createBaseModules(): BaseModule[] {
  const mods: BaseModule[] = [];

  // 1. foundation_floor
  {
    const g = makeGrid();
    fillFloor(g, 0, STONE_BRICKS);
    for (let x = 1; x <= 3; x++) for (let z = 1; z <= 3; z++) g[gIdx(x, 0, z)] = POPLAR_PLANKS;
    mods.push({
      name: "foundation_floor",
      blocks: g,
      sockets: { "+X": "int", "-X": "int", "+Z": "int", "-Z": "int", "+Y": "int_v", "-Y": "ground" },
      weight: 1.4,
      tags: ["interior", "ground_only", "floor"],
    });
  }

  // 2. wall_window
  {
    const g = makeGrid();
    fillFloor(g, 0, POPLAR_PLANKS);
    for (let x = 0; x < 5; x++) for (let y = 0; y < 5; y++) g[gIdx(x, y, 0)] = POPLAR_PLANKS;
    for (let y = 0; y < 5; y++) {
      g[gIdx(0, y, 0)] = POPLAR_LOG_Y;
      g[gIdx(4, y, 0)] = POPLAR_LOG_Y;
    }
    for (let x = 0; x < 5; x++) {
      g[gIdx(x, 0, 0)] = STONE_BRICKS;
      g[gIdx(x, 4, 0)] = POPLAR_LOG_X;
    }
    for (let x = 1; x <= 3; x++) for (let y = 2; y <= 3; y++) g[gIdx(x, y, 0)] = GLASS_PANE_EW;
    g[gIdx(2, 1, 0)] = TUFF_CHISELED;
    mods.push({
      name: "wall_window",
      blocks: g,
      sockets: { "+X": "wall_e", "-X": "wall_eF", "+Z": "int", "-Z": "air", "+Y": "wall_top@0", "-Y": "wall_base@0" },
      weight: 1.5,
      tags: ["exterior", "wall"],
    });
  }

  // 3. wall_solid
  {
    const g = makeGrid();
    fillFloor(g, 0, POPLAR_PLANKS);
    for (let x = 0; x < 5; x++) for (let y = 0; y < 5; y++) g[gIdx(x, y, 0)] = STONE_BRICKS;
    for (let y = 0; y < 5; y++) {
      g[gIdx(0, y, 0)] = POPLAR_LOG_Y;
      g[gIdx(4, y, 0)] = POPLAR_LOG_Y;
    }
    for (let x = 0; x < 5; x++) g[gIdx(x, 4, 0)] = TUFF_CHISELED;
    g[gIdx(2, 2, 0)] = TUFF_CHISELED;
    mods.push({
      name: "wall_solid",
      blocks: g,
      sockets: { "+X": "wall_e", "-X": "wall_eF", "+Z": "int", "-Z": "air", "+Y": "wall_top@0", "-Y": "wall_base@0" },
      weight: 1.2,
      tags: ["exterior", "wall"],
    });
  }

  // 4. wall_timber_frame
  {
    const g = makeGrid();
    fillFloor(g, 0, POPLAR_PLANKS);
    for (let x = 0; x < 5; x++) for (let y = 0; y < 5; y++) g[gIdx(x, y, 0)] = WHITE_WOOL;
    for (let y = 0; y < 5; y++) {
      g[gIdx(0, y, 0)] = POPLAR_LOG_Y;
      g[gIdx(4, y, 0)] = POPLAR_LOG_Y;
    }
    for (let x = 0; x < 5; x++) {
      g[gIdx(x, 0, 0)] = STONE_BRICKS;
      g[gIdx(x, 4, 0)] = POPLAR_LOG_X;
    }
    for (let y = 1; y <= 3; y++) g[gIdx(2, y, 0)] = STRIPPED_POPLAR_Y;
    mods.push({
      name: "wall_timber_frame",
      blocks: g,
      sockets: { "+X": "wall_e", "-X": "wall_eF", "+Z": "int", "-Z": "air", "+Y": "wall_top@0", "-Y": "wall_base@0" },
      weight: 1.3,
      tags: ["exterior", "wall"],
    });
  }

  // 5. entrance_arch
  {
    const g = makeGrid();
    fillFloor(g, 0, STONE_BRICKS);
    for (let x = 0; x < 5; x++) for (let y = 0; y < 5; y++) g[gIdx(x, y, 0)] = STONE_BRICKS;
    for (let y = 0; y < 5; y++) {
      g[gIdx(0, y, 0)] = POPLAR_LOG_Y;
      g[gIdx(4, y, 0)] = POPLAR_LOG_Y;
    }
    for (let x = 1; x <= 3; x++) for (let y = 1; y <= 3; y++) g[gIdx(x, y, 0)] = AIR;
    g[gIdx(1, 3, 0)] = "minecraft:poplar_stairs[facing=west,half=top,shape=straight,waterlogged=false]";
    g[gIdx(3, 3, 0)] = "minecraft:poplar_stairs[facing=east,half=top,shape=straight,waterlogged=false]";
    g[gIdx(2, 1, 0)] = "minecraft:poplar_door[facing=north,half=lower,hinge=left,open=false,powered=false]";
    g[gIdx(2, 2, 0)] = "minecraft:poplar_door[facing=north,half=upper,hinge=left,open=false,powered=false]";
    g[gIdx(2, 3, 1)] = LANTERN_HANG;
    mods.push({
      name: "entrance_arch",
      blocks: g,
      sockets: { "+X": "wall_e", "-X": "wall_eF", "+Z": "int", "-Z": "air", "+Y": "wall_top@0", "-Y": "wall_base@0" },
      weight: 0.9,
      tags: ["exterior", "entrance", "ground_only"],
    });
  }

  // 6. corner_pillar
  {
    const g = makeGrid();
    fillFloor(g, 0, POPLAR_PLANKS);
    for (let x = 0; x < 5; x++) for (let y = 0; y < 5; y++) g[gIdx(x, y, 0)] = STONE_BRICKS;
    for (let z = 0; z < 5; z++) for (let y = 0; y < 5; y++) g[gIdx(0, y, z)] = STONE_BRICKS;
    for (let y = 0; y < 5; y++) {
      g[gIdx(0, y, 0)] = POPLAR_LOG_Y;
      g[gIdx(4, y, 0)] = POPLAR_LOG_Y;
      g[gIdx(0, y, 4)] = POPLAR_LOG_Y;
    }
    for (let x = 0; x < 5; x++) g[gIdx(x, 4, 0)] = TUFF_CHISELED;
    for (let z = 0; z < 5; z++) g[gIdx(0, 4, z)] = TUFF_CHISELED;
    g[gIdx(2, 2, 0)] = GLASS_PANE_EW;
    g[gIdx(0, 2, 2)] = GLASS_PANE_NS;
    mods.push({
      name: "corner_pillar",
      blocks: g,
      sockets: { "+X": "wall_e", "-X": "air", "+Z": "wall_eF", "-Z": "air", "+Y": "corner_top@0", "-Y": "corner_base@0" },
      weight: 1.3,
      tags: ["exterior", "corner"],
    });
  }

  // 7. interior_library
  {
    const g = makeGrid();
    fillFloor(g, 0, POPLAR_PLANKS);
    for (let x = 1; x <= 3; x++) for (let y = 1; y <= 3; y++) g[gIdx(x, y, 1)] = BOOKSHELF;
    g[gIdx(2, 1, 3)] = "minecraft:poplar_stairs[facing=north,half=bottom,shape=straight,waterlogged=false]";
    g[gIdx(2, 4, 2)] = LANTERN_HANG;
    mods.push({
      name: "interior_library",
      blocks: g,
      sockets: { "+X": "int", "-X": "int", "+Z": "int", "-Z": "int", "+Y": "int_v", "-Y": "int_v" },
      weight: 1.1,
      tags: ["interior"],
    });
  }

  // 8. interior_hearth
  {
    const g = makeGrid();
    fillFloor(g, 0, POPLAR_PLANKS);
    for (let x = 1; x <= 3; x++) for (let y = 1; y <= 3; y++) g[gIdx(x, y, 1)] = TUFF_CHISELED;
    g[gIdx(2, 2, 1)] = AIR;
    g[gIdx(2, 1, 1)] = CAMPFIRE_LIT;
    g[gIdx(1, 1, 3)] = "minecraft:poplar_stairs[facing=north,half=bottom,shape=straight,waterlogged=false]";
    g[gIdx(3, 1, 3)] = "minecraft:poplar_stairs[facing=north,half=bottom,shape=straight,waterlogged=false]";
    g[gIdx(2, 4, 3)] = LANTERN_HANG;
    mods.push({
      name: "interior_hearth",
      blocks: g,
      sockets: { "+X": "int", "-X": "int", "+Z": "int", "-Z": "int", "+Y": "int_v", "-Y": "int_v" },
      weight: 1.0,
      tags: ["interior"],
    });
  }

  // 9. interior_bedroom
  {
    const g = makeGrid();
    fillFloor(g, 0, POPLAR_PLANKS);
    g[gIdx(2, 1, 2)] = "minecraft:straw_bed[facing=north,occupied=false,part=foot]";
    g[gIdx(2, 1, 1)] = "minecraft:straw_bed[facing=north,occupied=false,part=head]";
    g[gIdx(1, 1, 1)] = POPLAR_PLANKS;
    g[gIdx(1, 2, 1)] = LANTERN_STAND;
    g[gIdx(3, 1, 1)] = BOOKSHELF;
    mods.push({
      name: "interior_bedroom",
      blocks: g,
      sockets: { "+X": "int", "-X": "int", "+Z": "int", "-Z": "int", "+Y": "int_v", "-Y": "int_v" },
      weight: 1.0,
      tags: ["interior"],
    });
  }

  // 10. interior_hall
  {
    const g = makeGrid();
    fillFloor(g, 0, POPLAR_PLANKS);
    g[gIdx(2, 4, 2)] = LANTERN_HANG;
    for (let y = 1; y < 5; y++) {
      g[gIdx(0, y, 0)] = STRIPPED_POPLAR_Y;
      g[gIdx(4, y, 4)] = STRIPPED_POPLAR_Y;
    }
    mods.push({
      name: "interior_hall",
      blocks: g,
      sockets: { "+X": "int", "-X": "int", "+Z": "int", "-Z": "int", "+Y": "int_v", "-Y": "int_v" },
      weight: 1.2,
      tags: ["interior"],
    });
  }

  // 11. stair_core
  {
    const g = makeGrid();
    fillFloor(g, 0, POPLAR_PLANKS);
    for (let y = 0; y < 5; y++) g[gIdx(2, y, 2)] = STRIPPED_POPLAR_Y;
    g[gIdx(1, 1, 2)] = "minecraft:poplar_stairs[facing=north,half=bottom,shape=straight,waterlogged=false]";
    g[gIdx(1, 2, 1)] = POPLAR_SLAB_BOT;
    g[gIdx(2, 2, 1)] = "minecraft:poplar_stairs[facing=east,half=bottom,shape=straight,waterlogged=false]";
    g[gIdx(3, 3, 1)] = POPLAR_SLAB_BOT;
    g[gIdx(3, 3, 2)] = "minecraft:poplar_stairs[facing=south,half=bottom,shape=straight,waterlogged=false]";
    g[gIdx(3, 4, 3)] = POPLAR_SLAB_BOT;
    g[gIdx(2, 4, 3)] = "minecraft:poplar_stairs[facing=west,half=bottom,shape=straight,waterlogged=false]";
    mods.push({
      name: "stair_core",
      blocks: g,
      sockets: { "+X": "int", "-X": "int", "+Z": "int", "-Z": "int", "+Y": "int_v", "-Y": "int_v" },
      weight: 1.1,
      tags: ["interior", "stairs"],
    });
  }

  // 12. tower_body
  {
    const g = makeGrid();
    for (let y = 0; y < 5; y++) {
      for (let i = 1; i <= 3; i++) {
        g[gIdx(i, y, 0)] = TUFF_BRICKS;
        g[gIdx(i, y, 4)] = TUFF_BRICKS;
        g[gIdx(0, y, i)] = TUFF_BRICKS;
        g[gIdx(4, y, i)] = TUFF_BRICKS;
      }
    }
    fillFloor(g, 0, STONE_BRICKS);
    g[gIdx(2, 2, 0)] = COPPER_GRATE;
    g[gIdx(2, 2, 4)] = COPPER_GRATE;
    g[gIdx(0, 2, 2)] = COPPER_GRATE;
    for (let y = 1; y < 5; y++) g[gIdx(2, y, 2)] = STRIPPED_POPLAR_Y;
    mods.push({
      name: "tower_body",
      blocks: g,
      sockets: { "+X": "air", "-X": "air", "+Z": "air", "-Z": "air", "+Y": "tower_v", "-Y": "tower_v" },
      weight: 0.7,
      tags: ["tower", "exterior"],
    });
  }

  // 13. tower_crown
  {
    const g = makeGrid();
    fillFloor(g, 0, TUFF_CHISELED);
    for (let i = 1; i <= 3; i++) {
      g[gIdx(i, 1, 0)] = TUFF_BRICKS;
      g[gIdx(i, 1, 4)] = TUFF_BRICKS;
      g[gIdx(0, 1, i)] = TUFF_BRICKS;
      g[gIdx(4, 1, i)] = TUFF_BRICKS;
    }
    for (const [cx, cz] of [[0, 1], [0, 3], [4, 1], [4, 3], [1, 0], [3, 0], [1, 4], [3, 4]]) {
      g[gIdx(cx, 2, cz)] = TUFF_CHISELED;
    }
    for (let y = 1; y <= 3; y++) g[gIdx(2, y, 2)] = COPPER_BLOCK;
    g[gIdx(2, 4, 2)] = LANTERN_STAND;
    g[gIdx(1, 2, 0)] = COPPER_GRATE;
    mods.push({
      name: "tower_crown",
      blocks: g,
      sockets: { "+X": "air", "-X": "air", "+Z": "air", "-Z": "air", "+Y": "air", "-Y": "tower_v" },
      weight: 0.6,
      tags: ["tower", "roof", "exterior"],
    });
  }

  // 14. roof_sloped
  {
    const g = makeGrid();
    for (let z = 0; z < 5; z++) {
      const y = Math.min(z, 4);
      for (let x = 0; x < 5; x++) {
        g[gIdx(x, y, z)] = "minecraft:white_wool_stairs[facing=south,half=bottom,shape=straight,waterlogged=false]";
        if (y > 0) g[gIdx(x, y - 1, z)] = POPLAR_PLANKS;
      }
    }
    g[gIdx(0, 0, 0)] = "minecraft:poplar_stairs[facing=south,half=bottom,shape=straight,waterlogged=false]";
    g[gIdx(4, 0, 0)] = "minecraft:poplar_stairs[facing=south,half=bottom,shape=straight,waterlogged=false]";
    mods.push({
      name: "roof_sloped",
      blocks: g,
      sockets: { "+X": "roof_e", "-X": "roof_eF", "+Z": "roof_in", "-Z": "air", "+Y": "air", "-Y": "roof_mount@0" },
      weight: 1.3,
      tags: ["roof", "exterior"],
    });
  }

  // 15. roof_corner
  {
    const g = makeGrid();
    for (let x = 0; x < 5; x++) {
      for (let z = 0; z < 5; z++) {
        const y = Math.min(x, z);
        if (x === z) {
          g[gIdx(x, y, z)] = "minecraft:white_wool_stairs[facing=south,half=bottom,shape=outer_left,waterlogged=false]";
        } else if (z < x) {
          g[gIdx(x, y, z)] = "minecraft:white_wool_stairs[facing=south,half=bottom,shape=straight,waterlogged=false]";
        } else {
          g[gIdx(x, y, z)] = "minecraft:white_wool_stairs[facing=east,half=bottom,shape=straight,waterlogged=false]";
        }
        if (y > 0) g[gIdx(x, y - 1, z)] = POPLAR_PLANKS;
      }
    }
    mods.push({
      name: "roof_corner",
      blocks: g,
      sockets: { "+X": "roof_e", "-X": "air", "+Z": "roof_eF", "-Z": "air", "+Y": "air", "-Y": "roof_corner_mount@0" },
      weight: 1.3,
      tags: ["roof", "exterior"],
    });
  }

  // 16. roof_ridge
  {
    const g = makeGrid();
    fillFloor(g, 0, POPLAR_PLANKS);
    fillFloor(g, 1, GRAY_CONCRETE);
    for (let x = 1; x <= 3; x++) for (let z = 1; z <= 3; z++) g[gIdx(x, 2, z)] = POPLAR_SLAB_BOT;
    g[gIdx(2, 2, 2)] = LANTERN_STAND;
    mods.push({
      name: "roof_ridge",
      blocks: g,
      sockets: { "+X": "roof_in", "-X": "roof_in", "+Z": "roof_in", "-Z": "roof_in", "+Y": "air", "-Y": "int_v" },
      weight: 1.2,
      tags: ["roof"],
    });
  }

  // 17. garden_mushroom
  {
    const g = makeGrid();
    fillFloor(g, 0, MOSS_BLOCK);
    for (let y = 1; y <= 3; y++) g[gIdx(1, y, 1)] = POPLAR_LOG_Y;
    for (let y = 3; y <= 4; y++) {
      for (let z = 0; z <= 2; z++) g[gIdx(1, y, z)] = RED_LEAVES;
      for (let x = 0; x <= 2; x++) g[gIdx(x, y, 1)] = RED_LEAVES;
    }
    g[gIdx(1, 2, 0)] = SHELF_MUSHROOM_N;
    g[gIdx(2, 2, 1)] = SHELF_MUSHROOM_E;
    g[gIdx(3, 1, 3)] = FLOWER_POT;
    mods.push({
      name: "garden_mushroom",
      blocks: g,
      sockets: { "+X": "garden", "-X": "garden", "+Z": "garden", "-Z": "garden", "+Y": "air", "-Y": "ground" },
      weight: 0.9,
      tags: ["garden", "ground_only"],
    });
  }

  // 18. garden_path
  {
    const g = makeGrid();
    fillFloor(g, 0, GRASS_BLOCK);
    for (let x = 1; x <= 3; x++) for (let z = 0; z < 5; z++) g[gIdx(x, 0, z)] = STONE_BRICKS;
    for (let z = 0; z < 5; z++) g[gIdx(0, 1, z)] = OAK_FENCE_EW;
    g[gIdx(4, 1, 2)] = POPLAR_LOG_Y;
    g[gIdx(4, 2, 2)] = LANTERN_STAND;
    mods.push({
      name: "garden_path",
      blocks: g,
      sockets: { "+X": "garden", "-X": "garden", "+Z": "garden", "-Z": "garden", "+Y": "air", "-Y": "ground" },
      weight: 0.8,
      tags: ["garden", "ground_only"],
    });
  }

  // 19. balcony_copper
  {
    const g = makeGrid();
    fillFloor(g, 0, COPPER_GRATE);
    for (let x = 0; x < 5; x++) g[gIdx(x, 1, 0)] = COPPER_GRATE;
    for (let y = 1; y <= 3; y++) {
      g[gIdx(0, y, 0)] = TUFF_CHISELED;
      g[gIdx(4, y, 0)] = TUFF_CHISELED;
    }
    g[gIdx(0, 4, 0)] = LANTERN_HANG;
    g[gIdx(4, 4, 0)] = LANTERN_HANG;
    for (let x = 0; x < 5; x++) g[gIdx(x, 0, 4)] = POPLAR_PLANKS;
    mods.push({
      name: "balcony_copper",
      blocks: g,
      sockets: { "+X": "wall_e", "-X": "wall_eF", "+Z": "int", "-Z": "air", "+Y": "air", "-Y": "roof_mount@0" },
      weight: 0.9,
      tags: ["exterior", "roof", "balcony"],
    });
  }

  // 20. void_air
  {
    mods.push({
      name: "void_air",
      blocks: makeGrid(),
      sockets: { "+X": "air", "-X": "air", "+Z": "air", "-Z": "air", "+Y": "air", "-Y": "air" },
      weight: 0.7,
      tags: ["void"],
    });
  }

  return mods;
}

function buildVariants(): ModuleVariant[] {
  const variants: ModuleVariant[] = [];
  const seen = new Set<string>();
  let actionId = 0;

  for (const mod of createBaseModules()) {
    for (const rot of [0, 90, 180, 270]) {
      const rotBlocks = makeGrid();
      for (let x = 0; x < 5; x++) {
        for (let y = 0; y < 5; y++) {
          for (let z = 0; z < 5; z++) {
            let nx = x;
            let nz = z;
            if (rot === 90) {
              nx = 4 - z;
              nz = x;
            } else if (rot === 180) {
              nx = 4 - x;
              nz = 4 - z;
            } else if (rot === 270) {
              nx = z;
              nz = 4 - x;
            }
            rotBlocks[gIdx(nx, y, nz)] = rotateBlockState(mod.blocks[gIdx(x, y, z)], rot);
          }
        }
      }
      const rotSocks = rotateSockets(mod.sockets, rot);
      const sockSig = FACES.map((f) => `${f}=${rotSocks[f]}`).join("|");
      const hash = crypto.createHash("sha256").update(`${sockSig}::${rotBlocks.join("|")}`).digest("hex");
      if (seen.has(hash)) continue;
      seen.add(hash);
      variants.push({
        actionId,
        baseName: mod.name,
        rotation: rot,
        blocks: rotBlocks,
        sockets: rotSocks,
        weight: mod.weight,
        tags: new Set(mod.tags),
        });
      actionId++;
    }
  }
  return variants;
}

export const MODULE_VARIANTS = buildVariants();
export const N_ACTIONS = MODULE_VARIANTS.length;

const COMPAT: boolean[][][] = FACES.map((face) => {
  const opp = OPPOSITE_FACE[face];
  return MODULE_VARIANTS.map((va) =>
    MODULE_VARIANTS.map((vb) => socketsCompatible(va.sockets[face], vb.sockets[opp]))
  );
});

const SIDE_SAFE = new Set(["air", "garden", "roof_in"]);
const NEIGHBOR_DELTAS: Array<[number, number, number, number]> = [
  [1, 0, 0, 0],
  [-1, 0, 0, 1],
  [0, 1, 0, 2],
  [0, -1, 0, 3],
  [0, 0, 1, 4],
  [0, 0, -1, 5],
];

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function selectTowerColumns(gx: number, gz: number, towerCount: number): Set<string> {
  const count = Math.max(0, Math.min(towerCount, 6));
  if (count === 0 || gx < 2 || gz < 2) return new Set();
  const candidates: Array<[number, number]> = [
    [0, 0],
    [gx - 1, 0],
    [0, gz - 1],
    [gx - 1, gz - 1],
    [Math.floor(gx / 2), 0],
    [Math.floor(gx / 2), gz - 1],
  ];
  const out = new Set<string>();
  for (const [x, z] of candidates) {
    if (out.size >= count) break;
    out.add(`${x},${z}`);
  }
  return out;
}

export const CONCEPT_PALETTES: Record<string, DynamicPalette> = {
  forest_manor: {
    foundation: "minecraft:stone_bricks",
    wall_main: "minecraft:poplar_planks",
    wall_variant: "minecraft:white_wool",
    roof_main: "minecraft:white_wool_stairs",
    roof_trim: "minecraft:poplar_stairs",
    accent: "minecraft:chiseled_tuff_bricks",
    window: "minecraft:glass_pane",
  },
  copper_fortress: {
    foundation: "minecraft:tuff_bricks",
    wall_main: "minecraft:cut_copper",
    wall_variant: "minecraft:oxidized_copper",
    roof_main: "minecraft:gray_concrete_stairs",
    roof_trim: "minecraft:deepslate_brick_stairs",
    accent: "minecraft:copper_block",
    window: "minecraft:copper_grate",
  },
  ancient_ruins: {
    foundation: "minecraft:mossy_stone_bricks",
    wall_main: "minecraft:cracked_stone_bricks",
    wall_variant: "minecraft:mossy_stone_bricks",
    roof_main: "minecraft:deepslate_brick_stairs",
    roof_trim: "minecraft:poplar_stairs",
    accent: "minecraft:chiseled_tuff_bricks",
    window: "minecraft:iron_bars",
  },
  ice_temple: {
    foundation: "minecraft:blue_ice",
    wall_main: "minecraft:packed_ice",
    wall_variant: "minecraft:quartz_bricks",
    roof_main: "minecraft:quartz_stairs",
    roof_trim: "minecraft:prismarine_brick_stairs",
    accent: "minecraft:sea_lantern",
    window: "minecraft:glass_pane",
  },
  steampunk_tower: {
    foundation: "minecraft:deepslate_bricks",
    wall_main: "minecraft:cut_copper",
    wall_variant: "minecraft:spruce_planks",
    roof_main: "minecraft:deepslate_brick_stairs",
    roof_trim: "minecraft:spruce_stairs",
    accent: "minecraft:copper_block",
    window: "minecraft:copper_grate",
  },
  volcanic_fortress: {
    foundation: "minecraft:obsidian",
    wall_main: "minecraft:polished_blackstone_bricks",
    wall_variant: "minecraft:cracked_polished_blackstone_bricks",
    roof_main: "minecraft:polished_blackstone_brick_stairs",
    roof_trim: "minecraft:deepslate_brick_stairs",
    accent: "minecraft:magma_block",
    window: "minecraft:iron_bars",
  },
  elf_treehouse: {
    foundation: "minecraft:moss_block",
    wall_main: "minecraft:spruce_planks",
    wall_variant: "minecraft:poplar_planks",
    roof_main: "minecraft:spruce_stairs",
    roof_trim: "minecraft:poplar_stairs",
    accent: "minecraft:amethyst_block",
    window: "minecraft:glass_pane",
  },
  ocean_sanctuary: {
    foundation: "minecraft:dark_prismarine",
    wall_main: "minecraft:prismarine_bricks",
    wall_variant: "minecraft:quartz_bricks",
    roof_main: "minecraft:prismarine_brick_stairs",
    roof_trim: "minecraft:quartz_stairs",
    accent: "minecraft:sea_lantern",
    window: "minecraft:glass_pane",
  },
};

export function resolvePaletteForTheme(theme: string, custom?: Partial<DynamicPalette> | null): DynamicPalette {
  const key = (theme || "forest_manor").toLowerCase().replace(/[\s-]+/g, "_");
  let base: DynamicPalette = CONCEPT_PALETTES.forest_manor;
  if (key in CONCEPT_PALETTES) base = CONCEPT_PALETTES[key];
  else if (/(ice|buz|snow|kar|glacier|frost)/.test(key)) base = CONCEPT_PALETTES.ice_temple;
  else if (/(steam|clock|gear|brass|buhar|mekanik)/.test(key)) base = CONCEPT_PALETTES.steampunk_tower;
  else if (/(volcan|lava|obsidian|nether|volkan|lav|bazalt)/.test(key)) base = CONCEPT_PALETTES.volcanic_fortress;
  else if (/(elf|tree|ağaç|agac|druid|fairy)/.test(key)) base = CONCEPT_PALETTES.elf_treehouse;
  else if (/(ocean|sea|deniz|okyanus|prismarine|aquatic)/.test(key)) base = CONCEPT_PALETTES.ocean_sanctuary;
  else if (/(copper|bakır|bakir|fortress|kale|citadel)/.test(key)) base = CONCEPT_PALETTES.copper_fortress;
  else if (/(ruin|harabe|antik|ancient|temple|tapınak)/.test(key)) base = CONCEPT_PALETTES.ancient_ruins;

  const norm = (v: unknown, fb: string) => {
    const s = typeof v === "string" ? v.trim().toLowerCase() : "";
    if (!s) return fb;
    return s.includes(":") ? s : `minecraft:${s}`;
  };
  return {
    foundation: norm(custom?.foundation, base.foundation),
    wall_main: norm(custom?.wall_main, base.wall_main),
    wall_variant: norm(custom?.wall_variant, base.wall_variant),
    roof_main: norm(custom?.roof_main, base.roof_main),
    roof_trim: norm(custom?.roof_trim, base.roof_trim),
    accent: norm(custom?.accent, base.accent),
    window: norm(custom?.window, base.window),
  };
}

export function buildZoneMatrix(
  gridSize: [number, number, number],
  towerCount: number,
  gardenDensity: number,
  requestedZones?: unknown
): ZoneType[][] {
  const [gx, , gz] = gridSize;
  const towerCols = selectTowerColumns(gx, gz, towerCount);
  const valid = new Set<ZoneType>(["main_hall", "tower", "courtyard", "garden"]);
  const matrix: ZoneType[][] = Array.from({ length: gx }, () => new Array<ZoneType>(gz).fill("main_hall"));

  if (
    Array.isArray(requestedZones) &&
    requestedZones.length === gx &&
    requestedZones.every((row) => Array.isArray(row) && row.length === gz)
  ) {
    for (let x = 0; x < gx; x++) {
      for (let z = 0; z < gz; z++) {
        const zStr = String((requestedZones[x] as unknown[])[z]).trim().toLowerCase() as ZoneType;
        if (valid.has(zStr)) matrix[x][z] = zStr;
      }
    }
    for (const tc of towerCols) {
      const [tx, tz] = tc.split(",").map(Number);
      matrix[tx][tz] = "tower";
    }
    return matrix;
  }

  for (let x = 0; x < gx; x++) {
    for (let z = 0; z < gz; z++) {
      if (towerCols.has(`${x},${z}`)) {
        matrix[x][z] = "tower";
        continue;
      }
      const isFront = z === 0 && x > 0 && x < gx - 1;
      const isCornerGarden = (x === 0 || x === gx - 1 || z === gz - 1) && gx >= 4 && gz >= 4;
      if (gardenDensity >= 0.55 && isCornerGarden && (x + z) % 2 === 1) matrix[x][z] = "garden";
      else if (gardenDensity >= 0.4 && isFront && x === Math.floor(gx / 2) && gx >= 4) matrix[x][z] = "courtyard";
      else matrix[x][z] = "main_hall";
    }
  }
  return matrix;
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

const FEATURE_DIM = 18;
const DATA_DIR = path.resolve(process.cwd(), "schem-architect", "data");
const LINEAR_RL_PATH = path.join(DATA_DIR, "ts_linear_rl.json");

function initPriorWeights(): Float64Array {
  const w = new Float64Array(FEATURE_DIM);
  w[0] = 0.05;
  w[7] = 0.35;
  w[8] = 0.25;
  w[9] = 0.20;
  w[10] = 0.35;
  w[11] = 0.40;
  w[12] = 0.45;
  w[13] = 0.30;
  w[14] = 0.25;
  w[15] = 0.30;
  w[16] = 0.30;
  w[17] = 0.15;
  return w;
}

const HEAVINESS_MAP: Record<string, number> = {
  "minecraft:obsidian": 1.0,
  "minecraft:crying_obsidian": 0.96,
  "minecraft:polished_blackstone_bricks": 0.92,
  "minecraft:cracked_polished_blackstone_bricks": 0.88,
  "minecraft:deepslate_bricks": 0.92,
  "minecraft:deepslate_tiles": 0.90,
  "minecraft:basalt": 0.88,
  "minecraft:stone_bricks": 0.86,
  "minecraft:mossy_stone_bricks": 0.84,
  "minecraft:cracked_stone_bricks": 0.80,
  "minecraft:cobblestone": 0.85,
  "minecraft:tuff_bricks": 0.86,
  "minecraft:chiseled_tuff_bricks": 0.84,
  "minecraft:dark_prismarine": 0.86,
  "minecraft:blue_ice": 0.84,
  "minecraft:packed_ice": 0.72,
  "minecraft:copper_block": 0.78,
  "minecraft:cut_copper": 0.74,
  "minecraft:oxidized_copper": 0.68,
  "minecraft:quartz_bricks": 0.64,
  "minecraft:chiseled_quartz_block": 0.66,
  "minecraft:prismarine_bricks": 0.70,
  "minecraft:poplar_log": 0.65,
  "minecraft:stripped_poplar_log": 0.60,
  "minecraft:spruce_log": 0.68,
  "minecraft:dark_oak_log": 0.72,
  "minecraft:poplar_planks": 0.45,
  "minecraft:spruce_planks": 0.48,
  "minecraft:dark_oak_planks": 0.50,
  "minecraft:oak_planks": 0.46,
  "minecraft:white_wool": 0.25,
  "minecraft:snow_block": 0.28,
  "minecraft:gray_concrete": 0.55,
  "minecraft:glass_pane": 0.20,
  "minecraft:copper_grate": 0.35,
  "minecraft:iron_bars": 0.38,
  "minecraft:red_poplar_leaves": 0.14,
  "minecraft:flowering_azalea_leaves": 0.14,
};

function blockHeaviness(baseName: string): number {
  if (baseName in HEAVINESS_MAP) return HEAVINESS_MAP[baseName];
  if (baseName.endsWith("_stairs") || baseName.endsWith("_slab")) return 0.3;
  if (baseName.endsWith("_trapdoor") || baseName.endsWith("_door")) return 0.25;
  return 0.5;
}

function noiseHash3D(x: number, y: number, z: number, seed: number): number {
  let h = (x * 73856093) ^ (y * 19349663) ^ (z * 83492791) ^ (seed * 2654435761);
  h = Math.imul(h ^ (h >>> 13), 1274126177) >>> 0;
  return (h % 10000) / 10000;
}

const STAIR_BASE_MAP: Record<string, string> = {
  "minecraft:poplar_planks": "minecraft:poplar_stairs",
  "minecraft:white_wool": "minecraft:white_wool_stairs",
  "minecraft:gray_concrete": "minecraft:gray_concrete_stairs",
  "minecraft:quartz_bricks": "minecraft:quartz_stairs",
  "minecraft:chiseled_quartz_block": "minecraft:quartz_stairs",
  "minecraft:deepslate_bricks": "minecraft:deepslate_brick_stairs",
  "minecraft:deepslate_tiles": "minecraft:deepslate_brick_stairs",
  "minecraft:polished_blackstone_bricks": "minecraft:polished_blackstone_brick_stairs",
  "minecraft:spruce_planks": "minecraft:spruce_stairs",
  "minecraft:dark_oak_planks": "minecraft:dark_oak_stairs",
  "minecraft:prismarine_bricks": "minecraft:prismarine_brick_stairs",
};

function coerceStairName(targetRaw: string, fallback: string): string {
  const base = targetRaw.split("[")[0];
  if (base.endsWith("_stairs")) return base;
  return STAIR_BASE_MAP[base] || fallback;
}

export class ArchitectEngine {
  private weights = initPriorWeights();
  private actionCounts = new Int32Array(N_ACTIONS);
  private ucbC = 0.35;
  private episode = 0;
  private totalSteps = 0;
  private epsilon = 0.65;
  private alpha = 0.1;
  private gamma = 0.95;
  private bestReward = 0;
  private baselineReward: number | null = null;
  private baselineSamples: number[] = [];
  private rewardHistory: number[] = [];
  private sparkline: number[] = [];
  private staticSpark: number[] = [];
  private accessSpark: number[] = [];
  private depthSpark: number[] = [];
  private harmonySpark: number[] = [];
  private recentStatic: number[] = [];
  private recentAccess: number[] = [];
  private recentDepth: number[] = [];
  private recentHarmony: number[] = [];
  private stepsPerSec = 0;
  private running = true;
  private trajectories = new Map<string, { phis: number[][]; voted: boolean }>();
  private trajOrder: string[] = [];
  private builds = new Map<
    string,
    {
      voxels: Int32Array;
      size: [number, number, number];
      palette: string[];
      blocks: Array<[number, number, number, number]>;
      score_report: ScoreReport;
      blueprint: Blueprint;
      episode: number | null;
      meta: Record<string, string | number>;
    }
  >();
  private buildOrder: string[] = [];
  private latestEpisodeBuildId: string | null = null;
  private timer: NodeJS.Timeout | null = null;

  private loadPersistedState(): void {
    try {
      if (fs.existsSync(LINEAR_RL_PATH)) {
        const parsed = JSON.parse(fs.readFileSync(LINEAR_RL_PATH, "utf8")) as Record<string, unknown>;
        if (
          Number(parsed.feature_dim) === FEATURE_DIM &&
          Array.isArray(parsed.weights) &&
          parsed.weights.length === FEATURE_DIM
        ) {
          for (let i = 0; i < FEATURE_DIM; i++) this.weights[i] = Number(parsed.weights[i]) || 0;
          if (Array.isArray(parsed.action_counts) && parsed.action_counts.length === N_ACTIONS) {
            for (let a = 0; a < N_ACTIONS; a++) this.actionCounts[a] = Number(parsed.action_counts[a]) || 0;
          }
          this.episode = Number(parsed.episode) || 0;
          this.totalSteps = Number(parsed.total_steps) || 0;
          this.epsilon = typeof parsed.epsilon === "number" ? parsed.epsilon : 0.65;
          this.alpha = typeof parsed.alpha === "number" ? parsed.alpha : 0.1;
          this.bestReward = Number(parsed.best_reward) || 0;
          this.baselineReward = typeof parsed.baseline_reward === "number" ? parsed.baseline_reward : null;
          if (Array.isArray(parsed.baseline_samples)) this.baselineSamples = parsed.baseline_samples.map(Number);
          if (Array.isArray(parsed.reward_history)) this.rewardHistory = parsed.reward_history.map(Number);
          if (Array.isArray(parsed.sparkline)) this.sparkline = parsed.sparkline.map(Number);
          if (Array.isArray(parsed.static_spark)) this.staticSpark = parsed.static_spark.map(Number);
          if (Array.isArray(parsed.access_spark)) this.accessSpark = parsed.access_spark.map(Number);
          if (Array.isArray(parsed.depth_spark)) this.depthSpark = parsed.depth_spark.map(Number);
          if (Array.isArray(parsed.harmony_spark)) this.harmonySpark = parsed.harmony_spark.map(Number);
        }
      }
    } catch {
      // start fresh on parse error
    }
  }

  savePersistedState(): void {
    try {
      fs.mkdirSync(DATA_DIR, { recursive: true });
      fs.writeFileSync(
        LINEAR_RL_PATH,
        JSON.stringify({
          feature_dim: FEATURE_DIM,
          n_actions: N_ACTIONS,
          weights: Array.from(this.weights),
          action_counts: Array.from(this.actionCounts),
          episode: this.episode,
          total_steps: this.totalSteps,
          epsilon: this.epsilon,
          alpha: this.alpha,
          best_reward: this.bestReward,
          baseline_reward: this.baselineReward,
          baseline_samples: this.baselineSamples,
          reward_history: this.rewardHistory,
          sparkline: this.sparkline,
          static_spark: this.staticSpark,
          access_spark: this.accessSpark,
          depth_spark: this.depthSpark,
          harmony_spark: this.harmonySpark,
        })
      );
    } catch {
      // ignore disk write errors
    }
  }

  startBackground(): void {
    if (this.timer) return;
    this.loadPersistedState();
    const warmup = this.episode === 0 ? 12 : 2;
    for (let i = 0; i < warmup; i++) this.runOneEpisode();
    this.savePersistedState();
    this.timer = setInterval(() => {
      if (!this.running) return;
      const t0 = performance.now();
      const steps = this.runOneEpisode();
      const dt = Math.max((performance.now() - t0) / 1000, 0.001);
      this.stepsPerSec = Math.round(steps / dt);
      if (this.episode % 20 === 0) {
        this.savePersistedState();
      }
    }, 350);
  }

  stopBackground(): void {
    if (this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
    this.savePersistedState();
  }

  pause(): void {
    this.running = false;
  }

  resume(): void {
    this.running = true;
  }

  getMetrics() {
    let exploredActions = 0;
    for (let a = 0; a < N_ACTIONS; a++) {
      if (this.actionCounts[a] > 0) exploredActions++;
    }
    let wNormSq = 0;
    for (let i = 0; i < FEATURE_DIM; i++) wNormSq += this.weights[i] * this.weights[i];
    const avg100 =
      this.rewardHistory.length > 0
        ? this.rewardHistory.reduce((a, b) => a + b, 0) / this.rewardHistory.length
        : 0;
    const baseline = this.baselineReward ?? avg100;
    const improvementPct =
      Math.abs(baseline) > 0.5 ? ((avg100 - baseline) / Math.abs(baseline)) * 100 : 0;

    const latestItem = this.latestEpisodeBuildId ? this.builds.get(this.latestEpisodeBuildId) : null;

    return {
      episode: this.episode,
      total_steps: this.totalSteps,
      epsilon: Number(this.epsilon.toFixed(4)),
      alpha: Number(this.alpha.toFixed(4)),
      avg_reward_100: Number(avg100.toFixed(2)),
      baseline_reward: Number(baseline.toFixed(2)),
      improvement_pct: Number(improvementPct.toFixed(1)),
      best_reward: Number(this.bestReward.toFixed(2)),
      steps_per_sec: this.stepsPerSec,
      q_coverage: Number((exploredActions / N_ACTIONS).toFixed(5)),
      non_zero_states: exploredActions,
      n_actions: N_ACTIONS,
      feature_dim: FEATURE_DIM,
      weight_norm: Number(Math.sqrt(wNormSq).toFixed(3)),
      status: this.running ? "running" : "paused",
      latest_build_id: this.latestEpisodeBuildId,
      latest_episode_info: latestItem
        ? {
            episode: latestItem.episode,
            theme: latestItem.blueprint.theme,
            concept: latestItem.blueprint.concept || latestItem.blueprint.theme,
            roof_style: latestItem.blueprint.roof_style,
            tower_count: latestItem.blueprint.tower_count,
            grade: latestItem.score_report.grade,
            total_reward: latestItem.score_report.total_score,
          }
        : null,
      recent_rewards: [...this.sparkline],
      recent_subscores: {
        static: [...this.staticSpark],
        accessibility: [...this.accessSpark],
        facade_depth: [...this.depthSpark],
        harmony: [...this.harmonySpark],
      },
    };
  }

  getBuildView(buildId: string) {
    const targetId = buildId === "latest" ? this.latestEpisodeBuildId : buildId;
    if (!targetId) return null;
    const item = this.builds.get(targetId);
    if (!item) return null;
    return {
      build_id: targetId,
      size: item.size,
      palette: item.palette,
      blocks: item.blocks,
      block_count: item.blocks.length,
      score_report: item.score_report,
      metrics: item.score_report,
      blueprint: item.blueprint,
      episode: item.episode,
    };
  }

  exportQTableNpz(): Buffer {
    const w32 = new Float32Array(FEATURE_DIM);
    for (let i = 0; i < FEATURE_DIM; i++) w32[i] = this.weights[i];
    const c32 = new Float32Array(N_ACTIONS);
    for (let i = 0; i < N_ACTIONS; i++) c32[i] = this.actionCounts[i];
    return buildNpzArchive([
      { name: "weights.npy", shape: [FEATURE_DIM], data: w32 },
      { name: "action_counts.npy", shape: [N_ACTIONS], data: c32 },
    ]);
  }

  private extractFeatures(
    cell: [number, number, number],
    actionId: number,
    domain: boolean[][],
    gx: number,
    gy: number,
    gz: number,
    stepIdx: number,
    totalCells: number,
    bp: Blueprint,
    zones: ZoneType[][]
  ): number[] {
    const [cx, cy, cz] = cell;
    const v = MODULE_VARIANTS[actionId];
    const zone = zones[cx]?.[cz] ?? "main_hall";
    const isPerim = cx === 0 || cx === gx - 1 || cz === 0 || cz === gz - 1 ? 1 : 0;
    const isCorner = (cx === 0 || cx === gx - 1) && (cz === 0 || cz === gz - 1) ? 1 : 0;
    const cIdx = (x: number, y: number, z: number) => x * gy * gz + y * gz + z;

    let groundedBelow = cy === 0 ? 1 : 0;
    if (cy > 0) {
      const bMask = domain[cIdx(cx, cy - 1, cz)];
      let bCnt = 0;
      let bLast = 0;
      for (let a = 0; a < N_ACTIONS; a++) {
        if (bMask[a]) {
          bCnt++;
          bLast = a;
        }
      }
      if (bCnt === 1 && MODULE_VARIANTS[bLast].baseName !== "void_air") groundedBelow = 1;
      else if (bCnt > 1) groundedBelow = 0.5;
    }

    let collapsedNb = 0;
    let nonVoidNb = 0;
    for (const [dx, dy, dz] of NEIGHBOR_DELTAS) {
      const nx = cx + dx;
      const ny = cy + dy;
      const nz = cz + dz;
      if (nx < 0 || nx >= gx || ny < 0 || ny >= gy || nz < 0 || nz >= gz) continue;
      const nbMask = domain[cIdx(nx, ny, nz)];
      let cnt = 0;
      let last = 0;
      for (let a = 0; a < N_ACTIONS; a++) {
        if (nbMask[a]) {
          cnt++;
          last = a;
        }
      }
      if (cnt === 1) {
        collapsedNb++;
        if (MODULE_VARIANTS[last].baseName !== "void_air") nonVoidNb++;
      }
    }

    let roofMatch = 0;
    if (cy === gy - 1 && v.tags.has("roof")) {
      if (
        (bp.roof_style === "gabled" && (v.baseName === "roof_sloped" || v.baseName === "roof_ridge")) ||
        (bp.roof_style === "hipped" && (v.baseName === "roof_sloped" || v.baseName === "roof_corner")) ||
        (bp.roof_style === "flat_battlement" && (v.baseName === "balcony_copper" || v.baseName === "roof_ridge" || v.baseName === "tower_crown")) ||
        (bp.roof_style === "spire" && (v.baseName === "tower_crown" || v.baseName === "roof_corner" || v.baseName === "roof_sloped"))
      ) {
        roofMatch = 1;
      }
    }

    const phi = new Array<number>(FEATURE_DIM).fill(0);
    phi[0] = 1.0;
    phi[1] = cy / Math.max(gy - 1, 1);
    phi[2] = cy === 0 ? 1 : 0;
    phi[3] = cy === gy - 1 ? 1 : 0;
    phi[4] = isPerim;
    phi[5] = isCorner;
    phi[6] = stepIdx / Math.max(totalCells, 1);
    phi[7] = zone === "tower" && v.tags.has("tower") ? 1 : 0;
    phi[8] = (zone === "garden" || zone === "courtyard") && (v.tags.has("garden") || v.baseName === "entrance_arch" || v.baseName === "void_air") ? 1 : 0;
    phi[9] = zone === "main_hall" && v.baseName !== "void_air" ? 1 : 0;
    phi[10] = roofMatch;
    phi[11] = groundedBelow * (v.baseName !== "void_air" ? 1 : 0);
    phi[12] = cy === 0 && isPerim > 0.5 && v.baseName === "entrance_arch" ? 1 : 0;
    phi[13] = gy > 1 && v.baseName === "stair_core" ? 1 : 0;
    phi[14] = v.baseName.startsWith("interior_") ? 1 : 0;
    phi[15] = v.baseName === "wall_window" || v.baseName === "wall_timber_frame" || v.baseName === "corner_pillar" || v.baseName === "balcony_copper" ? 1 : 0;
    phi[16] = v.baseName === "roof_sloped" || v.baseName === "roof_corner" || v.baseName === "roof_ridge" ? 1 : 0;
    phi[17] = collapsedNb > 0 ? nonVoidNb / 6 : 0.25;
    return phi;
  }

  private dotWeights(phi: number[]): number {
    let s = 0;
    for (let i = 0; i < FEATURE_DIM; i++) s += this.weights[i] * phi[i];
    return s;
  }

  private updateLinearWeights(phis: number[][], totalScore: number, lr: number): void {
    const normReturn = (totalScore - 55) / 50;
    const tLen = phis.length;
    for (let idx = tLen - 1; idx >= 0; idx--) {
      const phi = phis[idx];
      const discTarget = normReturn * Math.pow(this.gamma, tLen - 1 - idx);
      const pred = this.dotWeights(phi);
      const err = Math.max(-1.5, Math.min(1.5, discTarget - pred));
      for (let f = 0; f < FEATURE_DIM; f++) {
        this.weights[f] += lr * err * phi[f];
      }
    }
    for (let f = 0; f < FEATURE_DIM; f++) {
      this.weights[f] = Math.max(-8, Math.min(8, this.weights[f] * 0.9998));
    }
  }

  private solveWFC(
    bp: Blueprint,
    eps: number,
    useUcb: boolean
  ): { grid: Int32Array; phis: number[][]; actions: number[]; zones: ZoneType[][] } {
    const [gx, gy, gz] = bp.grid_size;
    const total = gx * gy * gz;
    const zones = buildZoneMatrix(bp.grid_size, bp.tower_count, bp.garden_density, bp.zones);
    const towerCols = new Set<string>();
    for (let x = 0; x < gx; x++) {
      for (let z = 0; z < gz; z++) {
        if (zones[x][z] === "tower") towerCols.add(`${x},${z}`);
      }
    }
    const baseSeed = bp.seed ?? ((this.episode * 131 + 17) & 0x7fffffff);

    const cellWeights: number[][] = new Array(total);
    for (let x = 0; x < gx; x++) {
      for (let y = 0; y < gy; y++) {
        for (let z = 0; z < gz; z++) {
          const isPerim = x === 0 || x === gx - 1 || z === 0 || z === gz - 1;
          const zone = zones[x][z];
          const cw = new Array<number>(N_ACTIONS);
          for (const v of MODULE_VARIANTS) {
            let w = v.weight;
            if (v.tags.has("ground_only") && y > 0) w *= 0.05;
            if (zone === "garden") {
              if (y === 0 && v.tags.has("garden")) w *= 5.0;
              else if (y > 0 && v.baseName === "void_air") w *= 6.0;
            } else if (zone === "courtyard") {
              if (y === 0 && (v.baseName === "garden_path" || v.baseName === "entrance_arch")) w *= 4.0;
              else if (y > 0 && v.baseName === "void_air") w *= 3.0;
            } else if (v.tags.has("garden")) {
              w *= y === 0 && isPerim ? 0.2 + 2.4 * bp.garden_density : 0.05;
            }
            if (y === 0 && isPerim && v.baseName === "entrance_arch") w *= 3.2;
            if (gy > 1 && !isPerim && v.baseName === "stair_core") w *= 2.2;
            if (y === gy - 1 && v.tags.has("roof")) {
              if (bp.roof_style === "gabled" && (v.baseName === "roof_sloped" || v.baseName === "roof_ridge")) w *= 3.5;
              else if (bp.roof_style === "hipped" && (v.baseName === "roof_sloped" || v.baseName === "roof_corner")) w *= 3.5;
              else if (bp.roof_style === "flat_battlement" && (v.baseName === "balcony_copper" || v.baseName === "roof_ridge" || v.baseName === "tower_crown")) w *= 3.5;
              else if (bp.roof_style === "spire" && (v.baseName === "tower_crown" || v.baseName === "roof_corner" || v.baseName === "roof_sloped")) w *= 3.5;
            }
            if (towerCols.has(`${x},${z}`)) {
              if (y === gy - 1 && v.baseName === "tower_crown") w *= 25;
              else if (y < gy - 1 && v.baseName === "tower_body") w *= 25;
            }
            cw[v.actionId] = w;
          }
          cellWeights[x * gy * gz + y * gz + z] = cw;
        }
      }
    }

    const cIdx = (x: number, y: number, z: number) => x * gy * gz + y * gz + z;

    for (let restart = 0; restart < 8; restart++) {
      const rng = mulberry32(baseSeed + restart * 9973);
      const domain: boolean[][] = new Array(total);
      for (let x = 0; x < gx; x++) {
        for (let y = 0; y < gy; y++) {
          for (let z = 0; z < gz; z++) {
            const mask = new Array<boolean>(N_ACTIONS).fill(true);
            for (const v of MODULE_VARIANTS) {
              const aid = v.actionId;
              if (
                y === 0 &&
                !(v.sockets["-Y"] === "ground" || v.sockets["-Y"] === "air" || v.sockets["-Y"] === "tower_v" || v.sockets["-Y"].startsWith("wall_base@") || v.sockets["-Y"].startsWith("corner_base@"))
              ) {
                mask[aid] = false;
              }
              if (
                y === gy - 1 &&
                !(v.sockets["+Y"] === "air" || v.sockets["+Y"] === "int_v" || v.sockets["+Y"] === "tower_v" || v.sockets["+Y"].startsWith("wall_top@") || v.sockets["+Y"].startsWith("corner_top@"))
              ) {
                mask[aid] = false;
              }
              if (x === 0 && !SIDE_SAFE.has(v.sockets["-X"])) mask[aid] = false;
              if (x === gx - 1 && !SIDE_SAFE.has(v.sockets["+X"])) mask[aid] = false;
              if (z === 0 && !SIDE_SAFE.has(v.sockets["-Z"])) mask[aid] = false;
              if (z === gz - 1 && !SIDE_SAFE.has(v.sockets["+Z"])) mask[aid] = false;
              if (towerCols.has(`${x},${z}`)) {
                if (y === gy - 1 && v.baseName !== "tower_crown") mask[aid] = false;
                if (y < gy - 1 && v.baseName !== "tower_body") mask[aid] = false;
              }
              if (y === 0 && gy > 1 && v.tags.has("roof") && !v.tags.has("tower")) mask[aid] = false;
            }
            domain[cIdx(x, y, z)] = mask;
          }
        }
      }

      const propagate = (queue: number[]): boolean => {
        const inQ = new Set<number>(queue);
        while (queue.length > 0) {
          const cur = queue.shift()!;
          inQ.delete(cur);
          const cx = Math.floor(cur / (gy * gz));
          const rem = cur % (gy * gz);
          const cy = Math.floor(rem / gz);
          const cz = rem % gz;
          const curMask = domain[cur];
          for (const [dx, dy, dz, fIdx] of NEIGHBOR_DELTAS) {
            const nx = cx + dx;
            const ny = cy + dy;
            const nz = cz + dz;
            if (nx < 0 || nx >= gx || ny < 0 || ny >= gy || nz < 0 || nz >= gz) continue;
            const nbIdx = cIdx(nx, ny, nz);
            const nbMask = domain[nbIdx];
            let changed = false;
            let anyLeft = false;
            for (let b = 0; b < N_ACTIONS; b++) {
              if (!nbMask[b]) continue;
              let supported = false;
              for (let a = 0; a < N_ACTIONS; a++) {
                if (curMask[a] && COMPAT[fIdx][a][b]) {
                  supported = true;
                  break;
                }
              }
              if (!supported) {
                nbMask[b] = false;
                changed = true;
              } else {
                anyLeft = true;
              }
            }
            if (!anyLeft) return false;
            if (changed && !inQ.has(nbIdx)) {
              queue.push(nbIdx);
              inQ.add(nbIdx);
            }
          }
        }
        return true;
      };

      if (!propagate(Array.from({ length: total }, (_, i) => i))) continue;

      const collapsed = new Uint8Array(total);
      const chosen = new Int32Array(total).fill(-1);
      const phis: number[][] = [];
      const actions: number[] = [];
      const logT = Math.log(Math.max(2, this.totalSteps + 2));
      let failed = false;

      for (let step = 0; step < total; step++) {
        let bestCell = -1;
        let bestScore = Infinity;
        for (let i = 0; i < total; i++) {
          if (collapsed[i]) continue;
          const mask = domain[i];
          let cnt = 0;
          for (let a = 0; a < N_ACTIONS; a++) if (mask[a]) cnt++;
          if (cnt === 0) {
            bestCell = i;
            bestScore = -1;
            break;
          }
          const score = cnt + rng() * 0.001;
          if (score < bestScore) {
            bestScore = score;
            bestCell = i;
          }
        }
        if (bestCell === -1 || bestScore < 0) {
          failed = true;
          break;
        }
        const cx = Math.floor(bestCell / (gy * gz));
        const rem = bestCell % (gy * gz);
        const cy = Math.floor(rem / gz);
        const cz = rem % gz;
        const mask = domain[bestCell];
        const valid: number[] = [];
        for (let a = 0; a < N_ACTIONS; a++) if (mask[a]) valid.push(a);
        if (valid.length === 0) {
          failed = true;
          break;
        }

        const cw = cellWeights[bestCell];
        let act = valid[0];
        let chosenPhi: number[] | null = null;

        if (valid.length === 1) {
          chosenPhi = this.extractFeatures([cx, cy, cz], act, domain, gx, gy, gz, step, total, bp, zones);
        } else if (rng() < eps) {
          let sumW = 0;
          for (const a of valid) sumW += cw[a];
          let r = rng() * sumW;
          for (const a of valid) {
            r -= cw[a];
            if (r <= 0) {
              act = a;
              break;
            }
          }
          chosenPhi = this.extractFeatures([cx, cy, cz], act, domain, gx, gy, gz, step, total, bp, zones);
        } else {
          let bestVal = -Infinity;
          for (const a of valid) {
            const phi = this.extractFeatures([cx, cy, cz], a, domain, gx, gy, gz, step, total, bp, zones);
            const qVal = this.dotWeights(phi);
            const ucb = useUcb ? this.ucbC * Math.sqrt(logT / (this.actionCounts[a] + 1)) : 0;
            const totalVal = qVal + ucb + 0.04 * Math.log1p(cw[a]);
            if (totalVal > bestVal) {
              bestVal = totalVal;
              act = a;
              chosenPhi = phi;
            }
          }
        }

        for (let a = 0; a < N_ACTIONS; a++) mask[a] = a === act;
        collapsed[bestCell] = 1;
        chosen[bestCell] = act;
        phis.push(chosenPhi!);
        actions.push(act);

        if (!propagate([bestCell])) {
          failed = true;
          break;
        }
      }

      if (!failed) return { grid: chosen, phis, actions, zones };
    }
    throw new Error("WFC solver failed to converge.");
  }

  private resolveSlotState(template: string, pal: DynamicPalette, rng: () => number, theme: string, worldY: number): string {
    if (template === AIR) return AIR;
    const base = template.split("[")[0];
    const props = template.includes("[") ? template.slice(template.indexOf("[")) : "";

    let out = template;
    if (base === "minecraft:stone_bricks" || base === "minecraft:tuff_bricks") {
      out = pal.foundation;
    } else if (base === "minecraft:poplar_planks") {
      out = pal.wall_main;
    } else if (base === "minecraft:white_wool" || base === "minecraft:gray_concrete") {
      out = pal.wall_variant;
    } else if (base === "minecraft:chiseled_tuff_bricks" || base === "minecraft:copper_block") {
      out = pal.accent;
    } else if (base === "minecraft:white_wool_stairs") {
      out = coerceStairName(pal.roof_main, base) + props;
    } else if (base === "minecraft:poplar_stairs") {
      out = coerceStairName(pal.roof_trim, base) + props;
    } else if (base === "minecraft:glass_pane" || base === "minecraft:copper_grate") {
      const target = pal.window.split("[")[0];
      if (target === "minecraft:glass_pane" || target === "minecraft:iron_bars") {
        out = target + (props && props.includes("east=") ? props : "[east=true,north=false,south=false,waterlogged=false,west=true]");
      } else if (target === "minecraft:copper_grate") {
        out = "minecraft:copper_grate[waterlogged=false]";
      } else {
        out = target;
      }
    }

    if (theme.includes("ruin") && (out === pal.wall_main || out === pal.wall_variant || out === pal.foundation)) {
      const r = rng();
      if (r < 0.10 && worldY > 0) return AIR;
      if (r < 0.20) return worldY === 0 ? MOSS_BLOCK : CRACKED_BRICKS;
    }
    return out;
  }

  private materializeVoxels(grid: Int32Array, bp: Blueprint) {
    const [gx, gy, gz] = bp.grid_size;
    const W = gx * 5;
    const H = gy * 5;
    const L = gz * 5;
    const seed = bp.seed ?? 42;
    const rng = mulberry32(seed);
    const palSpec = resolvePaletteForTheme(bp.theme, bp.palette);

    const blocks3d = new Array<string>(W * H * L).fill(AIR);
    const bIdx = (x: number, y: number, z: number) => x + z * W + y * W * L;

    for (let mx = 0; mx < gx; mx++) {
      for (let my = 0; my < gy; my++) {
        for (let mz = 0; mz < gz; mz++) {
          const aid = grid[mx * gy * gz + my * gz + mz];
          const v = MODULE_VARIANTS[aid];
          for (let lx = 0; lx < 5; lx++) {
            for (let ly = 0; ly < 5; ly++) {
              for (let lz = 0; lz < 5; lz++) {
                const st = v.blocks[gIdx(lx, ly, lz)];
                if (st === AIR) continue;
                const x = mx * 5 + lx;
                const y = my * 5 + ly;
                const z = mz * 5 + lz;
                blocks3d[bIdx(x, y, z)] = this.resolveSlotState(st, palSpec, rng, bp.theme, y);
              }
            }
          }
        }
      }
    }

    // ArchitecturalDetailer Pass:
    // 1. Vertical block gradient + 3D deterministic texture blend
    const fBase = palSpec.foundation.split("[")[0];
    const wMain = palSpec.wall_main.split("[")[0];
    const wVar = palSpec.wall_variant.split("[")[0];
    const acc = palSpec.accent.split("[")[0];
    const roofTrimStair = coerceStairName(palSpec.roof_trim, "minecraft:poplar_stairs");
    const trapdoorBlock =
      wMain.includes("spruce") || roofTrimStair.includes("spruce")
        ? "minecraft:spruce_trapdoor"
        : wMain.includes("dark_oak") || roofTrimStair.includes("dark_oak")
          ? "minecraft:dark_oak_trapdoor"
          : "minecraft:poplar_trapdoor";

    for (let y = 0; y < H; y++) {
      const hNorm = y / Math.max(1, H - 1);
      for (let z = 0; z < L; z++) {
        for (let x = 0; x < W; x++) {
          const idx = bIdx(x, y, z);
          const cur = blocks3d[idx];
          if (cur === AIR) continue;
          const bn = cur.split("[")[0];
          if (
            bn.endsWith("_door") ||
            bn.endsWith("_stairs") ||
            bn.endsWith("_slab") ||
            bn.endsWith("_trapdoor") ||
            bn === "minecraft:straw_bed" ||
            bn === "minecraft:lantern" ||
            bn === "minecraft:soul_lantern" ||
            bn === "minecraft:campfire" ||
            bn === "minecraft:bookshelf" ||
            bn === "minecraft:flower_pot" ||
            bn === "minecraft:shelf_mushroom"
          ) {
            continue;
          }
          const n = noiseHash3D(x, y, z, seed);
          if (bn === wMain && y <= 1 && n < 0.65) {
            blocks3d[idx] = palSpec.foundation;
          } else if (bn === wMain && y >= 2 && hNorm < 0.85) {
            if (n >= 0.68 && n < 0.90) blocks3d[idx] = palSpec.wall_variant;
            else if (n >= 0.95 && (x + z) % 2 === 0) blocks3d[idx] = acc;
          } else if (bn === fBase && y > 2 && n < 0.14 && !bp.theme.includes("ruin")) {
            blocks3d[idx] = wVar;
          }
        }
      }
    }

    // 2. Window Sill Trapdoors on exterior windows
    for (let y = 2; y < H - 1; y++) {
      for (let z = 1; z < L - 1; z++) {
        for (let x = 1; x < W - 1; x++) {
          const bn = blocks3d[bIdx(x, y, z)].split("[")[0];
          if (bn !== "minecraft:glass_pane" && bn !== "minecraft:copper_grate" && bn !== "minecraft:iron_bars") continue;
          for (const [facing, dx, dz] of [
            ["north", 0, -1],
            ["south", 0, 1],
            ["west", -1, 0],
            ["east", 1, 0],
          ] as const) {
            const ox = x + dx;
            const oz = z + dz;
            if (blocks3d[bIdx(ox, y, oz)] === AIR && blocks3d[bIdx(ox, y - 1, oz)] === AIR) {
              blocks3d[bIdx(ox, y - 1, oz)] = `${trapdoorBlock}[facing=${facing},half=top,open=false,powered=false,waterlogged=false]`;
              break;
            }
          }
        }
      }
    }

    // 3. 1-block Roof Eave Overhangs outside sloped stairs
    const eavePlacements: Array<[number, number, number, string]> = [];
    for (let y = Math.max(3, H - 5); y < H; y++) {
      for (let z = 0; z < L; z++) {
        for (let x = 0; x < W; x++) {
          const st = blocks3d[bIdx(x, y, z)];
          const bn = st.split("[")[0];
          if (!bn.endsWith("_stairs") || !st.includes("half=bottom")) continue;
          const m = st.match(/facing=(north|east|south|west)/);
          if (!m) continue;
          const facing = m[1];
          const [dx, dz] =
            facing === "south" ? [0, -1] : facing === "north" ? [0, 1] : facing === "east" ? [-1, 0] : [1, 0];
          const nx = x + dx;
          const nz = z + dz;
          if (nx >= 0 && nx < W && nz >= 0 && nz < L && blocks3d[bIdx(nx, y, nz)] === AIR) {
            eavePlacements.push([
              nx,
              y,
              nz,
              `${roofTrimStair}[facing=${facing},half=top,shape=straight,waterlogged=false]`,
            ]);
          }
        }
      }
    }
    for (const [ex, ey, ez, est] of eavePlacements) {
      if (blocks3d[bIdx(ex, ey, ez)] === AIR) blocks3d[bIdx(ex, ey, ez)] = est;
    }

    // Pack into sparse indices & palette
    const voxels = new Int32Array(W * H * L);
    const paletteMap = new Map<string, number>([[AIR, 0]]);
    const palette: string[] = [AIR];
    const sparseBlocks: Array<[number, number, number, number]> = [];

    for (let y = 0; y < H; y++) {
      for (let z = 0; z < L; z++) {
        for (let x = 0; x < W; x++) {
          const st = blocks3d[bIdx(x, y, z)];
          if (st === AIR) continue;
          let pIdx = paletteMap.get(st);
          if (pIdx === undefined) {
            pIdx = palette.length;
            paletteMap.set(st, pIdx);
            palette.push(st);
          }
          voxels[bIdx(x, y, z)] = pIdx;
          sparseBlocks.push([x, y, z, pIdx]);
        }
      }
    }

    return { voxels, size: [W, H, L] as [number, number, number], palette, sparseBlocks, zones: bp.zones };
  }

  private evaluateStructure(
    voxels: Int32Array,
    size: [number, number, number],
    palette: string[],
    bp: Blueprint,
    zones: ZoneType[][]
  ): ScoreReport {
    const [W, H, L] = size;
    const WL = W * L;
    const vCount = W * H * L;
    const basePalette = palette.map((s) => s.split("[")[0]);

    const isGardenSet = new Set([
      "minecraft:red_poplar_leaves",
      "minecraft:flowering_azalea_leaves",
      "minecraft:moss_block",
      "minecraft:grass_block",
      "minecraft:shelf_mushroom",
      "minecraft:flower_pot",
      "minecraft:oak_fence",
    ]);
    const isLightSet = new Set([
      "minecraft:lantern",
      "minecraft:soul_lantern",
      "minecraft:campfire",
      "minecraft:sea_lantern",
      "minecraft:glowstone",
      "minecraft:magma_block",
    ]);
    const isWindowSet = new Set(["minecraft:glass_pane", "minecraft:copper_grate", "minecraft:iron_bars"]);

    const isSolid = new Uint8Array(vCount);
    const isStair = new Uint8Array(vCount);
    const isSlab = new Uint8Array(vCount);
    const isDoor = new Uint8Array(vCount);
    const isTrapdoor = new Uint8Array(vCount);
    const isWindow = new Uint8Array(vCount);
    const isLight = new Uint8Array(vCount);
    const isGarden = new Uint8Array(vCount);
    const isDecor = new Uint8Array(vCount);

    let solidVoxels = 0;
    let lightSources = 0;
    let winBlocks = 0;
    let gardenCount = 0;
    const doorCoords: Array<[number, number, number]> = [];
    const paletteFreq = new Map<string, number>();

    for (let y = 0; y < H; y++) {
      for (let z = 0; z < L; z++) {
        for (let x = 0; x < W; x++) {
          const i = x + z * W + y * WL;
          const p = voxels[i];
          if (p === 0) continue;
          const bn = basePalette[p];
          if (bn === "minecraft:air") continue;
          isSolid[i] = 1;
          solidVoxels++;
          if (bn.endsWith("_stairs")) isStair[i] = 1;
          if (bn.endsWith("_slab")) isSlab[i] = 1;
          if (bn.endsWith("_door")) {
            isDoor[i] = 1;
            doorCoords.push([x, y, z]);
          }
          if (bn.endsWith("_trapdoor")) isTrapdoor[i] = 1;
          if (isWindowSet.has(bn)) {
            isWindow[i] = 1;
            winBlocks++;
          }
          if (isLightSet.has(bn)) {
            isLight[i] = 1;
            lightSources++;
          }
          if (isGardenSet.has(bn)) {
            isGarden[i] = 1;
            gardenCount++;
          }
          if (isStair[i] || isSlab[i] || isTrapdoor[i] || isLight[i] || isGarden[i] || bn === "minecraft:flower_pot") {
            isDecor[i] = 1;
          } else if (!isDoor[i]) {
            paletteFreq.set(bn, (paletteFreq.get(bn) || 0) + 1);
          }
        }
      }
    }

    if (solidVoxels === 0) {
      return {
        total_score: 0,
        grade: "D",
        subscores: {
          structural_static: 0,
          interior_accessibility: 0,
          facade_depth_silhouette: 0,
          gradient_harmony: 0,
          symmetry_proportion: 0,
          blueprint_adherence: 0,
        },
        defects: ["Yapı tamamen boş (katı blok yok)."],
        stats: {
          solid_voxels: 0,
          floating_blocks: 0,
          grounded_ratio: 0,
          cantilever_violations: 0,
          max_cantilever_span: 0,
          com_offset: 0,
          interior_walkable_cells: 0,
          reachable_ratio: 0,
          boxy_patches: 0,
          eave_overhang_blocks: 0,
          wall_entropy: 0,
          vertical_gradient_corr: 0,
          mirror_symmetry: 0,
          palette_size: 0,
          light_sources: 0,
          window_blocks: 0,
        },
      };
    }

    const defects: string[] = [];

    // 1. Structural Static & Gravity Integrity (25 pts)
    const grounded = new Uint8Array(vCount);
    const qStruct = new Int32Array(vCount);
    let qH = 0;
    let qT = 0;
    let baseCount = 0;
    let baseSumX = 0;
    let baseSumZ = 0;
    for (let z = 0; z < L; z++) {
      for (let x = 0; x < W; x++) {
        const i = x + z * W;
        if (isSolid[i]) {
          grounded[i] = 1;
          qStruct[qT++] = i;
          baseCount++;
          baseSumX += x;
          baseSumZ += z;
        }
      }
    }
    while (qH < qT) {
      const cur = qStruct[qH++];
      const y = Math.floor(cur / WL);
      const rem = cur % WL;
      const z = Math.floor(rem / W);
      const x = rem % W;
      const tryPush = (nx: number, ny: number, nz: number) => {
        if (nx < 0 || nx >= W || ny < 0 || ny >= H || nz < 0 || nz >= L) return;
        const ni = nx + nz * W + ny * WL;
        if (isSolid[ni] && !grounded[ni]) {
          grounded[ni] = 1;
          qStruct[qT++] = ni;
        }
      };
      tryPush(x + 1, y, z);
      tryPush(x - 1, y, z);
      tryPush(x, y + 1, z);
      tryPush(x, y - 1, z);
      tryPush(x, y, z + 1);
      tryPush(x, y, z - 1);
    }
    const floatingBlocks = solidVoxels - qT;
    const groundedRatio = qT / solidVoxels;

    let cantileverViolations = 0;
    let maxCantileverSpan = 0;
    const dist2d = new Int32Array(WL);
    const qCant = new Int32Array(WL);
    for (let y = 1; y < H; y++) {
      dist2d.fill(999);
      let cH = 0;
      let cT = 0;
      for (let z = 0; z < L; z++) {
        for (let x = 0; x < W; x++) {
          const i = x + z * W + y * WL;
          if (isSolid[i] && !isDecor[i] && isSolid[i - WL]) {
            const p = x + z * W;
            dist2d[p] = 0;
            qCant[cT++] = p;
          }
        }
      }
      while (cH < cT) {
        const p = qCant[cH++];
        const px = p % W;
        const pz = Math.floor(p / W);
        const nd = dist2d[p] + 1;
        for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          const nx = px + dx;
          const nz = pz + dz;
          if (nx < 0 || nx >= W || nz < 0 || nz >= L) continue;
          const ni = nx + nz * W + y * WL;
          const np = nx + nz * W;
          if (isSolid[ni] && !isDecor[ni] && nd < dist2d[np]) {
            dist2d[np] = nd;
            qCant[cT++] = np;
          }
        }
      }
      for (let z = 0; z < L; z++) {
        for (let x = 0; x < W; x++) {
          const i = x + z * W + y * WL;
          if (isSolid[i] && !isDecor[i]) {
            const d = dist2d[x + z * W];
            if (d > 2) cantileverViolations++;
            if (d < 999 && d > maxCantileverSpan) maxCantileverSpan = d;
          }
        }
      }
    }

    let sumX = 0;
    let sumZ = 0;
    for (let y = 0; y < H; y++) {
      for (let z = 0; z < L; z++) {
        for (let x = 0; x < W; x++) {
          if (isSolid[x + z * W + y * WL]) {
            sumX += x;
            sumZ += z;
          }
        }
      }
    }
    const comOffset =
      baseCount > 0
        ? Math.hypot((sumX / solidVoxels - baseSumX / baseCount) / Math.max(W * 0.5, 1), (sumZ / solidVoxels - baseSumZ / baseCount) / Math.max(L * 0.5, 1))
        : 1;

    const floatPenalty = Math.min(16, floatingBlocks * 0.65 + (1 - groundedRatio) * 16);
    const cantPenalty = Math.min(6, cantileverViolations * 0.08);
    const comPts = 4 * Math.max(0, 1 - comOffset * 1.4);
    const baseStatic = 15 * groundedRatio + 6 * Math.max(0, 1 - cantileverViolations / Math.max(solidVoxels * 0.15, 1)) + comPts;
    const structuralStatic = qT === 0 ? 0 : Math.max(0, Math.min(25, baseStatic - floatPenalty * 0.5 - cantPenalty * 0.4));

    if (floatingBlocks > 0) defects.push(`Statik hata: Zemine (y=0) bağlı olmayan ${floatingBlocks} havada blok tespit edildi.`);
    if (cantileverViolations > 6) defects.push(`Konsol uyarısı: 2 bloktan uzun desteksiz ${cantileverViolations} çıkıntı blok.`);

    // 2. Interior Accessibility & Flow (20 pts)
    const walkable = new Uint8Array(vCount);
    const interiorWalkable = new Uint8Array(vCount);
    let interiorCount = 0;
    for (let y = 1; y < H - 1; y++) {
      for (let z = 0; z < L; z++) {
        for (let x = 0; x < W; x++) {
          const i = x + z * W + y * WL;
          const below = i - WL;
          const above = i + WL;
          const floorOk = isSolid[below] && !isGarden[below];
          const p0 = !isSolid[i] || isDoor[i];
          const p1 = !isSolid[above] || isDoor[above];
          if (floorOk && p0 && p1) {
            walkable[i] = 1;
            let roofAbove = false;
            for (let ry = y + 1; ry < H; ry++) {
              if (isSolid[x + z * W + ry * WL]) {
                roofAbove = true;
                break;
              }
            }
            if (roofAbove) {
              interiorWalkable[i] = 1;
              interiorCount++;
            }
          }
        }
      }
    }

    const reachable = new Uint8Array(vCount);
    const qAcc: number[] = [];
    for (const [dx, dy, dz] of doorCoords) {
      const sy = dy < H - 1 ? (walkable[dx + dz * W + dy * WL] ? dy : Math.max(1, dy - 1)) : Math.max(1, H - 2);
      const si = dx + dz * W + sy * WL;
      if (!reachable[si]) {
        reachable[si] = 1;
        qAcc.push(si);
      }
    }
    let stairLinks = 0;
    let accHead = 0;
    while (accHead < qAcc.length) {
      const cur = qAcc[accHead++];
      const cy = Math.floor(cur / WL);
      const rem = cur % WL;
      const cz = Math.floor(rem / W);
      const cx = rem % W;
      for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const nx = cx + dx;
        const nz = cz + dz;
        if (nx < 0 || nx >= W || nz < 0 || nz >= L) continue;
        for (const dy of [0, 1, -1]) {
          const ny = cy + dy;
          if (ny < 1 || ny >= H - 1) continue;
          const ni = nx + nz * W + ny * WL;
          if (reachable[ni]) continue;
          const curEave = isStair[cur] || isSlab[cur] || isStair[Math.max(0, cur - WL)] || isSlab[Math.max(0, cur - WL)];
          const nxtEave = isStair[ni] || isSlab[ni] || isStair[Math.max(0, ni - WL)] || isSlab[Math.max(0, ni - WL)];
          if (walkable[ni] || (dy !== 0 && nxtEave && (!isSolid[ni] || isDoor[ni]))) {
            if (dy !== 0 && !curEave && !nxtEave) continue;
            if (dy !== 0) stairLinks++;
            reachable[ni] = 1;
            qAcc.push(ni);
          }
        }
      }
    }

    let stairCount = 0;
    for (let i = 0; i < vCount; i++) if (isStair[i]) stairCount++;
    if (stairCount > 0 && qAcc.length > 0) {
      for (let z = 0; z < L; z++) {
        for (let x = 0; x < W; x++) {
          const stairYs: number[] = [];
          for (let y = 0; y < H; y++) if (isStair[x + z * W + y * WL]) stairYs.push(y);
          if (stairYs.length === 0) continue;
          let near = false;
          for (let dx = -2; dx <= 2 && !near; dx++) {
            for (let dz = -2; dz <= 2 && !near; dz++) {
              const ax = x + dx;
              const az = z + dz;
              if (ax < 0 || ax >= W || az < 0 || az >= L) continue;
              for (let y = 1; y < H - 1; y++) {
                if (reachable[ax + az * W + y * WL]) {
                  near = true;
                  break;
                }
              }
            }
          }
          if (near) {
            for (const sy of stairYs) {
              for (let ay = Math.max(1, sy - 1); ay <= Math.min(H - 2, sy + 1); ay++) {
                for (let dx = -1; dx <= 1; dx++) {
                  for (let dz = -1; dz <= 1; dz++) {
                    const ax = x + dx;
                    const az = z + dz;
                    if (ax < 0 || ax >= W || az < 0 || az >= L) continue;
                    const ni = ax + az * W + ay * WL;
                    if (walkable[ni] && !reachable[ni]) {
                      reachable[ni] = 1;
                      qAcc.push(ni);
                      stairLinks++;
                    }
                  }
                }
              }
            }
          }
        }
      }
      while (accHead < qAcc.length) {
        const cur = qAcc[accHead++];
        const cy = Math.floor(cur / WL);
        const rem = cur % WL;
        const cz = Math.floor(rem / W);
        const cx = rem % W;
        for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          const nx = cx + dx;
          const nz = cz + dz;
          if (nx < 0 || nx >= W || nz < 0 || nz >= L) continue;
          const ni = nx + nz * W + cy * WL;
          if (walkable[ni] && !reachable[ni]) {
            reachable[ni] = 1;
            qAcc.push(ni);
          }
        }
      }
    }

    let reachableRatio = 0;
    let interiorAccessibility = 0;
    if (interiorCount === 0) {
      interiorAccessibility = gardenCount > solidVoxels * 0.25 ? 8 : 2;
      defects.push("İç mekan eksik: Yürünebilir kapalı yaşam alanı bulunamadı.");
    } else if (doorCoords.length === 0) {
      interiorAccessibility = 0;
      defects.push("Kritik erişim hatası: Dış giriş kapısı yok; iç mekan kilitli.");
    } else {
      let reachedInt = 0;
      for (let i = 0; i < vCount; i++) if (reachable[i] && interiorWalkable[i]) reachedInt++;
      reachableRatio = reachedInt / interiorCount;
      let multiFloor = false;
      for (let y = 5; y < H - 1 && !multiFloor; y++) {
        for (let i = y * WL; i < (y + 1) * WL; i++) if (interiorWalkable[i]) { multiFloor = true; break; }
      }
      const stairOk = !multiFloor || (stairCount >= 3 && stairLinks > 0);
      const stairPts = stairOk ? 4 : stairCount > 0 ? 1.5 : 0;
      interiorAccessibility = Math.min(20, 13 * reachableRatio + stairPts + 3);
      if (reachableRatio < 0.7) defects.push(`Erişim kusuru: İç mekanın yalnızca %${Math.round(reachableRatio * 100)}'ine ulaşılıyor.`);
    }

    // 3. Facade Depth & Silhouette Quality (20 pts)
    let minX = W;
    let maxX = -1;
    let minZ = L;
    let maxZ = -1;
    let reliefTotal = 0;
    for (let y = 0; y < H; y++) {
      for (let z = 0; z < L; z++) {
        for (let x = 0; x < W; x++) {
          const i = x + z * W + y * WL;
          if (!isSolid[i]) continue;
          if (!isGarden[i]) {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (z < minZ) minZ = z;
            if (z > maxZ) maxZ = z;
          }
          const bn = basePalette[voxels[i]];
          if (isWindow[i] || isTrapdoor[i] || isStair[i] || isDoor[i] || bn.endsWith("_log") || bn.includes("chiseled") || bn === "minecraft:copper_block") {
            reliefTotal++;
          }
        }
      }
    }
    if (maxX < minX) { minX = 0; maxX = W - 1; minZ = 0; maxZ = L - 1; }

    let boxyPatches = 0;
    let facadePlanes = 0;
    for (const zp of [minZ, maxZ]) {
      for (let x0 = minX; x0 <= Math.max(minX, maxX - 3); x0++) {
        for (let y0 = 0; y0 <= Math.max(0, H - 4); y0++) {
          if (x0 + 4 > W || y0 + 4 > H) continue;
          let sCnt = 0;
          let hasRelief = false;
          const uniq = new Set<string>();
          for (let dx = 0; dx < 4; dx++) {
            for (let dy = 0; dy < 4; dy++) {
              const ii = (x0 + dx) + zp * W + (y0 + dy) * WL;
              if (isSolid[ii]) {
                sCnt++;
                const bn = basePalette[voxels[ii]];
                uniq.add(bn);
                if (isWindow[ii] || isTrapdoor[ii] || isStair[ii] || isDoor[ii] || bn.endsWith("_log")) hasRelief = true;
              }
            }
          }
          if (sCnt < 14) continue;
          facadePlanes++;
          if (uniq.size <= 1 && !hasRelief) boxyPatches++;
        }
      }
    }
    const boxyRatio = boxyPatches / Math.max(1, facadePlanes);
    const reliefDens = reliefTotal / Math.max(1, solidVoxels);
    const facadeDepthPts = Math.max(0, 10 * (1 - Math.min(1, boxyRatio * 1.4)) * Math.min(1, 0.35 + reliefDens * 4.5));

    const topStart = Math.max(1, H - 5);
    let topSolid = 0;
    let topSloped = 0;
    for (let y = topStart; y < H; y++) {
      for (let i = y * WL; i < (y + 1) * WL; i++) {
        if (isSolid[i]) topSolid++;
        if (isStair[i] || isSlab[i]) topSloped++;
      }
    }
    const slopedRatio = topSloped / Math.max(1, topSolid);
    let eaveBlocks = 0;
    for (let z = 0; z < L; z++) {
      for (let x = 0; x < W; x++) {
        let baseWall = false;
        for (let y = 0; y < topStart; y++) if (isSolid[x + z * W + y * WL] && !isGarden[x + z * W + y * WL]) { baseWall = true; break; }
        let hasUpperEave = false;
        for (let y = Math.max(2, topStart - 1); y < H; y++) if (isStair[x + z * W + y * WL] || isSlab[x + z * W + y * WL]) { hasUpperEave = true; break; }
        if (hasUpperEave && !baseWall) eaveBlocks++;
      }
    }
    const facadeDepthSilhouette = Math.min(
      20,
      facadeDepthPts + 6.5 * Math.min(1, slopedRatio / 0.28) + 3.5 * Math.min(1, eaveBlocks / Math.max(4, (W + L) * 0.45))
    );
    if (boxyPatches > 2) defects.push(`Kutu bina kusuru: Girintisiz ${boxyPatches} düz 4x4 duvar yüzeyi tespit edildi.`);

    // 4. Block Gradient & Texture Harmony (15 pts)
    const freqs = Array.from(paletteFreq.values()).sort((a, b) => b - a);
    const freqTotal = freqs.reduce((a, b) => a + b, 0);
    let wallEntropy = 0;
    let harmonyFit = 0.15;
    if (freqTotal > 0 && freqs.length > 1) {
      const probs = freqs.map((c) => c / freqTotal);
      for (const p of probs) wallEntropy -= p * Math.log2(p + 1e-12);
      const normEnt = wallEntropy / Math.max(1e-6, Math.log2(probs.length));
      const p1 = probs[0];
      const p2 = probs[1] ?? 0;
      const p3 = probs.slice(2).reduce((a, b) => a + b, 0);
      const ratioFit = Math.max(0, 1 - (Math.abs(p1 - 0.7) + Math.abs(p2 - 0.25) + Math.abs(p3 - 0.05)) * 0.9);
      const monoPen = Math.max(0, (p1 - 0.9) * 4);
      const noisePen = probs.length >= 6 ? Math.max(0, (normEnt - 0.88) * 1.8) : 0;
      harmonyFit = Math.max(0, Math.min(1, 0.65 * ratioFit + 0.35 * (1 - Math.abs(normEnt - 0.62)) - monoPen - noisePen));
    }

    // Vertical heaviness correlation with (H - 1 - y)
    let nGrad = 0;
    let sumA = 0;
    let sumB = 0;
    let sumAA = 0;
    let sumBB = 0;
    let sumAB = 0;
    for (let y = 0; y < H; y++) {
      const a = H - 1 - y;
      for (let z = 0; z < L; z++) {
        for (let x = 0; x < W; x++) {
          const i = x + z * W + y * WL;
          if (!isSolid[i] || isGarden[i] || isLight[i]) continue;
          const b = blockHeaviness(basePalette[voxels[i]]);
          nGrad++;
          sumA += a;
          sumB += b;
          sumAA += a * a;
          sumBB += b * b;
          sumAB += a * b;
        }
      }
    }
    let gradCorr = 0;
    if (nGrad >= 10) {
      const cov = sumAB - (sumA * sumB) / nGrad;
      const varA = sumAA - (sumA * sumA) / nGrad;
      const varB = sumBB - (sumB * sumB) / nGrad;
      if (varA > 1e-6 && varB > 1e-6) gradCorr = cov / Math.sqrt(varA * varB);
    }
    const gradientHarmony = Math.min(15, 9 * harmonyFit + 6 * Math.max(0, Math.min(1, (gradCorr + 0.15) / 0.55)));

    // 5. Symmetry & Proportion Balance (10 pts)
    let symMX = 0;
    let symTX = 0;
    const halfX = Math.max(1, Math.floor((maxX - minX + 1) / 2));
    for (let y = 0; y < H; y++) {
      for (let z = minZ; z <= maxZ; z++) {
        for (let dx = 0; dx < halfX; dx++) {
          const lx = minX + dx;
          const rx = maxX - dx;
          if (lx >= rx) continue;
          const a = isSolid[lx + z * W + y * WL] !== 0;
          const b = isSolid[rx + z * W + y * WL] !== 0;
          if (a || b) { symTX++; if (a === b) symMX++; }
        }
      }
    }
    const mirrorSym = symMX / Math.max(1, symTX);
    const symPts = mirrorSym >= 0.72 && mirrorSym <= 0.92 ? 5 : mirrorSym > 0.92 ? 4.35 : 5 * (mirrorSym / 0.72);
    const winPts = 2.5 * Math.min(1, winBlocks / Math.max(4, solidVoxels * 0.025));
    const lightPts = 2.5 * Math.min(1, lightSources / Math.max(2, interiorCount * 0.04));
    const symmetryProportion = Math.min(10, symPts + winPts + lightPts);

    // 6. Blueprint Adherence (10 pts)
    const [gx, gy, gz] = bp.grid_size;
    let maxHActual = 0;
    const colMax = new Int32Array(WL);
    for (let z = 0; z < L; z++) {
      for (let x = 0; x < W; x++) {
        let mh = 0;
        for (let y = H - 1; y >= 0; y--) {
          if (isSolid[x + z * W + y * WL] && !isGarden[x + z * W + y * WL]) { mh = y + 1; break; }
        }
        colMax[x + z * W] = mh;
        if (mh > maxHActual) maxHActual = mh;
      }
    }
    let towerPts = 3;
    if (bp.tower_count > 0) {
      let tallCols = 0;
      for (let mx = 0; mx < gx; mx++) {
        for (let mz = 0; mz < gz; mz++) {
          if (zones[mx]?.[mz] !== "tower") continue;
          let cm = 0;
          for (let lx = 0; lx < 5; lx++) {
            for (let lz = 0; lz < 5; lz++) {
              const vx = mx * 5 + lx;
              const vz = mz * 5 + lz;
              if (vx < W && vz < L && colMax[vx + vz * W] > cm) cm = colMax[vx + vz * W];
            }
          }
          if (cm >= Math.max(5, maxHActual - 2)) tallCols++;
        }
      }
      towerPts = 3 * Math.min(1, tallCols / Math.max(1, Math.min(bp.tower_count, 4)));
    }
    const gardenPts = 2 * Math.max(0, 1 - Math.abs(gardenCount / Math.max(1, WL) - bp.garden_density * 0.45) * 1.4);
    const heightPts = 2.5 * Math.min(1, maxHActual / Math.max(4, gy * 4));
    const palSpec = resolvePaletteForTheme(bp.theme, bp.palette);
    const wanted = [
      palSpec.foundation.split("[")[0],
      palSpec.wall_main.split("[")[0],
      palSpec.wall_variant.split("[")[0],
      coerceStairName(palSpec.roof_main, "minecraft:white_wool_stairs"),
      palSpec.accent.split("[")[0],
    ];
    let matchedPal = 0;
    for (const wItem of wanted) if (paletteFreq.has(wItem)) matchedPal++;
    const palettePts = 2.5 * (matchedPal / wanted.length);
    const blueprintAdherence = Math.min(10, towerPts + gardenPts + heightPts + palettePts);

    const totalScore = Math.max(
      0,
      Math.min(100, structuralStatic + interiorAccessibility + facadeDepthSilhouette + gradientHarmony + symmetryProportion + blueprintAdherence)
    );
    let grade: ScoreReport["grade"] = "D";
    if (totalScore >= 90) grade = "S+";
    else if (totalScore >= 82) grade = "S";
    else if (totalScore >= 72) grade = "A";
    else if (totalScore >= 60) grade = "B";
    else if (totalScore >= 45) grade = "C";

    if (defects.length === 0) defects.push("Mimari bütünlük, erişilebilirlik, cephe derinliği ve blok gradyanı dengeli.");

    return {
      total_score: Number(totalScore.toFixed(2)),
      grade,
      subscores: {
        structural_static: Number(structuralStatic.toFixed(2)),
        interior_accessibility: Number(interiorAccessibility.toFixed(2)),
        facade_depth_silhouette: Number(facadeDepthSilhouette.toFixed(2)),
        gradient_harmony: Number(gradientHarmony.toFixed(2)),
        symmetry_proportion: Number(symmetryProportion.toFixed(2)),
        blueprint_adherence: Number(blueprintAdherence.toFixed(2)),
      },
      defects,
      stats: {
        solid_voxels: solidVoxels,
        floating_blocks: floatingBlocks,
        grounded_ratio: Number(groundedRatio.toFixed(3)),
        cantilever_violations: cantileverViolations,
        max_cantilever_span: maxCantileverSpan,
        com_offset: Number(comOffset.toFixed(3)),
        interior_walkable_cells: interiorCount,
        reachable_ratio: Number(reachableRatio.toFixed(3)),
        boxy_patches: boxyPatches,
        eave_overhang_blocks: eaveBlocks,
        wall_entropy: Number(wallEntropy.toFixed(3)),
        vertical_gradient_corr: Number(gradCorr.toFixed(3)),
        mirror_symmetry: Number(mirrorSym.toFixed(3)),
        palette_size: paletteFreq.size,
        light_sources: lightSources,
        window_blocks: winBlocks,
      },
    };
  }

  private runOneEpisode(): number {
    const concepts = Object.keys(CONCEPT_PALETTES);
    const roofs: RoofStyle[] = ["gabled", "hipped", "flat_battlement", "spire"];
    const epSeed = this.episode * 131 + 17;
    const rng = mulberry32(epSeed);
    const theme = concepts[Math.floor(rng() * concepts.length)];
    const gx = 3 + Math.floor(rng() * 2);
    const gy = 2 + Math.floor(rng() * 2);
    const gz = 3 + Math.floor(rng() * 2);
    const towerCount = Math.floor(rng() * 3);
    const gardenDensity = rng() * 0.8;
    const bp: Blueprint = {
      grid_size: [gx, gy, gz],
      theme,
      concept: theme.replace(/_/g, " "),
      tower_count: towerCount,
      garden_density: gardenDensity,
      roof_style: roofs[Math.floor(rng() * roofs.length)],
      seed: epSeed,
      description: "",
      palette: resolvePaletteForTheme(theme),
      zones: buildZoneMatrix([gx, gy, gz], towerCount, gardenDensity),
    };
    try {
      const { grid, phis, actions, zones } = this.solveWFC(bp, this.epsilon, true);
      const mat = this.materializeVoxels(grid, bp);
      const report = this.evaluateStructure(mat.voxels, mat.size, mat.palette, bp, zones);

      this.updateLinearWeights(phis, report.total_score, this.alpha * 0.15);
      for (const act of actions) this.actionCounts[act]++;

      const tLen = phis.length;
      this.episode++;
      this.totalSteps += tLen;
      this.epsilon = Math.max(0.05, this.epsilon * 0.996);
      this.alpha = Math.max(0.02, this.alpha * 0.9985);

      if (this.baselineReward === null) {
        this.baselineSamples.push(report.total_score);
        if (this.baselineSamples.length >= 10) {
          this.baselineReward = this.baselineSamples.reduce((a, b) => a + b, 0) / this.baselineSamples.length;
        }
      }

      this.rewardHistory.push(report.total_score);
      if (this.rewardHistory.length > 100) this.rewardHistory.shift();
      this.recentStatic.push(report.subscores.structural_static);
      if (this.recentStatic.length > 20) this.recentStatic.shift();
      this.recentAccess.push(report.subscores.interior_accessibility);
      if (this.recentAccess.length > 20) this.recentAccess.shift();
      this.recentDepth.push(report.subscores.facade_depth_silhouette);
      if (this.recentDepth.length > 20) this.recentDepth.shift();
      this.recentHarmony.push(report.subscores.gradient_harmony);
      if (this.recentHarmony.length > 20) this.recentHarmony.shift();

      if (report.total_score > this.bestReward) this.bestReward = report.total_score;

      if (this.episode % 2 === 0 || this.sparkline.length < 5) {
        const avg = this.rewardHistory.reduce((a, b) => a + b, 0) / this.rewardHistory.length;
        this.sparkline.push(Number(avg.toFixed(2)));
        if (this.sparkline.length > 60) this.sparkline.shift();

        const avgS = this.recentStatic.reduce((a, b) => a + b, 0) / this.recentStatic.length;
        const avgA = this.recentAccess.reduce((a, b) => a + b, 0) / this.recentAccess.length;
        const avgD = this.recentDepth.reduce((a, b) => a + b, 0) / this.recentDepth.length;
        const avgH = this.recentHarmony.reduce((a, b) => a + b, 0) / this.recentHarmony.length;
        this.staticSpark.push(Number(avgS.toFixed(2)));
        this.accessSpark.push(Number(avgA.toFixed(2)));
        this.depthSpark.push(Number(avgD.toFixed(2)));
        this.harmonySpark.push(Number(avgH.toFixed(2)));
        if (this.staticSpark.length > 60) this.staticSpark.shift();
        if (this.accessSpark.length > 60) this.accessSpark.shift();
        if (this.depthSpark.length > 60) this.depthSpark.shift();
        if (this.harmonySpark.length > 60) this.harmonySpark.shift();
      }

      const epBuildId = `ep${this.episode}_${crypto.randomBytes(3).toString("hex")}`;
      if (this.trajOrder.length >= 200) {
        const oldest = this.trajOrder.shift()!;
        this.trajectories.delete(oldest);
      }
      this.trajOrder.push(epBuildId);
      this.trajectories.set(epBuildId, { phis, voted: false });

      if (this.buildOrder.length >= 24) {
        const oldest = this.buildOrder.shift()!;
        this.builds.delete(oldest);
      }
      this.buildOrder.push(epBuildId);
      this.builds.set(epBuildId, {
        voxels: mat.voxels,
        size: mat.size,
        palette: mat.palette,
        blocks: mat.sparseBlocks,
        score_report: report,
        blueprint: bp,
        episode: this.episode,
        meta: { Name: `RL_Ep${this.episode}_${bp.theme}`, Author: "Rotex" },
      });
      this.latestEpisodeBuildId = epBuildId;
      return tLen;
    } catch {
      return 0;
    }
  }

  generateBuild(bp: Blueprint) {
    const seed = bp.seed ?? Math.floor(Math.random() * 1_000_000);
    const effectiveBp: Blueprint = {
      ...bp,
      seed,
      palette: resolvePaletteForTheme(bp.theme, bp.palette),
      zones: buildZoneMatrix(bp.grid_size, bp.tower_count, bp.garden_density, bp.zones),
    };
    const { grid, phis, zones } = this.solveWFC(effectiveBp, 0.05, false);
    const { voxels, size, palette, sparseBlocks } = this.materializeVoxels(grid, effectiveBp);
    const report = this.evaluateStructure(voxels, size, palette, effectiveBp, zones);

    const buildId = crypto.randomBytes(6).toString("hex");
    if (this.trajOrder.length >= 200) {
      const oldest = this.trajOrder.shift()!;
      this.trajectories.delete(oldest);
    }
    this.trajOrder.push(buildId);
    this.trajectories.set(buildId, { phis, voted: false });

    if (this.buildOrder.length >= 24) {
      const oldest = this.buildOrder.shift()!;
      this.builds.delete(oldest);
    }
    this.buildOrder.push(buildId);
    this.builds.set(buildId, {
      voxels,
      size,
      palette,
      blocks: sparseBlocks,
      score_report: report,
      blueprint: effectiveBp,
      episode: null,
      meta: { Name: `SchemArchitect_${effectiveBp.theme}_${buildId}`, Author: "Rotex" },
    });

    return {
      build_id: buildId,
      size,
      palette,
      blocks: sparseBlocks,
      block_count: sparseBlocks.length,
      score_report: report,
      metrics: report,
      blueprint: effectiveBp,
      episode: null,
    };
  }

  applyFeedback(buildId: string, vote: number): number {
    const rec = this.trajectories.get(buildId);
    if (!rec) throw new Error("NOT_FOUND");
    if (rec.voted) throw new Error("DUPLICATE_VOTE");
    const tLen = rec.phis.length;
    const scaled = vote / 50;
    for (let idx = 0; idx < tLen; idx++) {
      const phi = rec.phis[idx];
      const credit = scaled * Math.pow(this.gamma, tLen - 1 - idx);
      for (let f = 0; f < FEATURE_DIM; f++) {
        this.weights[f] += 0.08 * credit * phi[f];
      }
    }
    for (let f = 0; f < FEATURE_DIM; f++) {
      this.weights[f] = Math.max(-8, Math.min(8, this.weights[f]));
    }
    rec.voted = true;
    this.savePersistedState();
    return tLen;
  }

  exportSchem(buildId: string, version: 2 | 3): Buffer | null {
    const item = this.builds.get(buildId);
    if (!item) return null;
    return buildSpongeSchem(item.voxels, item.size, item.palette, version, item.meta);
  }
}

// ---- Valid NumPy .npz Archive Builder ----

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32(buf: Buffer): number {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC32_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function encodeNpyFloat32(shape: number[], data: Float32Array): Buffer {
  const dict = `{'descr': '<f4', 'fortran_order': False, 'shape': (${shape.join(", ")}${shape.length === 1 ? "," : ""}), }`;
  const unpaddedLen = 10 + dict.length + 1;
  const padLen = (16 - (unpaddedLen % 16)) % 16;
  const headerBuf = Buffer.from(dict + " ".repeat(padLen) + "\n", "ascii");
  const prefix = Buffer.allocUnsafe(10);
  prefix[0] = 0x93;
  prefix.write("NUMPY", 1, "ascii");
  prefix[6] = 1;
  prefix[7] = 0;
  prefix.writeUInt16LE(headerBuf.length, 8);
  return Buffer.concat([prefix, headerBuf, Buffer.from(data.buffer, data.byteOffset, data.byteLength)]);
}

function buildNpzArchive(entries: Array<{ name: string; shape: number[]; data: Float32Array }>): Buffer {
  const localParts: Buffer[] = [];
  const centralParts: Buffer[] = [];
  let offset = 0;
  for (const entry of entries) {
    const npyBuf = encodeNpyFloat32(entry.shape, entry.data);
    const compressed = zlib.deflateRawSync(npyBuf, { level: 6 });
    const nameBuf = Buffer.from(entry.name, "utf8");
    const crc = crc32(npyBuf);

    const localHdr = Buffer.allocUnsafe(30);
    localHdr.writeUInt32LE(0x04034b50, 0);
    localHdr.writeUInt16LE(20, 4);
    localHdr.writeUInt16LE(0, 6);
    localHdr.writeUInt16LE(8, 8);
    localHdr.writeUInt16LE(0, 10);
    localHdr.writeUInt16LE(0, 12);
    localHdr.writeUInt32LE(crc, 14);
    localHdr.writeUInt32LE(compressed.length, 18);
    localHdr.writeUInt32LE(npyBuf.length, 22);
    localHdr.writeUInt16LE(nameBuf.length, 26);
    localHdr.writeUInt16LE(0, 28);
    localParts.push(localHdr, nameBuf, compressed);

    const cdHdr = Buffer.allocUnsafe(46);
    cdHdr.writeUInt32LE(0x02014b50, 0);
    cdHdr.writeUInt16LE(20, 4);
    cdHdr.writeUInt16LE(20, 6);
    cdHdr.writeUInt16LE(0, 8);
    cdHdr.writeUInt16LE(8, 10);
    cdHdr.writeUInt16LE(0, 12);
    cdHdr.writeUInt16LE(0, 14);
    cdHdr.writeUInt32LE(crc, 16);
    cdHdr.writeUInt32LE(compressed.length, 20);
    cdHdr.writeUInt32LE(npyBuf.length, 24);
    cdHdr.writeUInt16LE(nameBuf.length, 28);
    cdHdr.writeUInt16LE(0, 30);
    cdHdr.writeUInt16LE(0, 32);
    cdHdr.writeUInt16LE(0, 34);
    cdHdr.writeUInt16LE(0, 36);
    cdHdr.writeUInt32LE(0, 38);
    cdHdr.writeUInt32LE(offset, 42);
    centralParts.push(cdHdr, nameBuf);
    offset += localHdr.length + nameBuf.length + compressed.length;
  }
  const cdBuf = Buffer.concat(centralParts);
  const eocd = Buffer.allocUnsafe(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(0, 4);
  eocd.writeUInt16LE(0, 6);
  eocd.writeUInt16LE(entries.length, 8);
  eocd.writeUInt16LE(entries.length, 10);
  eocd.writeUInt32LE(cdBuf.length, 12);
  eocd.writeUInt32LE(offset, 16);
  eocd.writeUInt16LE(0, 20);
  return Buffer.concat([...localParts, cdBuf, eocd]);
}

// ---- Sponge Schematic v2 & v3 Binary NBT Writer ----

function encodeVarIntArray(arr: Int32Array): Buffer {
  const bytes: number[] = [];
  for (let i = 0; i < arr.length; i++) {
    let v = arr[i];
    while (true) {
      const b = v & 0x7f;
      v >>>= 7;
      if (v !== 0) bytes.push(b | 0x80);
      else { bytes.push(b); break; }
    }
  }
  return Buffer.from(bytes);
}

class NbtWriter {
  private chunks: Buffer[] = [];
  writeByte(v: number) { const b = Buffer.allocUnsafe(1); b.writeInt8(v, 0); this.chunks.push(b); }
  writeUShort(v: number) { const b = Buffer.allocUnsafe(2); b.writeUInt16BE(v, 0); this.chunks.push(b); }
  writeInt(v: number) { const b = Buffer.allocUnsafe(4); b.writeInt32BE(v, 0); this.chunks.push(b); }
  writeLong(v: bigint) { const b = Buffer.allocUnsafe(8); b.writeBigInt64BE(v, 0); this.chunks.push(b); }
  writeString(s: string) { const buf = Buffer.from(s, "utf8"); this.writeUShort(buf.length); this.chunks.push(buf); }
  writeHeader(tagId: number, name: string) { this.writeByte(tagId); this.writeString(name); }
  writeByteArray(name: string, data: Buffer) { this.writeHeader(7, name); this.writeInt(data.length); this.chunks.push(data); }
  writeIntArray(name: string, vals: number[]) { this.writeHeader(11, name); this.writeInt(vals.length); for (const v of vals) this.writeInt(v); }
  toBuffer(): Buffer { return Buffer.concat(this.chunks); }
}

function buildSpongeSchem(
  voxels: Int32Array,
  size: [number, number, number],
  palette: string[],
  version: 2 | 3,
  meta: Record<string, string | number>
): Buffer {
  const [w, h, l] = size;
  const blockData = encodeVarIntArray(voxels);
  const nbt = new NbtWriter();
  const writeMetadata = () => {
    nbt.writeHeader(10, "Metadata");
    nbt.writeHeader(3, "WEOffsetX"); nbt.writeInt(0);
    nbt.writeHeader(3, "WEOffsetY"); nbt.writeInt(0);
    nbt.writeHeader(3, "WEOffsetZ"); nbt.writeInt(0);
    nbt.writeHeader(8, "Name"); nbt.writeString(String(meta.Name || "SchemArchitect"));
    nbt.writeHeader(8, "Author"); nbt.writeString("Rotex");
    nbt.writeHeader(4, "Date"); nbt.writeLong(BigInt(Date.now()));
    nbt.writeByte(0);
  };
  const writePalette = () => {
    nbt.writeHeader(10, "Palette");
    for (let i = 0; i < palette.length; i++) { nbt.writeHeader(3, palette[i]); nbt.writeInt(i); }
    nbt.writeByte(0);
  };

  nbt.writeHeader(10, "");
  if (version === 2) {
    nbt.writeHeader(3, "Version"); nbt.writeInt(2);
    nbt.writeHeader(3, "DataVersion"); nbt.writeInt(MC_DATA_VERSION);
    nbt.writeHeader(2, "Width"); nbt.writeUShort(w);
    nbt.writeHeader(2, "Height"); nbt.writeUShort(h);
    nbt.writeHeader(2, "Length"); nbt.writeUShort(l);
    nbt.writeHeader(3, "PaletteMax"); nbt.writeInt(palette.length);
    writePalette();
    nbt.writeByteArray("BlockData", blockData);
    nbt.writeIntArray("Offset", [0, 0, 0]);
    writeMetadata();
  } else {
    nbt.writeHeader(10, "Schematic");
    nbt.writeHeader(3, "Version"); nbt.writeInt(3);
    nbt.writeHeader(3, "DataVersion"); nbt.writeInt(MC_DATA_VERSION);
    nbt.writeHeader(2, "Width"); nbt.writeUShort(w);
    nbt.writeHeader(2, "Height"); nbt.writeUShort(h);
    nbt.writeHeader(2, "Length"); nbt.writeUShort(l);
    nbt.writeIntArray("Offset", [0, 0, 0]);
    writeMetadata();
    nbt.writeHeader(10, "Blocks");
    writePalette();
    nbt.writeByteArray("Data", blockData);
    nbt.writeHeader(9, "BlockEntities");
    nbt.writeByte(10); nbt.writeInt(0); nbt.writeByte(0);
    nbt.writeByte(0);
  }
  nbt.writeByte(0);
  return zlib.gzipSync(nbt.toBuffer());
}
