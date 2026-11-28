import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import dotenv from "dotenv";
import express from "express";
import {
  ArchitectEngine,
  buildZoneMatrix,
  resolvePaletteForTheme,
  type Blueprint,
  type DynamicPalette,
} from "./server/engine.ts";

dotenv.config();

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = 3000;
const engine = new ArchitectEngine();

const sessionContext = new Map<
  string,
  { history: Array<{ role: "user" | "model"; text: string }>; lastBlueprint: Blueprint | null }
>();

const SAFE_PALETTE_BLOCKS = new Set([
  "minecraft:stone_bricks",
  "minecraft:mossy_stone_bricks",
  "minecraft:cracked_stone_bricks",
  "minecraft:tuff_bricks",
  "minecraft:chiseled_tuff_bricks",
  "minecraft:poplar_planks",
  "minecraft:poplar_stairs",
  "minecraft:spruce_planks",
  "minecraft:spruce_stairs",
  "minecraft:dark_oak_planks",
  "minecraft:dark_oak_stairs",
  "minecraft:white_wool",
  "minecraft:white_wool_stairs",
  "minecraft:gray_concrete",
  "minecraft:gray_concrete_stairs",
  "minecraft:cut_copper",
  "minecraft:copper_block",
  "minecraft:oxidized_copper",
  "minecraft:copper_grate",
  "minecraft:blue_ice",
  "minecraft:packed_ice",
  "minecraft:snow_block",
  "minecraft:quartz_bricks",
  "minecraft:chiseled_quartz_block",
  "minecraft:quartz_stairs",
  "minecraft:deepslate_bricks",
  "minecraft:deepslate_tiles",
  "minecraft:deepslate_brick_stairs",
  "minecraft:polished_blackstone_bricks",
  "minecraft:cracked_polished_blackstone_bricks",
  "minecraft:polished_blackstone_brick_stairs",
  "minecraft:basalt",
  "minecraft:obsidian",
  "minecraft:crying_obsidian",
  "minecraft:magma_block",
  "minecraft:prismarine_bricks",
  "minecraft:dark_prismarine",
  "minecraft:prismarine_brick_stairs",
  "minecraft:sea_lantern",
  "minecraft:glowstone",
  "minecraft:amethyst_block",
  "minecraft:moss_block",
  "minecraft:glass_pane",
  "minecraft:iron_bars",
  "minecraft:oak_fence",
  "minecraft:bookshelf",
]);

function sanitizeThemeSlug(raw: unknown): string {
  const cleaned = String(raw || "forest_manor")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_\s-]/g, "")
    .replace(/[\s-]+/g, "_")
    .replace(/^_+|_+$/g, "");
  return cleaned.slice(0, 48) || "forest_manor";
}

function filterPaletteInput(raw: Partial<DynamicPalette> | undefined | null): Partial<DynamicPalette> | undefined {
  if (!raw || typeof raw !== "object") return undefined;
  const out: Partial<DynamicPalette> = {};
  const slots: Array<keyof DynamicPalette> = [
    "foundation",
    "wall_main",
    "wall_variant",
    "roof_main",
    "roof_trim",
    "accent",
    "window",
  ];
  for (const slot of slots) {
    const val = raw[slot];
    if (typeof val !== "string") continue;
    const norm = val.trim().toLowerCase();
    const full = norm.includes(":") ? norm : `minecraft:${norm}`;
    if (SAFE_PALETTE_BLOCKS.has(full)) out[slot] = full;
  }
  return out;
}

function clampBlueprint(raw: Partial<Blueprint> | null | undefined): Blueprint | null {
  if (!raw || typeof raw !== "object") return null;
  const gs = Array.isArray(raw.grid_size) && raw.grid_size.length === 3 ? raw.grid_size : [4, 3, 4];
  const gx = Math.max(1, Math.min(8, Math.round(Number(gs[0]) || 4)));
  const gy = Math.max(1, Math.min(6, Math.round(Number(gs[1]) || 3)));
  const gz = Math.max(1, Math.min(6, Math.round(Number(gs[2]) || 4)));
  const validRoofs = new Set(["gabled", "hipped", "flat_battlement", "spire"]);
  const theme = sanitizeThemeSlug(raw.theme);
  const roof = validRoofs.has(String(raw.roof_style)) ? (raw.roof_style as Blueprint["roof_style"]) : "gabled";
  const towerCount = Math.max(0, Math.min(6, Math.round(Number(raw.tower_count) || 0)));
  const gardenDensity = Math.max(0, Math.min(1, Number(raw.garden_density ?? 0.35)));
  const palette = resolvePaletteForTheme(theme, filterPaletteInput(raw.palette));
  const zones = buildZoneMatrix([gx, gy, gz], towerCount, gardenDensity, raw.zones);
  const concept =
    typeof raw.concept === "string" && raw.concept.trim()
      ? raw.concept.trim().slice(0, 80)
      : theme.replace(/_/g, " ");
  return {
    grid_size: [gx, gy, gz],
    theme,
    concept,
    tower_count: towerCount,
    garden_density: gardenDensity,
    roof_style: roof,
    seed: typeof raw.seed === "number" ? Math.round(raw.seed) : null,
    description: typeof raw.description === "string" ? raw.description.slice(0, 200) : "",
    palette,
    zones,
  };
}

class GroqArchitectError extends Error {
  statusCode: number;
  code: string;
  constructor(message: string, statusCode = 502, code = "GROQ_ERROR") {
    super(message);
    this.statusCode = statusCode;
    this.code = code;
  }
}

function extractJsonObject(raw: string): Record<string, unknown> {
  let cleaned = raw.trim().replace(/<think>[\s\S]*?<\/think>/gi, "").trim();
  if (cleaned.startsWith("```")) {
    cleaned = cleaned.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "").trim();
  }
  const start = cleaned.indexOf("{");
  const end = cleaned.lastIndexOf("}");
  if (start !== -1 && end > start) {
    cleaned = cleaned.slice(start, end + 1);
  }
  return JSON.parse(cleaned) as Record<string, unknown>;
}

const GROQ_SYSTEM_PROMPT =
  "You are a Master Minecraft 26.3 Dynamic Art Director & Architect. Respond warmly in the user's language (Turkish or English). " +
  "Understand ANY creative building concept (e.g. ice temple, steampunk tower, volcanic fortress, elf treehouse, ocean sanctuary, desert palace, forest manor). " +
  "Return ONLY a valid JSON object matching this exact schema:\n" +
  "{\n" +
  '  "reply": "<warm architectural response in user language>",\n' +
  '  "blueprint": {\n' +
  '    "grid_size": [4, 3, 4],\n' +
  '    "theme": "snake_case_slug",\n' +
  '    "concept": "Readable Concept Title",\n' +
  '    "tower_count": 2,\n' +
  '    "garden_density": 0.35,\n' +
  '    "roof_style": "gabled | hipped | flat_battlement | spire",\n' +
  '    "description": "<brief build summary>",\n' +
  '    "palette": {\n' +
  '      "foundation": "<block>",\n' +
  '      "wall_main": "<block>",\n' +
  '      "wall_variant": "<block>",\n' +
  '      "roof_main": "<stair_block>",\n' +
  '      "roof_trim": "<stair_block>",\n' +
  '      "accent": "<block>",\n' +
  '      "window": "<window_block>"\n' +
  "    },\n" +
  '    "zones": [["tower", "main_hall", "main_hall", "tower"]]\n' +
  "  }\n" +
  "}\n" +
  "Rules:\n" +
  "- grid_size bounds: x in [1..8], y (floors) in [1..6], z in [1..6]; tower_count in [0..6]; garden_density in [0.0..1.0].\n" +
  "- zones: x-by-z 2D matrix with values from ['main_hall', 'tower', 'courtyard', 'garden'].\n" +
  "- Verified 26.3 blocks for foundation/wall_main/wall_variant/accent: [stone_bricks, mossy_stone_bricks, cracked_stone_bricks, tuff_bricks, chiseled_tuff_bricks, poplar_planks, spruce_planks, dark_oak_planks, white_wool, gray_concrete, cut_copper, copper_block, oxidized_copper, blue_ice, packed_ice, snow_block, quartz_bricks, chiseled_quartz_block, deepslate_bricks, deepslate_tiles, polished_blackstone_bricks, cracked_polished_blackstone_bricks, basalt, obsidian, crying_obsidian, magma_block, prismarine_bricks, dark_prismarine, sea_lantern, glowstone, amethyst_block, moss_block, bookshelf].\n" +
  "- Verified stairs for roof_main/roof_trim: [poplar_stairs, spruce_stairs, dark_oak_stairs, white_wool_stairs, gray_concrete_stairs, deepslate_brick_stairs, polished_blackstone_brick_stairs, quartz_stairs, prismarine_brick_stairs].\n" +
  "- Verified window blocks: [glass_pane, copper_grate, iron_bars, oak_fence].\n" +
  "- Revise Previous Blueprint Context when the user asks for modifications.";

async function callGroqArchitect(message: string, sessionId: string) {
  const apiKey = (process.env.GROQ_API_KEY || "").trim();
  if (!apiKey || apiKey === "MY_GROQ_API_KEY") {
    throw new GroqArchitectError(
      "GROQ_API_KEY tanımlı değil. Lütfen Secrets / .env içerisine GROQ_API_KEY ekleyin.",
      503,
      "GROQ_API_KEY_MISSING"
    );
  }

  const groqModel = (process.env.GROQ_MODEL || "openai/gpt-oss-20b").trim() || "openai/gpt-oss-20b";
  const state = sessionContext.get(sessionId) ?? { history: [], lastBlueprint: null };
  sessionContext.set(sessionId, state);

  const messages: Array<{ role: "system" | "user" | "assistant"; content: string }> = [
    { role: "system", content: GROQ_SYSTEM_PROMPT },
  ];
  if (state.lastBlueprint) {
    messages.push({
      role: "system",
      content: `Previous Blueprint Context: ${JSON.stringify(state.lastBlueprint)}`,
    });
  }
  for (const m of state.history.slice(-10)) {
    messages.push({
      role: m.role === "user" ? "user" : "assistant",
      content: m.text,
    });
  }
  messages.push({ role: "user", content: message });

  let lastErr: unknown = null;
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const resp = await fetch("https://api.groq.com/openai/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${apiKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: groqModel,
          messages,
          response_format: { type: "json_object" },
          temperature: 0.4,
          max_completion_tokens: 4096,
        }),
      });

      if (!resp.ok) {
        const errText = await resp.text().catch(() => "");
        const shouldRetry = resp.status === 429 || resp.status >= 500;
        const err = new GroqArchitectError(
          `Groq API HTTP ${resp.status}: ${errText.slice(0, 260)}`,
          resp.status === 401 ? 401 : 502,
          "GROQ_API_ERROR"
        );
        if (!shouldRetry || attempt === 2) throw err;
        lastErr = err;
        await new Promise((r) => setTimeout(r, 500 * Math.pow(2, attempt)));
        continue;
      }

      const payload = (await resp.json()) as {
        choices?: Array<{ message?: { content?: string } }>;
      };
      const rawContent = payload.choices?.[0]?.message?.content ?? "";
      const parsed = extractJsonObject(rawContent) as {
        reply?: string;
        blueprint?: Partial<Blueprint>;
      };
      const bp = clampBlueprint(parsed.blueprint);
      if (!bp) {
        throw new GroqArchitectError("Groq geçerli bir Blueprint JSON döndürmedi.", 502, "GROQ_INVALID_JSON");
      }
      const replyText = typeof parsed.reply === "string" && parsed.reply.trim()
        ? parsed.reply.trim()
        : "Groq Sanat Yönetmeni planı hazırladı.";

      state.history.push({ role: "user", text: message }, { role: "model", text: replyText });
      if (state.history.length > 20) state.history.splice(0, state.history.length - 20);
      state.lastBlueprint = bp;

      return { reply: replyText, blueprint: bp, mode: `groq:${groqModel}` };
    } catch (err) {
      lastErr = err;
      if (err instanceof GroqArchitectError && err.statusCode === 401) throw err;
      if (attempt < 2) {
        await new Promise((r) => setTimeout(r, 500 * Math.pow(2, attempt)));
      }
    }
  }

  if (lastErr instanceof GroqArchitectError) throw lastErr;
  throw new GroqArchitectError(
    `Groq (${groqModel}) bağlantı hatası: ${lastErr instanceof Error ? lastErr.message : String(lastErr)}`,
    502,
    "GROQ_FAILED"
  );
}

async function startServer(): Promise<void> {
  engine.startBackground();

  const app = express();
  app.use(express.json({ limit: "2mb" }));

  app.get("/api/health", (_req, res) => {
    res.json({ status: "ok", data_version: Number(process.env.MC_DATA_VERSION || 5023) });
  });

  app.get("/api/download-project-zip", (_req, res) => {
    const zipPath = path.join(__dirname, "schem-architect.zip");
    if (!fs.existsSync(zipPath)) {
      res.status(404).json({ error: "NOT_FOUND", detail: "schem-architect.zip not found." });
      return;
    }
    res.download(zipPath, "schem-architect.zip");
  });

  app.post("/api/chat", async (req, res) => {
    const message = String(req.body?.message ?? "").trim();
    const sessionId = String(req.body?.session_id ?? "default");
    if (!message) {
      res.status(422).json({ error: "VALIDATION_ERROR", detail: "Message is required." });
      return;
    }
    try {
      const groqRes = await callGroqArchitect(message, sessionId);
      res.json(groqRes);
    } catch (err) {
      if (err instanceof GroqArchitectError) {
        res.status(err.statusCode).json({ error: err.code, detail: err.message });
        return;
      }
      res.status(502).json({
        error: "GROQ_ERROR",
        detail: err instanceof Error ? err.message : "Groq isteği başarısız oldu.",
      });
    }
  });

  app.post("/api/generate", (req, res) => {
    const bp = clampBlueprint(req.body?.blueprint);
    if (!bp) {
      res.status(422).json({ error: "VALIDATION_ERROR", detail: "Valid blueprint required." });
      return;
    }
    try {
      res.json(engine.generateBuild(bp));
    } catch (err) {
      res.status(422).json({ error: "WFC_ERROR", detail: err instanceof Error ? err.message : "Failed" });
    }
  });

  app.get("/api/build/:buildId/view", (req, res) => {
    const view = engine.getBuildView(req.params.buildId);
    if (!view) {
      res.status(404).json({ error: "NOT_FOUND", detail: "Build not found." });
      return;
    }
    res.json(view);
  });

  app.get("/api/build/:buildId/schem", (req, res) => {
    const ver = Number(req.query.v) === 3 ? 3 : 2;
    const buf = engine.exportSchem(req.params.buildId, ver);
    if (!buf) {
      res.status(404).json({ error: "NOT_FOUND", detail: "Build not found." });
      return;
    }
    res.setHeader("Content-Type", "application/octet-stream");
    res.setHeader("Content-Disposition", `attachment; filename="schem_${req.params.buildId}_v${ver}.schem"`);
    res.send(buf);
  });

  app.post("/api/feedback", (req, res) => {
    const buildId = String(req.body?.build_id ?? "");
    const vote = Number(req.body?.vote);
    if (vote !== 50 && vote !== -50) {
      res.status(422).json({ error: "VALIDATION_ERROR", detail: "Vote must be 50 or -50." });
      return;
    }
    try {
      const updated = engine.applyFeedback(buildId, vote);
      res.json({ status: "ok", build_id: buildId, vote, updated_steps: updated });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "";
      if (msg === "DUPLICATE_VOTE") {
        res.status(409).json({ error: "DUPLICATE_VOTE", detail: "Already voted for this build." });
      } else {
        res.status(404).json({ error: "NOT_FOUND", detail: "Unknown build_id." });
      }
    }
  });

  app.get("/api/training-status", (_req, res) => {
    res.json(engine.getMetrics());
  });

  app.get("/api/training-stream", (req, res) => {
    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache");
    res.setHeader("Connection", "keep-alive");
    res.flushHeaders();

    const send = () => {
      res.write(`data: ${JSON.stringify(engine.getMetrics())}\n\n`);
    };
    send();
    const id = setInterval(send, 1000);
    req.on("close", () => {
      clearInterval(id);
      res.end();
    });
  });

  app.post("/api/training/pause", (_req, res) => {
    engine.pause();
    res.json(engine.getMetrics());
  });

  app.post("/api/training/resume", (_req, res) => {
    engine.resume();
    res.json(engine.getMetrics());
  });

  app.get("/api/qtable/download", (_req, res) => {
    const npz = engine.exportQTableNpz();
    res.setHeader("Content-Type", "application/octet-stream");
    res.setHeader("Content-Disposition", 'attachment; filename="q_table.npz"');
    res.send(npz);
  });

  app.get("/api/training-stats/download", (_req, res) => {
    const stats = engine.getMetrics();
    res.setHeader("Content-Type", "application/json; charset=utf-8");
    res.setHeader("Content-Disposition", 'attachment; filename="training_stats.json"');
    res.send(JSON.stringify(stats, null, 2));
  });

  if (process.env.NODE_ENV !== "production") {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(__dirname, "dist");
    app.use(express.static(distDir));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  }

  const server = app.listen(PORT, "0.0.0.0", () => {
    console.log(`Schem Architect listening on http://0.0.0.0:${PORT}`);
  });

  const shutdown = () => {
    engine.stopBackground();
    server.close();
    process.exit(0);
  };
  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);
}

startServer().catch((err) => {
  console.error("Server failed to start:", err);
  process.exit(1);
});
