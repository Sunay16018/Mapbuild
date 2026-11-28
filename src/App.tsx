import { useEffect, useRef, useState } from "react";
import {
  BarChart3,
  Box,
  ChevronDown,
  ChevronUp,
  Compass,
  Download,
  FileJson,
  HelpCircle,
  Pause,
  Play,
  Radio,
  Send,
  ThumbsDown,
  ThumbsUp,
  X,
} from "lucide-react";
import { SceneViewport, type DynamicPalette, type VoxelBuild } from "./components/SceneViewport";

interface Blueprint {
  grid_size: [number, number, number];
  theme: string;
  concept?: string;
  tower_count: number;
  garden_density: number;
  roof_style: "gabled" | "hipped" | "flat_battlement" | "spire";
  seed: number | null;
  description: string;
  palette?: DynamicPalette;
  zones?: string[][];
}

interface ChatMessage {
  role: "user" | "bot";
  text: string;
}

interface TrainingMetrics {
  episode: number;
  total_steps: number;
  epsilon: number;
  alpha: number;
  avg_reward_100: number;
  baseline_reward: number;
  improvement_pct: number;
  best_reward: number;
  steps_per_sec: number;
  q_coverage: number;
  non_zero_states: number;
  n_actions: number;
  feature_dim?: number;
  weight_norm?: number;
  status: "running" | "paused";
  latest_build_id?: string | null;
  latest_episode_info?: {
    episode: number | null;
    theme: string;
    concept?: string;
    roof_style: string;
    tower_count: number;
    grade: string;
    total_reward: number;
  } | null;
  recent_rewards: number[];
  recent_subscores: {
    static: number[];
    accessibility: number[];
    facade_depth: number[];
    harmony: number[];
  };
}

const QUICK_PROMPTS = [
  { label: "Buz Tapınağı", text: "3 katlı buz tapınağı yap, 2 kuleli ve sivri çatılı" },
  { label: "Volkanik Kale", text: "3 katlı volkanik kale, 4 kuleli ve düz siper çatılı" },
  { label: "Steampunk Kule", text: "4 katlı steampunk kule, bakır ve ladin detaylı" },
  { label: "Orman Köşkü", text: "3 katlı kavak orman köşkü, 2 kule ve mantarlı bahçe" },
];

function toPolyline(pts: number[], minVal: number, maxVal: number, width = 260, height = 96): string {
  if (pts.length < 2) return `0,${height / 2} ${width},${height / 2}`;
  const span = Math.max(maxVal - minVal, 1);
  return pts
    .map((v, i) => {
      const x = (i / (pts.length - 1)) * width;
      const y = height - 6 - ((v - minVal) / span) * (height - 12);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

function gradeTone(grade: string): string {
  if (grade === "S+" || grade === "S") return "border-emerald-500/60 bg-emerald-950/60 text-emerald-300";
  if (grade === "A") return "border-teal-500/60 bg-teal-950/60 text-teal-300";
  if (grade === "B") return "border-sky-500/60 bg-sky-950/60 text-sky-300";
  if (grade === "C") return "border-amber-500/60 bg-amber-950/60 text-amber-300";
  return "border-red-500/60 bg-red-950/60 text-red-300";
}

export default function App() {
  const [mobileTab, setMobileTab] = useState<"chat" | "scene" | "rl">("scene");
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      role: "bot",
      text: 'Merhaba! Sağda sürekli eğitilen RL modelinin ürettiği yapıları canlı izliyorsunuz. Özel bir yapı isterseniz buraya tarif edin (ör. "4 kuleli bakır kale" veya "mantar bahçeli kavak köşk").',
    },
  ]);
  const [chatInput, setChatInput] = useState("");
  const [chatMode, setChatMode] = useState("groq:openai/gpt-oss-20b");
  const [chatBusy, setChatBusy] = useState(false);

  const [blueprint, setBlueprint] = useState<Blueprint | null>(null);
  const [build, setBuild] = useState<VoxelBuild | null>(null);
  const [liveMode, setLiveMode] = useState(true);
  const [generating, setGenerating] = useState(false);
  const [voted, setVoted] = useState<"like" | "dislike" | null>(null);
  const [schemVersion, setSchemVersion] = useState<2 | 3>(2);
  const [yMin, setYMin] = useState(0);
  const [yMax, setYMax] = useState(19);
  const [scoreOpen, setScoreOpen] = useState(false);
  const [howItWorksOpen, setHowItWorksOpen] = useState(false);
  const [resetCameraKey, setResetCameraKey] = useState(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [metrics, setMetrics] = useState<TrainingMetrics>({
    episode: 0,
    total_steps: 0,
    epsilon: 0.65,
    alpha: 0.08,
    avg_reward_100: 0,
    baseline_reward: 0,
    improvement_pct: 0,
    best_reward: 0,
    steps_per_sec: 0,
    q_coverage: 0,
    non_zero_states: 0,
    n_actions: 0,
    feature_dim: 18,
    weight_norm: 0,
    status: "running",
    latest_build_id: null,
    latest_episode_info: null,
    recent_rewards: [],
    recent_subscores: { static: [], accessibility: [], facade_depth: [], harmony: [] },
  });
  const [connMode, setConnMode] = useState("SSE bağlanıyor");

  const sessionIdRef = useRef("web_" + Math.random().toString(36).slice(2, 10));
  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const lastFetchedLiveIdRef = useRef<string | null>(null);
  const lastLiveFetchAtRef = useRef(0);
  const liveFetchBusyRef = useRef(false);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  async function fetchBuildView(buildId: string) {
    if (liveFetchBusyRef.current) return;
    liveFetchBusyRef.current = true;
    try {
      const res = await fetch(`/api/build/${buildId}/view`);
      if (!res.ok) return;
      const data: VoxelBuild = await res.json();
      setBuild(data);
      setVoted(null);
      setYMin(0);
      setYMax(Math.max(0, data.size[1] - 1));
    } catch {
      // ignore transient fetch errors during live stream
    } finally {
      liveFetchBusyRef.current = false;
    }
  }

  async function generateBuild(bp: Blueprint) {
    setLiveMode(false);
    setGenerating(true);
    setErrorMsg(null);
    setVoted(null);
    try {
      const res = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ blueprint: { ...bp, seed: null } }),
      });
      const data: VoxelBuild = await res.json();
      if (!res.ok) throw new Error((data as unknown as { detail?: string }).detail || "Üretim hatası");
      setBuild(data);
      setYMin(0);
      setYMax(Math.max(0, data.size[1] - 1));
      setResetCameraKey((k) => k + 1);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Üretim hatası");
    } finally {
      setGenerating(false);
    }
  }

  // Initial load: immediately fetch whatever the live RL engine just built
  useEffect(() => {
    fetchBuildView("latest");
  }, []);

  // Stream live training metrics via SSE (with polling fallback)
  useEffect(() => {
    let pollTimer: number | null = null;
    let reconnectTimer: number | null = null;
    let es: EventSource | null = null;
    let closed = false;

    const startPolling = () => {
      if (pollTimer !== null) return;
      setConnMode("Polling (2sn)");
      pollTimer = window.setInterval(async () => {
        try {
          const r = await fetch("/api/training-status");
          if (r.ok) setMetrics(await r.json());
        } catch {
          // ignore
        }
      }, 2000);
    };

    const connect = () => {
      if (closed) return;
      es = new EventSource("/api/training-stream");
      es.onopen = () => {
        setConnMode("Canlı SSE");
        if (pollTimer !== null) {
          clearInterval(pollTimer);
          pollTimer = null;
        }
      };
      es.onmessage = (ev) => {
        try {
          setMetrics(JSON.parse(ev.data));
        } catch {
          // ignore
        }
      };
      es.onerror = () => {
        es?.close();
        startPolling();
        reconnectTimer = window.setTimeout(connect, 10000);
      };
    };

    connect();
    return () => {
      closed = true;
      es?.close();
      if (pollTimer !== null) clearInterval(pollTimer);
      if (reconnectTimer !== null) clearTimeout(reconnectTimer);
    };
  }, []);

  // Whenever liveMode is ON and a new RL episode finishes, update the 3D viewport (throttled ~1.4s so each build is readable)
  useEffect(() => {
    if (!liveMode || !metrics.latest_build_id) return;
    if (metrics.latest_build_id === lastFetchedLiveIdRef.current) return;
    const now = Date.now();
    if (now - lastLiveFetchAtRef.current < 1400 && build !== null) return;
    lastFetchedLiveIdRef.current = metrics.latest_build_id;
    lastLiveFetchAtRef.current = now;
    fetchBuildView(metrics.latest_build_id);
  }, [liveMode, metrics.latest_build_id, build]);

  async function sendMessage(text: string) {
    const trimmed = text.trim();
    if (!trimmed || chatBusy) return;
    setMessages((prev) => [...prev, { role: "user", text: trimmed }]);
    setChatInput("");
    setChatBusy(true);
    setErrorMsg(null);
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: trimmed, session_id: sessionIdRef.current }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Groq sohbet hatası");
      setChatMode(data.mode || "groq:openai/gpt-oss-20b");
      setMessages((prev) => [...prev, { role: "bot", text: data.reply }]);
      if (data.blueprint) {
        const nextBp: Blueprint = { ...data.blueprint, seed: null };
        setBlueprint(nextBp);
        await generateBuild(nextBp);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Groq sohbet hatası";
      setErrorMsg(msg);
      setMessages((prev) => [...prev, { role: "bot", text: `Hata: ${msg}` }]);
    } finally {
      setChatBusy(false);
    }
  }

  async function submitVote(vote: 50 | -50) {
    if (!build || voted) return;
    try {
      const res = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ build_id: build.build_id, vote }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Oy kaydedilemedi");
      setVoted(vote > 0 ? "like" : "dislike");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Oy hatası");
    }
  }

  async function toggleTraining(action: "pause" | "resume") {
    try {
      const res = await fetch(`/api/training/${action}`, { method: "POST" });
      if (res.ok) setMetrics(await res.json());
    } catch {
      setErrorMsg("Eğitim durumu güncellenemedi");
    }
  }

  const rewardMin = Math.min(...metrics.recent_rewards, 0);
  const rewardMax = Math.max(...metrics.recent_rewards, 100);
  const rewardLine = toPolyline(metrics.recent_rewards, rewardMin, rewardMax, 260, 96);
  const staticLine = toPolyline(metrics.recent_subscores?.static ?? [], 0, 25, 260, 96);
  const accessLine = toPolyline(metrics.recent_subscores?.accessibility ?? [], 0, 20, 260, 96);
  const depthLine = toPolyline(metrics.recent_subscores?.facade_depth ?? [], 0, 20, 260, 96);
  const harmonyLine = toPolyline(metrics.recent_subscores?.harmony ?? [], 0, 15, 260, 96);

  const maxY = build ? Math.max(0, build.size[1] - 1) : 14;
  const activeReport = build ? (build.score_report ?? build.metrics) : null;

  const scoreDimensions = activeReport
    ? [
        { label: "Yapısal Statik & Yerçekimi", val: activeReport.subscores.structural_static, max: 25, bar: "bg-sky-400" },
        { label: "İç Mekan Erişilebilirliği", val: activeReport.subscores.interior_accessibility, max: 20, bar: "bg-amber-400" },
        { label: "Cephe Derinliği & Silüet", val: activeReport.subscores.facade_depth_silhouette, max: 20, bar: "bg-violet-400" },
        { label: "Blok Gradyanı & Harmoni", val: activeReport.subscores.gradient_harmony, max: 15, bar: "bg-emerald-400" },
        { label: "Simetri & Oran Dengesi", val: activeReport.subscores.symmetry_proportion, max: 10, bar: "bg-teal-400" },
        { label: "Blueprint Hedef Uyumu", val: activeReport.subscores.blueprint_adherence, max: 10, bar: "bg-cyan-400" },
      ]
    : [];

  return (
    <div className="flex flex-col h-screen bg-[#0b0f17] text-slate-200 overflow-hidden">
      <header className="h-13 shrink-0 px-4 border-b border-slate-800 bg-[#111827] flex items-center justify-between gap-4">
        <a href="/" className="text-base font-semibold tracking-tight text-white whitespace-nowrap shrink-0">
          Schem Architect
        </a>
        <div className="hidden md:flex items-center gap-3 text-xs text-slate-400">
          <span>Minecraft Java 26.3</span>
          <span aria-hidden="true">·</span>
          <span>DataVersion 5023</span>
          <span aria-hidden="true">·</span>
          <span>Sponge Schematic v2 / v3</span>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => setHowItWorksOpen((v) => !v)}
            className="px-2.5 py-1.5 text-xs font-medium rounded-md border border-slate-700 bg-slate-800/80 hover:border-sky-400 text-slate-200 flex items-center gap-1.5 whitespace-nowrap transition-colors"
          >
            <HelpCircle className="w-3.5 h-3.5 text-sky-400" />
            Nasıl Çalışır?
          </button>
          <a
            href="/api/download-project-zip"
            className="px-3 py-1.5 text-xs font-medium rounded-md border border-slate-700 bg-slate-800/80 hover:border-emerald-500 text-slate-200 whitespace-nowrap transition-colors"
          >
            Proje ZIP İndir
          </a>
        </div>
      </header>

      <div className="flex lg:hidden border-b border-slate-800 bg-[#111827]">
        {(
          [
            ["chat", "Mimar Sohbet"],
            ["scene", "3D Sahne"],
            ["rl", "RL Eğitim"],
          ] as const
        ).map(([key, label]) => (
          <button
            key={key}
            type="button"
            onClick={() => setMobileTab(key)}
            className={`flex-1 py-2.5 text-xs font-medium border-b-2 transition-colors ${
              mobileTab === key
                ? "border-emerald-400 text-emerald-300"
                : "border-transparent text-slate-400"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      <main className="flex-1 grid grid-cols-1 lg:grid-cols-[320px_1fr_310px] min-h-0">
        <section
          className={`${
            mobileTab === "chat" ? "flex" : "hidden lg:flex"
          } flex-col min-h-0 border-r border-slate-800 bg-[#111827]`}
        >
          <div className="px-3.5 py-2.5 border-b border-slate-800 flex items-center justify-between text-xs text-slate-400">
            <span className="font-semibold text-slate-300">Mimar Chatbot</span>
            <span className="font-mono text-emerald-400">{chatMode}</span>
          </div>

          <div className="flex-1 overflow-y-auto p-3 space-y-2.5">
            {messages.map((m, idx) => (
              <div
                key={idx}
                className={`px-3 py-2 rounded-lg text-sm leading-relaxed max-w-[92%] ${
                  m.role === "user"
                    ? "ml-auto bg-slate-800 border border-slate-700 text-slate-100"
                    : "mr-auto bg-[#161f30] border border-slate-800 text-slate-200"
                }`}
              >
                {m.text}
              </div>
            ))}
            <div ref={chatEndRef} />
          </div>

          <div className="px-3 pb-2 flex flex-wrap gap-1.5">
            {QUICK_PROMPTS.map((q) => (
              <button
                key={q.label}
                type="button"
                onClick={() => sendMessage(q.text)}
                className="px-2.5 py-1 text-xs rounded border border-slate-700 bg-[#161f30] text-slate-300 hover:border-emerald-500 transition-colors"
              >
                {q.label}
              </button>
            ))}
          </div>

          {blueprint && (
            <div className="mx-3 mb-2.5 p-3 rounded-lg bg-[#0d1422] border border-emerald-500/30 text-xs space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-emerald-300">Seçili Plan (Blueprint)</span>
                <button
                  type="button"
                  disabled={generating}
                  onClick={() => generateBuild(blueprint)}
                  className="px-3 py-1.5 rounded-md bg-emerald-500 hover:bg-emerald-400 disabled:opacity-50 text-slate-950 font-semibold flex items-center gap-1.5 whitespace-nowrap"
                >
                  <Box className="w-3.5 h-3.5" />
                  {generating ? "Üretiliyor..." : "Yeni Varyasyon"}
                </button>
              </div>
              <div className="grid grid-cols-2 gap-1.5 text-slate-400 tabular-nums">
                <span>
                  Boyut: <strong className="text-slate-200">{blueprint.grid_size.join("×")}</strong>
                </span>
                <span className="truncate" title={blueprint.concept || blueprint.theme}>
                  Konsept: <strong className="text-slate-200">{blueprint.concept || blueprint.theme}</strong>
                </span>
                <span>
                  Kule: <strong className="text-slate-200">{blueprint.tower_count}</strong>
                </span>
                <span>
                  Çatı: <strong className="text-slate-200">{blueprint.roof_style}</strong>
                </span>
                <span>
                  Bahçe: <strong className="text-slate-200">{Math.round(blueprint.garden_density * 100)}%</strong>
                </span>
                {blueprint.palette && (
                  <span className="truncate" title={blueprint.palette.wall_main}>
                    Duvar: <strong className="text-emerald-300">{blueprint.palette.wall_main.replace("minecraft:", "")}</strong>
                  </span>
                )}
              </div>
            </div>
          )}

          <form
            onSubmit={(e) => {
              e.preventDefault();
              sendMessage(chatInput);
            }}
            className="p-3 border-t border-slate-800 flex gap-2"
          >
            <input
              type="text"
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              placeholder="Yapıyı tarif edin (otomatik inşa eder)..."
              disabled={chatBusy}
              className="flex-1 px-3 py-2 text-sm rounded-md bg-[#161f30] border border-slate-700 text-slate-100 focus:border-emerald-400 outline-none"
            />
            <button
              type="submit"
              disabled={chatBusy || !chatInput.trim()}
              className="px-3 py-2 rounded-md bg-emerald-500 hover:bg-emerald-400 disabled:opacity-50 text-slate-950 font-semibold"
              aria-label="Gönder"
            >
              <Send className="w-4 h-4" />
            </button>
          </form>
        </section>

        <section
          className={`${
            mobileTab === "scene" ? "flex" : "hidden lg:flex"
          } flex-col min-h-0 bg-[#070b12] relative`}
        >
          <div className="flex-1 relative min-h-0">
            <SceneViewport build={build} yMin={yMin} yMax={yMax} resetCameraKey={resetCameraKey} />

            <div className="absolute top-3 left-3 right-3 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
              <div className="flex flex-wrap items-center gap-2 pointer-events-auto">
                <div className="px-3 py-1.5 rounded-md bg-[#111827] border border-slate-800 text-xs text-slate-300 tabular-nums">
                  {generating
                    ? "WFC + Linear RL + Usta Detailer inşa ediyor..."
                    : build && activeReport
                      ? build.episode
                        ? `Canlı RL Episode #${build.episode} · ${build.blueprint?.concept || build.blueprint?.theme || ""} · ${build.blueprint?.roof_style ?? ""} · ${build.block_count} blok · Skor ${activeReport.total_score}/100`
                        : `Özel Yapı #${build.build_id} · ${build.blueprint?.concept || build.blueprint?.theme || ""} · ${build.size.join("×")} · ${build.block_count} blok · Skor ${activeReport.total_score}/100`
                      : "RL modelinin ilk üretimi bekleniyor..."}
                </div>
                {build && activeReport && (
                  <button
                    type="button"
                    onClick={() => setScoreOpen((s) => !s)}
                    className={`px-2.5 py-1.5 rounded-md border text-xs font-semibold flex items-center gap-1.5 tabular-nums transition-colors ${gradeTone(
                      activeReport.grade
                    )}`}
                  >
                    <BarChart3 className="w-3.5 h-3.5" />
                    <span>Sınıf {activeReport.grade}</span>
                    {scoreOpen ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                  </button>
                )}
              </div>

              <div className="flex items-center gap-2 pointer-events-auto">
                <button
                  type="button"
                  onClick={() => {
                    const next = !liveMode;
                    setLiveMode(next);
                    if (next) {
                      lastFetchedLiveIdRef.current = null;
                      fetchBuildView("latest");
                    }
                  }}
                  className={`px-2.5 py-1.5 rounded-md border text-xs font-medium flex items-center gap-1.5 transition-colors ${
                    liveMode
                      ? "border-emerald-500/60 bg-emerald-950/70 text-emerald-300"
                      : "border-slate-700 bg-[#111827] text-slate-300 hover:border-emerald-400"
                  }`}
                >
                  <Radio className="w-3.5 h-3.5" />
                  <span>{liveMode ? "Canlı Model Akışı: Açık" : "Canlı Akışa Dön"}</span>
                </button>
                <button
                  type="button"
                  onClick={() => setResetCameraKey((k) => k + 1)}
                  className="px-2.5 py-1.5 rounded-md border border-slate-700 bg-[#111827] hover:border-slate-500 text-xs text-slate-300 flex items-center gap-1"
                  title="Kamerayı Ortala"
                >
                  <Compass className="w-3.5 h-3.5" />
                  <span>Odakla</span>
                </button>
              </div>
            </div>

            {errorMsg && (
              <div className="absolute top-14 right-3 max-w-xs px-3 py-2 rounded-md bg-red-950 border border-red-500 text-xs text-red-200 z-20">
                {errorMsg}
              </div>
            )}

            {howItWorksOpen && (
              <div className="absolute top-14 right-3 w-[min(420px,calc(100%-24px))] p-4 rounded-lg bg-[#111827] border border-sky-500/50 shadow-2xl text-xs space-y-2.5 z-30">
                <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                  <span className="font-semibold text-sky-300">Sistem Mimarisi Nasıl Çalışır?</span>
                  <button
                    type="button"
                    onClick={() => setHowItWorksOpen(false)}
                    className="text-slate-400 hover:text-white"
                    aria-label="Kapat"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
                <div className="space-y-2 text-slate-300 leading-relaxed">
                  <div>
                    <strong className="text-white">1. Dinamik Sanat Yönetmeni (Groq · openai/gpt-oss-20b):</strong> İstediğiniz her konsepti (ör. buz tapınağı, volkanik kale, steampunk kule) 7 slotlu <code className="text-emerald-300">DynamicPalette</code> ve 2D bölge haritasına (<code className="text-emerald-300">zones</code>) çevirir.
                  </div>
                  <div>
                    <strong className="text-white">2. Slot Tabanlı WFC + Usta Detailer:</strong> Soyut modüller ($FOUNDATION, $WALL_MAIN, $ROOF_MAIN vb.) komşu soket kurallarıyla dizilir; ardından 3D gradyan aşınması, 1 blok çatı saçağı ve pencere altı tuzak kapıları uygulanır.
                  </div>
                  <div>
                    <strong className="text-white">3. 18D Linear Value RL + Saf Matematiksel BuildScorer (0–100):</strong> Sıfır LLM çağrısıyla 6 boyutta (3D zemin BFS, kapı-oda yürüme BFS, cephe kutusuzluk &amp; saçak, Shannon entropisi + dikey ağırlık gradyanı, ayna simetrisi ve plan uyumu) puanlanır ve UCB + ε-greedy ile sürekli öğrenir.
                  </div>
                  <div>
                    <strong className="text-white">4. Gerçek 26.3 Doku &amp; .schem:</strong> Minecraft 26.3 client.jar blok dokularıyla canlı 3D önizler; oy (+50/−50) ile ağırlık vektörünü eğitebilir veya WorldEdit <code className="text-emerald-300">.schem</code> olarak indirebilirsiniz.
                  </div>
                </div>
              </div>
            )}

            {scoreOpen && build && activeReport && (
              <div className="absolute top-14 left-3 w-[min(440px,calc(100%-24px))] max-h-[calc(100%-68px)] overflow-y-auto p-3.5 rounded-lg bg-[#111827] border border-slate-700 shadow-2xl text-xs space-y-3 z-20">
                <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                  <div>
                    <div className="font-semibold text-slate-100">Saf Matematiksel Mimari Skor Analizi</div>
                    <div className="text-[11px] text-slate-400">
                      6 boyutlu topoloji, BFS erişim, Shannon entropisi ve simetri motoru
                    </div>
                  </div>
                  <div className={`px-2.5 py-1 rounded border font-bold text-sm tabular-nums ${gradeTone(activeReport.grade)}`}>
                    {activeReport.grade} · {activeReport.total_score}/100
                  </div>
                </div>

                <div className="space-y-2 tabular-nums">
                  {scoreDimensions.map((dim) => {
                    const pct = Math.max(0, Math.min(100, (dim.val / dim.max) * 100));
                    return (
                      <div key={dim.label} className="space-y-1">
                        <div className="flex justify-between text-[11px]">
                          <span className="text-slate-300">{dim.label}</span>
                          <span className="text-slate-200 font-medium">
                            {dim.val.toFixed(1)} / {dim.max}
                          </span>
                        </div>
                        <div className="h-1.5 rounded-sm bg-slate-800 overflow-hidden">
                          <div className={`h-full ${dim.bar}`} style={{ width: `${pct}%` }} />
                        </div>
                      </div>
                    );
                  })}
                </div>

                <div className="grid grid-cols-5 gap-1.5 pt-1 border-t border-slate-800 tabular-nums text-[11px]">
                  <div className="p-1.5 rounded bg-[#161f30] border border-slate-800">
                    <div className="text-slate-400">Zemin</div>
                    <div className="font-semibold text-slate-100">
                      {Math.round(activeReport.stats.grounded_ratio * 100)}%
                    </div>
                  </div>
                  <div className="p-1.5 rounded bg-[#161f30] border border-slate-800">
                    <div className="text-slate-400">Erişim</div>
                    <div className="font-semibold text-amber-300">
                      {Math.round(activeReport.stats.reachable_ratio * 100)}%
                    </div>
                  </div>
                  <div className="p-1.5 rounded bg-[#161f30] border border-slate-800">
                    <div className="text-slate-400">Simetri</div>
                    <div className="font-semibold text-teal-300">
                      {Math.round(activeReport.stats.mirror_symmetry * 100)}%
                    </div>
                  </div>
                  <div className="p-1.5 rounded bg-[#161f30] border border-slate-800">
                    <div className="text-slate-400">Entropi</div>
                    <div className="font-semibold text-emerald-300">
                      {activeReport.stats.wall_entropy.toFixed(2)}
                    </div>
                  </div>
                  <div className="p-1.5 rounded bg-[#161f30] border border-slate-800">
                    <div className="text-slate-400">Saçak</div>
                    <div className="font-semibold text-violet-300">
                      {activeReport.stats.eave_overhang_blocks}
                    </div>
                  </div>
                </div>

                {build.blueprint?.palette && (
                  <div className="grid grid-cols-2 gap-1 pt-1 border-t border-slate-800 text-[10px] text-slate-400">
                    <span className="truncate">Temel: <strong className="text-slate-200">{build.blueprint.palette.foundation.replace("minecraft:", "")}</strong></span>
                    <span className="truncate">Duvar: <strong className="text-slate-200">{build.blueprint.palette.wall_main.replace("minecraft:", "")}</strong></span>
                    <span className="truncate">Çatı: <strong className="text-slate-200">{build.blueprint.palette.roof_main.replace("minecraft:", "")}</strong></span>
                    <span className="truncate">Vurgu: <strong className="text-slate-200">{build.blueprint.palette.accent.replace("minecraft:", "")}</strong></span>
                  </div>
                )}

                <div className="space-y-1 pt-1 border-t border-slate-800">
                  <div className="text-[11px] font-semibold text-slate-300">Mimari Kusur ve Teşhisler</div>
                  {activeReport.defects.map((d, idx) => (
                    <div key={idx} className="text-[11px] text-slate-300 leading-snug">
                      • {d}
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className="px-4 py-2.5 border-t border-slate-800 bg-[#111827] flex flex-wrap items-center justify-between gap-3 text-xs">
            <div className="flex items-center gap-4 flex-wrap tabular-nums text-slate-400">
              <label className="flex items-center gap-2">
                <span>Y Min</span>
                <input
                  type="range"
                  min={0}
                  max={maxY}
                  value={yMin}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    setYMin(v);
                    if (v > yMax) setYMax(v);
                  }}
                  className="w-24 accent-emerald-400"
                />
                <span className="w-5 text-slate-200">{yMin}</span>
              </label>
              <label className="flex items-center gap-2">
                <span>Y Max</span>
                <input
                  type="range"
                  min={0}
                  max={maxY}
                  value={yMax}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    setYMax(v);
                    if (v < yMin) setYMin(v);
                  }}
                  className="w-24 accent-emerald-400"
                />
                <span className="w-5 text-slate-200">{yMax}</span>
              </label>
            </div>

            <div className="flex items-center gap-2 flex-wrap">
              <button
                type="button"
                disabled={!build || voted !== null}
                onClick={() => submitVote(50)}
                className="px-3 py-1.5 rounded-md border border-slate-700 bg-[#161f30] hover:border-emerald-400 disabled:opacity-45 flex items-center gap-1.5 whitespace-nowrap"
              >
                <ThumbsUp className="w-3.5 h-3.5 text-emerald-400" />
                {voted === "like" ? "Oy Verildi (+50)" : "Beğendim +50"}
              </button>
              <button
                type="button"
                disabled={!build || voted !== null}
                onClick={() => submitVote(-50)}
                className="px-3 py-1.5 rounded-md border border-red-900/60 bg-red-950/40 hover:border-red-500 disabled:opacity-45 text-red-200 flex items-center gap-1.5 whitespace-nowrap"
              >
                <ThumbsDown className="w-3.5 h-3.5 text-red-400" />
                {voted === "dislike" ? "Oy Verildi (-50)" : "Hatalı −50"}
              </button>

              <select
                value={schemVersion}
                onChange={(e) => setSchemVersion(Number(e.target.value) as 2 | 3)}
                className="px-2.5 py-1.5 rounded-md border border-slate-700 bg-[#161f30] text-slate-200"
              >
                <option value={2}>Sponge v2</option>
                <option value={3}>Sponge v3</option>
              </select>

              <a
                href={build ? `/api/build/${build.build_id}/schem?v=${schemVersion}` : "#"}
                className={`px-3 py-1.5 rounded-md bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold flex items-center gap-1.5 whitespace-nowrap ${
                  !build ? "pointer-events-none opacity-45" : ""
                }`}
              >
                <Download className="w-3.5 h-3.5" />
                .schem İndir
              </a>
            </div>
          </div>
        </section>

        <section
          className={`${
            mobileTab === "rl" ? "flex" : "hidden lg:flex"
          } flex-col min-h-0 border-l border-slate-800 bg-[#111827]`}
        >
          <div className="px-3.5 py-2.5 border-b border-slate-800 flex items-center justify-between text-xs">
            <span className="font-semibold text-slate-300">Sürekli RL Eğitimi</span>
            <span className={metrics.status === "running" ? "text-emerald-400" : "text-amber-400"}>
              {metrics.status === "running" ? "Sürekli Eğitiliyor" : "Duraklatıldı"}
            </span>
          </div>

          <div className="p-3 space-y-2.5 overflow-y-auto">
            <div className="grid grid-cols-2 gap-2 tabular-nums">
              <div className="p-2 rounded-lg bg-[#161f30] border border-slate-800">
                <div className="text-[11px] text-slate-400">Episode</div>
                <div className="text-base font-semibold text-white">{metrics.episode}</div>
              </div>
              <div className="p-2 rounded-lg bg-[#161f30] border border-slate-800">
                <div className="text-[11px] text-slate-400">Gelişim (Baz: {metrics.baseline_reward.toFixed(1)})</div>
                <div
                  className={`text-base font-semibold ${
                    metrics.improvement_pct >= 0 ? "text-emerald-400" : "text-amber-400"
                  }`}
                >
                  {metrics.improvement_pct >= 0 ? "+" : ""}
                  {metrics.improvement_pct.toFixed(1)}%
                </div>
              </div>
              <div className="p-2 rounded-lg bg-[#161f30] border border-slate-800">
                <div className="text-[11px] text-slate-400">Ort. Ödül (100)</div>
                <div className="text-base font-semibold text-white">{metrics.avg_reward_100.toFixed(1)}</div>
              </div>
              <div className="p-2 rounded-lg bg-[#161f30] border border-slate-800">
                <div className="text-[11px] text-slate-400">En İyi Skor</div>
                <div className="text-base font-semibold text-white">{metrics.best_reward.toFixed(1)}</div>
              </div>
              <div className="p-2 rounded-lg bg-[#161f30] border border-slate-800">
                <div className="text-[11px] text-slate-400">Linear RL ({metrics.feature_dim ?? 18}D)</div>
                <div className="text-sm font-semibold text-white">
                  ||W||={metrics.weight_norm ?? 0} · {(metrics.q_coverage * 100).toFixed(0)}%
                </div>
              </div>
              <div className="p-2 rounded-lg bg-[#161f30] border border-slate-800">
                <div className="text-[11px] text-slate-400">Epsilon · Adım/sn</div>
                <div className="text-sm font-semibold text-white">
                  {metrics.epsilon.toFixed(3)} · {metrics.steps_per_sec}
                </div>
              </div>
            </div>

            <div className="p-2.5 rounded-lg bg-[#161f30] border border-slate-800 space-y-2">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-slate-300 font-medium">Öğrenme Gelişim Eğrisi</span>
                <span className="text-slate-400 tabular-nums">{metrics.total_steps.toLocaleString("tr-TR")} adım</span>
              </div>
              <svg viewBox="0 0 260 96" className="w-full h-24 block bg-[#0d1422] rounded border border-slate-800/80">
                <polyline fill="none" stroke="#38bdf8" strokeWidth="1.5" strokeOpacity="0.7" points={staticLine} />
                <polyline fill="none" stroke="#fbbf24" strokeWidth="1.5" strokeOpacity="0.7" points={accessLine} />
                <polyline fill="none" stroke="#a78bfa" strokeWidth="1.5" strokeOpacity="0.75" points={depthLine} />
                <polyline fill="none" stroke="#4ade80" strokeWidth="1.5" strokeOpacity="0.7" points={harmonyLine} />
                <polyline fill="none" stroke="#2dd4bf" strokeWidth="2.2" points={rewardLine} />
              </svg>
              <div className="grid grid-cols-2 gap-1 text-[10px] text-slate-400">
                <span className="flex items-center gap-1.5">
                  <span className="w-2.5 h-0.5 bg-[#2dd4bf] inline-block" /> Ort. Skor (0–100)
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="w-2.5 h-0.5 bg-[#38bdf8] inline-block" /> Statik &amp; Yerçekimi
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="w-2.5 h-0.5 bg-[#fbbf24] inline-block" /> İç Erişim (BFS)
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="w-2.5 h-0.5 bg-[#a78bfa] inline-block" /> Cephe &amp; Silüet
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="w-2.5 h-0.5 bg-[#4ade80] inline-block" /> Gradyan &amp; Harmoni
                </span>
              </div>
            </div>

            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => toggleTraining("pause")}
                className="flex-1 py-2 px-3 rounded-md border border-slate-700 bg-[#161f30] hover:border-amber-400 text-xs font-medium flex items-center justify-center gap-1.5"
              >
                <Pause className="w-3.5 h-3.5" />
                Duraklat
              </button>
              <button
                type="button"
                onClick={() => toggleTraining("resume")}
                className="flex-1 py-2 px-3 rounded-md border border-slate-700 bg-[#161f30] hover:border-emerald-400 text-xs font-medium flex items-center justify-center gap-1.5"
              >
                <Play className="w-3.5 h-3.5" />
                Devam Et
              </button>
            </div>

            <div className="pt-1 border-t border-slate-800 space-y-1.5">
              <div className="text-[11px] font-medium text-slate-300">Eğitilmiş Model & Gelişim Verisi</div>
              <div className="grid grid-cols-1 gap-1.5">
                <a
                  href="/api/qtable/download"
                  className="py-2 px-3 rounded-md bg-emerald-500/15 border border-emerald-500/50 hover:bg-emerald-500/25 text-emerald-300 text-xs font-medium flex items-center justify-center gap-1.5 transition-colors"
                >
                  <Download className="w-3.5 h-3.5" />
                  Linear RL Ağırlık Modeli (weights.npz)
                </a>
                <a
                  href="/api/training-stats/download"
                  className="py-1.5 px-3 rounded-md border border-slate-700 bg-[#161f30] hover:border-sky-400 text-slate-300 text-xs font-medium flex items-center justify-center gap-1.5 transition-colors"
                >
                  <FileJson className="w-3.5 h-3.5 text-sky-400" />
                  Gelişim İstatistikleri (JSON)
                </a>
              </div>
            </div>

            <div className="text-[11px] text-slate-500">Bağlantı: {connMode} · Otomatik Disk Kaydı Aktif</div>
          </div>
        </section>
      </main>
    </div>
  );
}
