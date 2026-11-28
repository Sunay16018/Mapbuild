# Schem Architect (Minecraft 26.3 "Wilderness Bound")

Doğal dil sohbeti (Groq `openai/gpt-oss-20b` Dinamik Sanat Yönetmeni), Wave Function Collapse (WFC) ve sürekli Linear RL/RLHF motoru ile Minecraft Java Edition **26.3** (`DataVersion 5023`) için WorldEdit/FAWE uyumlu `.schem` (Sponge Schematic v2 / v3) yapıları üreten web uygulaması.

## Özellikler
- **Minecraft 26.3 Blok Kataloğu**: `poplar_*`, `white_wool_stairs`, `gray_concrete_stairs`, `red_poplar_leaves[persistent=true]`, `shelf_mushroom`, `straw_bed` (çift baş/ayak tutarlılığı), `copper_grate`, `chiseled_tuff_bricks`, `lantern` ve opsiyonel `blocks.json` (`server.jar --reports`) çapraz doğrulaması.
- **Sponge Schematic v2 & v3**: Saf Python gzip + binary NBT yazıcı/okuyucu, `minecraft:air = 0` palet garantisi, `Author=Rotex`.
- **WFC + Q-Learning**: 20 adet 5×5×5 modül, rotasyon simetri elemesi (≥64 aksiyon), AC-3 yayılımı, geri izleme ve sürekli arka plan eğitimi (`q_table.npz`, `training_stats.json`, `trajectories.jsonl`).
- **Three.js 3D Önizleme**: `InstancedMesh` + anlık Y-katmanı kesit kaydırıcıları ve 6-komşu yüz gizleme.

## Kurulum

### Standart Linux / macOS / Windows (Python 3.11+)
```bash
cd schem-architect
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

### Android / Termux Kurulumu
Termux üzerinde NumPy'ı kaynak koddan derlemek yerine sistem paketini kurun:
```bash
pkg update && pkg install python python-numpy
pip install -r requirements.txt --no-deps  # veya numpy hariç saf-Python bağımlılıklar
pip install fastapi uvicorn pydantic python-dotenv httpx pytest
```

## Çalıştırma & Test
```bash
pytest tests/
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 1
```
> **Önemli:** Arka plan Q-Learning döngüsü ve bellek-içi LRU yapı önbelleği tek süreçte çalıştığı için Uvicorn her zaman `--workers 1` ile başlatılmalıdır.

Tarayıcıdan `http://localhost:8000` adresini açın.

## Minecraft 26.3 Sunucuda Yükleme (WorldEdit / FAWE)
> Sunucu gereksinimi: **Minimum Java 25** (Minecraft Java Edition 26.3 "Wilderness Bound").

1. İndirdiğiniz `.schem` dosyasını sunucudaki `plugins/WorldEdit/schematics/` (veya `plugins/FastAsyncWorldEdit/schematics/`) klasörüne kopyalayın.
2. Oyun içinde:
   ```text
   //schem load schem_<id>_v2.schem
   //paste
   ```

## Sorun Giderme
- **Groq API anahtarı (`GROQ_API_KEY`)**: Sohbet üzerinden dinamik planlama (`openai/gpt-oss-20b`) için `.env` içinde `GROQ_API_KEY` tanımlayın veya arayüzdeki **Ayarlar (API)** modalından anahtarınızı yalnızca sunucu belleğine girin.
- **26.3 `blocks.json` doğrulaması**: Gerçek 26.3 sunucu jar'ınızdan rapor üretip doğrulamak için:
  ```bash
  java -DbundlerMainClass=net.minecraft.data.Main -jar server.jar --reports
  ```
  Ardından `.env` içinde `MC_BLOCKS_REPORT=/yol/blocks.json` tanımlayın.
- **Bozuk eğitim dosyaları**: `q_table.npz` veya `training_stats.json` bozulursa başlangıçta otomatik olarak `.bak` yedeğine dönülür.
