"""End-to-end API tests for chat, generation, .schem download, RLHF feedback, and training controls."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import create_app
from backend.schematics_exporter import read_schem


def test_full_api_workflow(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    app = create_app(data_dir=tmp_path, start_trainer=False)
    with TestClient(app) as client:
        # Health
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        # Without GROQ_API_KEY, /api/chat returns 503 (no local parser fallback)
        no_key = client.post("/api/chat", json={"message": "3 katlı kavak köşkü, 1 kuleli"})
        assert no_key.status_code == 503

        # With mocked Groq openai/gpt-oss-20b response
        async def _fake_groq_chat(message: str, session_id: str = "default"):
            return {
                "reply": "Buz tapınağı planı hazırlandı.",
                "blueprint": {
                    "grid_size": [4, 3, 4],
                    "theme": "ice_temple",
                    "concept": "Buz Tapınağı",
                    "tower_count": 1,
                    "garden_density": 0.3,
                    "roof_style": "spire",
                },
                "mode": "groq:openai/gpt-oss-20b",
            }

        monkeypatch.setattr(app.state.architect, "chat", _fake_groq_chat)
        chat_res = client.post("/api/chat", json={"message": "3 katlı buz tapınağı, 1 kuleli"})
        assert chat_res.status_code == 200
        chat_data = chat_res.json()
        assert chat_data["mode"] == "groq:openai/gpt-oss-20b"
        assert chat_data["blueprint"] is not None
        bp = chat_data["blueprint"]
        assert bp["grid_size"][1] == 3

        # Generate structure
        gen_res = client.post("/api/generate", json={"blueprint": bp})
        assert gen_res.status_code == 200
        gen_data = gen_res.json()
        build_id = gen_data["build_id"]
        assert gen_data["palette"][0] == "minecraft:air"
        assert len(gen_data["blocks"]) > 0

        # Download .schem v2 and v3 and verify round-trip
        dl_v2 = client.get(f"/api/build/{build_id}/schem?v=2")
        assert dl_v2.status_code == 200
        parsed_v2 = read_schem(dl_v2.content)
        assert parsed_v2["version"] == 2
        assert parsed_v2["palette"]["minecraft:air"] == 0

        dl_v3 = client.get(f"/api/build/{build_id}/schem?v=3")
        assert dl_v3.status_code == 200
        parsed_v3 = read_schem(dl_v3.content)
        assert parsed_v3["version"] == 3

        # RLHF Feedback (once OK, duplicate 409, unknown 404)
        fb1 = client.post("/api/feedback", json={"build_id": build_id, "vote": 50})
        assert fb1.status_code == 200
        fb_dup = client.post("/api/feedback", json={"build_id": build_id, "vote": -50})
        assert fb_dup.status_code == 409
        fb_miss = client.post("/api/feedback", json={"build_id": "nonexistent99", "vote": 50})
        assert fb_miss.status_code == 404

        # Training pause / resume / status
        p_res = client.post("/api/training/pause")
        assert p_res.status_code == 200
        assert p_res.json()["status"] == "paused"
        r_res = client.post("/api/training/resume")
        assert r_res.status_code == 200
        assert r_res.json()["status"] == "running"
        st_res = client.get("/api/training-status")
        assert st_res.status_code == 200
        assert "episode" in st_res.json()
