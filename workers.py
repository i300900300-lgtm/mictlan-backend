"""
MICTLÁN STUDIO — Worker Manager + Workflow Library
"""

import os, json, httpx
from pathlib import Path


# ─── WORKER MANAGER ─────────────────────────────
class WorkerManager:
    """Gestiona las URLs de los workers de Colab"""

    DEFAULT_WORKERS = {
        "visual":  "",   # Colab cuenta #1 — Kolors + ComfyUI
        "video":   "",   # Colab cuenta #2 — WAN 2.2
        "audio":   "",   # Colab cuenta #3 — ACE-Step + RVC
        "montaje": "",   # Colab cuenta #4 — FFmpeg
    }

    def __init__(self):
        self.workers = self._load()

    def _load(self) -> dict:
        cfg_file = Path("worker_config.json")
        if cfg_file.exists():
            try:
                return json.loads(cfg_file.read_text())
            except:
                pass
        return dict(self.DEFAULT_WORKERS)

    def _save(self):
        Path("worker_config.json").write_text(json.dumps(self.workers, indent=2))

    def get_worker(self, worker_type: str) -> str | None:
        url = self.workers.get(worker_type, "")
        return url if url else None

    def set_url(self, worker_id: str, url: str):
        self.workers[worker_id] = url.strip().rstrip("/")
        self._save()

    def status(self) -> dict:
        return {k: {"url": v, "configured": bool(v)} for k, v in self.workers.items()}

    async def ping_all(self) -> dict:
        results = {}
        async with httpx.AsyncClient(timeout=5) as client:
            for wid, url in self.workers.items():
                if not url:
                    results[wid] = "offline"
                    continue
                try:
                    r = await client.get(f"{url}/api/ping")
                    results[wid] = "online" if r.status_code == 200 else "error"
                except:
                    results[wid] = "offline"
        return results


# ─── WORKFLOW LIBRARY ────────────────────────────
class WorkflowLibrary:
    """Biblioteca de workflows disponibles"""

    BUILTIN = [
        {
            "id": "wan22-mictlan",
            "name": "WAN 2.2 · Video Mictlán",
            "desc": "T2V 8s con LoRA activa, estilo oscuro",
            "type": "video", "icon": "🎬",
            "tags": ["WAN 2.2", "LoRA", "8s"],
            "badge": "active",
            "nodes": [
                {"t": "model",   "l": "WAN 2.2 14B"},
                {"t": "lora",    "l": "LoRA Activa"},
                {"t": "sampler", "l": "DPM++ 2M"},
                {"t": "output",  "l": "Video 8s"}
            ],
            "comfyui_params": {
                "model": "wan2.2_14b.safetensors",
                "steps": 30, "cfg": 7.0,
                "sampler": "dpm_2_ancestral",
                "width": 832, "height": 480,
                "video_frames": 49
            }
        },
        {
            "id": "kolors-ref",
            "name": "Kolors · Frame Reference",
            "desc": "Genera frames de referencia consistentes",
            "type": "image", "icon": "🎨",
            "tags": ["Kolors", "IP-Adapter", "HD"],
            "badge": "active",
            "nodes": [
                {"t": "model",   "l": "Kolors"},
                {"t": "lora",    "l": "LoRA Visual"},
                {"t": "sampler", "l": "Euler A"},
                {"t": "output",  "l": "Imagen HD"}
            ],
            "comfyui_params": {
                "model": "kolors.safetensors",
                "steps": 25, "cfg": 5.0,
                "sampler": "euler_ancestral",
                "width": 1024, "height": 1024
            }
        },
        {
            "id": "wan22-pixar",
            "name": "Pixar Style · WAN 2.2",
            "desc": "Animación 3D estilo Pixar con LoRA propia",
            "type": "video", "icon": "🎭",
            "tags": ["Pixar", "WAN 2.2", "3D"],
            "badge": "new",
            "nodes": [
                {"t": "model",   "l": "WAN 2.2"},
                {"t": "lora",    "l": "Pixar + LoRA"},
                {"t": "sampler", "l": "DDIM"},
                {"t": "output",  "l": "Video 6s"}
            ],
            "comfyui_params": {
                "model": "wan2.2_14b.safetensors",
                "lora2": "pixar_wan21.safetensors",
                "steps": 35, "cfg": 7.5,
                "sampler": "ddim",
                "width": 832, "height": 480,
                "video_frames": 37
            }
        },
        {
            "id": "ace-rap",
            "name": "ACE-Step · Rap Mictlán",
            "desc": "Beat generativo · RVC voz · BPM adaptativo",
            "type": "audio", "icon": "🎵",
            "tags": ["ACE-Step", "RVC", "Beat"],
            "badge": "active",
            "nodes": [
                {"t": "model",   "l": "ACE-Step v1.5"},
                {"t": "lora",    "l": "Beat LoRA"},
                {"t": "sampler", "l": "RVC"},
                {"t": "output",  "l": "Audio WAV"}
            ],
            "ace_params": {
                "model": "ace-step-v1.5",
                "duration": 120,
                "bpm": 90,
                "genre": "mexican rap, dark, aztec",
                "rvc_enabled": True
            }
        },
        {
            "id": "riflext-long",
            "name": "RIFLEx · Video Extendido",
            "desc": "Extiende clips de 6s a 20s sin reentrenar",
            "type": "video", "icon": "⏱️",
            "tags": ["RIFLEx", "WAN 2.2", "20s"],
            "badge": "new",
            "nodes": [
                {"t": "model",   "l": "WAN 2.2 + RIFLEx"},
                {"t": "lora",    "l": "LoRA Activa"},
                {"t": "sampler", "l": "Flow Match"},
                {"t": "output",  "l": "Video 20s"}
            ],
            "comfyui_params": {
                "model": "wan2.2_14b.safetensors",
                "riflext": True,
                "steps": 40, "cfg": 7.0,
                "video_frames": 121
            }
        },
    ]

    def __init__(self):
        self.custom = self._load_custom()

    def _load_custom(self) -> list:
        f = Path("custom_workflows.json")
        if f.exists():
            try: return json.loads(f.read_text())
            except: pass
        return []

    def _save_custom(self):
        Path("custom_workflows.json").write_text(json.dumps(self.custom, indent=2))

    def get_all(self) -> list:
        return self.BUILTIN + self.custom

    def get(self, wf_id: str) -> dict | None:
        for wf in self.get_all():
            if wf["id"] == wf_id:
                return wf
        return None

    def add_custom(self, wf: dict):
        self.custom = [w for w in self.custom if w["id"] != wf["id"]]
        self.custom.append(wf)
        self._save_custom()

    def delete_custom(self, wf_id: str):
        self.custom = [w for w in self.custom if w["id"] != wf_id]
        self._save_custom()
