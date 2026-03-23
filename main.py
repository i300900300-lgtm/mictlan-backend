"""
MICTLÁN STUDIO — Backend Coordinador
FastAPI + LangGraph + WebSocket
Corre en Railway (gratis) o en cualquier servidor
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
import asyncio, json, os, shutil, uuid
from pathlib import Path
from typing import Optional
import httpx

from agent import SuperAgent
from workers import WorkerManager
from workflows import WorkflowLibrary

app = FastAPI(title="Mictlán Studio API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── DIRECTORIES ───────────────────────────────
UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# ─── SINGLETONS ────────────────────────────────
agent = SuperAgent()
workers = WorkerManager()
wf_lib = WorkflowLibrary()
active_connections: list[WebSocket] = []

# ─── WEBSOCKET ─────────────────────────────────
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    active_connections.append(ws)
    await ws.send_json({"type": "connected", "message": "Mictlán Studio conectado."})
    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            await handle_ws_message(ws, msg)
    except WebSocketDisconnect:
        active_connections.remove(ws)
    except Exception as e:
        print(f"WS error: {e}")
        if ws in active_connections:
            active_connections.remove(ws)

async def handle_ws_message(ws: WebSocket, msg: dict):
    t = msg.get("type")
    data = msg.get("data", {})

    if t == "flow_answer":
        response = await agent.process_flow_answer(data)
        if response:
            await ws.send_json(response)

    elif t == "chat_message":
        response = await agent.free_chat(data.get("text", ""))
        await ws.send_json({"type": "agent_message", **response})

    elif t == "build_workflow":
        wf = await agent.build_workflow(data.get("description", ""))
        await ws.send_json({"type": "workflow_built", "data": wf})

    elif t == "generate_scene":
        scene = data.get("scene", 1)
        config = data.get("config", {})
        asyncio.create_task(generate_scene_task(ws, scene, config))

    elif t == "scene_approved":
        asyncio.create_task(on_scene_approved(ws, data))

    elif t == "scene_rejected":
        asyncio.create_task(on_scene_rejected(ws, data))

    elif t == "run_workflow":
        wf_id = data.get("id")
        asyncio.create_task(run_workflow_task(ws, wf_id))

    elif t == "start_generation":
        gen_type = data.get("type")
        asyncio.create_task(start_generation(ws, gen_type))

    elif t == "manual_run":
        asyncio.create_task(manual_run_task(ws, data))

async def broadcast(msg: dict):
    for ws in active_connections:
        try:
            await ws.send_json(msg)
        except:
            pass

# ─── GENERATION TASKS ──────────────────────────
async def generate_scene_task(ws: WebSocket, scene: int, config: dict):
    try:
        worker_url = workers.get_worker("visual")
        if not worker_url:
            await ws.send_json({"type": "notification", "level": "warn",
                "title": "⚠️ Worker Visual offline",
                "body": "Inicia el notebook visual en Colab."})
            return

        prompt = await agent.generate_scene_prompt(scene, config)
        await ws.send_json({"type": "agent_message",
            "text": f"🎬 <strong style='color:var(--gold)'>Escena {scene}</strong> — {prompt['desc']}<br><br>Generando con tu LoRA...",
            "preview": {"id": f"scene_{scene}"}})

        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(f"{worker_url}/generate/image", json={
                "prompt": prompt["positive"],
                "negative_prompt": prompt["negative"],
                "lora": config.get("loraName", ""),
                "trigger": config.get("trigger", ""),
                "seed": scene * 42
            })
            if r.status_code == 200:
                result = r.json()
                await ws.send_json({"type": "scene_preview",
                    "data": {"scene_id": f"scene_{scene}", "image_url": result["image_url"]}})
            else:
                raise Exception(f"Worker error: {r.status_code}")
    except Exception as e:
        await ws.send_json({"type": "notification", "level": "warn",
            "title": "⚠️ Error generando escena", "body": str(e)})

async def on_scene_approved(ws: WebSocket, data: dict):
    scene_id = data.get("id", "")
    await ws.send_json({"type": "notification", "level": "success",
        "title": "✅ Escena aprobada", "body": f"Pasando a video de {scene_id}"})
    # Trigger video generation for this scene
    worker_url = workers.get_worker("video")
    if worker_url:
        asyncio.create_task(generate_video_clip(ws, scene_id, worker_url))

async def generate_video_clip(ws, scene_id, worker_url):
    try:
        async with httpx.AsyncClient(timeout=300) as client:
            r = await client.post(f"{worker_url}/generate/video", json={"scene_id": scene_id})
            if r.status_code == 200:
                result = r.json()
                await broadcast({"type": "production_update",
                    "data": {"progress": result.get("progress", 0), "currentStep": result.get("step", 2)}})
    except Exception as e:
        await ws.send_json({"type": "notification", "level": "warn",
            "title": "⚠️ Error en clip de video", "body": str(e)})

async def on_scene_rejected(ws, data):
    await ws.send_json({"type": "agent_message",
        "text": "🔄 Generando escena alternativa...",
        "preview": {"id": f"scene_alt_{uuid.uuid4().hex[:6]}"}})

async def run_workflow_task(ws, wf_id):
    wf = wf_lib.get(wf_id)
    if not wf:
        await ws.send_json({"type": "notification", "level": "warn", "title": "Workflow no encontrado", "body": wf_id})
        return
    worker_type = wf.get("type", "video")
    worker_url = workers.get_worker(worker_type)
    if not worker_url:
        await ws.send_json({"type": "notification", "level": "warn",
            "title": f"Worker {worker_type} offline", "body": "Inicia el notebook correspondiente."})
        return
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post(f"{worker_url}/workflow/run", json=wf)
            await ws.send_json({"type": "notification", "level": "info",
                "title": f"⚡ Workflow {wf['name']} iniciado", "body": f"Corriendo en worker {worker_type}"})
    except Exception as e:
        await ws.send_json({"type": "notification", "level": "warn", "title": "Error", "body": str(e)})

async def start_generation(ws, gen_type):
    await ws.send_json({"type": "notification", "level": "info",
        "title": f"⚡ Producción iniciada ({gen_type})", "body": "Coordiando instancias..."})

async def manual_run_task(ws, data):
    worker_url = workers.get_worker("visual" if data.get("duration", 6) <= 1 else "video")
    if not worker_url:
        await ws.send_json({"type": "notification", "level": "warn",
            "title": "Worker offline", "body": "Inicia la instancia correspondiente."})
        return
    await ws.send_json({"type": "notification", "level": "info",
        "title": "⚡ Generación manual iniciada", "body": "Enviado al worker."})

# ─── HTTP ENDPOINTS ─────────────────────────────
@app.get("/api/ping")
async def ping():
    return {"status": "ok", "service": "mictlan-studio", "version": "1.0.0"}

@app.get("/api/workers")
async def get_workers():
    return workers.status()

@app.post("/api/workers/{worker_id}/url")
async def set_worker_url(worker_id: str, body: dict):
    workers.set_url(worker_id, body.get("url", ""))
    return {"ok": True}

@app.post("/upload")
async def upload_file(file: UploadFile = File(...), type: str = Form(...)):
    ext = Path(file.filename).suffix
    safe_name = f"{type}_{uuid.uuid4().hex[:8]}{ext}"
    dest = UPLOAD_DIR / safe_name
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)
    # If a visual/video worker is available, push the file
    worker_url = workers.get_worker("visual")
    if worker_url:
        asyncio.create_task(push_file_to_worker(str(dest), type, worker_url))
    return {"ok": True, "filename": safe_name, "type": type}

async def push_file_to_worker(filepath, file_type, worker_url):
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            with open(filepath, "rb") as f:
                await client.post(f"{worker_url}/receive_file",
                    files={"file": f}, data={"type": file_type})
    except Exception as e:
        print(f"Push file error: {e}")

@app.get("/api/gallery")
async def get_gallery():
    outputs = []
    for f in OUTPUT_DIR.iterdir():
        if f.suffix in ['.mp4', '.png', '.jpg', '.wav']:
            outputs.append({"name": f.name, "size": f.stat().st_size, "type": f.suffix})
    return outputs

@app.get("/api/status")
async def full_status():
    return {
        "connected_clients": len(active_connections),
        "workers": workers.status(),
        "uploads": list(UPLOAD_DIR.iterdir().__class__),
    }

# ─── STATIC FILES ───────────────────────────────
if Path("frontend").exists():
    app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
