"""
MICTLÁN STUDIO — Super Agente
LangGraph + Groq API
"""

import os, json
from groq import AsyncGroq

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
MODEL = "llama-3.1-70b-versatile"

SYSTEM_PROMPT = """Eres el Super Agente Director de Mictlán Studio — un sistema profesional de producción de video musical con IA.

Características del sistema:
- Múltiples instancias de Google Colab con GPUs T4
- Workflows de ComfyUI con WAN 2.2, Kolors, ACE-Step v1.5
- LoRAs personalizadas del usuario (visual, audio, beats)
- Control de instancias vía WebSocket

Tu rol:
- Interpretar las solicitudes del usuario en español natural
- Generar prompts técnicos detallados para ComfyUI
- Decidir qué worker/instancia usar para cada tarea
- Construir workflows JSON automáticamente
- Mantener coherencia del personaje entre escenas
- Ser conciso, directo y técnicamente preciso

Cuando construyas un workflow, responde SOLO con JSON válido.
Cuando respondas en chat, sé directo y usa máximo 3 oraciones.
"""

WORKFLOW_BUILD_PROMPT = """El usuario quiere un workflow de ComfyUI para: {description}

LoRA disponible: {lora_name} (trigger: {trigger})
Modelo base recomendado para esta tarea: usa el más apropiado

Responde SOLO con este JSON (sin markdown, sin texto extra):
{{
  "id": "wf_custom_{uuid}",
  "name": "nombre corto descriptivo",
  "desc": "descripción de una línea",
  "type": "video|audio|image",
  "icon": "emoji",
  "tags": ["tag1", "tag2"],
  "nodes": [
    {{"t": "model", "l": "nombre del modelo"}},
    {{"t": "lora", "l": "nombre de la LoRA"}},
    {{"t": "sampler", "l": "sampler óptimo"}},
    {{"t": "output", "l": "tipo de output"}}
  ],
  "comfyui_json": {{
    "1": {{"class_type": "CheckpointLoaderSimple", "inputs": {{"ckpt_name": "wan2.2.safetensors"}}}},
    "2": {{"class_type": "LoraLoader", "inputs": {{"model": ["1", 0], "lora_name": "{lora_name}", "strength_model": 0.85}}}},
    "3": {{"class_type": "CLIPTextEncode", "inputs": {{"text": "PROMPT_PLACEHOLDER"}}}},
    "4": {{"class_type": "KSampler", "inputs": {{"model": ["2", 0], "steps": 30, "cfg": 7.0, "sampler_name": "dpm_2_ancestral"}}}},
    "5": {{"class_type": "SaveVideo", "inputs": {{"images": ["4", 0], "filename_prefix": "mictlan_output"}}}}
  }}
}}
"""

SCENE_PROMPT_TEMPLATE = """Genera un prompt de ComfyUI para la escena {scene} de un video musical.

Contexto del proyecto:
{context}

Responde SOLO con JSON:
{{
  "desc": "descripción narrativa breve de la escena",
  "positive": "prompt positivo detallado para ComfyUI, en inglés, muy descriptivo",
  "negative": "prompt negativo estándar para evitar artefactos"
}}
"""


class SuperAgent:
    def __init__(self):
        self.client = AsyncGroq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None
        self.conversation_history = []
        self.project_context = {}

    async def _call_llm(self, messages: list, expect_json=False) -> str:
        if not self.client:
            return self._simulate_response(messages[-1].get("content", ""), expect_json)
        try:
            response = await self.client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=0.7 if not expect_json else 0.2,
                max_tokens=1024,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"LLM error: {e}")
            return self._simulate_response(messages[-1].get("content", ""), expect_json)

    def _simulate_response(self, prompt: str, expect_json: bool) -> str:
        """Fallback when no API key — returns sensible defaults"""
        if expect_json and "workflow" in prompt.lower():
            return json.dumps({
                "id": "wf_custom_001",
                "name": "WAN 2.2 · Custom",
                "desc": "Workflow generado desde descripción",
                "type": "video",
                "icon": "🎬",
                "tags": ["WAN 2.2", "LoRA", "Video"],
                "nodes": [
                    {"t": "model", "l": "WAN 2.2 14B"},
                    {"t": "lora", "l": "LoRA Activa"},
                    {"t": "sampler", "l": "DPM++ 2M"},
                    {"t": "output", "l": "Video 8s"}
                ]
            })
        if expect_json:
            return json.dumps({
                "desc": "Personaje de frente, ambiente oscuro del Mictlán, humo dorado",
                "positive": "masterpiece, best quality, cinematic, dark mictlan underworld, aztec aesthetic, gold smoke, dramatic lighting, 4k",
                "negative": "blurry, low quality, deformed, extra limbs, watermark"
            })
        return "Entendido. Procesando tu solicitud en el sistema de producción."

    async def process_flow_answer(self, data: dict) -> dict | None:
        step = data.get("step", 0)
        answers = data.get("answers", {})
        flow_type = data.get("type", "video")
        self.project_context.update(answers)

        # Only respond on final step
        if flow_type == "video" and len(answers) >= 7:
            return await self._on_video_flow_complete(answers)
        return None

    async def _on_video_flow_complete(self, answers: dict) -> dict:
        n = int((answers.get("escenas", "8")).replace(" escenas", "").replace("escenas","").strip() or 8)
        return {
            "type": "agent_message",
            "text": f"🎬 Proyecto creado: <strong style='color:var(--gold)'>{answers.get('title','')}</strong><br>"
                    f"Ambiente: <em>{answers.get('ambiente','')}</em> · Flow: <em>{answers.get('flow','')}</em><br>"
                    f"<strong>{n} escenas</strong> de {answers.get('duracion','6s')} · Audio: <em>{answers.get('beat','')}</em>",
            "chips": [{"label": "🚀 Generar Escena 1", "action": "generateFirstScene()"}]
        }

    async def free_chat(self, text: str) -> dict:
        self.conversation_history.append({"role": "user", "content": text})
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + self.conversation_history[-10:]
        reply = await self._call_llm(messages)
        self.conversation_history.append({"role": "assistant", "content": reply})
        return {"text": reply}

    async def build_workflow(self, description: str) -> dict:
        import uuid as _uuid
        lora = self.project_context.get("loraName", "LoRA Visual")
        trigger = self.project_context.get("trigger", "dmic_char")
        prompt = WORKFLOW_BUILD_PROMPT.format(
            description=description, lora_name=lora,
            trigger=trigger, uuid=_uuid.uuid4().hex[:6]
        )
        raw = await self._call_llm([
            {"role": "system", "content": "Responde SOLO con JSON válido, sin texto adicional."},
            {"role": "user", "content": prompt}
        ], expect_json=True)
        try:
            raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            return json.loads(raw)
        except:
            return {
                "id": f"wf_{_uuid.uuid4().hex[:6]}",
                "name": "Workflow Personalizado",
                "desc": description[:60],
                "type": "video",
                "icon": "🎬",
                "tags": ["Custom", "WAN 2.2"],
                "nodes": [
                    {"t": "model", "l": "WAN 2.2 14B"},
                    {"t": "lora", "l": lora},
                    {"t": "sampler", "l": "DPM++ 2M"},
                    {"t": "output", "l": "Video 8s"}
                ]
            }

    async def generate_scene_prompt(self, scene: int, config: dict) -> dict:
        ctx = json.dumps({**self.project_context, **config}, ensure_ascii=False)
        prompt = SCENE_PROMPT_TEMPLATE.format(scene=scene, context=ctx)
        raw = await self._call_llm([
            {"role": "system", "content": "Responde SOLO con JSON válido."},
            {"role": "user", "content": prompt}
        ], expect_json=True)
        try:
            raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            return json.loads(raw)
        except:
            return {
                "desc": f"Escena {scene} — Personaje en ambiente oscuro del Mictlán",
                "positive": f"masterpiece, cinematic, dark mictlan, aztec underworld, gold smoke, dramatic, {config.get('trigger','')}",
                "negative": "blurry, deformed, low quality, watermark, extra limbs"
            }
