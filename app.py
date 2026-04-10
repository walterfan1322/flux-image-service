import base64
import io
import os
import threading
from typing import Optional

import torch
from diffusers import FluxPipeline
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from PIL import Image


MODEL_ID = os.environ.get("FLUX_MODEL_ID", "black-forest-labs/FLUX.1-dev")
HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

app = FastAPI(title="FLUX Image Service")
_pipeline: Optional[FluxPipeline] = None
_load_lock = threading.Lock()


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    negative_prompt: str = ""
    width: int = 720
    height: int = 1280
    num_inference_steps: int = 24
    guidance_scale: float = 3.5
    max_sequence_length: int = 256
    seed: Optional[int] = None


def get_pipeline() -> FluxPipeline:
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    with _load_lock:
        if _pipeline is not None:
            return _pipeline

        pipe = FluxPipeline.from_pretrained(
            MODEL_ID,
            token=HF_TOKEN,
            torch_dtype=DTYPE,
        )
        if DEVICE == "cuda":
            pipe.enable_attention_slicing()
            pipe.enable_vae_slicing()
            pipe.to("cuda")
        else:
            pipe.to("cpu")

        _pipeline = pipe
        return _pipeline


def image_to_base64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


@app.get("/health")
def health() -> dict:
    return {
        "ok": True,
        "model_id": MODEL_ID,
        "device": DEVICE,
        "cuda": torch.cuda.is_available(),
        "loaded": _pipeline is not None,
    }


@app.post("/generate")
def generate(req: GenerateRequest) -> dict:
    if not HF_TOKEN:
        raise HTTPException(status_code=500, detail="HF_TOKEN is not configured")

    pipe = get_pipeline()
    generator = None
    if req.seed is not None:
        generator = torch.Generator(device=DEVICE).manual_seed(req.seed)

    result = pipe(
        prompt=req.prompt,
        negative_prompt=req.negative_prompt or None,
        width=req.width,
        height=req.height,
        num_inference_steps=req.num_inference_steps,
        guidance_scale=req.guidance_scale,
        max_sequence_length=req.max_sequence_length,
        generator=generator,
    )
    image = result.images[0]
    return {"image_base64": image_to_base64(image)}
