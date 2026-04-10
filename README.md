# FLUX Image Service

A FastAPI REST API for AI-powered image generation using the [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) diffusion model from Black Forest Labs.

## Features

- **REST API**: Simple POST endpoint for text-to-image generation
- **GPU Accelerated**: CUDA-optimized with attention and VAE slicing for memory efficiency
- **Docker Ready**: Dockerfile and docker-compose with GPU passthrough and model caching
- **Lazy Loading**: Model loaded on first request, not on startup
- **Reproducible**: Optional seed parameter for deterministic generation
- **Health Check**: `/health` endpoint with CUDA status, model info, and load state

## Quick Start

### Docker Compose (Recommended)

```bash
export HF_TOKEN="your_hugging_face_token"
docker-compose up --build
# Service available at http://127.0.0.1:18080
```

### Local Installation

```bash
pip install -r requirements.txt
export HF_TOKEN="your_hugging_face_token"
uvicorn app:app --host 0.0.0.0 --port 8000
```

**Requirements**: NVIDIA GPU with CUDA support (falls back to CPU), Hugging Face token with FLUX.1-dev access.

## API Usage

### Generate an Image

```bash
curl -X POST http://127.0.0.1:18080/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A serene landscape with mountains and lake",
    "width": 720,
    "height": 1280,
    "num_inference_steps": 24,
    "guidance_scale": 3.5
  }'
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `prompt` | string | (required) | Text description of the image |
| `negative_prompt` | string | "" | What to avoid |
| `width` | int | 720 | Image width in pixels |
| `height` | int | 1280 | Image height in pixels |
| `num_inference_steps` | int | 24 | Quality/speed tradeoff |
| `guidance_scale` | float | 3.5 | Prompt adherence strength |
| `max_sequence_length` | int | 256 | Max token length for prompt |
| `seed` | int | null | For reproducible results |

### Response

```json
{
  "image_base64": "<base64-encoded PNG>"
}
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `HF_TOKEN` | (required) | Hugging Face API token |
| `FLUX_MODEL_ID` | `black-forest-labs/FLUX.1-dev` | Model to use |

## Performance

- ~30-60 seconds per image on modern GPUs (24 steps)
- ~10-15 GB GPU VRAM
- ~24 GB disk for model weights (cached in `hf-cache` volume)
