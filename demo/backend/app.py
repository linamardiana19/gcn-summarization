from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .inference import SummarizationEngine

DEMO_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = DEMO_DIR / "samples"
FRONTEND_DIR = DEMO_DIR / "frontend"
CHECKPOINTS_DIR = DEMO_DIR.parent / "checkpoints" / "xlsum"

CHECKPOINTS = {
    "gcn": CHECKPOINTS_DIR / "sbert_gcn_10ep_1e-3_256_bs16_thybrid_tadaptive_Empnet_d00_Smlp_Psin16" / "best.pt",
    "sbert": CHECKPOINTS_DIR / "sbert_gcn_10ep_1e-3_256_bs16_thybrid_tadaptive_Empnet_L0_d00_Smlp_Psin16" / "best.pt",
}

engine = SummarizationEngine()
samples_cache: dict[str, list[dict]] = {}


def load_samples():
    for name in ("xlsum", "liputan6"):
        path = SAMPLES_DIR / f"{name}.json"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                samples_cache[name] = json.load(f)
            print(f"Loaded {len(samples_cache[name])} samples for {name}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.load(CHECKPOINTS)
    load_samples()
    yield


app = FastAPI(title="SBERT+GCN Summarization Demo", lifespan=lifespan)


class SummarizeRequest(BaseModel):
    text: str
    model: str = "gcn"
    k: int = 2
    reference: str | None = None


@app.get("/api/samples/{dataset}")
def get_samples(dataset: str):
    if dataset not in samples_cache:
        raise HTTPException(404, f"Dataset '{dataset}' not found. Available: {list(samples_cache.keys())}")
    return samples_cache[dataset]


@app.post("/api/summarize")
def summarize(req: SummarizeRequest):
    try:
        return engine.summarize(
            text=req.text,
            model_name=req.model,
            k=req.k,
            reference=req.reference,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"Inference error: {e}")


@app.get("/")
def serve_index():
    return FileResponse(FRONTEND_DIR / "index.html")


app.mount("/", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend")
