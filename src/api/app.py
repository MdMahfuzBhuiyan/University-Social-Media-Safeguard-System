"""FastAPI service exposing the criticism pipeline.

Endpoints:
    POST /classify     -- classify a single text, return JSON
    POST /batch        -- classify a list of texts, return list of JSON
    GET  /health       -- health check
    GET  /actions      -- list the policy actions
    GET  /policy       -- dump the loaded policy rules

The service loads the v12 model once at startup; requests reuse it.

Run:
    uvicorn src.api.app:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Optional

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
except Exception as e:  # noqa: BLE001
    raise RuntimeError(
        "FastAPI is required: pip install fastapi uvicorn"
    ) from e

from src.criticism.pipeline import CriticismPipeline, get_pipeline


app = FastAPI(
    title="University Social Media Safeguard -- Moderation API",
    description=(
        "Phase 1 + constructive-vs-destructive thesis module. "
        "POST /classify to score a single text; POST /batch for many."
    ),
    version="0.1.0",
)


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    include_rewrite: bool = True


class BatchRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=200)


class PipelineResponse(BaseModel):
    text: str
    category: str
    category_confidence: float
    severity: int
    severity_label: str
    severity_confidence: float
    target: str
    target_secondary: list[str]
    criticism_direction: str
    is_criticism: bool
    action: str
    action_reason: str
    rewrite: str
    rewrite_changed: bool
    latency_ms: float
    model_id: str
    policy_id: str


_pipeline: Optional[CriticismPipeline] = None


def _pipeline() -> CriticismPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = get_pipeline()
    return _pipeline


@app.on_event("startup")
def _load() -> None:
    t0 = time.perf_counter()
    _pipeline()
    print(f"Pipeline ready in {(time.perf_counter() - t0):.1f}s", flush=True)


@app.get("/health")
def health() -> dict[str, Any]:
    p = _pipeline()
    return {
        "status": "ok",
        "model_id": p.model_id,
        "policy_id": p.policy_id,
        "device": p.device,
    }


@app.get("/actions")
def actions() -> dict[str, Any]:
    return {"actions": sorted(__import__("src.criticism.policy", fromlist=["ACTIONS"]).ACTIONS)}


@app.get("/policy")
def policy() -> dict[str, Any]:
    p = _pipeline()
    return {"policy_id": p.policy_id, "rules": p.policy.rules}


@app.post("/classify", response_model=PipelineResponse)
def classify(req: ClassifyRequest) -> PipelineResponse:
    p = _pipeline()
    r = p.analyze(req.text)
    return PipelineResponse(
        text=r.text,
        category=r.category,
        category_confidence=r.category_confidence,
        severity=r.severity,
        severity_label=r.severity_label,
        severity_confidence=r.severity_confidence,
        target=r.target,
        target_secondary=r.target_secondary,
        criticism_direction=r.criticism_direction,
        is_criticism=r.is_criticism,
        action=r.action,
        action_reason=r.action_reason,
        rewrite=(r.rewrite if req.include_rewrite else r.text),
        rewrite_changed=r.rewrite_changed,
        latency_ms=r.latency_ms,
        model_id=r.model_id,
        policy_id=r.policy_id,
    )


@app.post("/batch", response_model=list[PipelineResponse])
def batch(req: BatchRequest) -> list[PipelineResponse]:
    p = _pipeline()
    out: list[PipelineResponse] = []
    for t in req.texts:
        if not isinstance(t, str) or not t.strip():
            raise HTTPException(status_code=400, detail="each text must be a non-empty string")
        r = p.analyze(t)
        out.append(PipelineResponse(
            text=r.text, category=r.category, category_confidence=r.category_confidence,
            severity=r.severity, severity_label=r.severity_label,
            severity_confidence=r.severity_confidence,
            target=r.target, target_secondary=r.target_secondary,
            criticism_direction=r.criticism_direction, is_criticism=r.is_criticism,
            action=r.action, action_reason=r.action_reason,
            rewrite=r.rewrite, rewrite_changed=r.rewrite_changed,
            latency_ms=r.latency_ms, model_id=r.model_id, policy_id=r.policy_id,
        ))
    return out
