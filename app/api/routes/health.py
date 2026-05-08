from fastapi import APIRouter
from datetime import datetime

router = APIRouter()

@router.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "PulseIQ",
        "version": "1.0.0",
        "timestamp": datetime.utcnow().isoformat(),
    }

@router.get("/")
async def root():
    return {
        "service": "PulseIQ — Intelligent Root Cause Analysis Engine",
        "docs": "/docs",
        "health": "/health",
        "version": "1.0.0",
    }