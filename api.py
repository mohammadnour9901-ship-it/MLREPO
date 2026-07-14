from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

from scripts.genetic_trip_planner import plan_trip
from scripts.predict_recommendations import read_places, score_places


MODEL_PATH = Path("models/recommender_random_forest.joblib")
PLACES_PATH = Path("data/places.csv")

app = FastAPI(title="Place Recommendation API")

model_artifact: dict[str, Any] | None = None
places: list[dict[str, Any]] = []


class RecommendationRequest(BaseModel):
    latitude: float
    longitude: float
    interests: list[str] = Field(default_factory=lambda: ["historic", "nature"])
    budget: int = 25
    season: str = "spring"
    weather: str = "sunny"
    preferred_time: str = "morning"
    preferred_activity_level: int = 2
    pace: str = "balanced"
    limit: int = Field(default=10, ge=1, le=100)


class TripPlannerRequest(RecommendationRequest):
    days: int = Field(default=3, ge=1, le=14)


@app.on_event("startup")
def load_artifacts() -> None:
    global model_artifact, places
    model_artifact = joblib.load(MODEL_PATH)
    places = read_places(PLACES_PATH)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": model_artifact is not None,
        "places_count": len(places),
    }


@app.post("/api/ai/nearby-recommendations")
def nearby_recommendations(payload: RecommendationRequest) -> list[dict[str, Any]]:
    if model_artifact is None:
        raise RuntimeError("Model is not loaded")

    user = {
        "latitude": payload.latitude,
        "longitude": payload.longitude,
        "interests": payload.interests,
        "budget": payload.budget,
        "season": payload.season,
        "weather": payload.weather,
        "preferred_time": payload.preferred_time,
        "preferred_activity_level": payload.preferred_activity_level,
        "pace": payload.pace,
    }
    return score_places(model_artifact, places, user, payload.limit)


@app.post("/api/ai/smart-trip-planner")
def smart_trip_planner(payload: TripPlannerRequest) -> dict[str, Any]:
    if model_artifact is None:
        raise RuntimeError("Model is not loaded")

    user = {
        "latitude": payload.latitude,
        "longitude": payload.longitude,
        "interests": payload.interests,
        "budget": payload.budget,
        "season": payload.season,
        "weather": payload.weather,
        "preferred_time": payload.preferred_time,
        "preferred_activity_level": payload.preferred_activity_level,
        "pace": payload.pace,
    }
    return plan_trip(
        model_artifact=model_artifact,
        places=places,
        user=user,
        days=payload.days,
        budget=payload.budget,
    )
