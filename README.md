# OpenStreetMap Places Dataset

This folder contains an academic place dataset collected from OpenStreetMap via
the Overpass API.

## Files

- `data/places.csv`: generated places dataset for Syria.
- `data/training_dataset.csv`: generated user-place recommendation decisions.
- `scripts/backend_places.py`: reads runtime places from the Laravel backend API.
- `scripts/collect_osm_places.py`: reproducible collector script.
- `scripts/generate_training_dataset.py`: reproducible training dataset generator.
- `scripts/train_recommender.py`: trains a Random Forest recommendation model.
- `scripts/predict_recommendations.py`: scores places with the trained model.
- `scripts/genetic_trip_planner.py`: builds multi-day trip plans with a Genetic Algorithm.
- `models/recommender_random_forest.joblib`: trained model artifact.
- `models/recommender_metrics.json`: evaluation metrics and feature importance.
- `postman_collection.json`: Postman collection for testing the API.
- `API_RESPONSE_GUIDE.md`: response guide for the Laravel/frontend developer.

## Runtime Source Of Truth

The API reads runtime places from the Laravel backend API by default:

```text
http://127.0.0.1:8000/api/internal/ai/places
```

Override this endpoint with `AI_BACKEND_PLACES_URL` when Laravel runs on another
host. If the Laravel internal endpoint uses a shared token, set the same
`AI_INTERNAL_TOKEN` value for this service.

Set `AI_PLACES_SOURCE=csv` only for local fallback/testing.

### Connection to the Laravel backend (avoiding 503)

The AI service can read places from the Laravel backend (`AI_PLACES_SOURCE=api`,
the default) or from the bundled CSV (`AI_PLACES_SOURCE=csv`).

```text
AI_PLACES_SOURCE=api
AI_BACKEND_PLACES_URL=http://127.0.0.1:8000/api/internal/ai/places
AI_INTERNAL_TOKEN=            # must match Laravel's AI_INTERNAL_TOKEN
AI_BACKEND_TIMEOUT=30
```

> **Important:** The Laravel `php artisan serve` server is single-threaded. The
> AI service loads places **once at startup** (and on `POST /admin/reload-places`)
> instead of on every request. This avoids a circular dependency where Laravel
> waits for the AI service while the AI service waits for Laravel's places API,
> which caused `503` errors.
>
> If Laravel is not reachable, the AI service does **not** fall back to
> `data/places.csv`: generated plans must only contain database places.
> Recommendation/planner endpoints return `503` until `POST /admin/reload-places`
> succeeds (or the service is restarted with Laravel running). Check `/health`
> → `places_error` for details.

## Regenerate The Dataset

```powershell
python scripts/collect_osm_places.py --iso SY --output data/places.csv --limit 5000
```

For another country, change the ISO code:

```powershell
python scripts/collect_osm_places.py --iso LB --output data/lebanon_places.csv --limit 5000
```

For a named city or region, disable ISO lookup and use the area name:

```powershell
python scripts/collect_osm_places.py --iso "" --area Damascus --output data/damascus_places.csv --limit 2000
```

## Columns

- `place_id`: stable OSM identifier, such as `node/123`.
- `name`: place name from OSM.
- `category`: normalized recommendation category.
- `latitude`, `longitude`: coordinates.
- `cost`: estimated visit cost.
- `duration`: estimated visit duration in minutes.
- `activity_level`: estimated activity level from 1 to 4.
- `is_outdoor`: `1` for outdoor places, `0` otherwise.
- `average_rating`: deterministic synthetic rating for ML training.
- `reviews_count`: deterministic synthetic review count for ML training.
- `best_season`: recommended season.
- `recommended_time`: recommended time of day.
- `opening_hours`: raw OSM opening-hours value when available.
- `osm_type`, `osm_id`, `osm_tag_key`, `osm_tag_value`: source OSM metadata.

## Academic Note

OpenStreetMap provides names, coordinates, tags, and sometimes opening hours.
It usually does not provide ratings, review counts, visit cost, duration, or
best season. Those fields are generated with deterministic heuristics in the
collector script so the dataset can support a machine-learning recommendation
pipeline. In a report, describe them as engineered or synthetic features, not
as directly observed OSM facts.

OpenStreetMap data is available under the Open Database License. Include proper
attribution in your project report: "Data from OpenStreetMap contributors."

## Generate The Training Dataset

```powershell
python scripts/generate_training_dataset.py --places data/places.csv --output data/training_dataset.csv --rows 100000 --users 1000 --seed 42
```

Each row represents a recommendation decision for one synthetic user and one
candidate place. The final label is:

- `recommended = 1`: recommend this place.
- `recommended = 0`: do not recommend this place.

Main model-ready feature columns:

- `interest_match`
- `distance`
- `budget_match`
- `weather_match`
- `season_match`
- `time_match`
- `rating`
- `reviews`
- `activity_level`
- `activity_match`
- `is_outdoor`
- `pace_match`
- `cost`
- `duration`

Extra user-context columns are included for analysis and explainability:

- `user_primary_interest`
- `user_secondary_interest`
- `user_budget`
- `user_season`
- `user_weather`
- `user_preferred_time`
- `user_pace`

`recommendation_score_rule` is the deterministic rule-based score used to
create the synthetic label. Do not train the final classifier on this column,
because it directly leaks the label-generation logic.

## Train The Model

```powershell
python scripts/train_recommender.py --input data/training_dataset.csv --model models/recommender_random_forest.joblib --metrics models/recommender_metrics.json --test-size 0.2 --seed 42
```

The training script uses Random Forest and excludes `recommendation_score_rule`
to avoid label leakage. Current test-set metrics:

- Accuracy: `0.9163`
- Precision: `0.8128`
- Recall: `0.9062`
- F1: `0.8570`
- ROC AUC: `0.9803`

## Test Predictions

```powershell
python scripts/predict_recommendations.py --latitude 33.5138 --longitude 36.2765 --interests historic,nature --budget 25 --season spring --weather sunny --preferred-time morning --preferred-activity-level 2 --pace balanced --limit 5
```

This returns JSON sorted by recommendation score:

```json
[
  {
    "place_id": "way/120815898",
    "name": "Al Talaee Park",
    "category": "nature",
    "score": 0.9999
  }
]
```

## Run The API

```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8001
```

Health check:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8001/health"
```

Recommendation endpoint:

```http
POST http://127.0.0.1:8001/api/ai/nearby-recommendations
Content-Type: application/json
```

Example body:

```json
{
  "latitude": 33.5138,
  "longitude": 36.2765,
  "interests": ["historic", "nature"],
  "budget": 25,
  "season": "spring",
  "weather": "sunny",
  "preferred_time": "morning",
  "preferred_activity_level": 2,
  "pace": "balanced",
  "limit": 5
}
```

Smart Trip Planner endpoint:

```http
POST http://127.0.0.1:8001/api/ai/smart-trip-planner
Content-Type: application/json
```

Example body:

```json
{
  "latitude": 33.5138,
  "longitude": 36.2765,
  "interests": ["historic", "nature"],
  "budget": 120,
  "start_date": "2026-08-10",
  "days": 2,
  "season": "spring",
  "weather": "sunny",
  "preferred_time": "morning",
  "preferred_activity_level": 2,
  "pace": "balanced"
}
```

The Smart Trip Planner keeps the ML model responsible for scoring places. The
Genetic Algorithm then optimizes a multi-day itinerary using those scores plus
budget, pace, activity level, opening-hours hints, travel time, weather,
recommended visit time, and no duplicate places.

The website sends only user and trip preferences. GA settings such as
`population_size`, `generations`, `mutation_rate`, `max_candidates`, and `seed`
are internal Python-service settings.

## Postman

Import `postman_collection.json` into Postman. It includes:

- `Health Check`
- `Nearby Recommendations - Damascus Historic Nature`
- `Nearby Recommendations - Food And Shopping`
- `Smart Trip Planner - Genetic Algorithm`

The collection uses this variable:

```text
base_url = http://127.0.0.1:8001
```

Change `base_url` if the API runs on another host or port.
