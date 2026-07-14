# API Response Guide

This document explains the Python AI service responses for the Laravel/frontend
developer.

## Base URL

```text
http://127.0.0.1:8001
```

If the Python service runs on another port or server, change the base URL.

## 1. Health Check

### Request

```http
GET /health
```

### Response

```json
{
  "status": "ok",
  "model_loaded": true,
  "places_count": 5000
}
```

### Meaning

- `status`: API status.
- `model_loaded`: `true` means the Random Forest model was loaded.
- `places_count`: number of places loaded from `data/places.csv`.

## 2. Nearby Places Explore

This endpoint uses the Machine Learning model only.

The model is a Random Forest classifier. It scores places according to user
interest, budget, distance, weather, season, rating, reviews, activity level,
and other engineered features.

### Request

```http
POST /api/ai/nearby-recommendations
Content-Type: application/json
Accept: application/json
```

### Body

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

### Response

```json
[
  {
    "database_place_id": null,
    "place_id": "way/120815898",
    "osm_place_id": "way/120815898",
    "name": "Al Talaee Park",
    "category": "nature",
    "score": 0.9999,
    "image_urls": []
  },
  {
    "place_id": "way/1484739794",
    "name": "Battikha Square",
    "category": "nature",
    "score": 0.9999
  },
  {
    "place_id": "way/30764685",
    "name": "George Khoury Park",
    "category": "nature",
    "score": 0.9999
  }
]
```

### Meaning

- `place_id`: place identifier from OpenStreetMap.
- `database_place_id`: Laravel database place id. It is currently `null` until
  the OSM places are imported/mapped to the Laravel database.
- `osm_place_id`: original OpenStreetMap identifier.
- `name`: place name.
- `category`: normalized place category.
- `score`: Random Forest recommendation probability. Higher means more suitable.
- `image_urls`: array of image URLs for the frontend. It is currently empty
  because the current OSM dataset does not include images.

Laravel can display these places directly, sorted by `score`.

## 3. Smart Trip Planner

This endpoint uses both:

1. Random Forest to calculate a recommendation score for each candidate place.
2. Genetic Algorithm to build the best multi-day itinerary.

The Genetic Algorithm creates a population of trip plans, evaluates fitness,
uses selection, crossover, and mutation, then returns the best plan.

### Request

```http
POST /api/ai/smart-trip-planner
Content-Type: application/json
Accept: application/json
```

### Body

```json
{
  "latitude": 33.5138,
  "longitude": 36.2765,
  "interests": ["historic", "nature"],
  "budget": 120,
  "days": 2,
  "season": "spring",
  "weather": "sunny",
  "preferred_time": "morning",
  "preferred_activity_level": 2,
  "pace": "balanced"
}
```

This body contains only the user location, user preferences, and trip
requirements. The website does not send the matching places. The Python AI
service loads candidate places from `places.csv`, scores them with the Random
Forest model, then uses the Genetic Algorithm to build the trip.

The fields `population_size`, `generations`, `mutation_rate`, `max_candidates`,
and `seed` are internal AI-service settings and should not be sent by the
website.

### Response

```json
{
  "summary": {
    "algorithm": "machine_learning_scores_with_genetic_algorithm",
    "days": 2,
    "pace": "balanced",
    "budget": 120,
    "total_places": 8,
    "total_cost": 29,
    "total_duration": 810,
    "total_travel_time": 62,
    "fitness": 28.799,
    "generations": 120,
    "population_size": 80
  },
  "days": [
    {
      "day": 1,
      "total_cost": 19,
      "total_duration": 420,
      "total_travel_time": 35,
      "activities": [
        {
          "database_place_id": null,
          "place_id": "way/1137716361",
          "osm_place_id": "way/1137716361",
          "name": "قصر الشعب الثاني",
          "category": "historic",
          "latitude": 33.5091398,
          "longitude": 36.2274874,
          "image_urls": [],
          "score": 0.9984,
          "cost": 9,
          "duration": 120,
          "activity_level": 2,
          "is_outdoor": 1,
          "opening_hours": "",
          "recommended_time": "morning",
          "start_time": "09:10",
          "end_time": "11:10",
          "travel_time_from_previous": 10,
          "distance_from_previous": 4.57
        }
      ]
    }
  ]
}
```

### Summary Fields

- `algorithm`: confirms that the response uses ML scores with Genetic Algorithm.
- `days`: requested trip days.
- `pace`: selected trip pace.
- `budget`: requested total budget.
- `total_places`: total selected places across all days.
- `total_cost`: total estimated cost.
- `total_duration`: total visit duration in minutes.
- `total_travel_time`: total estimated travel time in minutes.
- `fitness`: final Genetic Algorithm fitness value for the selected plan.
- `generations`: internal number of GA generations used, returned for debugging.
- `population_size`: internal number of trip plans in each GA generation,
  returned for debugging.

### Day Fields

- `day`: day number.
- `total_cost`: cost for that day.
- `total_duration`: visit duration for that day in minutes.
- `total_travel_time`: travel time for that day in minutes.
- `activities`: ordered activities for that day.

### Activity Fields

- `place_id`: place identifier from OpenStreetMap.
- `database_place_id`: Laravel database place id. It is currently `null` until
  the place is mapped/imported into Laravel.
- `osm_place_id`: original OpenStreetMap identifier.
- `name`: place name.
- `category`: normalized category.
- `latitude`, `longitude`: place coordinates.
- `image_urls`: image URLs for the frontend. Currently an empty array.
- `score`: Random Forest score for this place.
- `cost`: estimated visit cost.
- `duration`: estimated visit duration in minutes.
- `activity_level`: estimated activity level.
- `is_outdoor`: `1` means outdoor, `0` means indoor.
- `opening_hours`: raw OSM opening hours if available.
- `recommended_time`: best time to visit.
- `start_time`: planned visit start time.
- `end_time`: planned visit end time.
- `travel_time_from_previous`: travel time from previous point in minutes.
- `distance_from_previous`: distance from previous point in kilometers.

## Important Notes For Laravel

- Do not change the frontend for Nearby Places Explore. Continue using:

```text
/api/ai/nearby-recommendations
```

- Use the Smart Trip Planner endpoint only for trip plans:

```text
/api/ai/smart-trip-planner
```

- For Nearby Places, display the returned array directly.
- For Smart Trip Planner, loop over `days`, then loop over each day's
  `activities`.
- The `score` field is for a single place.
- The `fitness` field is for the whole trip plan.

## Example Laravel Call

```php
$response = Http::post('http://127.0.0.1:8001/api/ai/smart-trip-planner', [
    'latitude' => 33.5138,
    'longitude' => 36.2765,
    'interests' => ['historic', 'nature'],
    'budget' => 120,
    'days' => 2,
    'season' => 'spring',
    'weather' => 'sunny',
    'preferred_time' => 'morning',
    'preferred_activity_level' => 2,
    'pace' => 'balanced',
]);

$tripPlan = $response->json();
```
