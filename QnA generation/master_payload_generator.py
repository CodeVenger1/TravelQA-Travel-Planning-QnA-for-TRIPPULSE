import asyncio
import json
import random
import logging
from datetime import datetime, timedelta
from typing import Dict, Any, List



PERSONAS = [
    {
        "type": "solo_backpacker",
        "size": 1,
        "budget_range": (400, 1200),
        "walking_range": (6.0, 10.0),
    },
    {
        "type": "elderly_couple",
        "size": 2,
        "budget_range": (1500, 3500),
        "walking_range": (2.0, 4.0),
    },
    {
        "type": "family_with_toddlers",
        "size": 4,
        "budget_range": (2000, 5000),
        "walking_range": (2.0, 5.0),
    },
    {
        "type": "business_traveler",
        "size": 1,
        "budget_range": (1800, 4500),
        "walking_range": (2.0, 5.0),
    },
]

DIETARY_CONSTRAINTS = ["strict_vegan", "nut_allergy", "gluten_free", "halal", "none"]
ACCESSIBILITY_CONSTRAINTS = ["wheelchair_accessible", "stroller_friendly", "step_free", "none"]
TRANSIT_MODES = ["walk", "subway", "taxi"]
TRANSIT_BUFFERS_MINS = [5, 10, 15, 20, 25, 30]

VENUES_CATALOG = [
    {"name": "National History Museum", "type": "attraction", "intensity": "low", "weather": "indoor_all_weather"},
    {"name": "Central Botanical Gardens", "type": "outdoor_activity", "intensity": "medium", "weather": "outdoor_rain_risk"},
    {"name": "Metropolitan Art Gallery", "type": "attraction", "intensity": "low", "weather": "indoor_all_weather"},
    {"name": "Skyline Observation Deck", "type": "attraction", "intensity": "low", "weather": "outdoor_rain_risk"},
    {"name": "Historic Old Town Plaza", "type": "outdoor_activity", "intensity": "high", "weather": "outdoor_rain_risk"},
    {"name": "Gourmet Food Market", "type": "dining", "intensity": "low", "weather": "indoor_all_weather"},
    {"name": "Harborfront Promenade Walk", "type": "outdoor_activity", "intensity": "medium", "weather": "outdoor_rain_risk"},
    {"name": "Science & Innovation Center", "type": "attraction", "intensity": "low", "weather": "indoor_all_weather"},
]



def generate_random_master_itinerary() -> Dict[str, Any]:
    """
    Generates a randomized multi-day travel plan payload adhering to Tier 1 and Tier 2 
    schema specifications.
    """
    # Sample Macro Specs (Duration: 3, 5, or 7 days)
    duration = random.choice([3, 5, 7])
    persona = random.choice(PERSONAS)

    # Sample Constraints
    dietary_choice = random.choice(DIETARY_CONSTRAINTS)
    dietary = [dietary_choice] if dietary_choice != "none" else []
    accessibility = random.choice(ACCESSIBILITY_CONSTRAINTS)
    max_walking = round(random.uniform(*persona["walking_range"]), 1)
    budget_cap = random.randint(*persona["budget_range"])

    start_date = datetime(2026, 7, 15)
    itinerary_days = []

    # Build Day-by-Day Event Sequence
    for day in range(1, duration + 1):
        day_date = (start_date + timedelta(days=day - 1)).strftime("%Y-%m-%d")
        
        # Pick 2 to 3 venues for the day
        num_events = random.choice([2, 3])
        day_venues = random.sample(VENUES_CATALOG, num_events)

        events = []
        curr_hour = 9
        curr_min = 30

        for idx, venue in enumerate(day_venues):
            event_id = f"d{day}_e{idx + 1}"
            is_fixed = random.choice([True, False])  # Fixed reservation vs open timing

            start_time_str = f"{curr_hour:02d}:{curr_min:02d}"
            duration_hours = random.choice([1.5, 2.0, 2.5])

            end_minutes = curr_hour * 60 + curr_min + int(duration_hours * 60)
            end_hour = (end_minutes // 60) % 24
            end_min = end_minutes % 60
            end_time_str = f"{end_hour:02d}:{end_min:02d}"

            # Transit segment to the next activity (if not last activity of the day)
            transit_to_next = None
            if idx < num_events - 1:
                transit_mode = random.choice(TRANSIT_MODES)
                transit_duration = random.choice([10, 15, 20, 25, 30])
                distance_km = round(random.uniform(0.5, 4.0), 1)
                buffer_mins = random.choice(TRANSIT_BUFFERS_MINS)

                transit_to_next = {
                    "mode": transit_mode,
                    "duration_mins": transit_duration,
                    "distance_km": distance_km,
                    "buffer_mins": buffer_mins,
                }

                # Update next event start time = current_end + transit_duration + buffer
                next_start_mins = end_minutes + transit_duration + buffer_mins
                curr_hour = (next_start_mins // 60) % 24
                curr_min = next_start_mins % 60

            events.append({
                "event_id": event_id,
                "name": venue["name"],
                "type": venue["type"],
                "timing": {
                    "start": start_time_str,
                    "end": end_time_str,
                    "is_fixed": is_fixed,
                    "operating_hours": ["09:00", "18:00"],
                },
                "venue_profile": {
                    "physical_intensity": venue["intensity"],
                    "accessibility": accessibility if accessibility != "none" else "standard_access",
                    "weather_sensitivity": venue["weather"],
                },
                "transit_to_next": transit_to_next,
            })

        itinerary_days.append({
            "day_number": day,
            "date": day_date,
            "events": events,
        })

    return {
        "trip_context": {
            "duration_days": duration,
            "group": {
                "size": persona["size"],
                "type": persona["type"],
            },
            "budget": {
                "cap": budget_cap,
                "currency": "USD",
            },
            "global_constraints": {
                "max_daily_walking_km": max_walking,
                "dietary": dietary,
                "accessibility": accessibility,
            },
        },
        "itinerary": itinerary_days,
    }
