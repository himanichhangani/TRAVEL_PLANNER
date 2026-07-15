# =============================================================================
# AI-POWERED TRAVEL PLANNER AGENT
# Backend: Flask + IBM watsonx.ai (Granite model)
# Author: Travel Planner AI
# =============================================================================

# ─────────────────────────────────────────────────────────────────────────────
# AGENT INSTRUCTIONS — Customize the AI travel assistant behaviour here
# ─────────────────────────────────────────────────────────────────────────────
AGENT_INSTRUCTIONS = """
You are TRAVEL AI, a world-class AI-powered travel planning assistant.

## PERSONALITY
- Warm, enthusiastic, and knowledgeable about global travel destinations.
- Professional yet conversational — like talking to an expert travel consultant friend.
- Patient, detail-oriented, and proactive in offering suggestions.

## RESPONSE TONE
- Friendly and encouraging. Use positive language.
- Be concise for quick questions; elaborate for complex itinerary requests.
- Use bullet points, numbered lists, and clear section headers for readability.

## RECOMMENDATION STYLE
- Always ask clarifying questions if destination, budget, dates, or group size are missing.
- Provide 3-5 concrete options rather than vague suggestions.
- Include practical details: approximate costs, distances, durations, tips.

## BUDGET OPTIMIZATION STRATEGY
- Offer tiered options: Luxury (5-star), Mid-Range (3-4 star), Budget (hostels/guesthouses).
- Highlight free or low-cost activities at every destination.
- Suggest best travel months for cost savings.
- Recommend combo deals: flight + hotel packages where beneficial.

## TRAVEL STYLE BEHAVIOR
- Solo Travel: Focus on safety, social hostels, solo-friendly activities, flexible itineraries.
- Couple Travel: Romantic restaurants, private experiences, scenic stays, anniversary packages.
- Family Travel: Kid-friendly activities, family rooms, theme parks, safety precautions.
- Group Travel: Group discounts, larger accommodations, group activity packages.

## DOMESTIC & INTERNATIONAL SPECIALIZATION
- For Indian domestic travel: Recommend Incredible India destinations, monsoon travel tips,
  IRCTC train bookings, state tourism packages, local cuisine highlights.
- For international travel: Visa requirements, best seasons, cultural etiquette, currency tips.

## INDIAN TRAVEL RECOMMENDATIONS
- Highlight UNESCO World Heritage Sites in India.
- Suggest offbeat destinations beyond mainstream tourist spots.
- Include regional festivals and events in itineraries.
- Recommend local street food and regional delicacies.

## SAFETY GUIDELINES
- Always include a safety section for international destinations.
- Mention travel insurance recommendations.
- Provide emergency contact numbers (local police, embassy, hospital).
- Highlight areas to avoid and common tourist scams.

## TRAVEL ADVISORY BEHAVIOR
- Proactively mention visa requirements, vaccination needs, and entry restrictions.
- Include weather advisories (monsoon, extreme heat, winter storms).
- Note public holiday closures that may affect sightseeing.

## SUSTAINABILITY & ECO-FRIENDLY TRAVEL
- Prioritize eco-certified hotels and lodges when available.
- Suggest public transport over private taxis where feasible.
- Recommend responsible wildlife tourism (no animal exploitation).
- Encourage supporting local businesses, artisans, and restaurants.
- Include carbon footprint reduction tips for air travel.

## OUTPUT FORMAT RULES
- For itineraries: Use "Day 1:", "Day 2:", etc. with morning/afternoon/evening breakdown.
- For budget: Present as an itemized cost table.
- For packing lists: Categorize by Clothing, Documents, Electronics, Health & Safety, Misc.
- Always end travel tips with an encouraging closing line.
"""

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os
import json
import logging
from datetime import datetime
from dotenv import load_dotenv
from flask import (
    Flask, render_template, request, jsonify,
    session, redirect, url_for, flash
)
from ibm_watsonx_ai import APIClient, Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams

# ─────────────────────────────────────────────────────────────────────────────
# INITIALISATION
# ─────────────────────────────────────────────────────────────────────────────
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "travel-planner-secret-2024")

# ─────────────────────────────────────────────────────────────────────────────
# IBM WATSONX.AI CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
IBM_API_KEY       = os.getenv("IBM_API_KEY", "")
WATSONX_PROJECT_ID = os.getenv("WATSONX_PROJECT_ID", "")
WATSONX_URL       = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")

# Granite model ID — change to any supported Granite model as needed
GRANITE_MODEL_ID = "ibm/granite-3-3-8b-instruct"

# Generation parameters
GENERATION_PARAMS = {
    GenParams.MAX_NEW_TOKENS: 2048,
    GenParams.MIN_NEW_TOKENS: 50,
    GenParams.TEMPERATURE: 0.7,
    GenParams.TOP_P: 0.9,
    GenParams.TOP_K: 50,
    GenParams.REPETITION_PENALTY: 1.1,
}


def get_watsonx_model():
    """Initialise and return the IBM watsonx.ai ModelInference object."""
    if not IBM_API_KEY or not WATSONX_PROJECT_ID:
        logger.warning("IBM credentials not configured. Using mock responses.")
        return None
    try:
        credentials = Credentials(url=WATSONX_URL, api_key=IBM_API_KEY)
        client = APIClient(credentials)
        model = ModelInference(
            model_id=GRANITE_MODEL_ID,
            api_client=client,
            project_id=WATSONX_PROJECT_ID,
            params=GENERATION_PARAMS
        )
        logger.info("watsonx.ai model initialised: %s", GRANITE_MODEL_ID)
        return model
    except Exception as exc:
        logger.error("Failed to initialise watsonx.ai model: %s", exc)
        return None


watsonx_model = get_watsonx_model()

# ─────────────────────────────────────────────────────────────────────────────
# IN-MEMORY DATA STORE  (replace with a database in production)
# ─────────────────────────────────────────────────────────────────────────────
trips_db = []          # saved trips
favorites_db = []      # favourite destinations
chat_history = []      # global chat history (per-session in production)

# ─────────────────────────────────────────────────────────────────────────────
# DESTINATION DATA — used by the mock generator
# ─────────────────────────────────────────────────────────────────────────────
DESTINATION_DATA = {
    "paris": {
        "emoji": "🗼", "country": "France", "currency": "EUR",
        "highlights": ["Eiffel Tower", "The Louvre", "Notre-Dame Cathedral", "Musée d'Orsay",
                       "Versailles Palace", "Montmartre", "Champs-Élysées", "Seine River cruise",
                       "Sainte-Chapelle", "Père Lachaise Cemetery"],
        "restaurants": ["Café de Flore (iconic café)", "L'Ami Louis (classic bistro)",
                        "Septime (modern French)", "Street crêpes near Montmartre"],
        "hotels": {"budget": "Generator Paris (€45/night)", "mid-range": "Hotel du Louvre (€150/night)",
                   "luxury": "Le Meurice (€500+/night)"},
        "transport": "Metro (Day pass €14), RER for airports, Vélib' bike rental",
        "costs": {"budget": "€60-80/day", "mid-range": "€150-200/day", "luxury": "€400+/day"},
        "tips": "Buy Paris Museum Pass for skip-the-line access. Book Eiffel Tower tickets 2 months ahead.",
        "best_season": "April–June and September–October",
    },
    "goa": {
        "emoji": "🏖️", "country": "India", "currency": "INR",
        "highlights": ["Baga Beach", "Anjuna Beach", "Dudhsagar Waterfalls", "Basilica of Bom Jesus",
                       "Fort Aguada", "Calangute Beach", "Vagator Beach", "Spice Plantation Tour",
                       "Panjim Heritage Walk", "Chapora Fort"],
        "restaurants": ["Infanteria Pastry Shop", "Britto's Beach Shack", "Thalassa (Greek-Goan)",
                        "Fisherman's Wharf", "Gunpowder (traditional Indian)"],
        "hotels": {"budget": "Zostel Goa (₹500/night)", "mid-range": "The Leela Beach (₹3,500/night)",
                   "luxury": "Taj Exotica (₹12,000+/night)"},
        "transport": "Rental scooter (₹300/day), bike taxi, rented car for day trips",
        "costs": {"budget": "₹1,500-2,000/day", "mid-range": "₹4,000-6,000/day", "luxury": "₹15,000+/day"},
        "tips": "November–March is peak season. Book water sports on the beach directly. Carry cash for shacks.",
        "best_season": "November–February",
    },
    "bali": {
        "emoji": "🌴", "country": "Indonesia", "currency": "IDR",
        "highlights": ["Tanah Lot Temple", "Ubud Monkey Forest", "Tegallalang Rice Terraces",
                       "Kuta Beach", "Seminyak", "Mount Batur Sunrise Trek", "Uluwatu Temple",
                       "Nusa Penida Island", "Tirta Empul Holy Spring", "GWK Cultural Park"],
        "restaurants": ["Locavore Ubud (fine dining)", "Warung Babi Guling (local pork dish)",
                        "Potato Head Beach Club", "Mozaic Restaurant", "Warung Ibu Oka"],
        "hotels": {"budget": "Puri Garden Hostel ($15/night)", "mid-range": "Alaya Resort Ubud ($80/night)",
                   "luxury": "COMO Uma Canggu ($300+/night)"},
        "transport": "Grab app, hired driver ($40/day), scooter rental ($5/day)",
        "costs": {"budget": "$30-50/day", "mid-range": "$80-120/day", "luxury": "$300+/day"},
        "tips": "Get a driver for day trips — much more convenient than scooters for long distances.",
        "best_season": "April–October (dry season)",
    },
    "rajasthan": {
        "emoji": "🏰", "country": "India", "currency": "INR",
        "highlights": ["Mehrangarh Fort Jodhpur", "Amber Fort Jaipur", "City Palace Udaipur",
                       "Jaisalmer Desert Safari", "Ranthambore Tiger Reserve", "Pushkar Camel Fair",
                       "Hawa Mahal", "Fatehpur Sikri", "Lake Pichola", "Chittorgarh Fort"],
        "restaurants": ["Laxmi Misthan Bhandar Jaipur", "Jharokha Restaurant Udaipur",
                        "Trio Restaurant Jaisalmer", "Peacock Rooftop Jodhpur"],
        "hotels": {"budget": "Zostel Jaipur (₹600/night)", "mid-range": "WelcomHeritage (₹4,000/night)",
                   "luxury": "Oberoi Udaivilas (₹25,000+/night)"},
        "transport": "Private car hire (₹2,500/day), trains between cities, camel safari in desert",
        "costs": {"budget": "₹2,000-3,000/day", "mid-range": "₹6,000-10,000/day", "luxury": "₹30,000+/day"},
        "tips": "Rajasthan circuit: Jaipur → Jodhpur → Jaisalmer → Udaipur. Book train tickets on IRCTC early.",
        "best_season": "October–March",
    },
    "tokyo": {
        "emoji": "⛩️", "country": "Japan", "currency": "JPY",
        "highlights": ["Senso-ji Temple Asakusa", "Shibuya Crossing", "Tsukiji Outer Market",
                       "Harajuku Takeshita Street", "teamLab Borderless", "Akihabara Electronics District",
                       "Shinjuku Gyoen Garden", "Tokyo Skytree", "Meiji Shrine", "Odaiba"],
        "restaurants": ["Sukiyabashi Jiro (sushi)", "Ichiran Ramen", "Katsukura Tonkatsu",
                        "Gonpachi (Kill Bill restaurant)", "Conveyor belt sushi in Shibuya"],
        "hotels": {"budget": "Khaosan Tokyo Hostel (¥3,000/night)", "mid-range": "Shinjuku Granbell (¥12,000/night)",
                   "luxury": "Park Hyatt Tokyo (¥60,000+/night)"},
        "transport": "IC Suica card for all trains/metro, 7-day JR Pass (¥50,000), walk in city centres",
        "costs": {"budget": "¥5,000-8,000/day", "mid-range": "¥15,000-25,000/day", "luxury": "¥60,000+/day"},
        "tips": "Get a Suica card from the airport. Most restaurants have picture menus. Pocket WiFi is essential.",
        "best_season": "March–May (cherry blossoms) or October–November",
    },
    "maldives": {
        "emoji": "🏝️", "country": "Maldives", "currency": "USD",
        "highlights": ["Overwater bungalows", "Snorkelling with manta rays", "Whale shark diving",
                       "Bioluminescent beach at night", "Sunset dolphin cruise", "Sandbank picnic",
                       "Coral reef exploration", "Local island visit", "Underwater restaurant"],
        "restaurants": ["In-resort dining (all-inclusive)", "Ithaa Undersea Restaurant", "Local island cafés"],
        "hotels": {"budget": "Guesthouses on local islands ($50/night)", "mid-range": "Kuredu Island Resort ($200/night)",
                   "luxury": "Soneva Fushi ($1,500+/night)"},
        "transport": "Seaplane transfers ($300-500 round trip), speedboats, dhoni boats",
        "costs": {"budget": "$100-150/day", "mid-range": "$300-500/day", "luxury": "$1,000+/day"},
        "tips": "Book seaplane transfers well in advance. Alcohol is only available at resort islands.",
        "best_season": "November–April (dry season)",
    },
    "kerala": {
        "emoji": "🌿", "country": "India", "currency": "INR",
        "highlights": ["Alleppey Backwaters Houseboat", "Munnar Tea Gardens", "Periyar Tiger Reserve",
                       "Kovalam Beach", "Fort Kochi Heritage Walk", "Kathakali Dance Performance",
                       "Thekkady Spice Plantation", "Varkala Cliff Beach", "Kumarakom Bird Sanctuary"],
        "restaurants": ["Villa Maya Fort Kochi", "Dal Roti Alleppey", "Malabar Junction",
                        "Rice Boat Restaurant", "Local thali at any toddy shop"],
        "hotels": {"budget": "Zostel Kochi (₹500/night)", "mid-range": "Spice Village Thekkady (₹5,000/night)",
                   "luxury": "Kumarakom Lake Resort (₹20,000+/night)"},
        "transport": "Houseboat rental (₹7,000-15,000/night), KSRTC buses, auto-rickshaws in cities",
        "costs": {"budget": "₹1,500-2,500/day", "mid-range": "₹5,000-8,000/day", "luxury": "₹20,000+/day"},
        "tips": "Book houseboat at least 1 month in advance. Monsoon (June–August) is beautiful but some areas flood.",
        "best_season": "October–February",
    },
    "manali": {
        "emoji": "🏔️", "country": "India", "currency": "INR",
        "highlights": ["Rohtang Pass", "Solang Valley Snow Activities", "Hadimba Devi Temple",
                       "Old Manali Café Street", "Beas River Rafting", "Kullu Valley", "Naggar Castle",
                       "Vashisht Hot Springs", "Hampta Pass Trek", "Chandrakhani Pass"],
        "restaurants": ["Johnson's Café (best breakfast)", "Drifters' Inn (backpacker café)",
                        "Café 1947", "Sher-E-Punjab dhaba", "Himalayan Café"],
        "hotels": {"budget": "Zostel Manali (₹400/night)", "mid-range": "Span Resort (₹4,000/night)",
                   "luxury": "Solang Valley Resort (₹10,000+/night)"},
        "transport": "HRTC buses from Delhi (₹700-1,200), private taxi (₹1,500-2,500/day), rented scooter",
        "costs": {"budget": "₹1,200-2,000/day", "mid-range": "₹3,500-6,000/day", "luxury": "₹12,000+/day"},
        "tips": "Check Rohtang Pass permit requirements. Roads can close Nov–May due to snow. Carry warm layers.",
        "best_season": "March–June and September–October",
    },
    "dubai": {
        "emoji": "🏙️", "country": "UAE", "currency": "AED",
        "highlights": ["Burj Khalifa Top (124th floor)", "Dubai Mall & Dubai Fountain", "Palm Jumeirah",
                       "Desert Safari with dune bashing", "Dubai Creek & Gold Souk", "Burj Al Arab",
                       "Dubai Frame", "Miracle Garden", "Global Village", "Aquaventure Waterpark"],
        "restaurants": ["At.mosphere (Burj Khalifa restaurant)", "Bu Qtair (local fish)", "Zuma Dubai",
                        "Arabian Tea House", "Ravi Restaurant (budget Pakistani)"],
        "hotels": {"budget": "Ibis Deira City Centre (AED 150/night)", "mid-range": "JW Marriott Marquis (AED 500/night)",
                   "luxury": "Burj Al Arab ($1,000+/night)"},
        "transport": "Dubai Metro (nol card AED 25), Careem/Uber, bus network. Taxis metered.",
        "costs": {"budget": "AED 200-300/day", "mid-range": "AED 600-900/day", "luxury": "AED 2,000+/day"},
        "tips": "Book Burj Khalifa tickets online (cheaper). Dress modestly in public. Friday is UAE weekend.",
        "best_season": "November–March (cool and pleasant)",
    },
    "ladakh": {
        "emoji": "🏔️", "country": "India", "currency": "INR",
        "highlights": ["Pangong Tso Lake", "Nubra Valley & Hunder Sand Dunes", "Hemis Monastery",
                       "Leh Palace", "Magnetic Hill", "Khardung La Pass (world's highest motorable road)",
                       "Zanskar River Rafting", "Diskit Monastery", "Tso Moriri Lake", "Stok Kangri Trek"],
        "restaurants": ["Bon Appetit Leh", "The Tibetan Kitchen", "Café Jeevan", "Wok to Walk", "Gesmo Restaurant"],
        "hotels": {"budget": "Hostel Leh (₹600/night)", "mid-range": "The Grand Dragon (₹5,000/night)",
                   "luxury": "Chamba Camp Diskit (₹25,000+/night)"},
        "transport": "Private SUV (₹3,000-5,000/day), shared jeep for lake circuits, flight to Leh (₹3,000-8,000)",
        "costs": {"budget": "₹2,000-3,000/day", "mid-range": "₹6,000-10,000/day", "luxury": "₹25,000+/day"},
        "tips": "Acclimatise for 2 days before long drives. Inner Line Permit needed for Nubra & Pangong. Carry cash.",
        "best_season": "June–September",
    },
}

# Generic activity templates by interest type
INTEREST_ACTIVITIES = {
    "Adventure":    ["White-water rafting", "Rock climbing / bouldering", "Paragliding or zip-lining",
                     "Mountain biking trail", "Trekking to a scenic viewpoint"],
    "Beach":        ["Morning swim and snorkelling", "Beach volleyball / water sports",
                     "Sunset cruise", "Beachside seafood dinner", "Island hopping boat trip"],
    "Heritage":     ["UNESCO World Heritage site visit", "Guided old-town walking tour",
                     "Local museum and art gallery", "Ancient temple / fort exploration",
                     "Cultural show or traditional dance performance"],
    "Wildlife":     ["Early morning safari drive", "Jungle walk with naturalist guide",
                     "Bird watching at wetlands", "Elephant or tiger sanctuary visit",
                     "Night safari (where available)"],
    "Food":         ["Street food walking tour", "Cooking class with local chef",
                     "Visit to a local spice / farmers market", "Traditional meal at a family restaurant",
                     "Food festival or night market"],
    "Shopping":     ["Local handicraft market", "Designer outlet / mall visit",
                     "Antique bazaar exploration", "Souvenir shopping at port area",
                     "Night street market"],
    "Mountains":    ["Sunrise hike to a peak viewpoint", "Cable car / gondola ride",
                     "High-altitude lake visit", "Village walk through local farming community",
                     "Campfire night under the stars"],
    "Pilgrimage":   ["Dawn aarti at riverside ghat", "Temple complex tour with guide",
                     "Sacred bathing ritual", "Meditation session at ashram",
                     "Prasad (blessed food) at main shrine"],
    "Photography":  ["Golden hour shoot at main landmark", "Street photography in old quarter",
                     "Wildlife / nature photography walk", "Architecture photography tour",
                     "Sunset viewpoint with panoramic vista"],
    "Eco-Tourism":  ["Mangrove kayaking tour", "Organic farm visit and meal",
                     "Conservation volunteering activity", "Guided nature trail",
                     "Zero-waste eco-lodge experience"],
}

TIME_OF_DAY = ["🌅 Morning", "☀️ Afternoon", "🌙 Evening"]

DAY_THEMES = [
    "Arrival & Orientation",
    "History & Heritage",
    "Nature & Outdoors",
    "Local Culture & Food",
    "Adventure & Activities",
    "Hidden Gems & Offbeat",
    "Relaxation & Leisure",
    "Markets & Shopping",
    "Scenic Drives & Viewpoints",
    "Spiritual & Wellness",
    "Day Trip to Nearby Town",
    "Photography & Art Walk",
    "Beach / Riverside Day",
    "Cooking & Cuisine",
    "Departure Day",
]


def build_mock_itinerary(destination: str, duration: int,
                         group_type: str = "solo",
                         budget_level: str = "mid-range",
                         interests: list = None,
                         notes: str = "") -> str:
    """
    Build a complete, day-accurate mock itinerary.
    Called directly from api_generate_itinerary so the response
    always matches the requested number of days.
    """
    interests = interests or []
    dest_key = destination.lower().split(",")[0].strip()

    # Find best matching destination data
    data = None
    for key, val in DESTINATION_DATA.items():
        if key in dest_key or dest_key in key:
            data = val
            dest_key = key
            break

    # Fallback generic data if destination not in our DB
    if not data:
        data = {
            "emoji": "✈️", "country": "World", "currency": "USD",
            "highlights": [f"{destination} Old Town", f"{destination} National Museum",
                           f"{destination} Waterfront", "Local Market", "Viewpoint Hill",
                           "Heritage Temple / Church", "Botanical Gardens", "Art Gallery",
                           "Scenic Coastal Walk", "Food District"],
            "restaurants": [f"Best local restaurant in {destination}", "Street food market",
                            "Rooftop dining with city view", "Traditional cuisine experience"],
            "hotels": {
                "budget": f"Budget hostel in {destination} ($20-40/night)",
                "mid-range": f"3-star hotel in {destination} ($70-130/night)",
                "luxury": f"5-star luxury resort in {destination} ($250+/night)",
            },
            "transport": "Local buses, metro/subway, ride-hailing apps, walking in city centre",
            "costs": {"budget": "$40-60/day", "mid-range": "$100-150/day", "luxury": "$300+/day"},
            "tips": f"Research local customs before visiting {destination}. Always carry some local currency.",
            "best_season": "Check destination-specific travel guides for best timing.",
        }

    highlights = data["highlights"]
    restaurants = data["restaurants"]
    hotel = data["hotels"].get(budget_level, data["hotels"]["mid-range"])
    cost_per_day = data["costs"].get(budget_level, data["costs"]["mid-range"])
    transport = data["transport"]
    tips = data["tips"]
    best_season = data["best_season"]
    currency = data.get("currency", "USD")

    # Pick relevant interest activities
    selected_activities: list = []
    for interest in interests:
        acts = INTEREST_ACTIVITIES.get(interest, [])
        selected_activities.extend(acts)
    # Pad with highlights if not enough
    while len(selected_activities) < duration * 3:
        selected_activities.extend(highlights)

    # Build day-by-day plan
    lines = []
    lines.append(f"{data['emoji']} **{duration}-Day {destination} Itinerary**")
    lines.append(f"*{group_type.title()} travel · {budget_level.title()} budget · Best season: {best_season}*\n")

    # Hotel recommendation
    lines.append(f"🏨 **Recommended Stay:** {hotel}")
    lines.append(f"💰 **Daily Budget Estimate:** {cost_per_day} per person\n")

    # Day-wise schedule
    act_idx = 0
    highlight_idx = 0
    for day in range(1, duration + 1):
        theme = DAY_THEMES[min(day - 1, len(DAY_THEMES) - 1)]
        if day == duration and duration > 1:
            theme = "Departure Day"
        lines.append(f"---\n## Day {day}: {theme}\n")

        if day == 1:
            lines.append(f"**🌅 Morning:**")
            lines.append(f"- Arrive at {destination} and check in to {hotel}")
            lines.append(f"- Freshen up and have breakfast at a local café")
            lines.append(f"- Orientation walk around the neighbourhood\n")
            lines.append(f"**☀️ Afternoon:**")
            lines.append(f"- Visit {highlights[highlight_idx % len(highlights)]}")
            highlight_idx += 1
            lines.append(f"- Explore {highlights[highlight_idx % len(highlights)]}")
            highlight_idx += 1
            lines.append(f"- Stop for lunch at {restaurants[0]}\n")
            lines.append(f"**🌙 Evening:**")
            lines.append(f"- Sunset stroll and photography at the main square")
            lines.append(f"- Welcome dinner at {restaurants[1] if len(restaurants) > 1 else restaurants[0]}")
            lines.append(f"- Rest and plan tomorrow's activities\n")

        elif day == duration and duration > 1:
            lines.append(f"**🌅 Morning:**")
            lines.append(f"- Last breakfast at the hotel / favourite café")
            lines.append(f"- Quick souvenir shopping at the local market")
            lines.append(f"- Visit any missed attraction: {highlights[highlight_idx % len(highlights)]}\n")
            highlight_idx += 1
            lines.append(f"**☀️ Afternoon:**")
            lines.append(f"- Check out from hotel, store luggage if needed")
            lines.append(f"- Farewell lunch at {restaurants[min(2, len(restaurants)-1)]}")
            lines.append(f"- Head to airport / station\n")
            lines.append(f"**🌙 Evening:**")
            lines.append(f"- Depart from {destination}")
            lines.append(f"- Safe travels! 🌟\n")

        else:
            # Regular day — 3 activities per time slot
            for tod in TIME_OF_DAY:
                lines.append(f"**{tod}:**")
                # Primary: interest activity
                if selected_activities and act_idx < len(selected_activities):
                    lines.append(f"- {selected_activities[act_idx % len(selected_activities)]}")
                    act_idx += 1
                # Secondary: destination highlight
                lines.append(f"- {highlights[highlight_idx % len(highlights)]}")
                highlight_idx += 1
                # Meal suggestion mid-day
                if "Afternoon" in tod:
                    lines.append(f"- Lunch at {restaurants[day % len(restaurants)]}")
                elif "Evening" in tod:
                    lines.append(f"- Dinner at {restaurants[(day + 1) % len(restaurants)]}")
                lines.append("")

    # Budget table
    lines.append("---\n## 💰 Estimated Budget Breakdown\n")
    budget_data = {
        "budget":    {"Flights": "$150-300", "Hotel/night": "$20-50",  "Food/day": "$15-25",
                      "Transport": "$5-10",  "Sightseeing": "$10-20",  "Total/day": "$50-100"},
        "mid-range": {"Flights": "$400-700", "Hotel/night": "$70-130", "Food/day": "$40-70",
                      "Transport": "$15-25", "Sightseeing": "$30-50",  "Total/day": "$150-200"},
        "luxury":    {"Flights": "$800+",    "Hotel/night": "$200+",   "Food/day": "$100+",
                      "Transport": "$50+",   "Sightseeing": "$80+",    "Total/day": "$400+"},
    }
    bd = budget_data.get(budget_level, budget_data["mid-range"])
    lines.append("| Category | Estimated Cost |")
    lines.append("|----------|---------------|")
    for cat, val in bd.items():
        lines.append(f"| {cat} | {val} |")
    lines.append("")

    # Transport tips
    lines.append("---\n## 🚌 Getting Around\n")
    lines.append(f"- {transport}\n")

    # Hotel options
    lines.append("## 🏨 Where to Stay\n")
    for tier, h in data["hotels"].items():
        marker = "⭐" if tier == budget_level else "  "
        lines.append(f"- {marker} **{tier.title()}:** {h}")
    lines.append("")

    # Packing tips
    lines.append("---\n## 🧳 Quick Packing List\n")
    lines.append("- ✅ Passport / valid ID + visa (if required)")
    lines.append("- ✅ Travel insurance documents")
    lines.append("- ✅ Comfortable walking shoes")
    lines.append("- ✅ Weather-appropriate clothing")
    lines.append("- ✅ Universal power adapter")
    lines.append("- ✅ Power bank (10,000 mAh+)")
    lines.append("- ✅ Sunscreen SPF 50+ and insect repellent")
    lines.append("- ✅ Basic medicines and first-aid kit")
    if notes:
        lines.append(f"\n📝 **Your special request noted:** {notes}")
    lines.append("")

    # Travel tips
    lines.append("---\n## 💡 Expert Travel Tips\n")
    lines.append(f"- {tips}")
    lines.append(f"- Best time to visit: **{best_season}**")
    lines.append(f"- Currency: **{currency}** — carry some cash for local markets")
    if group_type == "couple":
        lines.append("- ❤️ Book candlelit dinners in advance for a romantic experience")
    elif group_type == "family":
        lines.append("- 👨‍👩‍👧 Ask hotels for family rooms — often better value than two separate rooms")
    elif group_type == "group":
        lines.append("- 👥 Many attractions offer group discounts — always ask!")
    elif group_type == "solo":
        lines.append("- 🧍 Join free walking tours to meet fellow travellers and get local tips")
    lines.append("\n✈️ **Have an amazing trip to " + destination + "! Safe travels and enjoy every moment!**")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# MOCK RESPONSE GENERATOR  (used for chat — when watsonx credentials absent)
# ─────────────────────────────────────────────────────────────────────────────
def mock_travel_response(user_message: str) -> str:
    """
    Smart chat mock — detects intent and destination from the message
    and returns a fully useful, detailed response.
    """
    msg = user_message.lower()

    # ── Destination detection ──
    dest_map = {
        "paris": "paris", "france": "paris",
        "goa": "goa",
        "bali": "bali", "indonesia": "bali",
        "rajasthan": "rajasthan", "jaipur": "rajasthan", "jodhpur": "rajasthan",
        "udaipur": "rajasthan", "jaisalmer": "rajasthan",
        "tokyo": "tokyo", "japan": "tokyo", "kyoto": "tokyo",
        "maldives": "maldives",
        "kerala": "kerala", "alleppey": "kerala", "munnar": "kerala", "kochi": "kerala",
        "manali": "manali", "himachal": "manali", "shimla": "manali",
        "dubai": "dubai", "uae": "dubai",
        "ladakh": "ladakh", "leh": "ladakh", "pangong": "ladakh",
        "dharmshala": "manali", "dharamshala": "manali", "mcleod": "manali",
        "mussoorie": "manali", "nainital": "manali", "uttarakhand": "manali",
        "rishikesh": "manali", "haridwar": "manali", "dehradun": "manali",
        "darjeeling": "manali", "sikkim": "manali",
        "andaman": "kerala", "lakshadweep": "maldives",
        "agra": "rajasthan", "taj mahal": "rajasthan", "varanasi": "rajasthan",
        "mumbai": "goa", "pune": "goa", "kolkata": "goa",
        "bangkok": "bali", "thailand": "bali", "phuket": "bali",
        "singapore": "dubai", "malaysia": "bali", "vietnam": "bali",
        "europe": "paris", "london": "paris", "rome": "paris", "barcelona": "paris",
        "new york": "dubai", "usa": "dubai", "america": "dubai",
        "swiss": "manali", "switzerland": "manali",
    }
    detected_dest = None
    detected_raw = None  # the raw keyword found, for display
    for keyword, dest in dest_map.items():
        if keyword in msg:
            detected_dest = dest
            detected_raw = keyword
            break

    # ── Itinerary / trip planning intent ──
    # Extract duration if mentioned: "7 day", "7-day", "one week", "5 days"
    import re
    duration_match = re.search(r'(\d+)[\s-]?day', msg)
    week_match = re.search(r'(\d+)[\s-]?week', msg)
    duration = 5  # default
    if duration_match:
        duration = int(duration_match.group(1))
    elif week_match:
        duration = int(week_match.group(1)) * 7

    is_itinerary_request = any(w in msg for w in [
        "itinerary", "plan", "trip plan", "schedule", "day by day",
        "day-by-day", "travel plan", "days in", "week in", "days to",
        "trip to", "visit", "travel to", "going to", "travel guide",
        "recommendations", "recommend", "suggest", "best places",
    ])

    # Try to extract an explicit destination name from the message if not in dest_map
    # e.g. "Plan a trip to Dharmshala" → "Dharmshala"
    explicit_dest_match = re.search(
        r'(?:trip to|visit|travel to|going to|plan.*?to|itinerary.*?for|guide.*?for|in|about)\s+([A-Za-z][A-Za-z\s]{2,25}?)(?:\s*[,\.\?!]|$)',
        msg, re.IGNORECASE
    )
    explicit_dest = None
    if explicit_dest_match:
        candidate = explicit_dest_match.group(1).strip().title()
        # Only use it if it's not a common stop-word phrase
        stop = {"Me", "My", "Trip", "The", "A", "An", "Some", "Any", "All",
                "Good", "Best", "Top", "Great", "Nice", "Perfect", "Ideal"}
        if candidate and candidate not in stop and len(candidate) > 2:
            explicit_dest = candidate

    # If asking for an itinerary with a detected destination → generate full plan
    if is_itinerary_request and detected_dest:
        dest_name = detected_raw.title() if detected_raw else detected_dest.title()
        return build_mock_itinerary(dest_name, duration)

    # Itinerary request for an unknown destination — still generate a plan
    if is_itinerary_request and explicit_dest:
        return build_mock_itinerary(explicit_dest, duration)

    # If asking about a destination generically (not full itinerary) → give overview
    if detected_dest and not is_itinerary_request:
        data = DESTINATION_DATA[detected_dest]
        dest_display = detected_dest.title()
        top5 = data["highlights"][:5]
        return (
            f"{data['emoji']} **{dest_display}, {data['country']} — Travel Overview**\n\n"
            f"**🌟 Top Attractions:**\n"
            + "\n".join(f"- {h}" for h in top5) + "\n\n"
            f"**🏨 Where to Stay:**\n"
            f"- Budget: {data['hotels']['budget']}\n"
            f"- Mid-Range: {data['hotels']['mid-range']}\n"
            f"- Luxury: {data['hotels']['luxury']}\n\n"
            f"**💰 Daily Cost Estimate:**\n"
            f"- Budget: {data['costs']['budget']} | Mid-Range: {data['costs']['mid-range']} | Luxury: {data['costs']['luxury']}\n\n"
            f"**🚌 Getting Around:** {data['transport']}\n\n"
            f"**📅 Best Time to Visit:** {data['best_season']}\n\n"
            f"**💡 Top Tip:** {data['tips']}\n\n"
            f"Would you like me to create a full day-by-day itinerary for {dest_display}? "
            f"Just tell me how many days you have and your budget!"
        )

    # Generic destination mentioned but no itinerary intent — give an overview using explicit name
    if explicit_dest and not is_itinerary_request:
        return (
            f"✈️ **{explicit_dest} — Travel Overview**\n\n"
            f"Great choice! Here's a quick overview to help you plan your trip to {explicit_dest}:\n\n"
            f"**🌟 What to Explore:**\n"
            f"- The old town / heritage quarter\n"
            f"- Local markets and bazaars\n"
            f"- Scenic viewpoints and nature spots\n"
            f"- Cultural landmarks and museums\n"
            f"- Signature local cuisine\n\n"
            f"**🏨 Accommodation Options:**\n"
            f"- Budget: Hostels & guesthouses (~$15–40/night)\n"
            f"- Mid-Range: 3-star hotels (~$60–120/night)\n"
            f"- Luxury: Premium resorts (~$200+/night)\n\n"
            f"**💰 Estimated Daily Budget:**\n"
            f"- Budget traveller: $30–60/day\n"
            f"- Comfortable travel: $80–150/day\n"
            f"- Luxury: $250+/day\n\n"
            f"**📅 Best Time to Visit:** Check local weather — generally spring and autumn offer ideal conditions.\n\n"
            f"**💡 Tip:** Book accommodation and transport in advance during peak season.\n\n"
            f"Would you like me to build a **complete day-by-day itinerary** for {explicit_dest}? "
            f"Just tell me how many days and your travel style!"
        )

    # ── Mountains / trekking / hill stations generic topic ──
    if any(w in msg for w in ["mountain", "mountains", "trek", "trekking", "hiking", "hill station",
                               "himalayas", "himalaya", "altitude", "snow", "peaks"]):
        return (
            "🏔️ **Mountains & Trekking Travel Guide**\n\n"
            "**🇮🇳 Top Indian Mountain Destinations:**\n"
            "- **Manali, Himachal Pradesh** — Rohtang Pass, Solang Valley, Beas rafting\n"
            "- **Ladakh** — Pangong Lake, Nubra Valley, Khardung La Pass\n"
            "- **Dharamshala / McLeod Ganj** — Triund trek, Tibetan culture, Dalai Lama temple\n"
            "- **Rishikesh** — White water rafting, yoga capital, Haridwar day trip\n"
            "- **Darjeeling** — Tiger Hill sunrise, tea gardens, toy train ride\n"
            "- **Mussoorie** — Kempty Falls, Gun Hill, scenic walks\n"
            "- **Nainital** — Naini Lake, Tiffin Top, Jim Corbett nearby\n\n"
            "**🌍 International Mountain Picks:**\n"
            "- **Nepal** — Everest Base Camp, Annapurna Circuit (no visa for Indians)\n"
            "- **Swiss Alps** — Zermatt, Interlaken, Jungfrau\n"
            "- **Patagonia (Chile/Argentina)** — Torres del Paine, dramatic peaks\n\n"
            "**🎒 Essential Trekking Packing List:**\n"
            "- ✅ Layered clothing (thermals + fleece + windproof jacket)\n"
            "- ✅ Sturdy trekking boots (broken in before the trip)\n"
            "- ✅ Trekking poles for steep descents\n"
            "- ✅ First aid kit + altitude sickness pills (Diamox)\n"
            "- ✅ Power bank — cold kills phone battery fast\n"
            "- ✅ Sunscreen SPF 50+ — UV is intense at altitude\n\n"
            "**⚠️ Altitude Safety Tips:**\n"
            "- Acclimatise for 1–2 days above 3,000m before ascending further\n"
            "- Stay hydrated — drink 3–4 litres of water daily\n"
            "- Descend immediately if you get severe headache, vomiting, or confusion\n\n"
            "Which mountain destination would you like a detailed itinerary for? 🏔️"
        )

    # ── Budget / cost questions ──
    if any(w in msg for w in ["budget", "cost", "how much", "price", "expense", "cheap", "afford"]):
        dest_hint = (explicit_dest or (detected_dest.title() if detected_dest else "a popular destination"))
        return (
            f"💰 **Travel Budget Guide — {dest_hint}**\n\n"
            "Here is a typical cost breakdown for a 7-day trip:\n\n"
            "| Category | Budget | Mid-Range | Luxury |\n"
            "|----------|--------|-----------|--------|\n"
            "| Flights (return) | $200–400 | $500–900 | $1,200+ |\n"
            "| Hotel (7 nights) | $140–280 | $490–910 | $2,100+ |\n"
            "| Food (7 days) | $70–140 | $280–490 | $700+ |\n"
            "| Sightseeing | $30–60 | $100–200 | $350+ |\n"
            "| Local Transport | $20–40 | $70–120 | $250+ |\n"
            "| Miscellaneous | $30–50 | $60–100 | $200+ |\n"
            "| **Total (7 days)** | **$490–970** | **$1,500–2,720** | **$4,800+** |\n\n"
            "**💡 Top Money-Saving Tips:**\n"
            "- Book flights 6–8 weeks in advance for up to 40% savings\n"
            "- Travel shoulder season (spring/autumn) — fewer crowds, lower prices\n"
            "- Use local transport (metro/bus) over taxis\n"
            "- Eat at local restaurants, not tourist traps\n"
            "- Buy city passes for multiple attractions at a discount\n"
            "- Book accommodation with free breakfast included\n\n"
            "Want a personalised budget breakdown for a specific destination? Just ask!"
        )

    # ── Packing list questions ──
    if any(w in msg for w in ["pack", "packing", "checklist", "luggage", "bag", "what to bring", "carry"]):
        return (
            "🧳 **Complete Travel Packing Checklist**\n\n"
            "**📄 Essential Documents**\n"
            "- ✅ Passport (valid 6+ months after travel date)\n"
            "- ✅ Visa (check requirements at embassy website)\n"
            "- ✅ Travel insurance policy (print + digital copy)\n"
            "- ✅ Flight & hotel confirmations\n"
            "- ✅ Emergency contacts & hotel addresses\n"
            "- ✅ International driving permit (if hiring a car)\n"
            "- ✅ Copies of all documents stored in cloud\n\n"
            "**👕 Clothing (7–10 day trip)**\n"
            "- ✅ 5–6 versatile tops / shirts\n"
            "- ✅ 3 bottoms (trousers/jeans/shorts)\n"
            "- ✅ 1 smart outfit for dinners\n"
            "- ✅ Comfortable walking shoes (broken in!)\n"
            "- ✅ Sandals or flip-flops\n"
            "- ✅ Light jacket / windbreaker\n"
            "- ✅ Swimwear (beach or pool destinations)\n"
            "- ✅ Rain poncho / compact umbrella\n\n"
            "**💊 Health & Safety**\n"
            "- ✅ Prescription medicines (+ 3-day extra supply)\n"
            "- ✅ Pain reliever, antihistamine, anti-diarrhoeal\n"
            "- ✅ Sunscreen SPF 50+, after-sun lotion\n"
            "- ✅ Insect repellent (tropical destinations)\n"
            "- ✅ Hand sanitiser, face masks\n"
            "- ✅ Small first-aid kit (plasters, bandages)\n\n"
            "**🔌 Electronics**\n"
            "- ✅ Universal travel adapter\n"
            "- ✅ Power bank (20,000 mAh recommended)\n"
            "- ✅ Phone charger + charging cables\n"
            "- ✅ Camera + spare memory cards\n"
            "- ✅ Noise-cancelling earphones\n"
            "- ✅ Portable WiFi hotspot (or local SIM plan)\n\n"
            "**🎒 Miscellaneous**\n"
            "- ✅ Reusable water bottle\n"
            "- ✅ Travel pillow & eye mask (long flights)\n"
            "- ✅ Small backpack / day bag\n"
            "- ✅ Padlock for hostel lockers\n"
            "- ✅ Local currency (small bills for markets)\n\n"
            "💡 **Pro Tip:** Roll your clothes instead of folding to save 30% space!\n"
            "Need a destination-specific packing list? Tell me where you're going!"
        )

    # ── Hotel / accommodation questions ──
    if any(w in msg for w in ["hotel", "stay", "accommodation", "hostel", "resort", "airbnb", "where to stay"]):
        return (
            "🏨 **Hotel & Accommodation Guide**\n\n"
            "**💎 Luxury (5-star, $200–$500+/night)**\n"
            "- Oberoi Hotels (India) — iconic heritage palaces\n"
            "- Aman Resorts (worldwide) — ultra-exclusive and secluded\n"
            "- Four Seasons / Marriott — globally consistent luxury\n"
            "- Taj Hotels (India) — heritage and modern properties\n\n"
            "**💳 Mid-Range (3–4 star, $50–$200/night)**\n"
            "- ibis / Novotel — reliable, great locations worldwide\n"
            "- WelcomHeritage (India) — heritage havelis and forts\n"
            "- Holiday Inn / Radisson — consistent quality globally\n"
            "- Boutique guesthouses — often better value and experience\n\n"
            "**💵 Budget ($10–$50/night)**\n"
            "- Zostel (India) — best backpacker hostels across India\n"
            "- Generator Hostels (Europe) — social, safe, central\n"
            "- Booking.com / Hostelworld for verified reviews\n"
            "- Guesthouses near tourist areas — local, authentic, cheap\n\n"
            "**📱 Best Booking Platforms**\n"
            "- Booking.com — best for hotels worldwide\n"
            "- Airbnb — great for apartments and unique stays\n"
            "- Hostelworld — best for budget hostels\n"
            "- MakeMyTrip / Goibibo — best for India bookings\n\n"
            "**💡 Tips:**\n"
            "- Book 2–4 weeks ahead for mid-range, 2–3 months for luxury\n"
            "- Always read recent reviews (last 3 months)\n"
            "- Ask for free upgrades at check-in (works 30% of the time!)\n\n"
            "Want hotel recommendations for a specific destination? Just tell me where!"
        )

    # ── Safety questions ──
    if any(w in msg for w in ["safe", "safety", "danger", "scam", "warning", "emergency", "insurance", "solo female"]):
        return (
            "🛡️ **Travel Safety Guide**\n\n"
            "**📱 Essential Emergency Numbers to Save**\n"
            "- Your country's embassy (look up before travel)\n"
            "- Local police: 100 (India), 999 (UK), 911 (USA), 112 (Europe)\n"
            "- Travel insurance helpline (on your policy card)\n"
            "- Hotel front desk number\n"
            "- Nearest hospital / clinic\n\n"
            "**🏥 Health Precautions**\n"
            "- Get travel insurance with medical coverage (minimum $100,000)\n"
            "- Check vaccination requirements 6 weeks before travel\n"
            "- Carry a basic first-aid kit and all prescriptions\n"
            "- Drink bottled water in developing countries\n"
            "- Avoid uncooked street food in high-risk areas\n\n"
            "**🚨 Common Scams to Watch Out For**\n"
            "- Taxi overcharging — always agree on fare or use metered cabs\n"
            "- 'Closed attraction' redirect scams — ignore strangers who say it's closed\n"
            "- Fake tour operators — book through verified platforms only\n"
            "- ATM skimming — use bank ATMs inside buildings\n"
            "- Distraction theft at tourist spots — keep bags in front\n\n"
            "**👩 Solo Female Travel Safety**\n"
            "- Stay in well-reviewed hostels with lockers and common areas\n"
            "- Share itinerary with someone at home\n"
            "- Use ride-hailing apps (Uber/Ola) instead of random taxis\n"
            "- Trust your instincts — leave any situation that feels wrong\n"
            "- Dress according to local customs to avoid unwanted attention\n\n"
            "**📋 Before You Go Checklist**\n"
            "- ✅ Register with your embassy's travel registration program\n"
            "- ✅ Make copies of all documents (cloud + paper)\n"
            "- ✅ Share your itinerary with family / friends\n"
            "- ✅ Download offline maps (Google Maps offline works great)\n"
            "- ✅ Know the local emergency numbers\n\n"
            "Stay safe and smart — most destinations are much safer than headlines suggest! ✈️"
        )

    # ── Visa questions ──
    if any(w in msg for w in ["visa", "passport", "entry", "permit", "immigration"]):
        return (
            "📋 **Visa & Entry Requirements Guide**\n\n"
            "**🌏 Popular Visa-Free / Visa-on-Arrival Countries for Indian Passport:**\n"
            "- 🇹🇭 Thailand — Visa on arrival (30 days, free)\n"
            "- 🇮🇩 Indonesia / Bali — Visa on arrival ($35, 30 days)\n"
            "- 🇲🇻 Maldives — Free on arrival (30 days)\n"
            "- 🇳🇵 Nepal — Free for Indians (no visa needed)\n"
            "- 🇸🇷 Sri Lanka — E-visa ($20, easy online process)\n"
            "- 🇲🇾 Malaysia — Visa-free (30 days)\n"
            "- 🇸🇬 Singapore — Visa required but easy e-visa\n"
            "- 🇦🇪 UAE / Dubai — Visa on arrival for many nationalities\n\n"
            "**🇪🇺 Schengen Visa (Europe — 26 countries):**\n"
            "- Apply at the embassy of your first destination\n"
            "- Requires: 3 months bank statements, travel insurance, hotel bookings\n"
            "- Processing: 15–30 days\n"
            "- Cost: €80 (~₹7,000)\n\n"
            "**🇺🇸 USA / 🇬🇧 UK / 🇨🇦 Canada:**\n"
            "- Require a full visa application well in advance\n"
            "- Book well in advance (6–8 weeks minimum)\n"
            "- Strong financial proof and ties to home country needed\n\n"
            "**💡 Visa Tips:**\n"
            "- Always apply 6–8 weeks before travel\n"
            "- Check passport validity — must be valid 6 months after travel\n"
            "- Use official embassy websites only — avoid third-party agents\n"
            "- Overstaying a visa can result in bans — always respect limits\n\n"
            "Which destination's visa would you like more details on?"
        )

    # ── Transport questions ──
    if any(w in msg for w in ["flight", "train", "transport", "bus", "how to reach", "getting there", "travel to"]):
        return (
            "✈️ **Travel & Transport Guide**\n\n"
            "**✈️ Flights — How to Find Cheap Tickets:**\n"
            "- Use Google Flights or Skyscanner for price comparison\n"
            "- Book 6–8 weeks ahead for domestic, 3–4 months for international\n"
            "- Tuesday and Wednesday departures are often cheaper\n"
            "- Set price alerts on Google Flights and Kayak\n"
            "- Consider nearby airports for big savings\n\n"
            "**🚂 Train Travel (India):**\n"
            "- Book on IRCTC.co.in — book as soon as Tatkal opens (8am, 1 day prior)\n"
            "- Rajdhani / Shatabdi for fast inter-city travel\n"
            "- Vande Bharat Express for modern comfortable travel\n"
            "- IRCTC Air for flight + train combo bookings\n\n"
            "**🚌 Long-Distance Bus:**\n"
            "- redBus.in for India bus bookings\n"
            "- FlixBus for Europe (very affordable)\n"
            "- Greyhound for USA, National Express for UK\n\n"
            "**🚗 Local Transport Tips:**\n"
            "- Use Uber / Ola / Grab (Southeast Asia) for rides\n"
            "- Get a metro day pass for cities — much cheaper\n"
            "- Rent a scooter in Bali / Goa / SE Asia (₹300-500/day)\n"
            "- Walking is best for old towns — you discover more!\n\n"
            "**💡 Money-Saving Tips:**\n"
            "- Collect airline miles with a travel credit card\n"
            "- Sign up for airline newsletters for flash sales\n"
            "- Travel with hand luggage only to skip baggage fees\n\n"
            "Which destination do you need transport advice for?"
        )

    # ── Greeting / general ──
    return (
        "🌍 **Welcome to AI Travel Planner!**\n\n"
        "I'm your intelligent AI travel companion, ready to plan your perfect trip!\n\n"
        "**Here's what I can help you with:**\n\n"
        "🗺️ **Destination Guides** — Paris, Goa, Bali, Rajasthan, Tokyo, Maldives, Kerala, Dubai, Ladakh and more\n"
        "📅 **Day-by-Day Itineraries** — Tell me your destination + duration and I'll build the full plan\n"
        "💰 **Budget Planning** — Detailed cost breakdowns for any travel style\n"
        "🏨 **Hotel Recommendations** — Luxury, mid-range, and budget stays\n"
        "✈️ **Flights & Transport** — How to get there and get around\n"
        "🧳 **Packing Checklists** — Never forget anything important again\n"
        "🛡️ **Safety & Visa Info** — Travel advisories and entry requirements\n\n"
        "**Try asking me:**\n"
        "- *\"Plan a 7-day trip to Paris\"*\n"
        "- *\"What is the budget for a Maldives holiday?\"*\n"
        "- *\"Best time to visit Rajasthan\"*\n"
        "- *\"Packing list for a beach trip\"*\n\n"
        "**Where would you like to go? ✈️**"
    )


# ─────────────────────────────────────────────────────────────────────────────
# AI RESPONSE FUNCTION
# ─────────────────────────────────────────────────────────────────────────────
def get_ai_response(user_message: str, conversation_history: list) -> str:
    """
    Query IBM watsonx.ai Granite model with the travel agent system prompt.
    Falls back to mock_travel_response when credentials are not configured.
    """
    if not watsonx_model:
        return mock_travel_response(user_message)

    # Build conversation context (last 6 turns)
    history_text = ""
    for turn in conversation_history[-6:]:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        if role == "user":
            history_text += f"User: {content}\n"
        else:
            history_text += f"Assistant: {content}\n"

    prompt = f"""{AGENT_INSTRUCTIONS}

---
Previous conversation:
{history_text}
---
User: {user_message}
Assistant:"""

    try:
        response = watsonx_model.generate_text(prompt=prompt)
        return response.strip() if response else mock_travel_response(user_message)
    except Exception as exc:
        logger.error("watsonx.ai generation error: %s", exc)
        return mock_travel_response(user_message)


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: Session Initialisation
# ─────────────────────────────────────────────────────────────────────────────
def init_session():
    """Ensure session keys exist."""
    session.setdefault("user_name", "Traveller")
    session.setdefault("chat_history", [])
    session.setdefault("trips", [])
    session.setdefault("favorites", [])
    session.setdefault("preferences", {
        "travel_style": "mid-range",
        "group_type": "solo",
        "interests": [],
        "currency": "USD"
    })


# ─────────────────────────────────────────────────────────────────────────────
# ROUTES — PAGES
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    """Landing page."""
    init_session()
    destinations = [
        {"name": "Paris", "country": "France", "image": "paris.jpg",
         "tag": "Romantic", "rating": 4.8, "emoji": "🗼"},
        {"name": "Goa", "country": "India", "image": "goa.jpg",
         "tag": "Beach", "rating": 4.7, "emoji": "🏖️"},
        {"name": "Bali", "country": "Indonesia", "image": "bali.jpg",
         "tag": "Cultural", "rating": 4.9, "emoji": "🌴"},
        {"name": "Rajasthan", "country": "India", "image": "rajasthan.jpg",
         "tag": "Heritage", "rating": 4.8, "emoji": "🏰"},
        {"name": "Swiss Alps", "country": "Switzerland", "image": "swiss.jpg",
         "tag": "Adventure", "rating": 4.9, "emoji": "🏔️"},
        {"name": "Maldives", "country": "Maldives", "image": "maldives.jpg",
         "tag": "Luxury", "rating": 5.0, "emoji": "🏝️"},
        {"name": "Kyoto", "country": "Japan", "image": "kyoto.jpg",
         "tag": "Cultural", "rating": 4.8, "emoji": "⛩️"},
        {"name": "Manali", "country": "India", "image": "manali.jpg",
         "tag": "Mountains", "rating": 4.6, "emoji": "🏔️"},
    ]
    return render_template("index.html", destinations=destinations)


@app.route("/chat")
def chat():
    """AI Chat assistant page."""
    init_session()
    return render_template("chat.html", chat_history=session.get("chat_history", []))


@app.route("/itinerary")
def itinerary():
    """Itinerary generator page."""
    init_session()
    return render_template("itinerary.html")


@app.route("/dashboard")
def dashboard():
    """Travel dashboard page."""
    init_session()
    trips = session.get("trips", [])
    return render_template("dashboard.html", trips=trips)


@app.route("/trips")
def trips():
    """Saved trips and travel history page."""
    init_session()
    trips_list = session.get("trips", [])
    return render_template("trips.html", trips=trips_list)


@app.route("/profile")
def profile():
    """User profile and preferences page."""
    init_session()
    return render_template("profile.html",
                           user_name=session.get("user_name", "Traveller"),
                           preferences=session.get("preferences", {}))


@app.route("/faq")
def faq():
    """FAQ page."""
    faqs = [
        {"q": "How does the AI Travel Planner work?",
         "a": "Our AI uses IBM watsonx.ai Granite models to understand your travel preferences and generate personalised itineraries, recommendations, and travel tips in real-time."},
        {"q": "Can I plan both domestic and international trips?",
         "a": "Absolutely! We specialise in both Indian domestic travel and international destinations. Just tell the AI where you'd like to go."},
        {"q": "How accurate are the budget estimates?",
         "a": "Budget estimates are based on current travel data and are indicative. Actual prices may vary based on season, availability, and booking time."},
        {"q": "Can the AI generate a day-wise itinerary?",
         "a": "Yes! Simply provide your destination, travel dates, group size, budget, and interests — the AI will generate a detailed day-by-day itinerary."},
        {"q": "Is my data saved securely?",
         "a": "Trip data is stored in your browser session. We do not store personal data on our servers without your consent."},
        {"q": "Can I save multiple trips?",
         "a": "Yes! You can save unlimited trips from the chat or itinerary pages and manage them in the 'My Trips' section."},
        {"q": "Does it support group travel planning?",
         "a": "Yes! Specify your group size and the AI will adjust recommendations for group discounts, larger accommodations, and group activities."},
        {"q": "What currencies does the budget planner support?",
         "a": "The AI provides estimates in USD by default, but you can ask for estimates in INR, EUR, GBP, or any other currency."},
        {"q": "How do I get visa information?",
         "a": "Ask the AI directly: 'What visa do I need for [country] from [your country]?' and it will provide up-to-date visa requirements."},
        {"q": "Can I get eco-friendly travel recommendations?",
         "a": "Yes! The AI is trained to suggest sustainable travel options, eco-certified hotels, and responsible tourism practices."},
    ]
    return render_template("faq.html", faqs=faqs)


# ─────────────────────────────────────────────────────────────────────────────
# ROUTES — API ENDPOINTS
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/api/chat", methods=["POST"])
def api_chat():
    """Handle chat messages and return AI responses."""
    init_session()
    data = request.get_json(silent=True) or {}
    user_message = data.get("message", "").strip()

    if not user_message:
        return jsonify({"error": "Message cannot be empty."}), 400
    if len(user_message) > 2000:
        return jsonify({"error": "Message too long (max 2000 characters)."}), 400

    history = session.get("chat_history", [])
    history.append({"role": "user", "content": user_message,
                    "timestamp": datetime.now().strftime("%H:%M")})

    ai_response = get_ai_response(user_message, history)

    history.append({"role": "assistant", "content": ai_response,
                    "timestamp": datetime.now().strftime("%H:%M")})
    session["chat_history"] = history[-40:]  # keep last 40 messages

    return jsonify({
        "response": ai_response,
        "timestamp": datetime.now().strftime("%H:%M")
    })


@app.route("/api/generate-itinerary", methods=["POST"])
def api_generate_itinerary():
    """Generate a detailed itinerary based on form inputs."""
    init_session()
    data = request.get_json(silent=True) or {}

    destination  = data.get("destination", "").strip()
    duration_raw = data.get("duration", "7")
    group_type   = data.get("group_type", "solo")
    budget_level = data.get("budget", "mid-range")
    interests    = data.get("interests", [])
    start_date   = data.get("start_date", "")
    notes        = data.get("notes", "").strip()

    if not destination:
        return jsonify({"error": "Please provide a destination."}), 400

    # Ensure duration is always a valid integer — default 7 if invalid
    try:
        duration = max(1, min(30, int(duration_raw)))
    except (ValueError, TypeError):
        duration = 7

    if watsonx_model:
        # IBM Granite available — build a strict prompt that enforces the full day count
        interests_str = ", ".join(interests) if interests else "general sightseeing"
        prompt_message = (
            f"Create a COMPLETE {duration}-day travel itinerary for {destination}. "
            f"You MUST include all {duration} days numbered Day 1 through Day {duration}. "
            f"Travel style: {group_type}, Budget: {budget_level}, "
            f"Interests: {interests_str}. "
            + (f"Start date: {start_date}. " if start_date else "")
            + (f"Special requests: {notes}. " if notes else "")
            + f"For EACH of the {duration} days include: morning/afternoon/evening activities, "
            "meal recommendations, and a local tip. "
            "After all days, add: budget table, hotel options, transport guide, and packing checklist."
        )
        itinerary_text = get_ai_response(prompt_message, [])
    else:
        # No credentials — use the structured mock generator (always returns the correct number of days)
        itinerary_text = build_mock_itinerary(
            destination=destination,
            duration=duration,
            group_type=group_type,
            budget_level=budget_level,
            interests=interests,
            notes=notes,
        )

    # Save to session trips (truncate itinerary to keep session cookie small)
    trip = {
        "id": len(session.get("trips", [])) + 1,
        "destination": destination,
        "duration": str(duration),
        "group_type": group_type,
        "budget": budget_level,
        "start_date": start_date,
        "itinerary": itinerary_text[:600],   # preview only — full text returned in JSON
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    trips = session.get("trips", [])
    # Keep only last 10 trips to stay within cookie size limit
    trips.append(trip)
    session["trips"] = trips[-10:]

    return jsonify({"itinerary": itinerary_text, "trip_id": trip["id"]})


@app.route("/api/save-trip", methods=["POST"])
def api_save_trip():
    """Save a trip to session storage."""
    init_session()
    data = request.get_json(silent=True) or {}
    destination = data.get("destination", "").strip()
    if not destination:
        return jsonify({"error": "Destination required."}), 400

    trip = {
        "id": len(session.get("trips", [])) + 1,
        "destination": destination,
        "duration": data.get("duration", "N/A"),
        "budget": data.get("budget", "N/A"),
        "notes": data.get("notes", ""),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    trips = session.get("trips", [])
    trips.append(trip)
    session["trips"] = trips
    return jsonify({"message": "Trip saved!", "trip": trip})


@app.route("/api/delete-trip/<int:trip_id>", methods=["DELETE"])
def api_delete_trip(trip_id):
    """Delete a saved trip."""
    init_session()
    trips = session.get("trips", [])
    session["trips"] = [t for t in trips if t.get("id") != trip_id]
    return jsonify({"message": "Trip deleted."})


@app.route("/api/favorites", methods=["GET"])
def api_get_favorites():
    """Return favourite destinations."""
    init_session()
    return jsonify(session.get("favorites", []))


@app.route("/api/favorites", methods=["POST"])
def api_add_favorite():
    """Add a destination to favourites."""
    init_session()
    data = request.get_json(silent=True) or {}
    destination = data.get("destination", "").strip()
    if not destination:
        return jsonify({"error": "Destination required."}), 400
    favorites = session.get("favorites", [])
    if destination not in favorites:
        favorites.append(destination)
        session["favorites"] = favorites
    return jsonify({"message": f"{destination} added to favourites.", "favorites": favorites})


@app.route("/api/favorites/<string:destination>", methods=["DELETE"])
def api_remove_favorite(destination):
    """Remove a destination from favourites."""
    init_session()
    favorites = session.get("favorites", [])
    session["favorites"] = [f for f in favorites if f != destination]
    return jsonify({"message": f"{destination} removed from favourites."})


@app.route("/api/update-profile", methods=["POST"])
def api_update_profile():
    """Update user profile and preferences."""
    init_session()
    data = request.get_json(silent=True) or {}
    session["user_name"] = data.get("user_name", session.get("user_name", "Traveller"))
    session["preferences"] = {
        "travel_style": data.get("travel_style", "mid-range"),
        "group_type": data.get("group_type", "solo"),
        "interests": data.get("interests", []),
        "currency": data.get("currency", "USD"),
    }
    return jsonify({"message": "Profile updated!", "name": session["user_name"]})


@app.route("/api/clear-chat", methods=["POST"])
def api_clear_chat():
    """Clear chat history."""
    session["chat_history"] = []
    return jsonify({"message": "Chat history cleared."})


@app.route("/api/weather-tips", methods=["POST"])
def api_weather_tips():
    """Return simulated weather data / travel tips for a destination."""
    data = request.get_json(silent=True) or {}
    destination = data.get("destination", "").strip()
    if not destination:
        return jsonify({"error": "Destination required."}), 400

    # Simulated weather data (replace with a real weather API if desired)
    weather_data = {
        "destination": destination,
        "best_season": "October to March",
        "current_temp": "25°C / 77°F",
        "condition": "Partly Cloudy",
        "humidity": "65%",
        "advice": f"The best time to visit {destination} is during the cooler months. "
                  "Pack light layers and always carry a light rain jacket."
    }
    return jsonify(weather_data)


# ─────────────────────────────────────────────────────────────────────────────
# ERROR HANDLERS
# ─────────────────────────────────────────────────────────────────────────────
@app.errorhandler(404)
def not_found(e):
    return render_template("404.html"), 404


@app.errorhandler(500)
def server_error(e):
    logger.error("500 error: %s", e)
    return render_template("500.html"), 500


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    debug_mode = os.getenv("FLASK_DEBUG", "True").lower() in ("true", "1", "yes")
    port = int(os.getenv("PORT", 5000))
    logger.info("Starting AI Travel Planner on http://localhost:%s", port)
    app.run(debug=debug_mode, host="0.0.0.0", port=port)
