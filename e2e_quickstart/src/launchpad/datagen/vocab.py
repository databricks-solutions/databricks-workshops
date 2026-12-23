"""Static vocabularies for the Lakeshore Outfitters synthetic data generator (no Spark imports)."""

from __future__ import annotations

FIRST_NAMES = [
    "Olivia", "Liam", "Emma", "Noah", "Ava", "Mason", "Sophia", "Ethan", "Mia", "Lucas", "Isabella", "Logan",
    "Amelia", "Jackson", "Harper", "Aiden", "Evelyn", "Caleb", "Abigail", "Ryan", "Emily", "Nathan", "Ella",
    "Owen", "Scarlett", "Dylan", "Grace", "Hunter", "Chloe", "Wyatt", "Zoey", "Gavin", "Nora", "Parker",
    "Lily", "Carter", "Hazel", "Jordan", "Riley", "Quinn", "Maya", "Tessa", "Diego", "Priya", "Marcus",
]

LAST_NAMES = [
    "Smith", "Johnson", "Garcia", "Miller", "Davis", "Martinez", "Lopez", "Wilson", "Anderson", "Thomas",
    "Taylor", "Moore", "Jackson", "Martin", "Lee", "Perez", "Thompson", "White", "Harris", "Sanchez", "Clark",
    "Ramirez", "Lewis", "Robinson", "Walker", "Young", "Allen", "King", "Wright", "Scott", "Torres", "Nguyen",
    "Hill", "Flores", "Green", "Adams", "Nelson", "Baker", "Hall", "Rivera", "Campbell", "Mitchell", "Carter",
]

STREET_NAMES = [
    "Maple", "Oak", "Cedar", "Pine", "Elm", "Birch", "Willow", "Lakeshore", "Ridge", "Summit", "Canyon",
    "Meadow", "Aspen", "Harbor", "Prairie", "Juniper", "Spruce", "Hickory", "Sunset", "River", "Forest",
    "Granite", "Alder", "Hillcrest", "Trail",
]

STREET_TYPES = ["St", "Ave", "Rd", "Ln", "Dr", "Blvd", "Way", "Ct"]

EMAIL_DOMAINS = ["example.com", "example.net", "example.org"]

# (city, state, region, latitude, longitude, zip prefix)
CITIES = [
    ("Denver", "CO", "Mountain", 39.7392, -104.9903, "802"),
    ("Salt Lake City", "UT", "Mountain", 40.7608, -111.8910, "841"),
    ("Boise", "ID", "Mountain", 43.6150, -116.2023, "837"),
    ("Phoenix", "AZ", "Mountain", 33.4484, -112.0740, "850"),
    ("Seattle", "WA", "West", 47.6062, -122.3321, "981"),
    ("Portland", "OR", "West", 45.5152, -122.6784, "972"),
    ("San Francisco", "CA", "West", 37.7749, -122.4194, "941"),
    ("Los Angeles", "CA", "West", 34.0522, -118.2437, "900"),
    ("San Diego", "CA", "West", 32.7157, -117.1611, "921"),
    ("Las Vegas", "NV", "West", 36.1699, -115.1398, "891"),
    ("Chicago", "IL", "Midwest", 41.8781, -87.6298, "606"),
    ("Minneapolis", "MN", "Midwest", 44.9778, -93.2650, "554"),
    ("Detroit", "MI", "Midwest", 42.3314, -83.0458, "482"),
    ("Columbus", "OH", "Midwest", 39.9612, -82.9988, "432"),
    ("Milwaukee", "WI", "Midwest", 43.0389, -87.9065, "532"),
    ("Kansas City", "MO", "Midwest", 39.0997, -94.5786, "641"),
    ("Indianapolis", "IN", "Midwest", 39.7684, -86.1581, "462"),
    ("Austin", "TX", "South", 30.2672, -97.7431, "787"),
    ("Dallas", "TX", "South", 32.7767, -96.7970, "752"),
    ("Houston", "TX", "South", 29.7604, -95.3698, "770"),
    ("Atlanta", "GA", "South", 33.7490, -84.3880, "303"),
    ("Nashville", "TN", "South", 36.1627, -86.7816, "372"),
    ("Charlotte", "NC", "South", 35.2271, -80.8431, "282"),
    ("Miami", "FL", "South", 25.7617, -80.1918, "331"),
    ("Orlando", "FL", "South", 28.5383, -81.3792, "328"),
    ("New York", "NY", "Northeast", 40.7128, -74.0060, "100"),
    ("Boston", "MA", "Northeast", 42.3601, -71.0589, "021"),
    ("Philadelphia", "PA", "Northeast", 39.9526, -75.1652, "191"),
    ("Pittsburgh", "PA", "Northeast", 40.4406, -79.9959, "152"),
    ("Hartford", "CT", "Northeast", 41.7658, -72.6734, "061"),
]

# Customer segments with weights.
SEGMENTS = [
    ("Outdoor Enthusiast", 0.28), ("Weekend Explorer", 0.25), ("Urban Commuter", 0.17),
    ("Bargain Hunter", 0.18), ("Premium Adventurer", 0.12),
]

LOYALTY_TIERS = [("none", 0.60), ("silver", 0.25), ("gold", 0.10), ("platinum", 0.05)]

PAYMENT_METHODS = [("card", 0.55), ("paypal", 0.18), ("apple_pay", 0.17), ("gift_card", 0.10)]

DEVICES = [("mobile", 0.55), ("desktop", 0.35), ("tablet", 0.10)]

REFERRERS = [("direct", 0.30), ("search", 0.35), ("social", 0.15), ("email", 0.10), ("ads", 0.10)]

TICKET_CHANNELS = [("email", 0.50), ("chat", 0.35), ("phone", 0.15)]

TICKET_PRIORITIES = [("low", 0.40), ("medium", 0.35), ("high", 0.18), ("urgent", 0.07)]

TICKET_CATEGORIES = [
    ("shipping", 0.22), ("returns", 0.15), ("product_quality", 0.15), ("sizing", 0.14),
    ("billing", 0.12), ("account", 0.10), ("other", 0.12),
]

TICKET_SENTIMENTS = ["positive", "neutral", "negative"]

SEARCH_TERMS = [
    "waterproof jacket", "trail running shoes", "tent 2 person", "sleeping bag -10", "hiking boots women",
    "bike helmet", "kayak paddle", "ski goggles", "down vest", "climbing harness", "camp stove",
    "rain pants", "merino socks", "headlamp", "backpack 40l", "snowboard gloves", "water filter",
    "fleece pullover", "storm shell", "hydration pack",
]

BRANDS = [
    "Summit Forge", "Northline", "Ridgewater", "Basin Camp Co", "Alpine Thread", "Trailmark", "Ironbark",
    "Cascadia Works", "Redwood & Pine", "Drift Gear", "Harbor Lane", "Tundra Mill", "Keystone Outdoors",
    "Meadow & Co", "Blue Ridge Supply", "Granite Peak", "Lodestar Athletic", "Coastline Co", "Pinecrest",
    "Vantage Peak", "Stonehaven", "Oxbend", "Wildwood", "Ember & Oak",
]

ADJECTIVES = [
    "Ultralight", "Waterproof", "Insulated", "All-Weather", "Packable", "Trail", "Pro", "Classic", "Stretch",
    "Recycled", "Reflective", "Breathable", "Summit", "Compact", "Everyday", "Expedition",
]

# category -> (weight, price_low, price_high, [subcategories])
CATEGORIES = {
    "Camping": (0.12, 35.0, 420.0, ["Tent", "Sleeping Bag", "Camp Stove", "Lantern", "Sleeping Pad"]),
    "Hiking": (0.12, 25.0, 260.0, ["Daypack", "Trekking Poles", "Hiking Boot Insole", "Water Bottle", "Hydration Pack"]),
    "Climbing": (0.06, 40.0, 310.0, ["Harness", "Chalk Bag", "Rope", "Helmet", "Belay Device"]),
    "Water Sports": (0.08, 20.0, 480.0, ["Kayak Paddle", "Dry Bag", "Wetsuit", "Life Vest", "Paddle Board"]),
    "Winter Sports": (0.08, 30.0, 560.0, ["Ski Goggles", "Snowboard Gloves", "Insulated Jacket", "Ski Helmet", "Base Layer"]),
    "Cycling": (0.08, 18.0, 390.0, ["Bike Helmet", "Cycling Gloves", "Bike Lock", "Hydration Bottle", "Lights"]),
    "Apparel": (0.24, 22.0, 190.0, ["Rain Jacket", "Fleece Pullover", "Trail Pants", "Merino Tee", "Down Vest"]),
    "Footwear": (0.12, 45.0, 235.0, ["Trail Runner", "Hiking Boot", "Sandal", "Approach Shoe", "Winter Boot"]),
    "Accessories": (0.10, 8.0, 95.0, ["Headlamp", "Beanie", "Sunglasses", "Bandana", "Gaiters"]),
}

# Probability that an order is returned, by the category of its first line (sizing-heavy categories return more).
# Weighted by CATEGORIES this averages ~4.6%, the overall return rate.
RETURN_RATE_BY_CATEGORY = {
    "Footwear": 0.085, "Apparel": 0.065, "Winter Sports": 0.045, "Water Sports": 0.040, "Camping": 0.035,
    "Cycling": 0.035, "Hiking": 0.030, "Climbing": 0.025, "Accessories": 0.020,
}

# Stores: 30 cities x 2 physical stores each -> S001..S060 plus S000 (online).
STORE_TYPE_BY_INDEX = {1: "flagship", 2: "flagship", 3: "flagship", 4: "flagship"}
OUTLET_INDEXES = set(range(5, 13))

PAYMENT_SHARES = dict(PAYMENT_METHODS)
