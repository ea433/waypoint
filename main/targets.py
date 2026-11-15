"""
Mars target profiles for the Earth-analog similarity search.

Each Earth feature is converted to a percentile rank (0 = lowest on Earth's
land surface, 1 = highest). Each Mars site is described as the percentile
it would sit at on Earth's scale, clipped to what Earth can actually reach.

Exception: permafrost and snow are treated as 0-1 fractions, not percentiles.
"""

# NEO dataset -> feature name used in the code
# (download the long-term average / annual versions where available, CSV, 1 deg or 0.25 deg)
FEATURES = {
    "lst_day":   "Average Land Surface Temperature [Day]",
    "lst_night": "Average Land Surface Temperature [Night]",
    "diurnal":   "derived: lst_day - lst_night",
    "rain":      "Rainfall",
    "ndvi":      "Vegetation Index (NDVI)",
    "snow":      "Snow Cover",
    "permafrost": "Permafrost",
    "slope":     "derived from Topography",
    "uv":        "UV Index",
}

TARGETS = {
    "Gale Crater": {
        "mars_coords": (-4.49, 137.42),
        "note": "Equatorial; air ~0 C highs, ~-70 C lows; sedimentary layers",
        "profile": {   # percentile on Earth's scale (fractions for snow/permafrost)
            "lst_day": 0.40,    # warmest of the three Mars sites, but still cold
            "diurnal": 0.99,    # extreme day-night swing
            "rain": 0.00,
            "ndvi": 0.00,
            "snow": 0.0,
            "permafrost": 0.0,
            "slope": 0.20,      # landing ellipse flat; Mount Sharp nearby
            "uv": 0.95,         # equatorial, thin atmosphere
        },
        "weights": {"lst_day": 1, "diurnal": 2, "rain": 2, "ndvi": 2,
                    "snow": 1, "permafrost": 0.5, "slope": 0.5, "uv": 1},
    },
    "Jezero Crater": {
        "mars_coords": (18.44, 77.45),
        "note": "Ancient lake delta; mean air -55 C; 50-60 C daily swing",
        "profile": {
            "lst_day": 0.20,
            "diurnal": 0.99,
            "rain": 0.00,
            "ndvi": 0.00,
            "snow": 0.0,
            "permafrost": 0.0,
            "slope": 0.15,
            "uv": 0.85,
        },
        "weights": {"lst_day": 1.5, "diurnal": 2, "rain": 2, "ndvi": 2,
                    "snow": 1, "permafrost": 0.5, "slope": 0.5, "uv": 1},
    },
    "Arcadia Planitia": {
        "mars_coords": (40.0, 190.0),   # approximate centre of the SWIM study band
        "note": "Human-base candidate; shallow ground ice; flat plains",
        "profile": {
            "lst_day": 0.02,    # among the coldest land on Earth
            "diurnal": 0.90,
            "rain": 0.00,
            "ndvi": 0.00,
            "snow": 0.0,        # ice is buried, not snow-covered
            "permafrost": 1.0,  # key resource
            "slope": 0.05,      # very flat, safe landing
            "uv": 0.70,
        },
        "weights": {"lst_day": 2, "diurnal": 1, "rain": 2, "ndvi": 2,
                    "snow": 2, "permafrost": 2.5, "slope": 1.5, "uv": 0.5},
    },
}

# Known terrestrial analogs, used ONLY for validation (never for tuning).
# Expect: these rank in the top few % for at least one target.
KNOWN_ANALOGS = {
    "Atacama Desert (Chile)":        (-24.5, -69.25),
    "McMurdo Dry Valleys (Antarctica)": (-77.5, 162.0),
    "Haughton Crater, Devon Island (Canada)": (75.4, -89.7),
    "Death Valley (USA)":            (36.5, -117.0),
    "Rio Tinto (Spain)":             (37.7, -6.6),
    "Mauna Kea (Hawaii, USA)":       (19.8, -155.5),
    "Iceland highlands":             (64.9, -17.0),
    "Utah desert (MDRS)":            (38.4, -110.8),
}

NEW_CANDIDATES = {
    # new targets from top_agreement_cadidates.csv
    "Eastern Xinjiang": (40.5,91.5),
    "Copiapó, Chile": (-27.5,-70.5),
    "El Huaicazo, Chile": (-20.5,-69.5),
    "Nunatame, Greenland": (80.5,-63.5),
    "Dexterity Island, Greenland": (71.5,-72.5),
    "Grise Fiord, Canada": (76.5,-81.5),
    "Swakopmund, Namibia": (-22.5,14.5),
    "Jiuquan, China": (41.5,100.5),
    "Darhan Guunii Datsang, Mongolia": (46.5,94.5),
    "Qiemo Town, China": (37.5,85.5),
    "Callango, Peru": (-14.5,-75.5),
    "Devon Island, Canada": (76.5, -94.5),
    "Ula-Khora, Mongolia": (45.5, 107.5),
    "Sacanana, Argentina": (-42.5, -68.5),
    "Estancia San Pedro, Santa Cruz Province, Argentina": (-48.5, -69.5),
}
