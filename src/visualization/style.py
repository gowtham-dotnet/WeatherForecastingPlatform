"""
Shared chart colours for report figures (light) and the dashboard (dark).

Categorical hues are assigned to entities in a fixed order and never
re-cycled, so a city or model has the same colour in every chart.
Palette validated for colour-vision deficiency (adjacent CVD ΔE >= 11)
in both modes.
"""

LIGHT = {
    "surface": "#ffffff",
    "text": "#191919",
    "muted": "#666666",
    "grid": "#e6e6e6",
    "series": ["#257de0", "#f47230", "#00b894", "#f2a600",
               "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    "baseline": "#8c8c8c",
}

DARK = {
    "surface": "#191919",
    "panel": "#222222",
    "text": "#efefef",
    "muted": "#9c9c9c",
    "grid": "#2e2e2e",
    "series": ["#338ced", "#e76624", "#00a888", "#d28e05",
               "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
    "baseline": "#8c8c8c",
}

CITIES = ["Dublin", "Cork", "Galway", "Limerick"]
MODELS = ["Linear Regression", "Random Forest", "Gradient Boosting"]
ENGINES = ["Pandas", "PySpark"]
BASELINES = ["Persistence baseline", "Seasonal persistence (24h)"]

# Sequential (magnitude) ramp, light -> dark, one hue.
SEQUENTIAL_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
                   "#2370cd", "#1757ac", "#0e3d7e"]
# Diverging blue <-> red with neutral midpoint (temperature anomalies).
DIVERGING_DARK = ["#1757ac", "#338ced", "#9dc8f7", "#383838",
                  "#f4a3a3", "#eb6263", "#b52f30"]
DIVERGING_LIGHT = ["#1757ac", "#338ced", "#9dc8f7", "#efefef",
                   "#f4a3a3", "#eb6263", "#b52f30"]


def color_map(theme=DARK):
    """Entity -> colour, identical in every chart of a theme."""

    series = theme["series"]
    mapping = {city: series[i] for i, city in enumerate(CITIES)}
    mapping.update({model: series[i] for i, model in enumerate(MODELS)})
    mapping.update({engine: series[i] for i, engine in enumerate(ENGINES)})
    for name in BASELINES:
        mapping[name] = theme["baseline"]
    return mapping


def city_colors(theme=LIGHT):
    return {city: theme["series"][i] for i, city in enumerate(CITIES)}
