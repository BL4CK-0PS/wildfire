"""Real meteorological observation & forecast integration."""

from .service import (
    DEFAULT_WEATHER_BASE_URL,
    DEFAULT_WEATHER_LAT,
    DEFAULT_WEATHER_LON,
    WEATHER_NOTE,
    WeatherConfig,
    WeatherError,
    WeatherService,
)

__all__ = [
    "DEFAULT_WEATHER_BASE_URL",
    "DEFAULT_WEATHER_LAT",
    "DEFAULT_WEATHER_LON",
    "WEATHER_NOTE",
    "WeatherConfig",
    "WeatherError",
    "WeatherService",
]
