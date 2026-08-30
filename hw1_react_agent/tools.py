"""Інструменти для Travel Planning ReAct Agent.

Кожен інструмент має окрему Pydantic v2 схему параметрів,
валідацію вхідних даних та детальний docstring для LLM.

Для відтворюваності домашнього завдання інструменти працюють
із локальними демонстраційними даними та не залежать від
сторонніх API.
"""

from typing import Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field, field_validator


# =====================================================================
# Локальні демонстраційні дані
# =====================================================================

WEATHER_DATA = {
    "warsaw": {
        "temperature_c": 12,
        "condition": "хмарно",
        "rain_probability": 35,
    },
    "prague": {
        "temperature_c": 15,
        "condition": "сонячно",
        "rain_probability": 10,
    },
    "berlin": {
        "temperature_c": 13,
        "condition": "мінлива хмарність",
        "rain_probability": 25,
    },
    "vienna": {
        "temperature_c": 17,
        "condition": "сонячно",
        "rain_probability": 5,
    },
    "budapest": {
        "temperature_c": 19,
        "condition": "сонячно",
        "rain_probability": 10,
    },
}

FLIGHT_DATA = {
    ("warsaw", "prague"): {
        "price_eur": 95.0,
        "duration_hours": 1.3,
        "airline": "LOT",
    },
    ("warsaw", "berlin"): {
        "price_eur": 80.0,
        "duration_hours": 1.2,
        "airline": "LOT",
    },
    ("warsaw", "vienna"): {
        "price_eur": 110.0,
        "duration_hours": 1.4,
        "airline": "Austrian Airlines",
    },
    ("prague", "vienna"): {
        "price_eur": 90.0,
        "duration_hours": 1.0,
        "airline": "Austrian Airlines",
    },
}

DESTINATION_DATA = {
    "warsaw": {
        "country": "Poland",
        "daily_budget_eur": 70,
        "recommended_days": 3,
        "highlights": [
            "Old Town",
            "Royal Castle",
            "Łazienki Park",
        ],
    },
    "prague": {
        "country": "Czech Republic",
        "daily_budget_eur": 80,
        "recommended_days": 3,
        "highlights": [
            "Charles Bridge",
            "Prague Castle",
            "Old Town Square",
        ],
    },
    "berlin": {
        "country": "Germany",
        "daily_budget_eur": 95,
        "recommended_days": 4,
        "highlights": [
            "Brandenburg Gate",
            "Museum Island",
            "Reichstag",
        ],
    },
    "vienna": {
        "country": "Austria",
        "daily_budget_eur": 100,
        "recommended_days": 3,
        "highlights": [
            "Schönbrunn Palace",
            "Belvedere",
            "St. Stephen's Cathedral",
        ],
    },
    "budapest": {
        "country": "Hungary",
        "daily_budget_eur": 75,
        "recommended_days": 3,
        "highlights": [
            "Hungarian Parliament",
            "Buda Castle",
            "Széchenyi Baths",
        ],
    },
}


# =====================================================================
# Tool 1: get_weather
# =====================================================================


class WeatherInput(BaseModel):
    """Параметри інструмента отримання погоди."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    city: str = Field(
        ...,
        min_length=2,
        max_length=50,
        description=(
            "Назва міста англійською мовою, для якого потрібно "
            "отримати погодні дані, наприклад 'Warsaw' або 'Prague'."
        ),
    )

    @field_validator("city")
    @classmethod
    def validate_city(cls, value: str) -> str:
        """Перевіряє, що назва міста має коректний формат."""
        if not value.replace(" ", "").replace("-", "").isalpha():
            raise ValueError(
                "Назва міста може містити лише літери, пробіли та дефіси."
            )
        return value


def _get_weather(city: str) -> dict:
    """Повертає демонстраційні погодні дані для підтримуваного міста."""
    normalized_city = city.strip().lower()

    weather = WEATHER_DATA.get(normalized_city)

    if weather is None:
        return {
            "ok": False,
            "error": (
                f"Немає погодних даних для міста '{city}'. "
                f"Доступні міста: {', '.join(sorted(WEATHER_DATA))}."
            ),
        }

    return {
        "ok": True,
        "city": city.strip().title(),
        **weather,
    }


get_weather = StructuredTool.from_function(
    func=_get_weather,
    name="get_weather",
    description=(
        "Отримує поточні демонстраційні погодні дані для міста. "
        "Використовуй цей інструмент, коли користувач питає про "
        "температуру, погодні умови або ймовірність дощу в конкретному "
        "місті. Не використовуй його для інформації про пам'ятки, "
        "перельоти або бюджет подорожі."
    ),
    args_schema=WeatherInput,
)


# =====================================================================
# Tool 2: search_flights
# =====================================================================


class FlightSearchInput(BaseModel):
    """Параметри пошуку демонстраційного авіарейсу."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    origin: str = Field(
        ...,
        min_length=2,
        max_length=50,
        description="Місто відправлення англійською мовою.",
    )

    destination: str = Field(
        ...,
        min_length=2,
        max_length=50,
        description="Місто призначення англійською мовою.",
    )

    travel_class: Literal["economy", "business"] = Field(
        default="economy",
        description=(
            "Клас подорожі. Допустимі значення: 'economy' або 'business'."
        ),
    )

    @field_validator("origin", "destination")
    @classmethod
    def validate_city(cls, value: str) -> str:
        """Перевіряє формат міста."""
        if not value.replace(" ", "").replace("-", "").isalpha():
            raise ValueError(
                "Назва міста може містити лише літери, пробіли та дефіси."
            )
        return value

    @field_validator("destination")
    @classmethod
    def validate_destination(
        cls,
        destination: str,
        info,
    ) -> str:
        """Забороняє маршрут з міста в те саме місто."""
        origin = info.data.get("origin")

        if origin and origin.casefold() == destination.casefold():
            raise ValueError(
                "Місто призначення повинно відрізнятися від міста відправлення."
            )

        return destination


def _search_flights(
    origin: str,
    destination: str,
    travel_class: str = "economy",
) -> dict:
    """Шукає демонстраційний прямий рейс між двома містами."""
    route = (origin.strip().lower(), destination.strip().lower())
    flight = FLIGHT_DATA.get(route)

    if flight is None:
        return {
            "ok": False,
            "error": (
                f"Для маршруту {origin} → {destination} "
                "демонстраційний рейс не знайдено."
            ),
        }

    price = flight["price_eur"]

    # Для демонстрації business class використовуємо
    # детермінований коефіцієнт ціни.
    if travel_class == "business":
        price *= 2.2

    return {
        "ok": True,
        "origin": origin.strip().title(),
        "destination": destination.strip().title(),
        "travel_class": travel_class,
        "airline": flight["airline"],
        "price_eur": round(price, 2),
        "duration_hours": flight["duration_hours"],
    }


search_flights = StructuredTool.from_function(
    func=_search_flights,
    name="search_flights",
    description=(
        "Шукає демонстраційний прямий авіарейс між двома містами "
        "та повертає авіакомпанію, ціну і тривалість. "
        "Використовуй, коли користувачу потрібна інформація про переліт "
        "або його вартість. Не використовуй для погоди, пам'яток чи "
        "розрахунку повного бюджету подорожі."
    ),
    args_schema=FlightSearchInput,
)


# =====================================================================
# Tool 3: get_destination_info
# =====================================================================


class DestinationInfoInput(BaseModel):
    """Параметри отримання інформації про туристичний напрямок."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    city: str = Field(
        ...,
        min_length=2,
        max_length=50,
        description=(
            "Назва туристичного міста англійською мовою, "
            "наприклад 'Vienna'."
        ),
    )

    @field_validator("city")
    @classmethod
    def validate_city(cls, value: str) -> str:
        """Перевіряє формат назви міста."""
        if not value.replace(" ", "").replace("-", "").isalpha():
            raise ValueError(
                "Назва міста може містити лише літери, пробіли та дефіси."
            )
        return value


def _get_destination_info(city: str) -> dict:
    """Повертає туристичну інформацію про підтримуване місто."""
    normalized_city = city.strip().lower()
    info = DESTINATION_DATA.get(normalized_city)

    if info is None:
        return {
            "ok": False,
            "error": (
                f"Немає туристичних даних для міста '{city}'. "
                f"Доступні міста: {', '.join(sorted(DESTINATION_DATA))}."
            ),
        }

    return {
        "ok": True,
        "city": city.strip().title(),
        **info,
    }


get_destination_info = StructuredTool.from_function(
    func=_get_destination_info,
    name="get_destination_info",
    description=(
        "Повертає туристичну інформацію про місто: країну, "
        "орієнтовний щоденний бюджет, рекомендовану тривалість "
        "перебування та основні пам'ятки. Використовуй для запитів "
        "про туристичний напрямок і визначні місця. Не використовуй "
        "для погоди або пошуку авіарейсів."
    ),
    args_schema=DestinationInfoInput,
)


# =====================================================================
# Tool 4: calculate_trip_budget
# =====================================================================


class TripBudgetInput(BaseModel):
    """Параметри розрахунку бюджету подорожі."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    days: int = Field(
        ...,
        ge=1,
        le=30,
        description="Кількість днів подорожі від 1 до 30.",
    )

    daily_budget_eur: float = Field(
        ...,
        gt=0,
        le=1000,
        description=(
            "Очікувані щоденні витрати на одну людину в євро."
        ),
    )

    flight_cost_eur: float = Field(
        default=0.0,
        ge=0,
        le=10000,
        description="Загальна вартість авіаквитків в євро.",
    )

    travelers: int = Field(
        default=1,
        ge=1,
        le=20,
        description="Кількість мандрівників від 1 до 20.",
    )

    @field_validator("daily_budget_eur", "flight_cost_eur")
    @classmethod
    def validate_money(cls, value: float) -> float:
        """Перевіряє, що грошове значення має максимум два знаки."""
        if round(value, 2) != value:
            raise ValueError(
                "Грошове значення повинно мати не більше двох знаків після коми."
            )
        return value


def _calculate_trip_budget(
    days: int,
    daily_budget_eur: float,
    flight_cost_eur: float = 0.0,
    travelers: int = 1,
) -> dict:
    """Розраховує детермінований орієнтовний бюджет подорожі."""
    living_cost = days * daily_budget_eur * travelers
    total = living_cost + flight_cost_eur

    return {
        "ok": True,
        "days": days,
        "travelers": travelers,
        "living_cost_eur": round(living_cost, 2),
        "flight_cost_eur": round(flight_cost_eur, 2),
        "total_budget_eur": round(total, 2),
    }


calculate_trip_budget = StructuredTool.from_function(
    func=_calculate_trip_budget,
    name="calculate_trip_budget",
    description=(
        "Розраховує загальний орієнтовний бюджет подорожі на основі "
        "кількості днів, щоденних витрат, вартості перельоту та кількості "
        "мандрівників. Використовуй після отримання необхідних цінових "
        "даних. Не вигадуй невідомі значення: спочатку отримай їх з "
        "відповідного інструмента або з запиту користувача."
    ),
    args_schema=TripBudgetInput,
)


# =====================================================================
# Реєстр tools
# =====================================================================

TOOLS = [
    get_weather,
    search_flights,
    get_destination_info,
    calculate_trip_budget,
]

TOOLS_BY_NAME = {tool.name: tool for tool in TOOLS}


# =====================================================================
# Локальна демонстрація / unit-like tests
# =====================================================================

if __name__ == "__main__":
    print("=== Коректні виклики ===")

    print(
        get_weather.invoke(
            {
                "city": "Warsaw",
            }
        )
    )

    print(
        search_flights.invoke(
            {
                "origin": "Warsaw",
                "destination": "Prague",
                "travel_class": "economy",
            }
        )
    )

    print(
        get_destination_info.invoke(
            {
                "city": "Vienna",
            }
        )
    )

    print(
        calculate_trip_budget.invoke(
            {
                "days": 3,
                "daily_budget_eur": 80.0,
                "flight_cost_eur": 95.0,
                "travelers": 1,
            }
        )
    )

    print("\n=== Перевірка Pydantic validation ===")

    invalid_cases = [
        (
            "Некоректне місто",
            get_weather,
            {"city": "Warsaw123"},
        ),
        (
            "Однакові origin та destination",
            search_flights,
            {
                "origin": "Warsaw",
                "destination": "Warsaw",
            },
        ),
        (
            "Некоректна кількість днів",
            calculate_trip_budget,
            {
                "days": 0,
                "daily_budget_eur": 80.0,
            },
        ),
        (
            "Некоректна сума",
            calculate_trip_budget,
            {
                "days": 3,
                "daily_budget_eur": 80.123,
            },
        ),
    ]

    for title, tool, arguments in invalid_cases:
        try:
            tool.invoke(arguments)
            print(f"[FAIL] {title}: validation не спрацювала")
        except Exception as exc:
            print(f"[PASS] {title}")
            print(f"       {exc}")