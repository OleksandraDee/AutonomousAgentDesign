# Autonomous Agent Design — Домашнє завдання №1: ReAct Agent у LangGraph

## Студент

**Ім'я:** Oleksandra Dembitska

**Курс:** Autonomous Agent Design

---

# Огляд проєкту

Мета цього проєкту — реалізувати повноцінного **ReAct (Reasoning + Acting) агента** з використанням **LangGraph**, LLM та набору валідованих інструментів.

Агент працює у домені **планування подорожей**. Він може отримувати інформацію про погоду, шукати авіарейси, надавати туристичну інформацію про міста та розраховувати бюджет подорожі.

Основний цикл роботи агента:

**LLM → Tool Call → Tool Observation → LLM → Final Answer**

LLM самостійно визначає, які інструменти необхідні для виконання конкретного запиту користувача. Виконання tools контролюється Python runtime, після чого отримані результати повертаються моделі як observations.

У проєкті реалізовано:

- Pydantic v2 валідацію параметрів усіх tools;
- structured output для фінальної відповіді;
- оркестрацію агента через LangGraph;
- обмеження максимальної кількості кроків;
- загальний timeout;
- детекцію повторюваних tool calls;
- JSON-логування траєкторії;
- автоматизовані test cases різної складності.

Tools використовують детерміновані локальні demo/mock-дані, щоб результати можна було відтворити під час тестування. Тому інформація про погоду, рейси, міста та ціни не є real-time даними.

---

# Технології

У проєкті використано:

- **Python**
- **LangGraph**
- **LangChain**
- **Google Gemini API**
- **ChatGoogleGenerativeAI**
- **Pydantic v2**
- **python-dotenv**
- **JSON**

Для фінальної реалізації використовується модель:

```text
gemini-3.6-flash
```

В умові домашнього завдання рекомендовано `gemini-2.5-flash`. Під час реалізації запит до цієї моделі повернув `404 ModelNotFound` із повідомленням, що модель недоступна для поточного API-акаунта.

Тому реалізацію було переведено на `gemini-3.6-flash` зі збереженням тієї самої архітектури LangChain та LangGraph.

---

# Структура проєкту

```text
hw1_react_agent/
│
├── screenshots/
│   ├── agentpy_output.png
│   └── toolspy_output.png
│
├── agent.py
├── logger.py
├── safety.py
├── test_runner.py
├── tools.py
│
├── trajectory.json
├── test_results.json
├── requirements.txt
├── README.md
└── .gitignore
```

Локально також використовуються:

```text
.env
.venv/
__pycache__/
```

Ці файли та директорії виключені з Git через `.gitignore`.

---

# Архітектура агента

Агент реалізований як **LangGraph StateGraph**.

Основний execution flow:

```text
                 ┌──────────────┐
                 │    START     │
                 └──────┬───────┘
                        │
                        ▼
                 ┌──────────────┐
                 │    agent     │
                 │     LLM      │
                 └──────┬───────┘
                        │
              conditional routing
                 ┌──────┴───────┐
                 │              │
            tool calls      no tool calls
                 │              │
                 ▼              ▼
          ┌────────────┐  ┌──────────────┐
          │   tools    │  │   finalize   │
          └─────┬──────┘  └──────┬───────┘
                │                │
                └────► agent     ▼
                               END
```

Граф містить три основні nodes.

## `agent`

Node `agent` передає поточний conversation state до Gemini разом із доступними tools, підключеними до моделі через `bind_tools`.

LLM визначає:

- чи потрібна додаткова інформація;
- який tool необхідно використати;
- які аргументи передати до tool;
- чи потрібно виконати декілька tool calls;
- чи вже достатньо інформації для формування відповіді.

## `tools`

Node `tools` виконує tool calls, які були обрані LLM.

Перед виконанням параметри перевіряються через відповідну Pydantic-схему.

Результати tools повертаються у conversation state як observations і стають доступними для наступної ітерації LLM.

## `finalize`

Після завершення ReAct-циклу фінальна відповідь формується у структурованому форматі.

Для цього використовується Pydantic-модель:

```python
class StructuredAgentResponse(BaseModel):
    status: Literal["success", "partial", "error"]
    answer: str
```

Таким чином, результат містить як machine-readable статус виконання, так і текстову відповідь користувачу.

---

# Tools

Для travel planning domain реалізовано чотири tools.

## 1. `get_weather`

Повертає demo-інформацію про погоду для підтримуваного міста.

Результат містить:

- температуру;
- погодні умови;
- ймовірність дощу.

Приклад:

```python
get_weather.invoke({
    "city": "Warsaw"
})
```

---

## 2. `search_flights`

Шукає demo-рейс між двома підтримуваними містами.

Вхідні параметри:

- місто відправлення;
- місто призначення;
- клас перельоту.

Результат містить:

- авіакомпанію;
- ціну;
- тривалість польоту.

Приклад:

```python
search_flights.invoke({
    "origin": "Warsaw",
    "destination": "Prague",
    "travel_class": "economy"
})
```

---

## 3. `get_destination_info`

Повертає туристичну інформацію про місто.

Результат містить:

- країну;
- рекомендований денний бюджет;
- рекомендовану тривалість подорожі;
- основні туристичні місця.

Приклад:

```python
get_destination_info.invoke({
    "city": "Vienna"
})
```

---

## 4. `calculate_trip_budget`

Розраховує орієнтовний загальний бюджет подорожі.

Для розрахунку використовуються:

- кількість днів;
- кількість мандрівників;
- денний бюджет;
- вартість перельоту.

Приклад:

```python
calculate_trip_budget.invoke({
    "days": 3,
    "daily_budget": 80,
    "flight_cost": 95,
    "travelers": 1
})
```

---

# Pydantic Validation

Кожен tool використовує окрему **Pydantic v2 `BaseModel`** для параметрів.

Схеми містять:

- `Field(description=...)`;
- `field_validator`;
- автоматичне видалення зайвих пробілів;
- перевірку числових діапазонів;
- логічну перевірку залежних параметрів.

Наприклад, validation відхиляє:

```text
Warsaw123
```

як некоректну назву міста,

```text
origin == destination
```

для пошуку рейсу,

```text
days = 0
```

для тривалості подорожі та

```text
daily_budget = 80.123
```

для monetary value з більш ніж двома знаками після десяткової крапки.

Validation layer захищає runtime від виконання некоректних або згенерованих LLM параметрів.

---

# Результати перевірки Tools

Tools були протестовані окремо перед інтеграцією з ReAct-агентом.

![Результат перевірки tools](screenshots/toolspy_output.png)

Під час standalone execution було перевірено:

- коректний weather request;
- коректний flight request;
- отримання destination information;
- розрахунок trip budget;
- обробку некоректних Pydantic inputs.

Усі окремі validation checks завершилися успішно.

---

# Safety Mechanisms

Автономний агент потенційно може продовжувати виконання занадто довго або повторювати однакові дії. Тому реалізовано декілька safety mechanisms.

## Maximum Steps

Максимальна кількість дозволених кроків:

```python
MAX_STEPS = 10
```

Це обмеження запобігає неконтрольованому ReAct loop.

При досягненні ліміту виконання припиняється, а агент повертає partial response із поясненням причини зупинки.

---

## Timeout

Максимальний час виконання:

```python
TIMEOUT_SECONDS = 120.0
```

Час контролюється за допомогою:

```python
time.monotonic()
```

Якщо дозволений час перевищено, виконання агента контрольовано припиняється.

---

## Loop Detection

`LoopDetector` відстежує останні tool calls за назвою tool та його аргументами.

Якщо той самий tool з тими самими аргументами викликається **3 рази поспіль**, поведінка визначається як потенційне зациклення і виконання припиняється.

Standalone safety tests підтвердили:

```text
[PASS] step_count у дозволених межах
[PASS] max_steps
[PASS] timeout не спрацьовує передчасно
[PASS] timeout
[PASS] два однакові виклики ще дозволені
[PASS] loop detector
[PASS] різні tool calls не вважаються циклом
```

---

# Логування траєкторії

Повна траєкторія виконання агента записується у:

```text
trajectory.json
```

Для кожного кроку зберігаються:

```json
{
  "step_number": 1,
  "node_name": "agent",
  "input": "...",
  "output": "...",
  "tool_calls": [],
  "timestamp": "...",
  "duration_ms": 0.0
}
```

Таким чином, кожен запис містить:

```text
step_number
node_name
input
output
tool_calls
timestamp
duration_ms
```

Для JSON serialization використовується:

```python
ensure_ascii=False
```

що дозволяє коректно зберігати український текст.

Для читабельного форматування використовується:

```python
indent=2
```

Великі поля додатково обмежуються за довжиною, щоб trajectory file не ставав надмірно великим.

Лог може використовуватися для post-mortem аналізу поведінки агента.

---

# Приклад роботи агента

Для перевірки повного ReAct flow було використано простий запит:

```text
Яка погода у Warsaw?
```

Агент самостійно обрав `get_weather`, отримав observation від tool та сформував фінальну відповідь.

![Результат роботи ReAct-агента](screenshots/agentpy_output.png)

Фактичний результат запуску:

```text
Agent:
У Варшаві зараз хмарно, температура повітря становить 12 °C,
а ймовірність дощу — 35%.

Status: success
Steps: 4
```

Цей запуск демонструє повний flow:

```text
User Query
    ↓
Agent
    ↓
get_weather
    ↓
Tool Observation
    ↓
Agent
    ↓
Structured Final Response
```

---

# Стратегія тестування

Агент тестувався на **5 test cases** трьох рівнів складності.

## Simple

Запит потребує одного tool call.

## Medium

Запит потребує декількох tool calls або порівняння декількох observations.

## Complex

Запит потребує отримання інформації з декількох tools та синтезу результатів.

Автоматизоване тестування реалізоване у:

```text
test_runner.py
```

Для кожного test case зберігаються:

- input query;
- expected behavior;
- actual response;
- execution status;
- кількість steps;
- tool calls;
- elapsed time;
- stop reason.

Результати зберігаються у:

```text
test_results.json
```

---

# Test Cases

## TC-001 — Simple Weather Request

Запит:

```text
Яка погода у Warsaw?
```

Очікуваний tool:

```text
get_weather
```

Результат:

```text
PASS
```

---

## TC-002 — Simple Destination Request

Запит:

```text
Розкажи основну туристичну інформацію про Vienna.
```

Очікуваний tool:

```text
get_destination_info
```

Результат:

```text
PASS
```

---

## TC-003 — Weather Comparison

Запит:

```text
Порівняй погоду у Warsaw та Prague.
Скажи, де тепліше і де менша ймовірність дощу.
```

Очікувана поведінка:

```text
get_weather(Warsaw)
get_weather(Prague)
```

Результат:

```text
PASS
```

---

## TC-004 — Flight and Weather

Запит:

```text
Я хочу полетіти з Warsaw до Prague економ-класом.
Знайди рейс і також перевір погоду у Prague.
```

Очікувані tools:

```text
search_flights
get_weather
```

Результат:

```text
PASS
```

---

## TC-005 — Complete Trip Planning

Complex test потребує:

- пошуку economy flight Warsaw → Prague;
- перевірки погоди у Prague;
- отримання destination information;
- отримання рекомендованого daily budget;
- розрахунку total trip budget.

Очікувані tools:

```text
search_flights
get_weather
get_destination_info
calculate_trip_budget
```

Під час фінального тестування виконання було перервано зовнішнім quota limit Gemini API до отримання завершеної complex trajectory.

API повернув:

```text
429 RESOURCE_EXHAUSTED

Quota exceeded for metric:
generativelanguage.googleapis.com/generate_content_free_tier_requests

limit: 20
model: gemini-3.6-flash
```

Після цього було виконано повторний selective запуск тільки TC-005, але API повернув ту саму quota error.

Результат навмисно залишено зі статусом `ERROR` у `test_results.json` замість ручної заміни на штучний успішний результат.

---

# Результати тестування

Фактичні результати:

| Test ID | Складність | Steps | Tool Calls | Execution Time | Status |
|---|---|---:|---|---:|---|
| TC-001 | Simple | 4 | `get_weather` | 10 578 ms | PASS |
| TC-002 | Simple | 4 | `get_destination_info` | 9 047 ms | PASS |
| TC-003 | Medium | 4 | `get_weather` × 2 | 31 937 ms | PASS |
| TC-004 | Medium | 4 | `search_flights`, `get_weather` | 11 469 ms | PASS |
| TC-005 | Complex | — | — | interrupted by API quota | ERROR |

Фінальний test summary:

```text
Total stored: 5
PASS:         4
FAIL:         0
ERROR:        1
```

---

# Аналіз результатів

## Чи правильно агент обирав Tools?

У всіх чотирьох test cases, які були успішно завершені, агент обрав очікувані tools.

**TC-001** потребував лише інформації про погоду, тому агент використав один виклик `get_weather`.

**TC-002** містив туристичний запит про Vienna. Агент правильно використав `get_destination_info`.

**TC-003** вимагав інформацію про два різні міста. Модель сформувала два виклики `get_weather` та використала обидва observations для порівняння Warsaw і Prague.

**TC-004** містив дві незалежні інформаційні потреби. Агент правильно використав `search_flights` для маршруту Warsaw → Prague та `get_weather` для Prague.

Отже, у всіх **4 завершених integration tests** неправильного tool selection не зафіксовано.

---

## Де агент помилявся і чому?

У TC-001–TC-004 не було зафіксовано неправильного tool selection або порожньої фінальної відповіді.

Помилка TC-005 була викликана зовнішнім LLM provider, а не локальною логікою ReAct-агента.

Gemini API повідомив про вичерпання free-tier quota:

```text
RESOURCE_EXHAUSTED
GenerateRequestsPerDayPerProjectPerModel-FreeTier
quotaValue: 20
```

Щоб не витрачати API requests на вже успішно перевірені TC-001–TC-004, TC-005 було повторно запущено окремо через selective mode. Однак provider повернув ту саму quota error.

Для прозорості та відтворюваності результат залишено у `test_results.json` як фактичний `ERROR`.

---

## Кількість кроків: Simple vs Medium vs Complex

Обидва simple tests завершилися за 4 graph steps.

Medium tests також завершилися за 4 graph steps, хоча вони потребували декількох tool calls.

Причина полягає в тому, що LLM може сформувати більше одного tool call протягом одного agent turn. Node `tools` після цього виконує декілька викликів у межах одного graph stage.

Отже, кількість graph steps не обов'язково лінійно збільшується разом із кількістю використаних tools.

Коректно порівняти кількість кроків із complex test TC-005 неможливо, оскільки його виконання було перервано зовнішнім API quota limit.

Тому для TC-005 не робиться припущень щодо кількості кроків, які агент використав би при успішному завершенні.

---

## Чи досягав агент `max_steps` або `timeout`?

Жоден з успішно завершених integration tests TC-001–TC-004 не досяг:

```text
MAX_STEPS = 10
```

або:

```text
TIMEOUT_SECONDS = 120
```

Safety mechanisms були окремо протестовані через `safety.py`.

Тести підтвердили:

- нормальне виконання до step limit;
- зупинку при досягненні `MAX_STEPS`;
- відсутність передчасного timeout;
- спрацювання timeout після заданого ліміту;
- дозвіл двох однакових tool calls;
- спрацювання loop detector на третьому послідовному однаковому виклику.

TC-005 не досяг внутрішнього safety limit. Виконання було перерване зовнішньою Gemini API quota error.

---

## Залежність Latency від складності

Фактичний execution time для завершених tests:

```text
TC-001: 10.578 s
TC-002:  9.047 s
TC-003: 31.937 s
TC-004: 11.469 s
```

TC-003 був найдовшим серед завершених test cases.

Водночас TC-004 також потребував двох tools, але завершився значно швидше.

Отже, результати не демонструють строго лінійної залежності між логічною складністю задачі та execution time.

Значну частину latency створюють зовнішні LLM API requests. Тому network latency, provider response time та поведінка самої моделі можуть впливати на загальний час сильніше, ніж кількість локальних tool calls.

---

## Випадки, коли агент не використав Tool, хоча мав би

Серед завершених TC-001–TC-004 таких випадків не зафіксовано.

Усі required tools, визначені відповідними test cases, були присутні у фактичних trajectories.

Для TC-005 робити висновок про tool selection неможливо, оскільки complex execution не завершився через API quota.

Відсутність завершених tool-call даних TC-005 не інтерпретується як помилка tool selection.

---

# Відомі обмеження

Поточна реалізація має декілька обмежень:

- weather data є детермінованими demo-даними, а не результатом real-time weather API;
- flight data є demo-даними, а не реальною інформацією авіакомпаній;
- destination data підтримує обмежений набір міст;
- LLM-частина потребує інтернет-з'єднання та валідного Gemini API key;
- free-tier quota Gemini може переривати повторні експерименти;
- TC-005 не вдалося завершити під час фінального тестування через вичерпання зовнішньої API quota;
- application-level timeout перевіряється між контрольованими етапами виконання та не є OS-level механізмом примусового скасування вже запущеного HTTP request.

Ці обмеження не впливають на основну навчальну мету проєкту — демонстрацію архітектури та поведінки ReAct-агента.

---

# Що можна покращити

Подальший розвиток проєкту може включати:

- повторний запуск TC-005 після відновлення Gemini API quota;
- інтеграцію реального weather API;
- інтеграцію реального flight search API;
- retry/backoff для тимчасових API rate-limit errors;
- підтримку більшої кількості міст і маршрутів;
- розширення integration test suite;
- додаткові edge cases для Pydantic validation.

---

# Інструкція запуску

## 1. Клонування репозиторію

```bash
git clone <repository-url>
cd hw1_react_agent
```

---

## 2. Створення Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

---

## 3. Встановлення залежностей

```powershell
pip install -r requirements.txt
```

---

## 4. Налаштування Gemini API Key

У корені проєкту потрібно створити `.env`:

```env
GOOGLE_API_KEY=your_api_key_here
```

Файл `.env` виключений з version control і не повинен завантажуватися у GitHub.

---

## 5. Перевірка Tools

```powershell
python tools.py
```

---

## 6. Перевірка Safety Mechanisms

```powershell
python safety.py
```

---

## 7. Перевірка Logger

```powershell
python logger.py
```

---

## 8. Запуск агента

```powershell
python agent.py
```

---

## 9. Запуск повного Test Suite

```powershell
python test_runner.py
```

---

## 10. Запуск окремого Test Case

Test runner підтримує selective execution:

```powershell
python test_runner.py --test TC-005
```

Цей режим дозволяє повторити окремий test case без повторного запуску всього test suite.

---

# Output Files

Основні generated artifacts:

```text
trajectory.json
test_results.json
```

`trajectory.json` містить детальну траєкторію виконання агента.

`test_results.json` містить результати автоматизованого тестування.

Разом ці файли дозволяють аналізувати як фінальний результат, так і внутрішню послідовність виконання ReAct-агента.

---

# Висновки

У межах домашнього завдання реалізовано повний ReAct agent pipeline:

```text
Pydantic Tools
      ↓
LangGraph Agent
      ↓
Tool Selection
      ↓
Tool Execution
      ↓
Observations
      ↓
LLM ReAct Loop
      ↓
Structured Final Response
      ↓
JSON Logging
      ↓
Automated Testing
```

Реалізовано:

- 4 tools з Pydantic v2 validation;
- автономний вибір tools через LLM;
- LangGraph StateGraph;
- цикл LLM–tools–LLM;
- structured final response;
- `max_steps`;
- timeout;
- loop detection;
- JSON trajectory logging;
- automated test runner;
- test cases різної складності.

Чотири integration test cases були успішно завершені та продемонстрували правильний tool selection як для single-tool, так і для multi-tool запитів.

П'ятий complex test був фактично запущений, але не завершився через вичерпання Gemini free-tier API quota. Помилка збережена у `test_results.json` та задокументована як зовнішнє обмеження замість заміни фактичного результату штучним успішним output.

Таким чином, проєкт демонструє основні компоненти автономного ReAct-агента: tool calling, validation, LangGraph orchestration, safety mechanisms, trajectory logging та аналіз поведінки на test cases різної складності.