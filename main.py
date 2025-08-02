import os
import requests
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

from langchain.agents import Tool, AgentExecutor, create_react_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain import hub
from starlette.responses import FileResponse

# --- 1. Завантаження змінних середовища ---
# Завантажуємо ключі API з файлу .env
load_dotenv()

# Перевірка наявності ключів
if "GOOGLE_API_KEY" not in os.environ:
    raise ValueError("Не знайдено GOOGLE_API_KEY. Будь ласка, додайте його до .env файлу.")
if "OPENWEATHER_API_KEY" not in os.environ:
    raise ValueError("Не знайдено OPENWEATHER_API_KEY. Будь ласка, додайте його до .env файлу.")

# --- 2. Створення інструменту для отримання погоди (Weather Tool) ---

# Отримуємо ключ API для погоди
OPENWEATHER_API_KEY = os.environ["OPENWEATHER_API_KEY"]


def get_weather(city: str) -> str:
    """
    Отримує поточну погоду для вказаного міста, використовуючи API OpenWeatherMap.
    Повертає рядок з описом погоди українською мовою.
    """
    # URL для запиту до API з потрібними параметрами
    # units=metric - для отримання температури в Цельсіях
    # lang=ua - для отримання опису погоди українською
    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={OPENWEATHER_API_KEY}&units=metric&lang=ua"

    try:
        response = requests.get(url)
        response.raise_for_status()  # Перевірка на HTTP помилки
        data = response.json()

        # Витягуємо потрібні дані з відповіді
        description = data['weather'][0]['description']
        temp = data['main']['temp']
        feels_like = data['main']['feels_like']
        humidity = data['main']['humidity']

        # Форматуємо результат у зручний для читання рядок
        return (
            f"Погода в місті {city.capitalize()}: {description}. "
            f"Температура: {temp}°C (відчувається як {feels_like}°C). "
            f"Вологість: {humidity}%. "
        )
    except requests.exceptions.HTTPError as http_err:
        # Обробка помилок, наприклад, якщо місто не знайдено (404)
        if response.status_code == 404:
            return f"Помилка: місто '{city}' не знайдено. Перевірте правильність назви."
        return f"Помилка HTTP: {http_err}"
    except Exception as e:
        return f"Виникла помилка при отриманні погоди: {e}"


# Створюємо LangChain Tool на основі нашої функції
weather_tool = Tool(
    name="WeatherTool",
    func=get_weather,
    description="Використовується для отримання актуальної погоди для конкретного міста. На вхід приймає назву міста.",
)

# --- 3. Ініціалізація моделі та агента LangChain ---

# Ініціалізуємо модель Gemini
# temperature=0.7 робить відповіді більш креативними, але все ще збалансованими
llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash-lite", temperature=0.7)

# Список інструментів, які буде використовувати агент
tools = [weather_tool]

# Завантажуємо готовий шаблон промпту для ReAct агента
# ReAct (Reasoning and Acting) - це потужний тип агента, що вміє міркувати та діяти
prompt_template = hub.pull("hwchase17/react")

# Створюємо агента, передаючи йому модель, інструменти та промпт
agent = create_react_agent(llm, tools, prompt_template)

# Створюємо виконавця агента (AgentExecutor), який буде запускати логіку
# verbose=True дозволяє бачити "думки" агента в консолі під час роботи
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# --- 4. Створення веб-додатку за допомогою FastAPI ---

# Ініціалізація FastAPI
app = FastAPI(
    title="API Туристичного Гіда",
    description="Надає поради щодо дозвілля в місті на основі погоди."
)


# Pydantic модель для валідації вхідних даних (назви міста)
class CityRequest(BaseModel):
    city: str


@app.post("/tour-guide", summary="Отримати пораду від туристичного гіда")
async def get_tour_guide_advice(request: CityRequest):
    """
    Приймає назву міста та повертає рекомендації.

    - **city**: Назва міста, для якого потрібна порада (напр., "Київ").
    """
    city = request.city

    # Створюємо повний запит для агента, щоб він зрозумів своє завдання
    input_prompt = (
        f"Ти — досвідчений туристичний гід. "
        f"Спочатку дізнайся погоду в місті {city}, а потім, спираючись на неї та свої знання про це місто, "
        f"напиши розгорнуту пораду: чим сьогодні краще зайнятись? "
        f"Запропонуй 2-3 варіанти для гарної та поганої погоди. "
        f"Відповідь має бути цікавою, неформальною та корисною для туриста. Пиши українською."
    )

    # Викликаємо агента з нашим запитом
    # Використовуємо асинхронний виклик ainvoke, оскільки FastAPI працює асинхронно
    response = await agent_executor.ainvoke({
        "input": input_prompt
    })

    return {"advice": response["output"]}


# Додатковий роут для перевірки роботи сервера
@app.get("/", summary="Перевірка стану сервера")
def read_root():
    return FileResponse("index.html", media_type="text/html")
