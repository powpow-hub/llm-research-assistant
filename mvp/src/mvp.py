"""
Первая сквозная проверка
"""

import requests
import trafilatura
import ollama
from datetime import datetime

SEARXNG_URL = "http://localhost:8888/search"
SUMMARY_MODEL = "qwen2.5:3b-instruct"   # быстрая модель
WRITER_MODEL = "qwen2.5:7b-instruct-q4_K_M"  # более крупная модель

N_RESULTS = 5  # сколько страниц брать

# Поиск через локальный SearXNG
def search_web(query: str, n_results: int = N_RESULTS) -> list[dict]:
    resp = requests.get(
        SEARXNG_URL,
        params={"q": query, "format": "json"},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    return data.get("results", [])[:n_results]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}

# Скачивает страницу и извлекает текст
def fetch_page_text(url: str) -> str | None:
    html = None
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        html = resp.text
    except Exception as e:
        print(f"requests не смог скачать: {e}")

    if html is None:
        try:
            html = trafilatura.fetch_url(url)
        except Exception as e:
            print(f"trafilatura не смог: {e}")
            html = None

    if html is None:
        print("Не удалось скачать страницу ни одним способом")
        return None

    text = trafilatura.extract(html)
    if not text:
        print(" Страница скачана, но текст не найден")
        return None

    return text

# Суммаризация одной страницы, учитывая запрос
def summarize_page(text: str, query: str, url: str) -> str:
    text = text[:4000]
    prompt = (
        f"Тема исследования: \"{query}\"\n\n"
        f"Ниже текст веб-страницы. Составь список из 3-5 тезисов на русском языке "
        f"с конкретными фактами из текста, которые имеют отношение к теме исследования. "
        f"Каждый тезис — отдельная строка, начинающаяся с \"- \". "
        f"Пиши только факты из текста, ничего не придумывай.\n\n"
        f"Текст страницы:\n{text}"
    )
    response = ollama.chat(
        model=SUMMARY_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={
            "num_ctx": 8192,
            "temperature": 0.2,
        },
    )
    result = response["message"]["content"]
    print(f"     [debug] ответ модели: {result[:300]}")
    return result

# Финальный синтез
def write_report(query: str, summaries: list[dict]) -> str:
    sources_block = "\n\n".join(
        f"Источник: {s['url']}\n{s['summary']}" for s in summaries
    )
    prompt = (
        f"Ты - ассистент-исследователь. Напиши структурированный отчёт "
        f"на русском языке в формате markdown по запросу пользователя.\n\n"
        f"Запрос пользователя: \"{query}\"\n\n"
        f"Используй только информацию из источников ниже. "
        f"В конце отчёта добавь раздел \"Источники\" со списком использованных ссылок. "
        f"Структура отчёта: заголовок, краткое введение, несколько тематических разделов "
        f"по существу вопроса, заключение, список источников.\n\n"
        f"Собранные материалы:\n{sources_block}"
    )
    response = ollama.chat(
        model=WRITER_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={
            "temperature": 0.3,
            "num_predict": 1500,
            "num_ctx": 8192,
        },
    )
    return response["message"]["content"]


def run(query: str, output_path: str | None = None) -> str:
    print(f" Поиск по запросу: {query}")
    results = search_web(query)
    print(f" Найдено {len(results)} результатов")

    summaries = []
    print("Скачивание и суммаризация страниц")
    for r in results:
        url = r.get("url")
        print(f" - {url}")
        text = fetch_page_text(url)
        if not text:
            continue
        print(f" текст извлечён ({len(text)} симв.)")
        summary = summarize_page(text, query, url)
        bullet_count = summary.count("\n-") + (1 if summary.strip().startswith("-") else 0)
        if bullet_count == 0:
            print(" пропущено: модель не выделила ни одного тезиса")
            continue
        print(f" добавлено в отчёт ({bullet_count} тезисов)")
        summaries.append({"url": url, "summary": summary})

    print(f"Синтез отчёта из {len(summaries)} релевантных источников")

    debug_path = "last_run_sources.md"
    with open(debug_path, "w", encoding="utf-8") as f:
        f.write(f" Промежуточные тезисы по запросу: {query}\n\n")
        for s in summaries:
            f.write(f" {s['url']}\n{s['summary']}\n\n")
    print(f" Промежуточные тезисы сохранены: {debug_path}")

    if not summaries:
        report = (
            f" Отчёт по запросу: {query}\n\n"
            f" Не удалось собрать релевантные материалы из источников. "
        )
        print("Релевантных источников нет - отчёт не сгенерирован")
    else:
        report = write_report(query, summaries)

    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"report_{timestamp}.md"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f" Отчёт сохранён: {output_path}")
    return output_path


if __name__ == "__main__":
    query = input(" Введите вопрос: ")
    run(query)