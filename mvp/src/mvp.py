"""
MVP пайплайна Deep Research ассистента
Пока без рефлексии
"""

import requests
import trafilatura
import ollama
from datetime import datetime

SEARXNG_URL = "http://localhost:8888/search"
SUMMARY_MODEL = "qwen2.5:3b-instruct"   # быстрая модель
WRITER_MODEL = "qwen2.5:7b-instruct-q4_K_M"  # более крупная модель

N_RESULTS = 5  # сколько страниц брать

# Разбиваем запрос на несколько подзапросов
def decompose_query(query: str, n_subqueries: int = 4) -> list[str]:
    prompt = (
        f"Ты помогаешь спланировать исследование по вопросу: \"{query}\"\n\n"
        f"Разбей его на {n_subqueries} конкретных, разноплановых поисковых подзапроса, "
        f"которые вместе дадут полную картину по теме. "
        f"Каждый подзапрос - короткая фраза для поиска в интернете (не вопрос, а поисковый запрос), "
        f"на отдельной строке, без нумерации и пояснений.\n\n"
        f"Пример для темы \"тенденции в развитии электромобилей\":\n"
        f"новые модели электромобилей 2026\n"
        f"технологии аккумуляторов электромобилей 2026\n"
        f"регулирование рынка электромобилей 2026\n"
        f"инфраструктура зарядных станций тренды"
    )
    response = ollama.chat(
        model=SUMMARY_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.4, "num_ctx": 4096},
    )
    lines = [
        line.strip("- \t")
        for line in response["message"]["content"].split("\n")
        if line.strip()
    ]
    subqueries = lines[:n_subqueries]
    print(f"[debug] подзапросы: {subqueries}")
    return subqueries if subqueries else [query]  # fallback на исходный запрос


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
        print(f"requests не смог скачать")

    if html is None:
        # запасной вариант
        try:
            html = trafilatura.fetch_url(url)
        except Exception as e:
            print(f"trafilatura.fetch_url тоже не смог")
            html = None

    if html is None:
        print("Не удалось скачать страницу ни одним способом")
        return None

    text = trafilatura.extract(html)
    if not text:
        print("Страница скачана, но trafilatura не нашла в ней текст")
        return None

    return text

# Суммаризация одной страницы, учитывая запрос
def summarize_page(text: str, query: str, url: str) -> str:
    text = text[:4000]
    prompt = (
        f"Тема исследования: \"{query}\"\n\n"
        f"Ниже текст веб-страницы. Составь список из 2-5 тезисов на русском языке "
        f"с конкретными фактами из текста, которые ИМЕЮТ ПРЯМОЕ отношение к теме исследования. "
        f"Каждый тезис — отдельная строка, начинающаяся с \"- \". "
        f"Используй только факты, явно присутствующие в тексте — конкретные цифры, названия, события. "
        f"Не пиши общие рассуждения без конкретики. "
        f"Если в тексте нет прямо относящихся к теме фактов, напиши одну строку: "
        f"\"- Релевантных фактов не найдено\".\n\n"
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
    print(f"[debug] ответ модели: {result[:300]}")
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
    print(f"[1/5] Декомпозиция запроса: {query}")
    subqueries = decompose_query(query)
    print(f"Подвопросы: {subqueries}")

    summaries = []
    results_per_subquery = 3  # меньше источников

    print("[2/5] Поиск и суммаризация по каждому подвопросу")
    seen_urls = set()
    for sq in subqueries:
        print(f"Подвопрос: {sq}")
        results = search_web(sq, n_results=results_per_subquery)
        print(f"Найдено {len(results)} результатов")
        for r in results:
            url = r.get("url")
            if url in seen_urls:
                print(f"- {url} (уже обработан, пропуск)")
                continue
            seen_urls.add(url)
            print(f"- {url}")
            text = fetch_page_text(url)
            if not text:
                continue
            print(f"текст извлечён ({len(text)} символов), суммаризация")
            summary = summarize_page(text, query, url)
            bullet_count = summary.count("\n-") + (1 if summary.strip().startswith("-") else 0)
            if bullet_count == 0:
                print("пропущено: нет ни одного тезиса")
                continue
            print(f"добавлено в отчёт ({bullet_count} тезисов)")
            summaries.append({"url": url, "summary": summary, "subquery": sq})

    # сохраняем промежуточные тезисы отдельно (для проверки, откуда взят каждый факт)
    debug_path = "last_run_sources.md"
    with open(debug_path, "w", encoding="utf-8") as f:
        f.write(f"# Промежуточные тезисы по запросу: {query}\n\n")
        for s in summaries:
            f.write(f"## {s['url']}\n{s['summary']}\n\n")
    print(f"Промежуточные тезисы сохранены: {debug_path}")

    print(f"[3/5] Синтез отчёта из {len(summaries)} релевантных источников")
    if not summaries:
        report = (
            f"# Отчёт по запросу: {query}\n\n"
            f"Не удалось собрать релевантные материалы из открытых источников."
            f"Отчёт не сформирован, чтобы не выдавать непроверенную информацию."
        )
        with open("report_error.md" if output_path is None else output_path, "w", encoding="utf-8") as f:
            f.write(report)
        print("Релевантных источников не найдено — отчёт не сгенерирован")
        return report

    report = write_report(query, summaries)

    print("[4/5] Отчёт сгенерирован")
    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"report_{timestamp}.md"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"[5/5] Отчёт сохранён: {output_path}")
    return output_path


if __name__ == "__main__":
    query = ""
    while not query.strip():
        query = input("Введите вопрос: ")
        if not query.strip():
            print("Вопрос не может быть пустым!")
    run(query)