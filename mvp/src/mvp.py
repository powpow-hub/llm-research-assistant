"""
MVP пайплайна ассистента
Запрос ->
-> декомпозиция на подвопросы (LLM) ->
-> для каждого подвопроса:поиск (SearXNG) ->
-> извлечение текста страниц (trafilatura) ->
-> суммаризация в тезисы (лёгкая модель) ->
-> оценивает полноту собранного и при пробелах запускает ещё один целевой раунд поиска (до 2 раундов суммарно) ->
-> финальный синтез отчёта из всех тезисов (более крупная модель) ->
-> сохранение в markdown
"""

import time
import requests
import trafilatura
import ollama
from datetime import datetime

from export import markdown_to_pdf

SEARXNG_URL = "http://localhost:8888/search"
SUMMARY_MODEL = "qwen2.5:3b-instruct"   # быстрая модель
WRITER_MODEL = "qwen2.5:7b-instruct-q4_K_M"  # более крупная модель

N_RESULTS = 5  # сколько страниц брать

# Разбиваем запрос на несколько подзапросов
def decompose_query(query: str, n_subqueries: int = 4) -> list[str]:
    if not query.strip():
        raise ValueError("decompose_query получила пустую строку")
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
        resp.encoding = resp.apparent_encoding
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

    mojibake_markers = text.count("Ð") + text.count("Ñ")
    if mojibake_markers > len(text) * 0.05:
        print("Похоже на испорченную кодировку, страница пропущена")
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

# Убираем обертку ```markdown ... ```
def strip_code_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        # убираем первую строку целиком
        lines = text.split("\n")
        lines = lines[1:]
        # и завершающие ```
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text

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

# Прогоняет поиск и суммаризацию по списку подзапросов, пропуская уже виденные URL
def search_and_summarize(subqueries: list[str], query: str, seen_urls: set, results_per_subquery: int = 3) -> list[dict]:
    new_summaries = []
    for sq in subqueries:
        print(f"Подвопрос: {sq}")
        time.sleep(2)
        results = search_web(sq, n_results=results_per_subquery)
        if not results:
            print("0 результатов, повтор через 5 сек")
            time.sleep(5)
            results = search_web(sq, n_results=results_per_subquery)
        print(f"Найдено {len(results)} результатов")
        for r in results:
            url = r.get("url")
            if url in seen_urls:
                print(f"- {url} (пропуск)")
                continue
            seen_urls.add(url)
            print(f"- {url}")
            text = fetch_page_text(url)
            if not text:
                continue
            print(f"текст извлечён ({len(text)} символов)")
            summary = summarize_page(text, query, url)
            bullet_count = summary.count("\n-") + (1 if summary.strip().startswith("-") else 0)
            is_empty_verdict = "релевантных фактов не найдено" in summary.lower()
            if bullet_count == 0 or is_empty_verdict:
                print("пропущено: релевантных фактов не найдено / нет тезисов")
                continue
            print(f"добавлено в отчёт ({bullet_count} тезисов)")
            new_summaries.append({"url": url, "summary": summary, "subquery": sq})
    return new_summaries

# Достаточно ли собранных тезисов для полного отчёта
def reflect_on_coverage(query: str, summaries: list[dict], n_extra: int = 3, min_sources: int = 5) -> list[str]:
    if not summaries:
        return []  # нечего оценивать, дополнительный поиск всё равно не поможет без базовых данных

    if len(summaries) < min_sources:
        print(f"[debug] источников меньше порога ({len(summaries)} < {min_sources}), принудительно продолжаем")
        topic_keywords = query.rstrip("?").strip()
        return [f"{topic_keywords} новости", f"{topic_keywords} обзор"]

    collected = "\n".join(f"- ({s['subquery']}): {s['summary'][:200]}" for s in summaries)
    prompt = (
        f"Тема исследования: \"{query}\"\n\n"
        f"Уже собраны следующие тезисы по теме:\n{collected}\n\n"
        f"Оцени: достаточно ли этой информации, чтобы написать полный и разносторонний отчёт "
        f"по теме исследования? Если да — ответь ровно одним словом: ДОСТАТОЧНО\n"
        f"Если есть явные пробелы (важные аспекты темы не затронуты) — перечисли "
        f"до {n_extra} новых поисковых подзапросов (не вопросов, а коротких поисковых фраз) "
        f"для восполнения пробелов, каждый на отдельной строке, без пояснений."
    )
    response = ollama.chat(
        model=SUMMARY_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.3, "num_ctx": 4096},
    )
    result = response["message"]["content"].strip()
    print(f"[debug] рефлексия: {result[:300]}")

    if "достаточно" in result.lower() and len(result) < 40:
        return []

    lines = [line.strip("-\t") for line in result.split("\n") if line.strip()]
    # на случай если модель всё-таки где-то вставила "ДОСТАТОЧНО" построчно
    lines = [l for l in lines if "достаточно" not in l.lower()]
    return lines[:n_extra]


def run(query: str, output_path: str | None = None) -> str:
    print(f"[1/6] Декомпозиция запроса: {query}")
    subqueries = decompose_query(query)
    print(f"Подвопросы: {subqueries}")

    results_per_subquery = 3  # меньше источников на подвопрос
    seen_urls = set()

    print("[2/6] Поиск и суммаризация по каждому подвопросу (раунд 1)")
    summaries = search_and_summarize(subqueries, query, seen_urls, results_per_subquery)

    print("[3/6] Оценка полноты собранной информации")
    extra_subqueries = reflect_on_coverage(query, summaries)
    max_rounds = 2  # доп. раунды
    round_num = 1
    while extra_subqueries and round_num < max_rounds:
        round_num += 1
        print(f"Обнаружены недостатки, доп. подзапросы: {extra_subqueries}")
        print(f"Раунд {round_num}: поиск и суммаризация дополнительно")
        extra_summaries = search_and_summarize(extra_subqueries, query, seen_urls, results_per_subquery)
        summaries.extend(extra_summaries)
        extra_subqueries = reflect_on_coverage(query, summaries)
    if not extra_subqueries:
        print("Информации достаточно")
    else:
        print(f"Достигнут лимит раундов ({max_rounds}), продолжаем с тем, что есть")

    # для проверки, откуда взят каждый факт
    debug_path = "last_run_sources.md"
    with open(debug_path, "w", encoding="utf-8") as f:
        f.write(f"# Промежуточные тезисы по запросу: {query}\n\n")
        for s in summaries:
            f.write(f"## {s['url']}\n{s['summary']}\n\n")
    print(f"Промежуточные тезисы сохранены: {debug_path}")

    print(f"[4/6] Синтез отчёта из {len(summaries)} релевантных источников")
    if not summaries:
        report = (
            f"# Отчёт по запросу: {query}\n\n"
            f"Не удалось собрать релевантные материалы из открытых источников "
            f"(страницы не скачались или не прошли фильтр релевантности). "
            f"Отчёт не сформирован, чтобы не выдавать непроверенную информацию.\n\n"
            f"Рекомендуется повторить запрос позже или проверить доступность "
            f"источников и логи выполнения."
        )
        with open("report_error.md" if output_path is None else output_path, "w", encoding="utf-8") as f:
            f.write(report)
        print("Релевантных источников не найдено")
        return report

    report = write_report(query, summaries)
    report = strip_code_fence(report)

    print("[5/6] Отчёт сгенерирован")
    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"report_{timestamp}.md"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)

    base_path = output_path.rsplit(".", 1)[0]
    pdf_path = f"{base_path}.pdf"
    try:
        markdown_to_pdf(report, pdf_path)
        print(f"Также сохранено: {pdf_path}")
    except Exception as e:
        print(f"Не удалось создать pdf-файл: {e}")

    print(f"[6/6] Отчёт сохранён: {output_path}")
    return output_path


if __name__ == "__main__":
    query = ""
    while not query.strip():
        query = input("Введите вопрос: ")
        if not query.strip():
            print("Вопрос не может быть пустым!")
    run(query)