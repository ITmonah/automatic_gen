import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter, sleep

import requests

from rag import NO_ANSWER, RAG, answer_question, build_context


# Вопрос, нужные разделы, ожидаемый ответ
TESTS = [
    ("Какой объём у чайника K100?", ["kettle-k100:1"], "1,7 л."),
    ("Сколько скоростей у блендера B200?", ["blender-b200:1"], "Две."),
    ("Сколько дней длится гарантия на пылесос V300?", ["vacuum-v300:3"], "730 дней."),
    ("K100 выключается ещё до кипения. Какие признаки этой поломки сообщить поддержке?",
     ["kettle-k100:4"], "Загорается ли индикатор и когда отключается чайник."),
    ("Куда идти, если гарантия уже закончилась и прибор нужно починить?",
     ["support-rules:3"], "В сервисный центр, чтобы уточнить возможность диагностики и ремонта."),
    ("Какой фильтр у vacuum-v300? Это HEPA?", ["vacuum-v300:1"], "Да, HEPA."),
    ("Есть ли мерный стакан в коробке blender-b200?", ["blender-b200:2"], "Да, есть."),
    ("Есть ли у kettle-k100 подставка и отключается ли он после закипания?",
     ["kettle-k100:1", "kettle-k100:2"], "Подставка в комплекте. При закипании чайник отключается."),
    ("Какой срок гарантии у B200 и какой у V300?",
     ["blender-b200:3", "vacuum-v300:3"], "B200 — 365 дней, V300 — 730 дней."),
    ("Что сообщить об остановке V300 во время уборки и какие данные нужны о покупке?",
     ["vacuum-v300:4", "support-rules:1"], "Время до остановки, повторяется ли она и дата покупки."),
    ("Что подготовить при действующей гарантии и у кого узнать, будет ли ремонт платным?",
     ["support-rules:2", "support-rules:4"], "Подтверждение покупки. Об оплате спросить в сервисном центре."),
    ("B200 не запускается. Какие признаки этой поломки описать поддержке?",
     ["blender-b200:4"], "На какой скорости возникает проблема и слышно ли двигатель."),
    ("Сколько стоит доставка в Казань?", [], NO_ANSWER),
    ("Какой длины кабель у чайника K100?", [], NO_ANSWER),
    ("Можно ли мыть насадку B200 в посудомоечной машине?", [], NO_ANSWER),
]

MODES = {
    "Обычный": {},
    "Hybrid Search": {"hybrid": True},
    "Metadata Filtering": {"filter_products": True},
    "Оба метода": {"hybrid": True, "filter_products": True},
}


def evaluate(with_answers, saved_cases=()):
    rag = RAG()
    rag.search(TESTS[0][0])  # Первый поиск прогревает модель и не входит в замеры.
    saved_answers = {
        (case["question"], tuple(run["found"])): run["reply"]
        for case in saved_cases for run in case["runs"].values()
        if "answer" in run.get("reply", {})
    }
    limit_error = None
    cases = []
    for number, (question, relevant, expected) in enumerate(TESTS, 1):
        runs = {}
        answers = {}
        for mode, options in MODES.items():
            start = perf_counter()
            chunks = rag.search(question, **options)
            search_ms = (perf_counter() - start) * 1000
            context = build_context(chunks)
            found = [chunk["chunk_id"] for chunk in chunks]
            row = {"found": found, "search_ms": round(search_ms, 3), "context_chars": len(context)}
            if with_answers:
                if context not in answers:
                    reply = saved_answers.get((question, tuple(found))) or limit_error
                    if reply is None:
                        try:
                            reply = answer_question(question, chunks)
                        except (ValueError, requests.RequestException) as error:
                            reply = {"error": str(error)}
                            if "free-models-per-day" in str(error):
                                limit_error = reply
                        sleep(3)
                    answers[context] = reply
                row["reply"] = answers[context]
            runs[mode] = row
        cases.append({"question": question, "relevant": relevant, "expected": expected, "runs": runs})
        if with_answers:
            print(f"{number}/{len(TESTS)} {question}", flush=True)
    return cases


def summarize(cases, with_answers):
    summary = {}
    for mode in MODES:
        runs = [case["runs"][mode] for case in cases]
        recalls = [
            len(set(case["relevant"]) & set(case["runs"][mode]["found"])) / len(case["relevant"])
            for case in cases if case["relevant"]
        ]
        row = {
            "Hit@3": round(mean(recall > 0 for recall in recalls), 3),
            "Recall@3": round(mean(recalls), 3),
            "Поиск, мс": round(mean(run["search_ms"] for run in runs), 2),
            "Контекст, символы": round(mean(run["context_chars"] for run in runs)),
        }
        if with_answers:
            missing = [case["runs"][mode]["reply"] for case in cases if not case["relevant"]]
            checked = [reply["answer"] for reply in missing if "answer" in reply]
            row["Верные отказы"] = f"{checked.count(NO_ANSWER)}/{len(checked)}" if checked else "—"
            row["Проверено отказов"] = f"{len(checked)}/{len(missing)}"
            row["Ошибки ответа"] = sum("error" in run["reply"] for run in runs)
        summary[mode] = row
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сравнение четырёх вариантов поиска")
    parser.add_argument("--answers", action="store_true", help="Также получить ответы через OpenRouter")
    parser.add_argument("--output", type=Path, help="Сохранить вопросы и результаты в JSON")
    parser.add_argument("--resume", action="store_true", help="Использовать ответы из предыдущего прогона")
    args = parser.parse_args()
    if args.resume and (not args.answers or not args.output or not args.output.is_file()):
        parser.error("--resume требует --answers и существующего файла --output")
    saved_cases = json.loads(args.output.read_text(encoding="utf-8"))["cases"] if args.resume else []
    cases = evaluate(args.answers, saved_cases)
    summary = summarize(cases, args.answers)
    print("\nРезультаты поиска")
    for mode, row in summary.items():
        print(f"\n{mode}")
        print(f"  Hit@3: {row['Hit@3']:.1%}")
        print(f"  Recall@3: {row['Recall@3']:.1%}")
        print(f"  Среднее время поиска: {row['Поиск, мс']} мс")
        print(f"  Средний размер контекста: {row['Контекст, символы']} символов")
        if args.answers:
            print(f"  Верные отказы: {row['Верные отказы']}")
            print(f"  Проверено вопросов без ответа: {row['Проверено отказов']}")
            print(f"  Ошибки ответа: {row['Ошибки ответа']}")
    if args.output:
        report = {"summary": summary, "cases": cases}
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
