"""Обезличивание реальной выгрузки Kaiten перед анализом.

Запускать только локально. Результат (data/tickets.csv) содержит хэши вместо имён и текстов,
но в публичный репозиторий всё равно кладём только выводы и графики, не сами строки.

  python anonymize.py путь/к/выгрузке.xlsx --salt "длинная-случайная-строка"

Соль держите при себе: без неё хэши не связать с людьми.
Названия колонок проверьте по своей выгрузке и поправьте COLUMNS при необходимости.
"""
import argparse
import hashlib
from pathlib import Path

import pandas as pd

# колонка в выгрузке Kaiten → колонка, которую ждёт analysis.py
COLUMNS = {
    "ID": "ticket_id",
    "Дата создания": "created_at",
    "Взята в работу": "taken_at",
    "Выполнена": "resolved_at",
    "Уровень": "level",
    "Тип": "category",
    "Автор": "author",
    "Ответственный": "agent",
    "Описание": "description",
    "Оценка": "rating",
    "Дата оценки": "rated_at",
    "Сообщений автору": "messages_to_author",  # если такой колонки нет, см. ниже
}


def h(value: object, salt: str, prefix: str) -> str:
    return f"{prefix}_{hashlib.sha256(f'{salt}{value}'.encode()).hexdigest()[:10]}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--salt", required=True)
    args = ap.parse_args()

    src = Path(args.src)
    raw = pd.read_excel(src) if src.suffix in {".xlsx", ".xls"} else pd.read_csv(src)
    missing = [c for c in COLUMNS if c not in raw.columns]
    if missing:
        print("Нет колонок:", missing, "\nЕсть:", list(raw.columns))
    df = raw[[c for c in COLUMNS if c in raw.columns]].rename(columns=COLUMNS)

    df["author"] = df["author"].map(lambda v: h(v, args.salt, "author"))
    df["agent"] = df["agent"].map(lambda v: h(v, args.salt, "agent"))
    # короткие заглушки («-», «ниже») не личные данные; остальной текст заменяем хэшем,
    # чтобы правило дубликатов по-прежнему видело одинаковые тексты
    df["description"] = df["description"].fillna("").astype(str).map(
        lambda t: t if len(t.strip()) <= 12 else h(t.strip().lower(), args.salt, "text"))
    if "messages_to_author" not in df:
        # в выгрузке нет счётчика сообщений: правило «пустых» закрытий тогда опирается только на время
        df["messages_to_author"] = 0
        print("Внимание: нет колонки с числом сообщений, правило быстрых закрытий станет грубее")
    for c in ["created_at", "taken_at", "resolved_at", "rated_at"]:
        if c in df:
            df[c] = pd.to_datetime(df[c], dayfirst=True, errors="coerce")

    out = Path(__file__).parent / "data"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "tickets.csv", index=False)
    print(f"Готово: {len(df)} заявок → data/tickets.csv")


if __name__ == "__main__":
    main()
