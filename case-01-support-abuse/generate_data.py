"""Синтетическая выгрузка заявок техподдержки в формате, близком к Kaiten.

Реальные заявки содержат персональные данные учеников, кураторов и коллег, поэтому в публичный
репозиторий идёт только синтетика. Распределения подобраны по агрегатам реального потока
(доли уровней, медианы решения, 22% описаний-заглушек, треть заявок по оплатам).

В данные подмешаны три вида злоупотреблений. Метки лежат отдельно в data/truth.csv,
analysis.py их не видит до шага оценки.
  fake_close   — сотрудник закрывает заявку за 1–2 минуты без единого сообщения автору,
                 чтобы поднять свои показатели.
  rating_farm  — несколько «своих» авторов ставят пятёрки одному сотруднику пачками.
  duplicate    — автор создаёт одну и ту же заявку повторно в течение нескольких минут.

Запуск: python generate_data.py   (создаёт data/tickets.csv и data/truth.csv)
"""
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
OUT = Path(__file__).parent / "data"
START, END = pd.Timestamp("2024-10-01"), pd.Timestamp("2026-09-30")

AGENTS = ["agent_A", "agent_B", "agent_C", "agent_D", "agent_E"]
LEVELS = {"L1": 0.20, "L2": 0.25, "internal": 0.55}
# медиана решения в часах по уровню
RESOLVE_MEDIAN_H = {"L1": 1.6, "L2": 12.0, "internal": 0.6}
CATEGORIES = {"payment_bitrix": 0.33, "lesson_access": 0.20, "video_audio": 0.17,
              "schedule": 0.15, "other": 0.15}
PLACEHOLDERS = ["опишу", "ниже", "-", ".", "см. скрин", "срочно"]
TEMPLATES = {
    "payment_bitrix": "Не проходит оплата по сделке, ученик оплатил пакет ({n} шт.), в Битриксе не отражается",
    "lesson_access": "Ученик не может зайти на урок, пишет ошибку доступа, урок через {n}0 минут",
    "video_audio": "У преподавателя пропадает звук на уроке, перезаход не помогает, уже {n}-й раз за урок",
    "schedule": "Нужно перенести занятия ({n} шт.) в расписании, в системе не даёт выбрать слот",
    "other": "Вопрос по работе платформы, подробности в переписке, учеников затронуто: {n}",
}


def daily_counts() -> pd.Series:
    days = pd.date_range(START, END, freq="D")
    # нагрузка растёт со временем и примерно удваивается с августа 2026
    trend = np.linspace(11, 17, len(days))
    trend[days >= "2026-08-01"] *= 2.0
    weekday = np.where(days.dayofweek >= 5, 0.45, 1.0)
    return pd.Series(RNG.poisson(trend * weekday), index=days)


def base_tickets() -> pd.DataFrame:
    counts = daily_counts()
    rows = []
    n_authors = 420
    # Зипф: небольшое число кураторов создаёт большую часть заявок
    author_w = 1 / np.arange(1, n_authors + 1) ** 0.95
    author_w /= author_w.sum()
    for day, k in counts.items():
        for _ in range(k):
            minutes = RNG.uniform(11.5 * 60, 23 * 60)  # рабочие часы 11:30–23:00
            rows.append({
                "created_at": day + pd.Timedelta(minutes=minutes),
                "level": RNG.choice(list(LEVELS), p=list(LEVELS.values())),
                "category": RNG.choice(list(CATEGORIES), p=list(CATEGORIES.values())),
                "author": f"author_{RNG.choice(n_authors, p=author_w):03d}",
                "agent": RNG.choice(AGENTS, p=[0.26, 0.24, 0.22, 0.16, 0.12]),
            })
    df = pd.DataFrame(rows).sort_values("created_at").reset_index(drop=True)

    # время взятия: в тихие дни очередь проверяют реже (наблюдение из реального потока)
    per_day_level = df.groupby([df.created_at.dt.date, "level"]).transform("size")
    quiet = per_day_level <= 3
    take_min = RNG.exponential(np.where(quiet, 4.5, 2.0))
    df["taken_at"] = df.created_at + pd.to_timedelta(take_min, unit="m")

    med = df.level.map(RESOLVE_MEDIAN_H).to_numpy()
    resolve_h = RNG.lognormal(np.log(med), 1.0)
    df["resolved_at"] = df.taken_at + pd.to_timedelta(np.maximum(resolve_h, 0.05), unit="h")
    df["messages_to_author"] = np.maximum(1, RNG.poisson(np.where(df.level == "L2", 4, 2)))

    is_ph = RNG.random(len(df)) < 0.22
    df["description"] = [
        RNG.choice(PLACEHOLDERS) if ph else TEMPLATES[c].format(n=RNG.integers(1, 9))
        for ph, c in zip(is_ph, df.category)
    ]
    rated = RNG.random(len(df)) < 0.20
    df["rating"] = np.where(rated, RNG.choice([5, 5, 5, 5, 5, 5, 4, 4, 3, 2], len(df)), np.nan)
    df["rated_at"] = np.where(
        rated, df.resolved_at + pd.to_timedelta(RNG.exponential(20, len(df)), unit="h"), pd.NaT)
    df["rated_at"] = pd.to_datetime(df["rated_at"])
    df["anomaly"] = ""
    return df


def inject_fake_close(df: pd.DataFrame) -> None:
    """agent_D в три месяца пикового сезона закрывает половину заявок за 1–2 минуты без контакта."""
    window = df.created_at.between("2026-06-01", "2026-08-31") & (df.agent == "agent_D")
    idx = df[window].sample(frac=0.5, random_state=1).index
    df.loc[idx, "resolved_at"] = df.loc[idx, "taken_at"] + pd.to_timedelta(
        RNG.uniform(40, 130, len(idx)), unit="s")
    df.loc[idx, "messages_to_author"] = 0
    df.loc[idx, "rating"] = np.nan
    df.loc[idx, "rated_at"] = pd.NaT
    df.loc[idx, "anomaly"] = "fake_close"


def inject_rating_farm(df: pd.DataFrame) -> None:
    """Три «своих» автора ставят agent_B пятёрки пачками в течение часа."""
    friends = ["author_377", "author_391", "author_405"]
    for _ in range(14):
        day = START + pd.Timedelta(days=int(RNG.integers(200, 700)))
        t0 = day + pd.Timedelta(hours=float(RNG.uniform(12, 20)))
        author = RNG.choice(friends)
        for j in range(int(RNG.integers(3, 6))):
            created = t0 + pd.Timedelta(minutes=j * float(RNG.uniform(4, 12)))
            taken = created + pd.Timedelta(minutes=float(RNG.uniform(0.3, 1.5)))
            resolved = taken + pd.Timedelta(minutes=float(RNG.uniform(3, 9)))
            df.loc[len(df)] = {
                "created_at": created, "level": "internal", "category": "other",
                "author": author, "agent": "agent_B", "taken_at": taken,
                "resolved_at": resolved, "messages_to_author": 1,
                "description": TEMPLATES["other"].format(n=1), "rating": 5.0,
                "rated_at": resolved + pd.Timedelta(minutes=float(RNG.uniform(1, 5))),
                "anomaly": "rating_farm",
            }


def inject_duplicates(df: pd.DataFrame) -> None:
    """Автор повторно создаёт ту же заявку через 1–6 минут (часто от нетерпения или по ошибке формы)."""
    src = df[df.anomaly == ""].sample(220, random_state=2)
    for _, r in src.iterrows():
        d = r.copy()
        d["created_at"] = r.created_at + pd.Timedelta(minutes=float(RNG.uniform(1, 6)))
        d["taken_at"] = d.created_at + pd.Timedelta(minutes=float(RNG.exponential(2)))
        d["resolved_at"] = d.taken_at + pd.Timedelta(minutes=float(RNG.uniform(1, 10)))
        d["messages_to_author"] = int(RNG.integers(0, 2))
        d["agent"] = RNG.choice(AGENTS)
        d["rating"], d["rated_at"] = np.nan, pd.NaT
        d["anomaly"] = "duplicate"
        df.loc[len(df)] = d


def main() -> None:
    df = base_tickets()
    inject_fake_close(df)
    inject_rating_farm(df)
    inject_duplicates(df)
    df = df.sort_values("created_at").reset_index(drop=True)
    for c in ["created_at", "taken_at", "resolved_at", "rated_at"]:
        df[c] = pd.to_datetime(df[c]).dt.round("s")
    df.insert(0, "ticket_id", np.arange(100000, 100000 + len(df)))

    OUT.mkdir(exist_ok=True)
    df[["ticket_id", "anomaly"]].to_csv(OUT / "truth.csv", index=False)
    df.drop(columns="anomaly").to_csv(OUT / "tickets.csv", index=False)
    print(f"tickets: {len(df)}; injected: {df.anomaly.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
