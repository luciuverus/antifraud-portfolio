"""Поиск злоупотреблений в потоке заявок техподдержки: правила на SQL + Isolation Forest.

Ход работы как у аналитика антифрода:
  1. правило v1 на простом признаке → смотрим ложные срабатывания → уточняем до v2;
  2. переходим от заявок к субъектам (сотрудник, автор) и ищем концентрацию;
  3. сравниваем правила с моделью без учителя;
  4. только в конце сверяемся с разметкой (data/truth.csv), которой в реальной жизни нет.

Запуск: python analysis.py   (пишет report.md и картинки в img/)
"""
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
DATA, IMG = HERE / "data", HERE / "img"
IMG.mkdir(exist_ok=True)

INK, MUTED, ACCENT, ALERT, GRID = "#1c211e", "#6b7570", "#2d6fa3", "#c0392b", "#e3e6e4"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})

df = pd.read_csv(DATA / "tickets.csv",
                 parse_dates=["created_at", "taken_at", "resolved_at", "rated_at"])
con = duckdb.connect()
con.register("tickets", df)


def q(sql: str) -> pd.DataFrame:
    return con.execute(sql).df()


# ---------------------------------------------------------------- 1. быстрые закрытия
FAST_V1 = q("""
    SELECT ticket_id FROM tickets
    WHERE date_diff('second', taken_at, resolved_at) < 180 AND messages_to_author = 0
""")

# у дубликата есть «старший брат»: тот же автор, та же категория и тот же текст за 10 минут до него
DUP = q("""
    SELECT DISTINCT b.ticket_id
    FROM tickets a JOIN tickets b
      ON a.author = b.author AND a.category = b.category
     AND b.created_at > a.created_at
     AND b.created_at <= a.created_at + INTERVAL 10 MINUTE
     AND a.description = b.description
     AND length(a.description) > 12          -- заглушки вида «-» совпадают случайно
""")
DUP_V1 = q("""
    SELECT DISTINCT b.ticket_id
    FROM tickets a JOIN tickets b
      ON a.author = b.author AND a.category = b.category
     AND b.created_at > a.created_at
     AND b.created_at <= a.created_at + INTERVAL 10 MINUTE
""")
con.register("dup", DUP)

# v2: быстро закрыть дубликат без переписки — нормально, это не накрутка
FAST_V2 = q("""
    SELECT t.ticket_id FROM tickets t
    WHERE date_diff('second', t.taken_at, t.resolved_at) < 180
      AND t.messages_to_author = 0
      AND t.ticket_id NOT IN (SELECT ticket_id FROM dup)
""")
con.register("fast", FAST_V2)

BY_AGENT_MONTH = q("""
    SELECT agent, date_trunc('month', created_at) AS month,
           count(*) AS tickets,
           avg(CASE WHEN ticket_id IN (SELECT ticket_id FROM fast) THEN 1 ELSE 0 END) AS fast_share
    FROM tickets GROUP BY 1, 2 ORDER BY 2, 1
""")
AGENT_TOTAL = q("""
    SELECT agent, count(*) AS tickets,
           sum(CASE WHEN ticket_id IN (SELECT ticket_id FROM fast) THEN 1 ELSE 0 END) AS fast
    FROM tickets GROUP BY 1 ORDER BY fast DESC
""")

# ---------------------------------------------------------------- 2. пачки оценок
RATING_BURSTS = q("""
    WITH r AS (
        SELECT ticket_id, author, agent, rated_at,
               count(*) OVER (PARTITION BY author, agent ORDER BY rated_at
                              RANGE BETWEEN INTERVAL 2 HOUR PRECEDING AND INTERVAL 2 HOUR FOLLOWING) AS n_window
        FROM tickets WHERE rating = 5
    )
    SELECT ticket_id, author, agent FROM r WHERE n_window >= 3
""")
FARM_PAIRS = (RATING_BURSTS.groupby(["author", "agent"]).size()
              .rename("ratings").reset_index().sort_values("ratings", ascending=False))

# ---------------------------------------------------------------- 3. Isolation Forest
feat = pd.DataFrame({
    "take_s": np.log1p((df.taken_at - df.created_at).dt.total_seconds()),
    "resolve_s": np.log1p((df.resolved_at - df.taken_at).dt.total_seconds()),
    "msgs": df.messages_to_author,
    "hour": df.created_at.dt.hour + df.created_at.dt.minute / 60,
    "desc_len": df.description.str.len(),
    "rated_fast": ((df.rated_at - df.resolved_at).dt.total_seconds() < 600).astype(int),
})
iso = IsolationForest(n_estimators=300, contamination=0.04, random_state=0).fit(feat)
df["iso_score"] = -iso.score_samples(feat)
ISO_TOP = df.nlargest(int(len(df) * 0.04), "iso_score")[["ticket_id"]]

# ---------------------------------------------------------------- 4. побочный вывод: SLA 5 минут
df["take_min"] = (df.taken_at - df.created_at).dt.total_seconds() / 60
day_load = df.groupby([df.created_at.dt.date, "level"]).ticket_id.transform("size")
df["load"] = pd.cut(day_load, [0, 3, 8, 1000], labels=["1–3 в день", "4–8 в день", "9+ в день"])
SLA = df.groupby("load", observed=True).agg(tickets=("ticket_id", "size"),
                                            late=("take_min", lambda s: (s > 5).mean()))

# ---------------------------------------------------------------- оценка по разметке
truth = pd.read_csv(DATA / "truth.csv").fillna("")


def score(flagged: pd.DataFrame, label: str | None) -> dict:
    ids = set(flagged.ticket_id)
    pos = set(truth.ticket_id[truth.anomaly != ""] if label is None
              else truth.ticket_id[truth.anomaly == label])
    tp = len(ids & pos)
    return {"flagged": len(ids), "tp": tp,
            "precision": tp / len(ids) if ids else 0.0, "recall": tp / len(pos) if pos else 0.0}


EVAL = pd.DataFrame({
    "Быстрое закрытие v1": score(FAST_V1, "fake_close"),
    "Быстрое закрытие v2": score(FAST_V2, "fake_close"),
    "Дубликаты v1": score(DUP_V1, "duplicate"),
    "Дубликаты v2": score(DUP, "duplicate"),
    "Пачки пятёрок": score(RATING_BURSTS, "rating_farm"),
    "Isolation Forest, топ-4%": score(ISO_TOP, None),
}).T
union = pd.concat([FAST_V2, DUP, RATING_BURSTS[["ticket_id"]]]).drop_duplicates()
EVAL.loc["Три правила вместе"] = score(union, None)
iso_by_type = truth[truth.ticket_id.isin(ISO_TOP.ticket_id)].anomaly.replace("", "норма").value_counts()
iso_hit = int(iso_by_type.drop("норма", errors="ignore").sum())
iso_norm_share = iso_by_type.get("норма", 0) / iso_by_type.sum()
n_anom = int((truth.anomaly != "").sum())
dup_fp_farm = int(truth[truth.ticket_id.isin(DUP.ticket_id)].anomaly.eq("rating_farm").sum())

# ---------------------------------------------------------------- графики
fig, ax = plt.subplots(figsize=(8, 4))
for agent, g in BY_AGENT_MONTH.groupby("agent"):
    hot = agent == "agent_D"
    ax.plot(g.month, g.fast_share * 100, color=ALERT if hot else MUTED,
            lw=2.2 if hot else 1, alpha=1 if hot else 0.5, label=agent if hot else None)
ax.set_ylabel("% заявок: закрыты < 3 мин без сообщений")
ax.set_title("У одного сотрудника всплеск «пустых» закрытий летом 2026", loc="left", color=INK)
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(IMG / "fast_close_by_agent.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4))
res_min = (df.resolved_at - df.taken_at).dt.total_seconds() / 60
bins = np.logspace(-1, 4, 60)
flag = df.ticket_id.isin(FAST_V2.ticket_id)
ax.hist(res_min[~flag], bins=bins, color=MUTED, alpha=0.6, label="остальные")
ax.hist(res_min[flag], bins=bins, color=ALERT, label="сработало правило v2")
ax.set_xscale("log"); ax.set_xlabel("минут от взятия до закрытия (лог. шкала)")
ax.set_title("Подозрительные закрытия отделены от основного потока", loc="left", color=INK)
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(IMG / "resolve_time.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3.4))
ax.bar(SLA.index.astype(str), SLA.late * 100, color=[ALERT, MUTED, MUTED], width=0.55)
for i, v in enumerate(SLA.late * 100):
    ax.text(i, v + 0.5, f"{v:.0f}%", ha="center", color=INK)
ax.set_ylim(0, SLA.late.max() * 118)
ax.set_ylabel("% взяты позже 5 минут"); ax.set_xlabel("заявок за день на уровне")
ax.set_title("SLA нарушают в тихие дни, а не в загруженные", loc="left", color=INK)
fig.tight_layout(); fig.savefig(IMG / "sla_by_load.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- отчёт
def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


ev = EVAL.copy()
ev["precision"] = ev.precision.map(pct)
ev["recall"] = ev.recall.map(pct)
ev = ev.astype({"flagged": int, "tp": int}).rename(columns={
    "flagged": "Срабатываний", "tp": "Верных", "precision": "Точность", "recall": "Полнота"})

top_agent = AGENT_TOTAL.iloc[0]
peak = BY_AGENT_MONTH[BY_AGENT_MONTH.agent == top_agent.agent].nlargest(1, "fast_share").iloc[0]
others = BY_AGENT_MONTH[BY_AGENT_MONTH.agent != top_agent.agent].fast_share
report = f"""# Кейс 1. Злоупотребления в потоке заявок техподдержки

> Данные синтетические (заявок: {len(df)}, период 2 года), структура и распределения повторяют реальную
> выгрузку Kaiten. Как получить такие же выводы на реальных данных, см. README.

## Короткий итог
- **Накрутка показателей.** У сотрудника `{top_agent.agent}` {int(top_agent.fast)} заявок закрыты меньше чем за 3 минуты
  без единого сообщения автору. Пик в {peak.month:%m.%Y}: {pct(peak.fast_share)} всех его заявок, у остальных
  в среднем {f"{others.mean() * 100:.1f}".replace(".", ",")}%.
- **Ферма оценок.** Пар «автор → сотрудник», где пятёрки идут пачками по 3+ за 2 часа: {len(FARM_PAIRS)}.
  Все они ведут к `{FARM_PAIRS.agent.mode().iat[0]}`.
- **Дубликаты.** Повторных заявок: {len(DUP)}. Тот же автор, та же категория и тот же текст в пределах 10 минут.
- **Побочный вывод для процесса.** Позже 5 минут берут {pct(SLA.late.iloc[0])} заявок в тихие дни и
  {pct(SLA.late.iloc[-1])} в загруженные. Очередь перестают проверять, когда она пустая.

## Как уточнялись правила
Точность и полнота посчитаны по разметке синтетических данных. В строке «Три правила вместе» верным
считается любой подмешанный случай, независимо от типа.

| Правило | Срабатываний | Верных | Точность | Полнота |
|---|---|---|---|---|
""" + "\n".join(f"| {i} | {r['Срабатываний']} | {r['Верных']} | {r['Точность']} | {r['Полнота']} |"
                for i, r in ev.iterrows()) + f"""

- **Быстрое закрытие v1 → v2.** В v1 попадали дубликаты: их честно закрывают за минуту без переписки.
  Исключили заявки, у которых есть «старший брат», и точность выросла.
- **Дубликаты v1 → v2.** Совпадение автора и категории за 10 минут ловит активных кураторов, у которых
  просто много разных заявок. Добавили совпадение текста и отсекли заглушки вида «-». Цена: дубликаты
  с текстом-заглушкой больше не ловятся (полнота {pct(EVAL.loc["Дубликаты v2", "recall"])}). Из «лишних»
  срабатываний v2 {dup_fp_farm} оказались заявками фермы оценок: тот же автор пишет один и тот же текст.
- **Isolation Forest** без подсказок нашёл {iso_hit} из {n_anom} подмешанных случаев, но {pct(iso_norm_share)}
  его срабатываний приходятся на обычные заявки ({", ".join(f"{k}: {v}" for k, v in iso_by_type.items())}).
  Пачки оценок он выделил почти целиком за счёт признака «оценка через минуты после закрытия», а дубликаты
  почти не видит: по отдельности дубликат выглядит как обычная заявка, аномалия только в паре.
  Вывод: модель подсказывает, какие признаки важны, а для ежедневного контроля правила на SQL точнее и их
  легко объяснить руководителю.

## Графики
![Быстрые закрытия по сотрудникам](img/fast_close_by_agent.png)
![Время до закрытия](img/resolve_time.png)
![SLA и нагрузка](img/sla_by_load.png)

## Что бы я предложил бизнесу
1. Правило v2 как ежедневный отчёт руководителю поддержки: сотрудник, число «пустых» закрытий, ссылки на заявки.
2. Не учитывать в рейтинге оценки, поставленные пачкой одним автором одному сотруднику.
3. Склеивать дубликаты автоматически при создании заявки.
4. Автовзятие заявок из очереди, чтобы закрыть провалы SLA в тихие дни.

## SQL основных правил
См. [`sql/rules.sql`](sql/rules.sql).
"""
(HERE / "report.md").write_text(report, encoding="utf-8")
print(EVAL.round(2).to_string())
print("\nIsolation Forest top-4% by type:", iso_by_type.to_dict())
print("\nFarm pairs:\n", FARM_PAIRS.head(10).to_string(index=False))
print("\nSLA:\n", SLA)
