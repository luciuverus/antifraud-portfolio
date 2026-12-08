-- Правила поиска злоупотреблений. Диалект DuckDB, переносится в PostgreSQL почти без правок
-- (date_diff → EXTRACT(EPOCH FROM ...), INTERVAL 10 MINUTE → INTERVAL '10 minutes').
-- Таблица tickets: ticket_id, created_at, taken_at, resolved_at, level, category,
--                  author, agent, messages_to_author, description, rating, rated_at

-- 1. Дубликаты: тот же автор, категория и текст в течение 10 минут после первой заявки
CREATE OR REPLACE TEMP VIEW dup AS
SELECT DISTINCT b.ticket_id
FROM tickets a
JOIN tickets b
  ON a.author = b.author
 AND a.category = b.category
 AND a.description = b.description
 AND b.created_at > a.created_at
 AND b.created_at <= a.created_at + INTERVAL 10 MINUTE
WHERE length(a.description) > 12;          -- заглушки «-», «ниже» совпадают случайно

-- 2. «Пустое» закрытие: меньше 3 минут от взятия, ни одного сообщения автору, не дубликат
CREATE OR REPLACE TEMP VIEW fast_close AS
SELECT t.ticket_id, t.agent, t.created_at
FROM tickets t
WHERE date_diff('second', t.taken_at, t.resolved_at) < 180
  AND t.messages_to_author = 0
  AND t.ticket_id NOT IN (SELECT ticket_id FROM dup);

-- 2a. Отчёт руководителю: доля «пустых» закрытий по сотрудникам и месяцам
SELECT t.agent,
       date_trunc('month', t.created_at)                                   AS month,
       count(*)                                                            AS tickets,
       count(f.ticket_id)                                                  AS fast_closed,
       round(100.0 * count(f.ticket_id) / count(*), 1)                     AS fast_pct
FROM tickets t
LEFT JOIN fast_close f USING (ticket_id)
GROUP BY 1, 2
HAVING count(f.ticket_id) >= 5
ORDER BY fast_pct DESC;

-- 3. Ферма оценок: 3+ пятёрки от одного автора одному сотруднику в окне ±2 часа
WITH r AS (
    SELECT ticket_id, author, agent, rated_at,
           count(*) OVER (
               PARTITION BY author, agent ORDER BY rated_at
               RANGE BETWEEN INTERVAL 2 HOUR PRECEDING AND INTERVAL 2 HOUR FOLLOWING
           ) AS n_window
    FROM tickets
    WHERE rating = 5
)
SELECT author, agent, count(*) AS burst_ratings
FROM r
WHERE n_window >= 3
GROUP BY 1, 2
ORDER BY burst_ratings DESC;
