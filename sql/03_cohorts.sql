-- 03 · Monthly acquisition cohorts and retention.
-- Cohort = calendar month of a customer's first purchase. A customer is retained in month k
-- if they place at least one purchase invoice in cohort month + k.
--
-- Only fully observed calendar months are used. The data ends on 9 Dec 2011, so December 2011 is
-- partial: it is excluded both as a cohort and as an activity month. The output is a complete grid:
-- every (cohort, month_index) whose calendar month is fully observed has a row, so a month in which
-- no customer of the cohort ordered is an explicit 0. Cells with no row are not yet observable.
--
-- Caveat: the Dec 2009 cohort contains customers who were already buying before the data starts.
CREATE OR REPLACE TABLE cohort_retention AS
WITH bounds AS (
    SELECT CASE
               WHEN CAST(MAX(invoice_ts) AS DATE) = last_day(MAX(invoice_ts))
                   THEN date_trunc('month', MAX(invoice_ts))
               ELSE date_trunc('month', MAX(invoice_ts)) - INTERVAL 1 MONTH
           END AS last_full_month
    FROM invoices
), first_month AS (
    SELECT customer_id, date_trunc('month', MIN(invoice_ts)) AS cohort_month
    FROM invoices WHERE NOT is_cancellation GROUP BY customer_id
), cohorts AS (
    SELECT cohort_month, COUNT(*) AS cohort_size
    FROM first_month, bounds
    WHERE cohort_month <= last_full_month
    GROUP BY cohort_month
), grid AS (
    SELECT c.cohort_month, c.cohort_size, g.month_index
    FROM cohorts c, bounds b,
         generate_series(0, date_diff('month', c.cohort_month, b.last_full_month)) AS g(month_index)
), activity AS (
    SELECT DISTINCT i.customer_id, f.cohort_month,
           date_diff('month', f.cohort_month, date_trunc('month', i.invoice_ts)) AS month_index
    FROM invoices i JOIN first_month f USING (customer_id), bounds b
    WHERE NOT i.is_cancellation AND date_trunc('month', i.invoice_ts) <= b.last_full_month
), counts AS (
    SELECT cohort_month, month_index, COUNT(*) AS active_customers
    FROM activity GROUP BY cohort_month, month_index
)
SELECT g.cohort_month,
       g.month_index,
       COALESCE(n.active_customers, 0) AS active_customers,
       g.cohort_size,
       ROUND(COALESCE(n.active_customers, 0) * 1.0 / g.cohort_size, 4) AS retention
FROM grid g
LEFT JOIN counts n USING (cohort_month, month_index)
ORDER BY g.cohort_month, g.month_index;
