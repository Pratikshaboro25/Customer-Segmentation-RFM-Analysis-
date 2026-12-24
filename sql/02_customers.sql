-- 02 · Customer table. A customer is an ID with at least one purchase invoice after cleaning.
-- Country is the customer's most frequent invoice country (ties broken alphabetically).
CREATE OR REPLACE TABLE customers AS
WITH purchases AS (
    SELECT * FROM invoices WHERE NOT is_cancellation
), returns AS (
    SELECT customer_id, -SUM(value) AS returns_value, COUNT(*) AS return_invoices
    FROM invoices WHERE is_cancellation GROUP BY customer_id
), country_rank AS (
    SELECT customer_id, country,
           ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY COUNT(*) DESC, country) AS rn
    FROM purchases GROUP BY customer_id, country
), ordered AS (
    SELECT customer_id, invoice_ts,
           LAG(invoice_ts) OVER (PARTITION BY customer_id ORDER BY invoice_ts) AS prev_ts
    FROM purchases
), gaps AS (
    SELECT customer_id, MEDIAN(date_diff('day', prev_ts, invoice_ts)) AS median_gap_days
    FROM ordered WHERE prev_ts IS NOT NULL GROUP BY customer_id
), agg AS (
    SELECT customer_id,
           MIN(invoice_ts) AS first_purchase,
           MAX(invoice_ts) AS last_purchase,
           COUNT(*) AS orders,
           ROUND(SUM(value), 2) AS gross_revenue,
           SUM(units) AS units
    FROM purchases GROUP BY customer_id
)
SELECT a.customer_id,
       c.country,
       a.first_purchase,
       a.last_purchase,
       a.orders,
       a.gross_revenue,
       ROUND(COALESCE(r.returns_value, 0), 2) AS returns_value,
       ROUND(a.gross_revenue - COALESCE(r.returns_value, 0), 2) AS net_revenue,
       ROUND(a.gross_revenue / a.orders, 2) AS aov,
       a.units,
       COALESCE(r.return_invoices, 0) AS return_invoices,
       g.median_gap_days,
       date_diff('day', CAST(a.last_purchase AS DATE), DATE '2011-12-10') AS recency_days,
       date_diff('day', CAST(a.first_purchase AS DATE), DATE '2011-12-10') AS tenure_days
FROM agg a
JOIN country_rank c ON c.customer_id = a.customer_id AND c.rn = 1
LEFT JOIN returns r ON r.customer_id = a.customer_id
LEFT JOIN gaps g ON g.customer_id = a.customer_id;
