-- 04 · Monthly revenue, orders, active and new customers (identified customers only).
CREATE OR REPLACE TABLE monthly_kpis AS
WITH firsts AS (
    SELECT customer_id, date_trunc('month', MIN(invoice_ts)) AS first_month
    FROM invoices WHERE NOT is_cancellation GROUP BY customer_id
), m AS (
    SELECT date_trunc('month', invoice_ts) AS month,
           SUM(CASE WHEN NOT is_cancellation THEN value ELSE 0 END) AS gross_revenue,
           SUM(value) AS net_revenue,
           COUNT(*) FILTER (WHERE NOT is_cancellation) AS orders,
           COUNT(DISTINCT customer_id) FILTER (WHERE NOT is_cancellation) AS active_customers
    FROM invoices GROUP BY 1
)
SELECT m.month,
       ROUND(m.gross_revenue, 2) AS gross_revenue,
       ROUND(m.net_revenue, 2) AS net_revenue,
       m.orders,
       m.active_customers,
       COALESCE(n.new_customers, 0) AS new_customers,
       ROUND(m.gross_revenue / NULLIF(m.orders, 0), 2) AS aov,
       ROUND(SUM(m.net_revenue) OVER (ORDER BY m.month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2)
           AS cumulative_net_revenue
FROM m
LEFT JOIN (SELECT first_month, COUNT(*) AS new_customers FROM firsts GROUP BY 1) n ON n.first_month = m.month
ORDER BY m.month;
