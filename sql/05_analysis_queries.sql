-- 05 · Analysis queries run against the pipeline tables (also executed by tests).
-- Each statement is separated by a line containing only "-- name: <query_name>".

-- name: revenue_concentration
-- Share of net revenue from the top 1%, 5%, 10%, 20% of customers (window ranking).
WITH ranked AS (
    SELECT customer_id, net_revenue,
           PERCENT_RANK() OVER (ORDER BY net_revenue DESC) AS pr,
           SUM(net_revenue) OVER () AS total
    FROM customers
)
SELECT t.top_share,
       ROUND(SUM(net_revenue) FILTER (WHERE pr < t.top_share) / ANY_VALUE(total), 4) AS revenue_share
FROM ranked CROSS JOIN (VALUES (0.01), (0.05), (0.10), (0.20)) t(top_share)
GROUP BY t.top_share ORDER BY t.top_share;

-- name: repeat_purchase
-- Repeat purchase rate and how quickly the second order arrives.
WITH ordered AS (
    SELECT customer_id, invoice_ts,
           ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY invoice_ts) AS n
    FROM invoices WHERE NOT is_cancellation
), second AS (
    SELECT o1.customer_id, date_diff('day', o1.invoice_ts, o2.invoice_ts) AS days_to_second
    FROM ordered o1 JOIN ordered o2 ON o1.customer_id = o2.customer_id AND o1.n = 1 AND o2.n = 2
)
SELECT (SELECT COUNT(*) FROM customers) AS customers,
       (SELECT COUNT(*) FROM customers WHERE orders >= 2) AS repeat_customers,
       ROUND((SELECT COUNT(*) FROM customers WHERE orders >= 2) * 1.0 / (SELECT COUNT(*) FROM customers), 4) AS repeat_rate,
       MEDIAN(days_to_second) AS median_days_to_second,
       ROUND(AVG(CASE WHEN days_to_second <= 90 THEN 1.0 ELSE 0 END), 4) AS share_second_within_90d
FROM second;

-- name: segment_performance
-- Segment KPIs; requires the customer_segments table written by the pipeline.
SELECT segment,
       COUNT(*) AS customers,
       ROUND(COUNT(*) * 1.0 / SUM(COUNT(*)) OVER (), 4) AS customer_share,
       ROUND(SUM(net_revenue), 2) AS net_revenue,
       ROUND(SUM(net_revenue) / SUM(SUM(net_revenue)) OVER (), 4) AS revenue_share,
       ROUND(SUM(gross_revenue) / SUM(orders), 2) AS aov,
       ROUND(AVG(orders), 2) AS avg_orders,
       ROUND(MEDIAN(recency_days), 1) AS median_recency_days
FROM customer_segments
GROUP BY segment
ORDER BY net_revenue DESC;

-- name: country_contribution
SELECT country,
       COUNT(*) AS customers,
       ROUND(SUM(net_revenue), 2) AS net_revenue,
       ROUND(SUM(net_revenue) / SUM(SUM(net_revenue)) OVER (), 4) AS revenue_share,
       RANK() OVER (ORDER BY SUM(net_revenue) DESC) AS revenue_rank
FROM customers
GROUP BY country
ORDER BY net_revenue DESC
LIMIT 10;
