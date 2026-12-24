-- 01 · Line-level cleaning.
-- Input: raw_lines (every row of both workbook sheets, loaded by customeriq/pipeline.py).
-- Each line gets exactly one status. Statuses are assigned in order, so a line that is both
-- a duplicate and missing a customer ID is counted once, as a duplicate.
--   duplicate         identical on all 8 source columns to an earlier line (incl. the 1-9 Dec 2010 sheet overlap) -> dropped
--   missing_customer  no Customer ID -> excluded from customer analytics (value reported as unattributed)
--   non_merchandise   postage, fees, manual adjustments, vouchers, tests -> excluded from revenue
--   invalid_price     price <= 0 (free samples, bad-debt adjustments) -> dropped
--   invalid_quantity  quantity <= 0 on a non-cancellation invoice (stock write-offs) -> dropped
--   return            line on a cancellation invoice (prefix C) -> kept and netted against the customer's revenue
--   sale              everything else -> kept
CREATE OR REPLACE TABLE lines AS
WITH numbered AS (
    SELECT *,
           ROW_NUMBER() OVER (
               PARTITION BY invoice, stock_code, description, quantity, invoice_ts, price, customer_id, country
               ORDER BY line_no
           ) AS dup_rank,
           COUNT(DISTINCT source_sheet) OVER (PARTITION BY invoice) AS sheets_for_invoice
    FROM raw_lines
), flagged AS (
    SELECT *,
           starts_with(invoice, 'C') AS is_cancellation,
           (upper(stock_code) IN (SELECT code FROM non_merch_codes)
             OR upper(stock_code) LIKE 'GIFT\_%' ESCAPE '\'
             OR upper(stock_code) LIKE 'TEST%') AS is_non_merch,
           quantity * price AS line_value
    FROM numbered
)
SELECT *,
       CASE
           WHEN dup_rank > 1 THEN 'duplicate'
           WHEN customer_id IS NULL THEN 'missing_customer'
           WHEN is_non_merch THEN 'non_merchandise'
           WHEN price <= 0 THEN 'invalid_price'
           WHEN NOT is_cancellation AND quantity <= 0 THEN 'invalid_quantity'
           WHEN is_cancellation THEN 'return'
           ELSE 'sale'
       END AS line_status,
       (dup_rank > 1 AND sheets_for_invoice > 1) AS is_sheet_overlap_dup
FROM flagged;

-- Treatment audit: rows and value per status.
CREATE OR REPLACE TABLE cleaning_summary AS
SELECT line_status,
       COUNT(*) AS lines,
       ROUND(SUM(line_value), 2) AS line_value,
       SUM(CASE WHEN is_sheet_overlap_dup THEN 1 ELSE 0 END) AS sheet_overlap_lines
FROM lines
GROUP BY line_status
ORDER BY lines DESC;

-- Kept lines. A cancellation with positive quantity (1 line in the source) is treated as a return of that value.
CREATE OR REPLACE TABLE clean_lines AS
SELECT invoice, stock_code, description, invoice_ts, customer_id, country, is_cancellation,
       CASE WHEN is_cancellation THEN -abs(quantity) ELSE quantity END AS quantity,
       price,
       CASE WHEN is_cancellation THEN -abs(line_value) ELSE line_value END AS line_value
FROM lines
WHERE line_status IN ('sale', 'return');

-- One row per invoice. Purchases have positive value, returns negative.
CREATE OR REPLACE TABLE invoices AS
SELECT invoice,
       customer_id,
       MIN(invoice_ts) AS invoice_ts,
       ANY_VALUE(country) AS country,
       is_cancellation,
       ROUND(SUM(line_value), 2) AS value,
       SUM(quantity) AS units,
       COUNT(*) AS line_count,
       COUNT(DISTINCT stock_code) AS sku_count
FROM clean_lines
GROUP BY invoice, customer_id, is_cancellation;
