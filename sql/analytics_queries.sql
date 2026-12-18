-- Curated SQL Analytics Suite
-- Demonstrates CTEs, Window Functions (LAG, SUM OVER, RANK, NTILE), Cohorts & Profitability

-- [QUERY: monthly_revenue_trends]
WITH order_financials AS (
    SELECT
        o.order_id,
        strftime('%Y-%m', o.order_date) AS year_month,
        o.customer_id,
        SUM(oi.quantity * oi.unit_price) AS gross_revenue,
        SUM(oi.quantity * oi.unit_cost)  AS cogs,
        o.discount_amount,
        o.shipping_cost
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Delivered'
    GROUP BY o.order_id
),
monthly AS (
    SELECT
        year_month,
        COUNT(DISTINCT order_id) AS orders,
        COUNT(DISTINCT customer_id) AS active_customers,
        ROUND(SUM(gross_revenue), 2) AS gross_revenue,
        ROUND(SUM(gross_revenue - discount_amount), 2) AS net_revenue,
        ROUND(SUM(gross_revenue - discount_amount - cogs - shipping_cost), 2) AS contribution_profit,
        ROUND(AVG(gross_revenue - discount_amount), 2) AS aov
    FROM order_financials
    GROUP BY year_month
)
SELECT
    year_month,
    orders,
    active_customers,
    gross_revenue,
    net_revenue,
    contribution_profit,
    ROUND(100.0 * contribution_profit / NULLIF(net_revenue, 0), 2) AS profit_margin_pct,
    aov,
    ROUND(100.0 * (net_revenue - LAG(net_revenue) OVER (ORDER BY year_month))
          / NULLIF(LAG(net_revenue) OVER (ORDER BY year_month), 0), 2) AS mom_growth_pct,
    ROUND(SUM(net_revenue) OVER (ORDER BY year_month), 2) AS cumulative_net_revenue
FROM monthly
ORDER BY year_month;

-- [QUERY: category_profitability]
WITH item_pnl AS (
    SELECT
        p.category,
        p.subcategory,
        o.status,
        oi.order_id,
        oi.quantity,
        oi.quantity * oi.unit_price AS gross_sales,
        oi.quantity * oi.unit_cost  AS cogs
    FROM order_items oi
    JOIN orders o   ON oi.order_id = o.order_id
    JOIN products p ON oi.product_id = p.product_id
    WHERE o.status IN ('Delivered', 'Returned')
)
SELECT
    category,
    COUNT(DISTINCT CASE WHEN status = 'Delivered' THEN order_id END) AS delivered_orders,
    COUNT(DISTINCT CASE WHEN status = 'Returned'  THEN order_id END) AS returned_orders,
    ROUND(100.0 * COUNT(DISTINCT CASE WHEN status = 'Returned' THEN order_id END)
          / NULLIF(COUNT(DISTINCT order_id), 0), 2) AS return_rate_pct,
    ROUND(SUM(CASE WHEN status = 'Delivered' THEN gross_sales ELSE 0 END), 2) AS gross_revenue,
    ROUND(SUM(CASE WHEN status = 'Delivered' THEN gross_sales - cogs ELSE 0 END), 2) AS gross_profit,
    ROUND(100.0 * SUM(CASE WHEN status = 'Delivered' THEN gross_sales - cogs ELSE 0 END)
          / NULLIF(SUM(CASE WHEN status = 'Delivered' THEN gross_sales ELSE 0 END), 0), 2) AS gross_margin_pct,
    RANK() OVER (ORDER BY SUM(CASE WHEN status = 'Delivered' THEN gross_sales - cogs ELSE 0 END) DESC) AS profit_rank
FROM item_pnl
GROUP BY category
ORDER BY gross_profit DESC;

-- [QUERY: regional_performance]
WITH order_net AS (
    SELECT
        o.order_id,
        c.region,
        c.customer_id,
        o.status,
        CASE
            WHEN o.delivered_date IS NOT NULL AND o.delivered_date > o.promised_date THEN 1
            ELSE 0
        END AS is_late,
        julianday(o.delivered_date) - julianday(o.order_date) AS delivery_days,
        SUM(oi.quantity * oi.unit_price) - o.discount_amount AS net_rev,
        SUM(oi.quantity * oi.unit_cost) + o.shipping_cost AS total_cost
    FROM orders o
    JOIN customers c   ON o.customer_id = c.customer_id
    JOIN order_items oi ON o.order_id = oi.order_id
    GROUP BY o.order_id
)
SELECT
    region,
    COUNT(DISTINCT customer_id) AS customers,
    COUNT(DISTINCT CASE WHEN status = 'Delivered' THEN order_id END) AS delivered_orders,
    ROUND(SUM(CASE WHEN status = 'Delivered' THEN net_rev ELSE 0 END), 2) AS net_revenue,
    ROUND(SUM(CASE WHEN status = 'Delivered' THEN net_rev - total_cost ELSE 0 END), 2) AS contribution_profit,
    ROUND(100.0 * SUM(CASE WHEN status = 'Delivered' THEN is_late ELSE 0 END)
          / NULLIF(COUNT(CASE WHEN status = 'Delivered' THEN 1 END), 0), 2) AS late_delivery_pct,
    ROUND(AVG(CASE WHEN status = 'Delivered' THEN delivery_days END), 2) AS avg_delivery_days,
    ROUND(100.0 * COUNT(CASE WHEN status = 'Returned' THEN 1 END)
          / NULLIF(COUNT(*), 0), 2) AS return_rate_pct
FROM order_net
GROUP BY region
ORDER BY net_revenue DESC;

-- [QUERY: acquisition_channel_ltv]
WITH customer_rev AS (
    SELECT
        c.customer_id,
        c.acquisition_ch,
        COUNT(DISTINCT CASE WHEN o.status = 'Delivered' THEN o.order_id END) AS order_count,
        COALESCE(SUM(CASE WHEN o.status = 'Delivered' THEN oi.quantity * oi.unit_price ELSE 0 END), 0) AS lifetime_gross_rev,
        COALESCE(SUM(CASE WHEN o.status = 'Delivered' THEN oi.quantity * (oi.unit_price - oi.unit_cost) ELSE 0 END), 0) AS lifetime_gross_profit
    FROM customers c
    LEFT JOIN orders o       ON c.customer_id = o.customer_id
    LEFT JOIN order_items oi ON o.order_id = oi.order_id
    GROUP BY c.customer_id, c.acquisition_ch
)
SELECT
    acquisition_ch,
    COUNT(*) AS total_customers,
    COUNT(CASE WHEN order_count >= 1 THEN 1 END) AS active_buyers,
    COUNT(CASE WHEN order_count >= 2 THEN 1 END) AS repeat_buyers,
    ROUND(100.0 * COUNT(CASE WHEN order_count >= 2 THEN 1 END)
          / NULLIF(COUNT(CASE WHEN order_count >= 1 THEN 1 END), 0), 2) AS repeat_rate_pct,
    ROUND(AVG(CASE WHEN order_count >= 1 THEN lifetime_gross_rev END), 2) AS avg_ltv_revenue,
    ROUND(AVG(CASE WHEN order_count >= 1 THEN lifetime_gross_profit END), 2) AS avg_ltv_profit,
    ROUND(SUM(lifetime_gross_rev), 2) AS channel_revenue
FROM customer_rev
GROUP BY acquisition_ch
ORDER BY avg_ltv_profit DESC;

-- [QUERY: delivery_sla_vs_rating]
WITH order_delivery AS (
    SELECT
        o.order_id,
        CASE
            WHEN o.status = 'Returned' THEN 'Returned'
            WHEN julianday(o.delivered_date) <= julianday(o.promised_date) THEN 'On Time'
            WHEN julianday(o.delivered_date) - julianday(o.promised_date) BETWEEN 1 AND 2 THEN 'Late (1-2d)'
            ELSE 'Late (3+d)'
        END AS delivery_bucket,
        r.rating
    FROM orders o
    JOIN reviews r ON o.order_id = r.order_id
    WHERE o.status IN ('Delivered', 'Returned')
)
SELECT
    delivery_bucket,
    COUNT(*) AS reviewed_orders,
    ROUND(AVG(rating), 2) AS avg_rating,
    ROUND(100.0 * COUNT(CASE WHEN rating <= 2 THEN 1 END) / COUNT(*), 2) AS negative_review_pct,
    ROUND(100.0 * COUNT(CASE WHEN rating >= 4 THEN 1 END) / COUNT(*), 2) AS positive_review_pct
FROM order_delivery
GROUP BY delivery_bucket
ORDER BY avg_rating DESC;

-- [QUERY: payment_method_mix]
SELECT
    p.payment_method,
    COUNT(DISTINCT p.order_id) AS orders,
    ROUND(SUM(p.payment_amount), 2) AS total_volume,
    ROUND(AVG(p.payment_amount), 2) AS avg_ticket,
    ROUND(100.0 * COUNT(CASE WHEN o.status = 'Returned' THEN 1 END) / COUNT(*), 2) AS return_rate_pct,
    ROUND(100.0 * COUNT(CASE WHEN o.status = 'Cancelled' THEN 1 END) / COUNT(*), 2) AS cancel_rate_pct
FROM payments p
JOIN orders o ON p.order_id = o.order_id
GROUP BY p.payment_method
ORDER BY total_volume DESC;

-- [QUERY: top_products_by_profit]
SELECT
    p.product_id,
    p.product_name,
    p.category,
    SUM(CASE WHEN o.status = 'Delivered' THEN oi.quantity ELSE 0 END) AS units_sold,
    ROUND(SUM(CASE WHEN o.status = 'Delivered' THEN oi.quantity * oi.unit_price ELSE 0 END), 2) AS gross_revenue,
    ROUND(SUM(CASE WHEN o.status = 'Delivered' THEN oi.quantity * (oi.unit_price - oi.unit_cost) ELSE 0 END), 2) AS gross_profit,
    ROUND(100.0 * COUNT(DISTINCT CASE WHEN o.status = 'Returned' THEN o.order_id END)
          / NULLIF(COUNT(DISTINCT o.order_id), 0), 2) AS return_rate_pct
FROM products p
JOIN order_items oi ON p.product_id = oi.product_id
JOIN orders o       ON oi.order_id = o.order_id
WHERE o.status IN ('Delivered', 'Returned')
GROUP BY p.product_id, p.product_name, p.category
HAVING units_sold >= 15
ORDER BY gross_profit DESC
LIMIT 15;
