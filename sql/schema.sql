-- Normalized Relational Warehouse Schema (SQLite)
-- E-Commerce Revenue, Retention & Churn Analytics Platform

PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS ab_experiments;
DROP TABLE IF EXISTS reviews;
DROP TABLE IF EXISTS payments;
DROP TABLE IF EXISTS order_items;
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS products;
DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
    customer_id      TEXT PRIMARY KEY,
    signup_date      DATE NOT NULL,
    city             TEXT NOT NULL,
    region           TEXT NOT NULL,
    acquisition_ch   TEXT NOT NULL,
    customer_tier    TEXT NOT NULL
);

CREATE TABLE products (
    product_id       TEXT PRIMARY KEY,
    product_name     TEXT NOT NULL,
    category         TEXT NOT NULL,
    subcategory      TEXT NOT NULL,
    unit_cost        REAL NOT NULL CHECK (unit_cost > 0),
    list_price       REAL NOT NULL CHECK (list_price >= unit_cost)
);

CREATE TABLE orders (
    order_id          TEXT PRIMARY KEY,
    customer_id       TEXT NOT NULL,
    order_date        DATE NOT NULL,
    status            TEXT NOT NULL CHECK (status IN ('Delivered', 'Returned', 'Cancelled')),
    promised_date     DATE NOT NULL,
    delivered_date    DATE,
    shipping_cost     REAL NOT NULL DEFAULT 0,
    discount_amount   REAL NOT NULL DEFAULT 0,
    sales_channel     TEXT NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers (customer_id)
);

CREATE TABLE order_items (
    order_item_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id         TEXT NOT NULL,
    product_id       TEXT NOT NULL,
    quantity         INTEGER NOT NULL CHECK (quantity > 0),
    unit_price       REAL NOT NULL CHECK (unit_price > 0),
    unit_cost        REAL NOT NULL CHECK (unit_cost > 0),
    FOREIGN KEY (order_id) REFERENCES orders (order_id),
    FOREIGN KEY (product_id) REFERENCES products (product_id)
);

CREATE TABLE payments (
    payment_id       TEXT PRIMARY KEY,
    order_id         TEXT NOT NULL,
    payment_method   TEXT NOT NULL,
    payment_amount   REAL NOT NULL CHECK (payment_amount >= 0),
    payment_status   TEXT NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders (order_id)
);

CREATE TABLE reviews (
    review_id        TEXT PRIMARY KEY,
    order_id         TEXT NOT NULL,
    rating           INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    review_date      DATE NOT NULL,
    sentiment        TEXT NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders (order_id)
);

CREATE TABLE ab_experiments (
    session_id       TEXT PRIMARY KEY,
    customer_id      TEXT,
    experiment_date  DATE NOT NULL,
    variant          TEXT NOT NULL CHECK (variant IN ('Control', 'Treatment')),
    device_type      TEXT NOT NULL,
    converted        INTEGER NOT NULL CHECK (converted IN (0, 1)),
    order_value      REAL NOT NULL DEFAULT 0
);

-- Indexes for fast analytical queries
CREATE INDEX idx_orders_customer_date ON orders (customer_id, order_date);
CREATE INDEX idx_orders_status_date   ON orders (status, order_date);
CREATE INDEX idx_order_items_order    ON order_items (order_id);
CREATE INDEX idx_order_items_product  ON order_items (product_id);
CREATE INDEX idx_reviews_order        ON reviews (order_id);
