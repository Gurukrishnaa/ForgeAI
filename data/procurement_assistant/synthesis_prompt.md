# Demo B — Synthetic Ship-Spares Procurement Documents Synthesis Prompt

Create a parts catalogue CSV and a supplier/procurement guidelines PDF:
1. `spares_catalogue.csv`: 12 marine engine and deck spare parts with `part_id`, `part_name`, `vessel_class`, `supplier_code`, `unit_price_usd`, `lead_time_days`, `min_order_qty`, and `in_stock`.
2. `supplier_guidelines.pdf`: Covers approved supplier tiers (`SUP-NORDIC` preferred 5% bulk discount on orders >= \$5,000; `SUP-PACIFIC` standard; `SUP-DELTA` emergency air-freight surcharge +\$350), approval thresholds (<= \$2,500 Superintendent; \$2,501–\$15,000 Fleet Manager; > \$15,000 Technical Director), and mandatory ISO-9001 certificate check for critical safety parts.

Note: Deliberately include multi-source questions (e.g., looking up unit price & supplier in CSV, then applying supplier discount or approval threshold from the PDF, plus calculator arithmetic).
