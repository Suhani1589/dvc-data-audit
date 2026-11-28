# DVC Data Audit

## Project Overview
This project audits a dataset containing mobile usage records to identify
data-quality issues before downstream analysis and machine learning.

## Dataset Summary
- Total rows: 1,039
- Unique records: 1,000
- Duplicate records: 39
- Record ID range: R00001-R01000
- Blank cells: 0

## Data Quality Findings

### 1. Duplicate Records
39 record IDs appear twice as identical adjacent rows.

### 2. Inconsistent Screen Time Units
Rural screen_hours values are recorded in minutes, while Urban and
Semi-urban values are recorded in hours.

### 3. Video Duration vs Screen Time
Video duration exceeds screen-on time for 165 unique records after
accounting for the Rural screen-time unit difference.

### 4. Incorrect GB Per Day Scale
The gb_per_day column matches the monthly bill within 5% for 960 records,
suggesting that the values may represent monthly usage rather than daily usage.
13 records appear to have values approximately 10 times the bill.

### 5. Missing Dates
No records are present for:
- 2026-01-12
- 2026-04-28

## Audit Results
Detailed findings and affected record IDs are available in `findings.yaml`.

## Purpose
The goal of this audit is to identify inconsistencies, duplication,
unit mismatches, and suspicious values before using the data for
machine learning or analytics.
