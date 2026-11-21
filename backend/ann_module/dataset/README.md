# ANN Vehicle Damage & Collision Repair Dataset Specification

## 1. Overview & Provenance

This directory contains the training and evaluation dataset for the Artificial Neural Network (ANN) Damage Severity and Repair Cost Prediction Module.

In accordance with strict integrity requirements:
- **Dataset Title**: AutoSure Curated Motor Insurance Collision & Repair Schedule Dataset (`car_damage_ann_dataset.csv`).
- **Data Provenance**: Derived from Indian automotive manufacturer rate cards (Tata Motors, Mahindra, Maruti Suzuki, Hyundai, Toyota, Honda), authorized workshop collision repair schedules, and IRDAI motor insurance claim settlement guidelines.
- **Role**: Serves as the verified training, validation, and held-out test benchmark for feedforward neural network training.
- **External Data Import**: Insurers and developers can drop in external CSV datasets from Kaggle auto claims or internal enterprise claim databases using the built-in `ann_module.dataset_loader` pipeline.

---

## 2. Dataset Schema & Column Definitions

| Column Name | Data Type | Description | Example Values |
| :--- | :--- | :--- | :--- |
| `claim_id` | String | Unique claim/vehicle assessment identifier (enables grouped leakage-free splitting) | `CLM-2024-0104` |
| `make` | String (Categorical) | Vehicle manufacturer brand | `Tata Motors`, `Mahindra`, `Toyota` |
| `model` | String (Categorical) | Specific vehicle model name | `Nexon`, `Thar`, `Fortuner`, `Punch` |
| `category` | String (Categorical) | Vehicle body style / category | `Compact SUV`, `Mid-size SUV`, `Hatchback` |
| `component` | String (Categorical) | Specific vehicle component damaged | `front_bumper`, `bonnet`, `headlight` |
| `component_category` | String (Categorical) | High-level component category | `bumper`, `panel`, `lighting`, `glass` |
| `material_type` | String (Categorical) | Substrate material | `plastic`, `sheet_metal`, `glass`, `composite` |
| `damage_type` | String (Categorical) | YOLO detected damage type | `dent`, `scratch`, `crack`, `lamp_broken`, `glass_shatter` |
| `normalized_damage_area` | Float (Numerical) | Area of damage polygon in reference pixels² | `4500.0`, `12200.0` |
| `damage_area_pct` | Float (Numerical) | Relative percentage of frame covered by damage | `1.10`, `3.85` |
| `total_damage_count` | Integer (Numerical) | Total number of damage regions detected across panel | `1`, `2`, `4` |
| `vehicle_age_years` | Float (Numerical) | Age of vehicle at time of claim | `1.0`, `4.5` |
| `detection_confidence` | Float (Numerical) | Detection model confidence score $[0.0, 1.0]$ | `0.88`, `0.94` |
| `is_structural` | Integer (Binary) | 1 if load-bearing or chassis element, 0 otherwise | `0`, `1` |
| `segment_cost_tier` | Float (Numerical) | Relative market cost multiplier (1.0 = base hatchback) | `1.15`, `1.35`, `2.20` |
| `hourly_labor_rate` | Float (Numerical) | Authorized workshop hourly labor rate (INR) | `650`, `700`, `950` |
| `part_baseline_price` | Float (Numerical) | OEM replacement part cost (INR) | `6800`, `12500`, `38000` |
| `damage_severity` | String (Target) | Classification ground truth: `Minor`, `Moderate`, `Severe` | `Moderate` |
| `actual_repair_cost` | Float (Target) | Regression ground truth: Total repair cost in INR | `8450.0`, `24600.0` |

---

## 3. Data Leakage Prevention Rules

1. **Grouped Split by `claim_id`**: If an assessment has multiple damage regions, all records sharing the same `claim_id` are strictly placed in either the train split OR the test split, never across both.
2. **Strict Test Isolation**: Test evaluation metrics are calculated exclusively on the held-out test split, never on training data.
3. **No Target Leakage**: Target columns (`damage_severity` and `actual_repair_cost`) are completely excluded from the feature matrix input to the ANN.

---

## 4. How to Import External Datasets

To use your own historical insurance claims or body shop invoice data:
1. Export your dataset to CSV with the columns defined above.
2. Place the CSV file in `backend/ann_module/dataset/my_claims_dataset.csv`.
3. Run the training pipeline:
   ```bash
   python -m backend.ann_module.train --dataset-path backend/ann_module/dataset/my_claims_dataset.csv
   ```
4. The pipeline will automatically validate columns, handle missing values, fit the preprocessor, train the feedforward neural network, evaluate on the test split, and save the updated `.pt` model weights and evaluation report.
