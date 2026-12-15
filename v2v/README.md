# Vibe-to-Value (V2V) Workshop

[![Open in Databricks](https://www.databricks.com/open-in-databricks.png)](https://login.databricks.com/signin?destination_url=%2Fopen%3Fp%3DeyJhY3Rpb24iOiJpbXBvcnRkYWIiLCJwYXlsb2FkIjp7ImdpdFVybCI6Imh0dHBzOi8vZ2l0aHViLmNvbS9kYXRhYnJpY2tzLXNvbHV0aW9ucy9kYXRhYnJpY2tzLXdvcmtzaG9wcyIsInN1YmRpciI6InYydiJ9fQ%3D%3D&utm_source=1m-workshop&utm_medium=dab&utm_campaign=v2v&utm_content=readme)

This directory contains the assets for the Vibe-to-Value (V2V) workshop.

## Run the workshop

1. Click the Open in Databricks button. It deploys the `databricks.yml` bundle in this folder. All notebooks below and their schemas land in your workspace.
2. Open the notebook for your industry.
3. Attach serverless compute. Keep the default `catalog` and `schema` widgets. Run the cells in order.

## Contents

| Asset | Description |
|-------|-------------|
| `databricks.yml` | Bundle that deploys every notebook in this folder with one button. It declares the `catalog` variable (default `workspace`) and the preset names and tags. |
| `resources/v2v.schemas.yml` | The seven schemas of the notebooks: `v2v_sales`, `v2v_finance`, `v2v_fins_doc_intel`, `v2v_mfg_doc_intel`, `v2v_mfg_demand`, `v2v_mfg_maintenance` and `v2v_hls`. Destroy drops them with every table, volume and model inside. |
| `Vibing_to_Value.py` | Guide for the hands-on build day. It contains the session slides and the build prompts for three tracks: Retail, Field Service, and Helpdesk. |
| `customer_360_lead_scoring_sales.py` | Sales notebook (Customer 360, Lead Scoring, Churn & Upsell Prediction). It joins CRM, billing, product telemetry and support data into one governed customer view in Unity Catalog. AI Functions turn raw text into signals. MLflow tracks the lead, churn and upsell models. Genie and an AI/BI dashboard show the results. |
| `fpa_cash_forecasting_cfo.py` | Office of the CFO notebook (FP&A Variance, Cash Forecasting & Revenue Assurance). It explains plan variance, forecasts cash position, and finds revenue leakage between contracts and billing. AI Functions run in SQL. MLflow validates the numbers. Genie and an AI/BI dashboard show the results. |
| `document_intelligence_financial_services.py` | Financial Services notebook (Loan, Investment & Claims Document Intelligence). It builds a multi-task Lakeflow Job of AI Function tasks. The tasks parse document packets, classify and split pages, and extract loan, deal and claim fields. The notebook then reconciles the fields against systems of record, flags mismatches, and enables Genie. |
| `document_intelligence_manufacturing.py` | Manufacturing notebook (Order, Invoice & Engineering Document Intelligence). It converts purchase orders, invoices, product data sheets and quality documents into validated data. The data includes line items, prices, specs and measurements. The notebook flags exceptions and enables Genie. |
| `demand_forecasting_manufacturing.py` | Manufacturing notebook (Demand Forecasting & Replenishment). It forecasts SKU demand by location with `ai_forecast`, flags unusual order patterns with `ai_detect_anomalies`, explains demand changes with `ai_top_drivers`, and turns the forecast into reorder recommendations. MLflow checks the results against a planted answer key. Genie and an AI/BI dashboard show the results. |
| `predictive_maintenance_manufacturing.py` | Manufacturing notebook (Equipment Failure, Sensor Anomaly, Scrap & Downtime Prediction). It scores failure risk for each asset and scrap risk for each production run, flags abnormal sensor readings, forecasts downtime, and explains what drives quality changes. All steps use Databricks AI Functions in SQL. MLflow checks every prediction. Genie and an AI/BI dashboard show the results. |
| `patient_demand_claims_healthcare.py` | Healthcare notebook (Patient Demand, Workforce & Claims Intelligence). It forecasts patient demand, predicts no-shows, finds staffing gaps, and predicts claim denials. All steps use Databricks AI Functions in SQL. Genie answers questions on the results. |

All industry notebooks are Databricks source-format notebooks. Each notebook starts with a setup section. Widgets in that section set the catalog and schema for the demo tables. If the schema does not exist, the notebook creates it. If the catalog does not exist, the notebook tries to create it; if you can't create catalogs, it prints a warning and uses your current catalog instead.

## Tear down

1. Open `databricks.yml` in the workspace, select the **Deployments** icon, then select **Destroy**. From a terminal, run `databricks bundle destroy`. Destroy removes the seven schemas with every table, volume and registered model inside. It also removes the deployed notebooks.
2. Delete by hand the objects that the notebooks create through the API. Destroy does not know about them:
   - The Lakeflow Jobs that the Sales, CFO, Financial Services, Manufacturing document intelligence and predictive maintenance notebooks create.
   - The MLflow experiments of the Sales, CFO, demand forecasting and predictive maintenance notebooks.
   - The Genie spaces and AI/BI dashboards that you create when you follow the notebook steps.

## How to get help

Databricks support does not cover this content. For questions or bugs, open a GitHub issue. The team will help on a best effort basis.
