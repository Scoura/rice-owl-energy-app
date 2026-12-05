# Rice Owl Energy | Residential Energy Assessment

An academic prototype of a residential energy advisory service for Montevideo, Uruguay.
The application screens uploaded hourly electricity profiles for rooftop solar,
battery storage, or an energy-use review, and visualizes consumption and technology scenarios.

## Run locally

Use a supported Python environment, install dependencies, then launch from the repository root:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Input and data

Upload a CSV with `timestamp` (local Uruguay time) and `load_kwh` (energy consumed in each hour).
The application includes a downloadable example CSV format. A full year is preferred; only
complete days can be used for the daily technology simulations.
The historical source is [Energy Consumption Uruguay 2019–2020](https://www.kaggle.com/datasets/brunorenterosparra/energy-consumption-uruguay-2019-2020).
The small files in `data/` contain historical financial benchmarks, battery preview configuration,
and the course's hourly PV reference when available. The large customer Parquet datasets and
DuckDB files are not required to serve this app.

## Deployment

Deploy this repository on Streamlit Community Cloud using `app.py` as the entrypoint.
No Google Drive mount or Colab kernel is required. Keep the `data/` and `images/` folders
beside `app.py` and include the validated solar reference for a reproducible solar simulation.

## Interpretation and limitations

The prediction pipeline loads three editable CSV tables from `data/`:

- `clustering_parameters.csv`: feature order, StandardScaler means and scales, and standardized K-means centroids. The centroid column order also defines the segment order for prediction.
- `hourly_tariffs.csv`: hourly USD/kWh rates and the model feature (cost-share period) assigned to each hour.
- `household_size_thresholds.csv`: annualized consumption boundaries for each technology segment; boundaries belong to the higher category.

These are the parameters used in the previous V8 application, exported at the existing precision. They are not newly fitted or updated tariff estimates. The classifier computes cost shares, standardizes them, selects the nearest centroid by Euclidean distance, and assigns the size category. Changes to these tables change model behavior; restart the app after an edit and revalidate against the analytical notebook. Changing tariffs alone without retraining may break consistency with the original model. Keep the published tables unchanged for the official reproduction.
It reports group-level Monte Carlo NPV benchmarks, not a guaranteed or customer-specific NPV.
PV and battery capacities are adjustable preliminary scenarios, not individually optimized designs.
If the historical PV reference is missing, solar generation is explicitly labeled illustrative.
This is an academic demonstration, not a commercial offer. Corporate references and contact
information are illustrative unless independently verified. Use anonymized or synthetic test inputs
and do not commit customer uploads, credentials or private data to GitHub.

For the analytical notebooks, model validation, economic assumptions and reproducibility steps,
see the separate main project repository (add its GitHub URL here before submission).
