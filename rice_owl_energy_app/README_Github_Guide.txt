RICE OWL ENERGY | OWLNET
Rice University - RCEL 506

Repository guide

All project files are located in rice_owl_energy_app/.

PROJECT DOCUMENTS

- Final Presentation (.html): Project overview, methodology and results. Download and open in a web browser.
- Google Colab Notebook (.ipynb): Complete data analysis, customer clustering, solar and battery financial models, Monte Carlo simulations and model validation.
- OwlNet_Performance_Review/: Three performance review documents, including Pooja's and Bruno's reviews.
- README - COLAB.txt: Instructions for running the Colab notebook.
- README - STREAMLIT.md: Instructions for using and running the OwlNet application.

APPLICATION FILES

- app.py: Main Streamlit application code.
- data/: Model parameters, financial benchmarks and simulation inputs.
    - clustering_parameters.csv: Stage 1 K-Means cluster centers and feature scaling parameters used to classify customers.
    - hourly_tariffs.csv: Hourly electricity prices (USD/kWh) and cost-share feature mapping.
    - household_size_thresholds.csv: Stage 2 annual consumption thresholds for Small, Medium, Big and Very Big solar and battery customers.
    - city_benchmarks_summary.csv: Monte Carlo financial results by segment and size, including customer counts, probability of positive NPV and NPV statistics.
    - solar_reference_1kwp.csv: Hourly reference generation for a 1 kWp solar PV system.
    - battery_preview_config.json: Battery efficiency, power-to-capacity ratio and state-of-charge limits for the illustrative battery simulation (if included).
- images/: Logos and visual assets used in the application.
- requirements.txt: Python packages required to run the application.
- streamlit_preview.log: Application execution log for technical reference.

SAMPLE CUSTOMER FILES

- customer_130764_off_peak.csv: Off-Peak Baseline User.
- customer_33860_solar_big.csv: Big Consumer - Rooftop Solar Candidate.
- customer_54077_battery_big.csv: Big Consumer - Prime Battery Candidate.

DATA SOURCE

Processed datasets are available on Kaggle:
https://www.kaggle.com/datasets/brunorenterosparra/energy-consumption-uruguay-2019-2020

The final presentation, Colab notebook and additional performance reviews are planned uploads.
