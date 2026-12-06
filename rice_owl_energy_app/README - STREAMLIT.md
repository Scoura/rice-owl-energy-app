##Rice Owl Energy — Residential Energy Advisory Platform

##Executive Overview
Rice Owl Energy is a residential energy advisory platform designed to identify financially promising opportunities for rooftop solar and battery energy storage in Montevideo, Uruguay.
The application supports an Energy Service Company (ESCO) business model, in which households can potentially reduce their electricity expenses without assuming the initial equipment investment.
By combining machine learning, historical electricity consumption data, and Monte Carlo financial simulations, the platform translates technical analysis into personalized and actionable energy recommendations.

##Live Application
Access the application: https://rice-owl-energy.streamlit.app/

The application is publicly accessible and does not require software installation, authentication, or access to the original datasets.

##How to Use the Application

1.	Open the deployed Rice Owl Energy website.
2.	Navigate to the Free Energy Assessment section.
3.	Upload a CSV file containing hourly household electricity consumption (you can find 3 examples in the folder "customer_130764_off_peak' corresponding a customer with no recomendation, 'customer_54077_battery_big'
whose recomendation is battery storage and finally 'customer_33860_solar_big' whose recomendation is solar pannels. 
5.	Review the recommended energy solution, household size category, and financial benchmarks.
6.	Explore the interactive electricity consumption charts.
7.	Select a representative day and adjust the proposed technology capacity to visualize its potential operation.


##Input Data Requirements
The application requires hourly electricity consumption data in CSV format, using the following structure:

timestamp	load_kwh
2019-01-01 00:00:00	0.350
2019-01-01 01:00:00	0.280
2019-01-01 02:00:00	0.310

•	timestamp: Date and time of each hourly observation, expressed in local Uruguay time.
•	load_kwh: Electricity consumption during the corresponding hour, expressed in kWh.

A complete year of hourly observations is recommended for reliable customer classification and seasonal analysis (it works without a year of data as well).
Prediction Methodology

The application implements a previously trained K-means clustering model to classify residential customers into three segments:
•	Rooftop Solar Candidates
•	Prime Battery Candidates
•	Off-Peak Baseline Users

The prediction pipeline calculates electricity expenditure across different tariff periods, standardizes the resulting features, and assigns the customer to the nearest trained cluster centroid.
Customers are subsequently categorized by annual electricity consumption and matched with financial benchmarks obtained from historical Monte Carlo simulations.
Model parameters are stored in external CSV files to improve transparency, reproducibility, and maintainability.

##Application Features
##Personalized Consumption Analysis
•	Interactive daily electricity consumption lollipop chart.
•	Electricity expenditure and consumption visualization.
•	Weekly electricity consumption heatmap.
•	Monthly consumption profile comparison.
•	Weekday and weekend consumption analysis.

##Rooftop Solar Assessment
•	Interactive PV capacity selection.
•	Hourly solar generation and household demand comparison.
•	Direct solar self-consumption.
•	Potential electricity exports.
•	Grid electricity imports.

##Battery Energy Storage Assessment
•	Interactive battery capacity selection.
•	Overnight charging and evening discharging simulation.
•	Grid and battery electricity supply visualization.
•	Daily electricity balance.

##Financial Screening
Financial benchmarks are retrieved from historical Monte Carlo simulations of households with comparable consumption characteristics.

##Repository Structure
##File or directory	Description
app.py	Streamlit interface and prediction pipeline
requirements.txt	Required Python dependencies
data/clustering_parameters.csv	Trained centroids and feature standardization parameters
data/household_size_thresholds.csv	Annual consumption classification thresholds
data/hourly_tariffs.csv	Hourly electricity tariffs used by the model
data/city_benchmarks_summary.csv	Historical financial simulation benchmarks
data/solar_reference_1kwp.csv	Hourly reference solar generation profile
data/battery_preview_config.json	Battery simulation parameters
images/	Company branding and team photographs

##Data Source
The original residential electricity consumption dataset is available through Kaggle:
Energy Consumption Uruguay 2019–2020
The deployed application uses exported model parameters, reference generation data, and financial summary tables. Downloading the complete historical dataset is not required to operate the application.

##Requirements
The application is developed in Python using Streamlit and requires the following libraries:
Streamlit (≥ 1.36.0): Web application interface and interactive components.
Pandas (≥ 2.0.0): Data processing and analysis.
NumPy (≥ 1.24.0): Numerical calculations and K-means prediction.
Altair (≥ 5.0.0): Interactive consumption charts and heatmaps.
Plotly (≥ 5.18.0): Interactive energy balance visualizations.
Pillow (≥ 10.0.0): Image and branding asset processing.
All external dependencies and their minimum required versions are specified in the requirements.txt file and are automatically installed when the application is deployed through Streamlit Community Cloud.

##Project Team
Team PBR — Rice University
•	Bruno Renteros
•	Pooja Somasundaram
•	Rodrigo Sanchez

