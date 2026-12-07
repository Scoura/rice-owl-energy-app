Rice Owl Energy — Google Colab Notebook

Team PBR | Rice University

1. Project Overview
This notebook contains the data analysis, machine learning models, and financial simulations developed for Rice Owl Energy. The objective is to identify residential customers in Montevideo, Uruguay, who could benefit financially from rooftop solar panels or battery energy storage.

2. Getting Started
The notebook was developed in Google Colab using Python (view access to online version here:https://colab.research.google.com/drive/1BP6aFB4tX5vbIvyXGcppNWr5cj00FFDS?usp=sharing. 

To get started:

1.	Open the notebook in Google Colab.
2.	Connect to a Python runtime. 
3.	Run the cells: 
- Import Libraries 
- Import Datasets.
4.	Navigate to the section you would like to explore or reproduce.

The required datasets are downloaded directly from Kaggle. The processed datasets and final simulation results are also available there.

Kaggle dataset:
https://www.kaggle.com/datasets/brunorenterosparra/energy-consumption-uruguay-2019-2020

3. Notebook Structure
The notebook is organized into the following sections:

•	Installments and Imports: Required libraries are downloaded, installed and imported.
•	Data Collection and Preparation: Explains how the original electricity consumption dataset was collected, filtered, cleaned, and converted into hourly observations for residential customers in Montevideo.
•	Data Visualization: Explores household electricity consumption through heatmaps, monthly profiles, and hourly consumption charts (dynamic charts).
•	Dataset Integration: Incorporates electricity tariffs and calculates hourly solar generation using historical weather data.
•	Machine Learning — Stage 1: Uses K-means clustering to classify customers into Rooftop Solar Candidates, Prime Battery Candidates, and Off-Peak Baseline Users (more than one test is conducted).
•	Machine Learning — Stage 2: Categorizes solar and battery candidates into four household sizes based on annualized electricity consumption.
•	Financial Analysis — Batteries: Evaluates battery capacity, electricity savings, and investment profitability through Monte Carlo simulations over a 12-year period.
•	Financial Analysis — Solar Panels: Evaluates different PV system capacities and their financial performance through Monte Carlo simulations over a 23-year period.
•	Streamlit Application: Contains the code used to develop the residential energy advisory website and export its model parameters.

4. Reproducing the Results
Several sections involve processing millions of electricity consumption records and performing financial simulations for thousands of households.
For this reason, we uploaded the processed datasets, customer classifications, and final Monte Carlo results to Kaggle.
If the objective is to explore the results, the published files can be used directly without repeating the complete analysis.
If the objective is to reproduce the methodology, execute the relevant preprocessing, clustering, and financial analysis cells in sequence. Some sections depend on variables and files generated in previous cells.
Cells identified as historical experiments or marked “Do not re-run” are included to document the development process and are not required for reviewing the final results.

5. Software and Libraries
The main Python libraries used throughout the notebook are Pandas, NumPy, DuckDB, Scikit-learn, Matplotlib, KaggleHub, and interactive visualization libraries.

6. Final Application
The results obtained in this notebook were integrated into a Streamlit application that allows users to upload their electricity consumption data, receive an initial energy recommendation, and explore potential solar or battery operation.
The application can be accessed directly without running the notebook.

Live application:
https://rice-owl-energy.streamlit.app/

Application repository:
https://github.com/Scoura/rice-owl-energy-app

7. Project Team
Team PBR — Rice University
•	Bruno Renteros
•	Pooja Somasundaram
•	Rodrigo Sanchez

