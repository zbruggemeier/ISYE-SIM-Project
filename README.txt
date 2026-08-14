README
    Zoe Bruggemeier | Group 457 | Project 18 Newsvendor Sim | ISYE 6644
    This project uses data from a meal delivery service to calculate the best quanity(Q) for simulated demand(D) to maximize profits.
    It uses a normal distribution, critical ratio, and p-value to determine its validity.
    An appication was created from this analysis to represent the data in an interactive way as if part of a business proposal for the delivery service.

DATASET: food_demand.csv
    This a free dataset imported from Kaggle detailing a perishable meal delivery service over 10 weeks at multiple centers
    (not all centers were used in this model for analytics, but they were included generally in the streamlit application for added interactivity).

MONTE CARLO ANALYSIS: newsvendor_sim.py
    This file contains all of the Monte Carlo/Newsvendor Analysis and dataset manipulation used to get results for the report.

STREAMLIT APP: streamlitapp.py
    This file imports the data from newsvendor_sim to create the streamlit app which is the visual tool associated with the project.