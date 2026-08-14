# streamlitapp.py
#
# Streamlit app for newsvendor Monte Carlo simulation project.
# Run with: streamlit run streamlitapp.py

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from newsvendor_sim import (
    fit_normal_to_demand,
    run_simulation,
    find_best_Q,
    goodness_of_fit_test,
    analytical_optimal_Q,
)

st.title("MONTE CARLO INVENTORY OPTIMIZATION FOR MEAL DELIVERY SERVICE")

st.write("""
This app is a user friendly tool which simulates the classic newsvendor problem using real weekly order
data from the Kaggle Food Demand Forecasting dataset. The business
must decide how much inventory (Q) to order based on siumulated demand
(D). This is a proposed business tool which models a simple version of a Monte Carlo simulation.
""")

##### Load the data

df = pd.read_csv("food_demand.csv")

st.subheader("Step 1: Pick a fulfillment center and meal")

center_list = sorted(df["center_id"].unique())
selected_center = st.selectbox("Fulfillment center", center_list)

meals_at_this_center = sorted(df[df["center_id"] == selected_center]["meal_id"].unique())
selected_meal = st.selectbox("Meal ID", meals_at_this_center)

##### filter the data down to just this center and meal combo
subset = df[(df["center_id"] == selected_center) & (df["meal_id"] == selected_meal)]
demand_data = subset["num_orders"].values

st.write(f"Found **{len(demand_data)} weeks** of historical order data for this center/meal.")


##### Fit a normal distribution to the demand data

demand_mean, demand_std = fit_normal_to_demand(demand_data)

st.write(f"Historical demand: mean = **{demand_mean:.0f} units/week**, std dev = **{demand_std:.0f}**")

##### histogram of the historical demand
fig1, ax1 = plt.subplots()
ax1.hist(demand_data, bins=15, edgecolor="black")
ax1.set_xlabel("Weekly demand (num_orders)")
ax1.set_ylabel("Number of weeks")
ax1.set_title("Historical demand for this center/meal")
st.pyplot(fig1)

##### goodness of fit test

ks_stat, p_value = goodness_of_fit_test(demand_data, demand_mean, demand_std)
st.write("**Goodness-of-fit test (Kolmogorov-Smirnov):** checking if a normal "
         "distribution is a reasonable model for this demand data.")
st.write(f"KS statistic = {ks_stat:.4f}, p-value = {p_value:.4f}")
if p_value < 0.05:
    st.write("Since p < 0.05, we reject the idea that this is normally distributed. "
             )
else:
    st.write("Since p >= 0.05, a normal distribution is used.")


##### Step 2: business inputs

st.subheader("Step 2: Set your business numbers")

col1, col2, col3 = st.columns(3)
with col1:
    price = st.slider("Selling price per unit ($)", 20, 500, 175)
with col2:
    cost = st.slider("Cost per unit ($)", 10, price, int(price * 0.55))
with col3:
    salvage = st.slider("Salvage value per unsold unit ($)", 0, cost, int(cost * 0.35))


##### Step 3: pick an order quantity and run the simulation

st.subheader("Step 3: Choose an order quantity(Q) and simulate")

Q = st.slider(
    "Order quantity (Q)",
    min_value=int(demand_mean * 0.3),
    max_value=int(demand_mean * 2),
    value=int(demand_mean),
)

num_trials = st.select_slider("Number of Monte Carlo trials", [1000, 5000, 10000, 20000], value=10000)

if st.button("Run simulation"):
    result = run_simulation(Q, price, cost, salvage, demand_mean, demand_std, num_trials)

    st.write(f"### Results for Q = {Q}")
    st.write(f"**Average simulated profit:** ${result['avg_profit']:,.2f}")
    st.write(f"**95% confidence interval:** (${result['ci_lower']:,.2f}, ${result['ci_upper']:,.2f})")

    # plot the distribution of simulated profits
    fig2, ax2 = plt.subplots()
    ax2.hist(result["all_profits"], bins=40, edgecolor="black")
    ax2.axvline(result["avg_profit"], color="red", linestyle="--", label="Average profit")
    ax2.set_xlabel("Simulated profit ($)")
    ax2.set_ylabel("Number of trials")
    ax2.set_title(f"Profit distribution across {num_trials} simulated weeks")
    ax2.legend()
    st.pyplot(fig2)


##### Step 4: find the best Q

st.subheader("Step 4: What is the best order quantity?")

st.write("This tries a range of possible Q values and finds which one gives "
         "the highest average simulated profit.")

if st.button("Find best Q"):
    Q_min = demand_mean * 0.3
    Q_max = demand_mean * 2
    best_Q, best_profit, results_df = find_best_Q(price, cost, salvage, demand_mean, demand_std, Q_min, Q_max)

    st.write(f"**Best Q found by simulation:** {best_Q:.0f} units (average profit: ${best_profit:,.2f})")

    # compare to the analytical / textbook answer
    Q_star_analytical, critical_ratio = analytical_optimal_Q(price, cost, salvage, demand_mean, demand_std)
    st.write(f"**Analytical (textbook) Q\\*:** {Q_star_analytical:.0f} units "
             f"(critical ratio = {critical_ratio:.3f})")
    st.write("These two numbers should be pretty close, which checks "
             "that the simulation is working.")

    # plot profit vs Q
    fig3, ax3 = plt.subplots()
    ax3.plot(results_df["Q"], results_df["avg_profit"], marker="o")
    ax3.axvline(best_Q, color="red", linestyle="--", label="Best Q (simulation)")
    ax3.axvline(Q_star_analytical, color="green", linestyle="--", label="Best Q (analytical)")
    ax3.set_xlabel("Order quantity (Q)")
    ax3.set_ylabel("Average simulated profit ($)")
    ax3.set_title("Profit vs order quantity")
    ax3.legend()
    st.pyplot(fig3)

