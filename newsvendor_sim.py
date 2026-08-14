# newsvendor_sim.py
#
# This is the analysis of Food_Demand.csv via Monte Carlo simulation.
# I imported this into the streamlit app so the app file stays concise.

import numpy as np
import pandas as pd
from scipy import stats


def calc_profit(Q, D, price, cost, salvage):
    
    ## Newsvendor profit formula
    ## Q = how much ordered
    ## D = how much demand (random)
    
    if Q <= D:
        profit = (price * Q) - (cost * Q)
    else:
        profit = (price * D) - (cost * Q) + (salvage * (Q - D))
    return profit


def fit_normal_to_demand(demand_data):
    # fit a normal distribution to our historical demand
    # return the mean and standard deviation
    mean = np.mean(demand_data)
    std = np.std(demand_data)
    return mean, std


def run_simulation(Q, price, cost, salvage, demand_mean, demand_std, num_trials=10000):
    
    # Runs the Monte Carlo simulation.
    # For each trial, we randomly generate a demand value from a normal distribution
    # Then calculate what the profit would be for our chosen Q.
    # We do this 10,000x (num_trials) and take the average.
    
    all_profits = []

    for i in range(num_trials):
        
        random_demand = np.random.normal(demand_mean, demand_std)

        # demand can't be negative, so set it to 0 if <0
        if random_demand < 0:
            random_demand = 0

        # calculate profit for this trial
        this_profit = calc_profit(Q, random_demand, price, cost, salvage)
        all_profits.append(this_profit)

    all_profits = np.array(all_profits)

    avg_profit = np.mean(all_profits)
    std_profit = np.std(all_profits)

    # 95% confidence interval using the normal approximation

    standard_error = std_profit / np.sqrt(num_trials)
    ci_lower = avg_profit - 1.96 * standard_error
    ci_upper = avg_profit + 1.96 * standard_error

    return {
        "all_profits": all_profits,
        "avg_profit": avg_profit,
        "std_profit": std_profit,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
    }


def find_best_Q(price, cost, salvage, demand_mean, demand_std, Q_min, Q_max, num_trials=2000):
    
    ## Tests out a range of Q values and returns the one with the highest average simulated profit
    
    Q_options = np.linspace(Q_min, Q_max, 30)  # try 30 different Q values

    best_Q = None
    best_profit = -np.inf
    results_list = []  # Create a list of results for plotting

    for Q in Q_options:
        result = run_simulation(Q, price, cost, salvage, demand_mean, demand_std, num_trials)
        results_list.append({"Q": Q, "avg_profit": result["avg_profit"]})

        if result["avg_profit"] > best_profit:
            best_profit = result["avg_profit"]
            best_Q = Q

    results_df = pd.DataFrame(results_list)
    return best_Q, best_profit, results_df

##### Decided to use KS test since Shapiro Wilk is for smaller sample sizes even though SW is "more powerful"--check Razali in references

def goodness_of_fit_test(demand_data, demand_mean, demand_std):
    """
    Kolmogorov-Smirnov test to check if a normal distribution is a
    good fit for our historical demand data.
    H0: the data follows a normal distribution
    """
    ks_stat, p_value = stats.kstest(demand_data, lambda x: stats.norm.cdf(x, demand_mean, demand_std))
    return ks_stat, p_value


def analytical_optimal_Q(price, cost, salvage, demand_mean, demand_std):
    
    ## This uses the critical ratio method to solve the newsvendor problem. I use this to check that my simulation is giving a reasonable answer.
    ## critical ratio = (price - cost) / (price - salvage)
    ## Q* = the demand value at that percentile (using the normal distribution)
    
    critical_ratio = (price - cost) / (price - salvage)
    Q_star = stats.norm.ppf(critical_ratio, loc=demand_mean, scale=demand_std)
    return Q_star, critical_ratio
