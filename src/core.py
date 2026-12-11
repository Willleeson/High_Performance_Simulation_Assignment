import numpy as np
import pandas as pd


def load_transition_matrix(file_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load observed customer transition counts from a CSV file and compute the transition probability matrix and standard errors.
    
    Args: 
        file_path: relative or absolute path to the transition counts CSV file(from_state as the first column)

    Returns: 
        a tuple (transition_probabilities, standard_error) where "transition_probabilities" is a 4x4 float NumPy array, and "standard_error" is a 4x4 NumPy float array

    Raises: 
        ValueError: if any row is zero or negative
    """    
    data = pd.read_csv(file_path, index_col="from_state")
    callable_data_2d_array = data.to_numpy(dtype=float)
    row_totals = callable_data_2d_array.sum(axis=1)

    if np.any(row_totals <= 0):
        raise ValueError("Row totals must be strictly positive.")

    transition_probabilities = callable_data_2d_array / row_totals[:, None]
    standard_error = np.sqrt(transition_probabilities * (1.0- transition_probabilities) / row_totals[:, None])

    return (transition_probabilities, standard_error)

def forecast_customers(transition_probabilties: np.ndarray, starting_customers: np.ndarray, months: int = 24) -> np.ndarray:
    """Forecast customer counts across each subscription state over a fixed number of months using markov chain

    Args: 
        transition_probabilities: a (num_states, num_states) transition probability matrix where each row sums to 1, 1 being the total amount of customers in that state

        starting_customers: a 1D array of length (num_states) containing the initial amount of customers in each state at month 0

        months: number of steps (1 step is 1 month) to project forward in the simulation, defaults to 24

    Returns: 
        a ('months' + 1, 'num_states') float NumPy array where row 't' contains the customer distribution at month 't'
       
    Raises:
        ValueError: if 'months' is negative or if 'transition_probabilities' and 'starting_customers' dimensions do not align
    """
    if months < 0:
        raise ValueError("Number of months cannot be negative")

    if starting_customers.ndim != 1:
        raise ValueError("starting_customers must be a 1D array")

    num_states = starting_customers.shape[0]
    if transition_probabilties.shape != (num_states, num_states):
        raise ValueError("transition_probabilities and starting customers dimensions do not align")

    history = np.zeros((months + 1, num_states), dtype=float)
    history[0] = starting_customers

    for month in range(1, months + 1):
        history[month] = history[month - 1] @ transition_probabilties

    return history

def solve_steady_state(transition_probabilities: np.ndarray) -> np.ndarray:
    """calculate the long-run stationary distribution of a discrete-time Markov chain

    Args:
        transition_probabilities: A (num_states, num_states) transition probability matrix where each row sums to 1

    Returns:
        a 1D float NumPy array pi of length num_states satisfying pi @ P = pi and sum(pi) = 1

    Raises:
        ValueError: If transition_probabilities is not a 2D square matrix
    """
    if transition_probabilities.ndim != 2 or transition_probabilities.shape[0] != transition_probabilities.shape[1]:
        raise ValueError("transition_probabilities must be a 2D square matrix.")

    num_states = transition_probabilities.shape[0]
    system_matrix = np.vstack([transition_probabilities.T - np.eye(num_states), np.ones(num_states)])
    target_vector = np.append(np.zeros(num_states), 1.0)

    steady_state = np.linalg.lstsq(system_matrix, target_vector, rcond=None)[0]
    return steady_state

if __name__ == "__main__":
    states = ["Free", "Standard", "Premium", "Cancelled"]
    transition_probability, standard_error = load_transition_matrix("assignment_datasets/dataset_D_transitions.csv")

    print("Transition Probability Matrix:")
    print(pd.DataFrame(transition_probability, index=states, columns=states).round(5))

    print("\nStandard Error Matrix:")
    print(pd.DataFrame(standard_error, index=states, columns=states).round(5))

    x0 = np.array([50000.0, 40000.0, 10000.0, 0.0])
    forecast = forecast_customers(transition_probability, x0, months=24)

    print("\nMonth 1 Forecast:", np.round(forecast[1], 2))
    print("Month 12 Forecast:", np.round(forecast[12], 2))
    print("Month 24 Forecast:", np.round(forecast[24], 2))

    pi = solve_steady_state(transition_probability)
    print("\nLong-Run Steady-State Shares (pi):", np.round(pi, 5))
    print("Long-Run Steady-State Customers (out of 100,000):", np.round(pi * 100_000, 1))