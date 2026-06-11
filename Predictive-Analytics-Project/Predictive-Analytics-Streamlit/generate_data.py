import pandas as pd
import numpy as np

def generate_sales_data(filename='historical_sales.csv', num_months=36):
    """
    Generates a sample historical sales dataset with an upward trend and some noise.
    Includes some 'dirty' data at the end to simulate real-world preprocessing needs.
    """
    np.random.seed(42) # For reproducibility
    
    # Base trend and noise
    months = np.arange(1, num_months + 1)
    base_sales = 10000
    trend = months * 500
    noise = np.random.normal(0, 1500, size=num_months)
    
    sales = base_sales + trend + noise
    
    # Create DataFrame
    df = pd.DataFrame({
        'Month': months,
        'Sales': np.round(sales, 2)
    })
    
    # Introduce some "dirty" data to demonstrate data cleaning in the app
    dirty_data = pd.DataFrame({
        'Month': ['NaN', 38, 'invalid_string'],
        'Sales': [np.nan, 'missing', 25000.0]
    })
    
    df = pd.concat([df, dirty_data], ignore_index=True)
    
    # Save to CSV
    df.to_csv(filename, index=False)
    print(f"Data generated and saved to {filename}")

if __name__ == "__main__":
    generate_sales_data()
