
import numpy as np
import pandas as pd
import os


def generate_dataset():
    """Generate a simulated queue waiting-time dataset."""

    np.random.seed(42)

    number_of_records = 1000

    queue_length = np.random.randint(1, 51, number_of_records)
    available_counters = np.random.randint(1, 6, number_of_records)
    avg_service_time = np.random.uniform(2, 10, number_of_records)
    hour = np.random.randint(8, 21, number_of_records)
    day_of_week = np.random.randint(0, 7, number_of_records)

    # Simulated waiting-time formula
    waiting_time = (
        (queue_length * avg_service_time) / available_counters
    ) * 0.7

    # Add small random variation
    noise = np.random.normal(0, 2, number_of_records)
    waiting_time = np.maximum(0, waiting_time + noise)

    data = pd.DataFrame({
        "queue_length": queue_length,
        "available_counters": available_counters,
        "avg_service_time": avg_service_time.round(2),
        "hour": hour,
        "day_of_week": day_of_week,
        "waiting_time": waiting_time.round(2)
    })

    os.makedirs("data", exist_ok=True)

    data.to_csv("data/queue_dataset.csv", index=False)

    print("Dataset generated successfully!")
    print("Total records:", len(data))
    print("\nFirst 5 records:")
    print(data.head())

    print("\nDataset information:")
    print(data.describe())
    print("\nMissing Values:")
    print(data.isnull().sum())

    print("\nDuplicate Records:")
    print(data.duplicated().sum())

    print("\nDataset Shape:")
    print(data.shape)


if __name__ == "__main__":
    generate_dataset()
