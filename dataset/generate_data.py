import numpy as np
import pandas as pd

np.random.seed(42)
n = 15000

gender = np.random.choice(['male', 'female'], n)
age = np.random.randint(18, 70, n)
height = np.where(gender == 'male',
                  np.random.normal(175, 8, n),
                  np.random.normal(163, 7, n))
weight = np.where(gender == 'male',
                  np.random.normal(78, 12, n),
                  np.random.normal(63, 10, n))
duration = np.random.randint(10, 90, n)
heart_rate = np.random.randint(60, 180, n)
body_temp = np.random.uniform(37.0, 41.5, n)

gender_num = (gender == 'male').astype(int)
bmi = weight / (height / 100) ** 2

calories = (
    (8.0 * weight * duration / 60)
    + (0.05 * heart_rate * duration)
    + (2.0 * body_temp * duration / 10)
    - (0.3 * age)
    + (10 * gender_num)
    - (0.5 * bmi)
    + np.random.normal(0, 10, n)
)
calories = np.clip(calories, 20, 1200).round(1)

df = pd.DataFrame({
    'Gender': gender,
    'Age': age,
    'Height': height.round(1),
    'Weight': weight.round(1),
    'Duration': duration,
    'Heart_Rate': heart_rate,
    'Body_Temp': body_temp.round(1),
    'Calories': calories
})

df.to_csv('calories.csv', index=False)
print(f"Dataset saved: {len(df)} rows")
print(df.describe())
