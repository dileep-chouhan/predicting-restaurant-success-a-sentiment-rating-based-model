import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import linregress
# --- 1. Synthetic Data Generation ---
np.random.seed(42) # for reproducibility
num_restaurants = 100
data = {
    'RestaurantID': range(1, num_restaurants + 1),
    'AvgRating': np.random.uniform(2.5, 4.5, num_restaurants),
    'NumReviews': np.random.randint(10, 500, num_restaurants),
    'PositiveSentiment': np.random.uniform(0.4, 0.9, num_restaurants),
    'NegativeSentiment': 1 - np.random.uniform(0.4, 0.9, num_restaurants),
    'Profitability': np.random.uniform(0,1, num_restaurants) * 100000 #Profitability in USD
}
df = pd.DataFrame(data)
# --- 2. Data Cleaning and Feature Engineering ---
# No significant cleaning needed for synthetic data, but this section is crucial for real-world data.
# --- 3. Analysis ---
#Correlation analysis
correlation_matrix = df[['AvgRating', 'NumReviews', 'PositiveSentiment', 'NegativeSentiment', 'Profitability']].corr()
print("Correlation Matrix:\n", correlation_matrix)
#Linear Regression: AvgRating vs Profitability
slope, intercept, r_value, p_value, std_err = linregress(df['AvgRating'], df['Profitability'])
print(f"\nLinear Regression (AvgRating vs Profitability):")
print(f"Slope: {slope:.2f}")
print(f"Intercept: {intercept:.2f}")
print(f"R-squared: {r_value**2:.2f}")
print(f"P-value: {p_value:.3f}")
# --- 4. Visualization ---
#Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix of Restaurant Attributes')
plt.savefig('correlation_heatmap.png')
print("Plot saved to correlation_heatmap.png")
#Scatter plot: AvgRating vs Profitability
plt.figure(figsize=(8, 6))
sns.scatterplot(x='AvgRating', y='Profitability', data=df)
plt.title('Average Rating vs. Profitability')
plt.xlabel('Average Rating')
plt.ylabel('Profitability (USD)')
plt.savefig('rating_profitability.png')
print("Plot saved to rating_profitability.png")
#Distribution of Profitability
plt.figure(figsize=(8,6))
sns.histplot(df['Profitability'], kde=True)
plt.title('Distribution of Restaurant Profitability')
plt.xlabel('Profitability (USD)')
plt.ylabel('Frequency')
plt.savefig('profitability_distribution.png')
print("Plot saved to profitability_distribution.png")