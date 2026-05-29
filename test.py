import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(42)

# 1. SIMULATE A/B TEST DATA

n_A = 13000
n_B = 13000

# Conversion rates
p_A = 0.032   # 3.2%
p_B = 0.039   # 3.9%

# Generate binary outcomes (0 = no conversion, 1 = conversion)
group_A = np.random.binomial(1, p_A, n_A)
group_B = np.random.binomial(1, p_B, n_B)

# Create DataFrame
data = pd.DataFrame({
    "group": ["A"] * n_A + ["B"] * n_B,
    "converted": np.concatenate([group_A, group_B])
})

# 2. DESCRIPTIVE STATISTICS

conversion_rates = data.groupby("group")["converted"].mean()

print("\nConversion Rates:")
print(conversion_rates)

# 3. HYPOTHESIS TEST (Z-TEST)

A_conversions = group_A.sum()
B_conversions = group_B.sum()

A_total = len(group_A)
B_total = len(group_B)

p1 = A_conversions / A_total
p2 = B_conversions / B_total

# pooled probability
p_pool = (A_conversions + B_conversions) / (A_total + B_total)

# standard error
se = np.sqrt(p_pool * (1 - p_pool) * (1/A_total + 1/B_total))

# z-score
z = (p2 - p1) / se

# p-value (two-tailed)
p_value = 2 * (1 - stats.norm.cdf(abs(z)))

print("\n--- Hypothesis Test Results ---")
print("Z-score:", z)
print("P-value:", p_value)

# 4. CONFIDENCE INTERVAL

ci_A = stats.norm.interval(0.95, loc=p1, scale=np.sqrt(p1*(1-p1)/A_total))
ci_B = stats.norm.interval(0.95, loc=p2, scale=np.sqrt(p2*(1-p2)/B_total))

print("\n95% CI for A:", ci_A)
print("95% CI for B:", ci_B)

# 5. VISUALIZATION

plt.figure(figsize=(6,4))
sns.barplot(x=conversion_rates.index, y=conversion_rates.values)
plt.title("Conversion Rate: A vs B")
plt.ylabel("Conversion Rate")
plt.show()

# 6. BUSINESS IMPACT

baseline_revenue = 1000000  # example yearly revenue
lift = (p2 - p1) / p1

projected_gain = baseline_revenue * lift

print("\n--- Business Impact ---")
print(f"Relative Lift: {lift*100:.2f}%")
print(f"Projected Revenue Gain: ${projected_gain:,.2f}")