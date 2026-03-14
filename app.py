import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

st.title("Vibecoded A/B Test Visualizer (Relative MDE)")

st.markdown("Let op output is niet gevalideerd!")

# --- Number inputs ---
baseline = st.number_input("Baseline conversion rate (%)", min_value=0.0, max_value=100.0, value=10.0, step=0.1) / 100
mde_rel = st.number_input("Relative MDE (%)", min_value=0.0, max_value=500.0, value=20.0, step=0.1) / 100
sample_size = st.number_input("Sample size per variant", min_value=1, max_value=1000000, value=5000, step=1)
alpha = st.number_input("Significance level α (%)", min_value=0.0, max_value=100.0, value=5.0, step=0.01) / 100

# --- Calculations ---
p0 = baseline
p1 = baseline * (1 + mde_rel)
abs_mde = p1 - p0

se0 = np.sqrt(p0 * (1 - p0) * 2 / sample_size)
se1 = np.sqrt((p0*(1-p0) + p1*(1-p1)) / sample_size)

z_crit = norm.ppf(1 - alpha/2)
crit_low = -z_crit * se0
crit_high = z_crit * se0

x = np.linspace(-5*se0, 5*se0 + abs_mde, 1000)
null_pdf = norm.pdf(x, 0, se0)
true_pdf = norm.pdf(x, abs_mde, se1)

beta = norm.cdf(crit_high, abs_mde, se1) - norm.cdf(crit_low, abs_mde, se1)
power = 1 - beta

# --- Plot ---
fig, ax = plt.subplots(figsize=(10,6))
ax.plot(x, null_pdf, label="Null (no effect)")
ax.plot(x, true_pdf, label=f"True effect ({mde_rel*100:.1f}% lift)")

# False positive area
fp_mask = (x < crit_low) | (x > crit_high)
ax.fill_between(x[fp_mask], null_pdf[fp_mask], alpha=0.3, label="False Positive")

# False negative area
fn_mask = (x > crit_low) & (x < crit_high)
ax.fill_between(x[fn_mask], true_pdf[fn_mask], alpha=0.3, label="False Negative")

ax.axvline(crit_low, linestyle="--", color="grey")
ax.axvline(crit_high, linestyle="--", color="grey")

ax.set_xlabel("Observed conversion difference")
ax.set_ylabel("Density")
ax.set_title(
    f"Baseline: {baseline:.2%} | Relative MDE: {mde_rel*100:.1f}% | Sample size: {sample_size}\n"
    f"False positive ≈ {alpha*100:.2f}% | False negative ≈ {beta*100:.2f}% | Power ≈ {power*100:.2f}%"
)
ax.legend()

st.pyplot(fig)