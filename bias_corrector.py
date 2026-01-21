import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PowerTransformer
import statsmodels.api as sm

# --- Robust Quantile Mapping Function ---
def robust_quantile_mapping(model_values, model_ref, obs_ref, lower_quantile=0.05, upper_quantile=0.95):
    """
    Map model data to observed data using robust quantile mapping.
    
    Parameters:
      model_values: array-like, model values to correct
      model_ref: array-like, reference model data used for determining quantiles
      obs_ref: array-like, observed data for mapping
      lower_quantile: float, lower bound for quantile clamping (default 0.05)
      upper_quantile: float, upper bound for quantile clamping (default 0.95)
      
    Returns:
      corrected: array, bias-corrected values
    """
    # Compute empirical quantiles for each model value (in [0,1])
    quantiles = np.array([stats.percentileofscore(model_ref, x) / 100.0 for x in model_values])
    # Clamp extreme quantiles to the robust range
    quantiles_clamped = np.clip(quantiles, lower_quantile, upper_quantile)
    # Map these clamped quantiles to the observed distribution
    corrected = np.percentile(obs_ref, quantiles_clamped * 100)
    return corrected

# --- New Data (from your graph: Yellow = raw, Pink = observed) ---
data = {
    "Month": np.arange(1, 13),
    "Model": [40, 30, 20, 5, 0, 4, 100, 290, 50, 10, 15, 35],
    "Observed": [35, 40, 20, 45, 100, 300, 460, 430, 200, 50, 10, 0]
}
df = pd.DataFrame(data)

# Avoid division by zero issues for multiplicative corrections by replacing 0 with a small epsilon.
epsilon = 1e-6
df["Model_eps"] = df["Model"].replace(0, epsilon)

# --- 1. Mean Bias Correction ---
additive_bias = np.mean(df["Observed"] - df["Model"])
df["Additive_Corrected"] = df["Model"] + additive_bias

multiplicative_bias = np.mean(df["Observed"] / df["Model_eps"])
df["Multiplicative_Corrected"] = df["Model"] * multiplicative_bias

# --- 2. Linear Scaling ---
scaling_factor = np.mean(df["Observed"]) / np.mean(df["Model"])
df["Linear_Scaling"] = df["Model"] * scaling_factor

# --- 3. Standard Quantile Mapping (QM) ---
model_sorted = np.sort(df["Model"])
obs_sorted = np.sort(df["Observed"])
df["Quantile_Mapping"] = np.interp(df["Model"], model_sorted, obs_sorted)

# --- 4. Empirical Quantile Mapping (EQM) ---
empirical_cdf = np.array([stats.percentileofscore(df["Model"], x) for x in df["Model"]]) / 100
df["Empirical_QM"] = np.percentile(df["Observed"], empirical_cdf * 100)

# --- 5. LOESS (Nonparametric Regression) ---
lowess_result = sm.nonparametric.lowess(df["Observed"], df["Model"], frac=0.5)
loess_model = lowess_result[:, 0]
loess_fit = lowess_result[:, 1]
df["LOESS_Corrected"] = np.interp(df["Model"], loess_model, loess_fit)

# --- 6. Gamma Quantile Mapping ---
model_positive = df["Model"].replace(0, epsilon)
shape, loc, scale = stats.gamma.fit(model_positive)
model_gamma_cdf = stats.gamma.cdf(model_positive, shape, loc, scale)
df["Gamma_QM"] = np.percentile(df["Observed"], model_gamma_cdf * 100)

# --- 7. Power Transformation (Yeo-Johnson) ---
pt = PowerTransformer(method='yeo-johnson')
df["Power_Transformed"] = pt.fit_transform(df[["Model"]]).flatten()

# --- 8. Machine Learning-Based Correction (Linear Regression) ---
X = df["Model"].values.reshape(-1, 1)
y = df["Observed"].values.reshape(-1, 1)
ml_model = LinearRegression().fit(X, y)
df["ML_Corrected"] = ml_model.predict(X).flatten()

# --- 9. Robust Quantile Mapping (RQM) ---
# Here we use our robust quantile mapping function with clamping (5th to 95th percentile).
df["Robust_QM"] = robust_quantile_mapping(df["Model"], df["Model"], df["Observed"],
                                           lower_quantile=0.05, upper_quantile=0.95)

# --- Evaluate Corrections ---
methods = ["Additive_Corrected", "Multiplicative_Corrected", "Linear_Scaling", 
           "Quantile_Mapping", "Empirical_QM", "LOESS_Corrected", 
           "Gamma_QM", "Power_Transformed", "ML_Corrected", "Robust_QM"]

print("Correlation of Bias-Corrected Methods with Observed Data:")
correlations = {}
for method in methods:
    corr = np.corrcoef(df["Observed"], df[method])[0, 1]
    correlations[method] = corr
    print(f"{method}: Correlation = {corr:.4f}")

best_method = max(correlations, key=correlations.get)
print(f"\nBest Bias Correction Method: {best_method} with correlation {correlations[best_method]:.4f}")

# Optionally, save results to a CSV for inspection.
df.to_csv("bias_corrected_results_robust_qm.csv", index=False)