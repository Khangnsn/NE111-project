import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats

st.title("Distribution Fitter")

# Data input (sidebar)
input_method = st.sidebar.radio("Data Input", ["Manual", "CSV Upload"])

data = None
if input_method == "Manual":
    text = st.sidebar.text_area("Enter data (comma or line separated)")
    if text:
        data = np.fromstring(text.replace('\n', ','), sep=',')
else:
    file = st.sidebar.file_uploader("Upload CSV (first column used)", type="csv")
    if file:
        data = pd.read_csv(file).iloc[:, 0].dropna().values

if data is None or len(data) < 2:
    st.info("Provide at least 2 data points.")
    st.stop()

# At least 10 distributions
dists = ["norm", "expon", "gamma", "weibull_min", "lognorm",
         "pareto", "uniform", "beta", "cauchy", "logistic"]

selected = st.multiselect("Distributions to fit", dists,
                         default=["norm", "gamma", "lognorm", "weibull_min"])

fits = {}
for d in selected:
    try:
        fits[d] = getattr(stats, d).fit(data)
    except:
        pass

if not fits:
    st.error("No successful fits.")
    st.stop()

# Histogram + fits
fig, ax = plt.subplots()
ax.hist(data, bins=30, density=True, alpha=0.6, color="gray")
x = np.linspace(data.min(), data.max(), 1000)
for name, params in fits.items():
    ax.plot(x, getattr(stats, name).pdf(x, *params), label=name)
ax.legend()
st.pyplot(fig)

# Results table with KS statistic
results = []
for name, params in fits.items():
    dist = getattr(stats, name)
    ks = stats.kstest(data, dist.cdf, params)[0]
    results.append({"Dist": name, "KS (lower better)": ks, "Params": params})

df = pd.DataFrame(results).sort_values("KS (lower better)")
st.dataframe(df)
st.success(f"Best: {df.iloc[0]['Dist']}")

# Manual fitting
st.header("Manual Fit")
dist_name = st.selectbox("Distribution", list(fits.keys()))
dist = getattr(stats, dist_name)
params = list(fits[dist_name])
shapes = dist.shapes.split(', ') if dist.shapes else []

adj = []
for i, s in enumerate(shapes):
    adj.append(st.slider(s, 0.01, 10.0, float(params[i])))
adj.append(st.slider("loc", float(data.min()-10), float(data.max()+10), float(params[-2])))
adj.append(st.slider("scale", 0.01, float(np.ptp(data)*5), float(params[-1])))

fig2, ax2 = plt.subplots()
ax2.hist(data, bins=30, density=True, alpha=0.6, color="gray")
ax2.plot(x, dist.pdf(x, *adj), "r-", lw=2)
st.pyplot(fig2)