import streamlit as st
import pandas as pd
import numpy as np
import io
import scipy as sp
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

st.markdown("""
<style>

/* Center all page titles & subtitles slightly */
h1, h2, h3 {
    text-align: center;
}

/* Slightly nicer sidebar background */
section[data-testid="stSidebar"] {
    background-color: #f5f5f5;
}

/* Round corners on sliders */
div[data-testid="stSlider"] > div > div {
    border-radius: 8px;
}

</style>
""", unsafe_allow_html=True)


st.sidebar.title("Distribution Graphing Tool")

tab = st.sidebar.selectbox("what graph:", [
    "Menu",
    "beta",
    "binomial",
    "exponential",
    "gamma",
    "logistic",
    "lognormal",
    "normal",
    "pareto",
    "poisson",
    "power",
])

mdata_string =st.sidebar.text_input("Add your own data!")
mdata_csv = st.sidebar.file_uploader("Or upload a CSV file", type=["csv"])


if mdata_csv:
    try:
        df = pd.read_csv(mdata_csv)
        mdata_list = df.iloc[:, 0].values
        mdata_list = np.array(mdata_list)
    except Exception as e:
        st.sidebar.error(f"Error reading CSV file: {e}")

if mdata_string:
    mdata_list = np.array([x.strip() for x in mdata_string.split(",")])
    try:    
        mdata_list = mdata_list.astype(float)
    except ValueError:
        st.sidebar.error("Please enter comma-separated numbers only.")
if tab == "Menu":
    st.title(
        "Welcome to the distribution graphing tool! Please select a distribution from the dropdown menu to see its graph and details."
    )

mdata_norm = (mdata_list - mdata_list.min())/(mdata_list.max() - mdata_list.min())
eps = 1e-6
mdata_norm = np.clip(mdata_norm, eps, 1 - eps)

# Ten identical-style if statements (one per distribution)
if tab == "beta":
    st.title("This is the beta distribution")
    try:
        mean = np.mean(mdata_norm)
        var = np.var(mdata_norm)
        a = ((1 - mean) / var - 1 / mean) * mean ** 2
        b = a * (1 / mean - 1)

        fig, ax = plt.subplots()
        ax.hist(mdata_norm, density=True, label='Empirical', color='steelblue')
        x = np.linspace(eps, 1-eps, 300)
        pdf = sp.stats.beta.pdf(x, a, b)
        ax.plot(x, pdf, linewidth=2, color='darkorange', label='Fitted')
        ax.set_ylim(bottom=0, top=pdf.max()*1.1)
        ax.set_xlabel('Value')
        ax.set_ylabel('Probability Density')
        #error calculator
        dist = sp.stats.beta(a, b, loc=0, scale=1)
        counts, bin_edges = np.histogram(mdata_norm, bins=30, density=True)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        model_pred = dist.pdf(bin_centers)
        errors = abs(counts - model_pred)
        #stats 
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("<div class='stat-box'>", unsafe_allow_html=True)
            st.markdown("### Fit Stats")
            st.text("Avg error: " + "\n" + str(np.mean(np.abs(errors))))
            st.text("Max error: " + "\n" + str(np.max(np.abs(errors))))
            st.text(f"Fitting parameters (a, b): \n{a} \n{b}")
            st.markdown("</div>", unsafe_allow_html=True)

        with col2:
            a = st.slider("Parameter a", min_value=0.1, max_value=10.0, value=float(a), step=0.1)
            b = st.slider("Parameter b", min_value=0.1, max_value=10.0, value=float(b), step=0.1)

        #manual fitting 
        pd = sp.stats.beta.pdf(x, a, b)
        ax.plot(x, pd, color='green', label='Manual')
        ax.legend()
        st.pyplot(fig)
    except NameError:
        st.error("No data provided. Enter comma-separated numbers or upload a CSV in the sidebar.")

if tab == "binomial":
    st.title("This is the binomial distribution")
    try:
        mdata_list = abs(mdata_list)
        mdata_int = np.round(mdata_list).astype(int)
        n_est = mdata_int.max()
        p_est = mdata_int.mean() / n_est
        x = np.arange(0, n_est + 1)
        pmf = sp.stats.binom.pmf(x, n_est, p_est)
        fig, ax = plt.subplots()
        ax.hist(mdata_int, bins=range(n_est + 2), density=True, label='Empirical', color='steelblue')
        ax.plot(x, pmf, label='Fitted', color='darkorange')
        ax.set_ylim(bottom=0, top=pmf.max()*1.1)
        ax.set_xlabel('Count')
        ax.set_ylabel('Probability')
        st.subheader("This graph forces your data to be integers for binomial distribution fitting.")
        #error calculator
        dist = sp.stats.binom(n_est, p_est)
        counts, bin_edges = np.histogram(mdata_int, bins=30, density=True)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        model_pred = dist.pmf(bin_centers)
        errors = abs(counts - model_pred)
        #stats 
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("<div class='stat-box'>", unsafe_allow_html=True)
            st.markdown("### Fit Stats")
            st.text("Avg error: " + "\n" + str(np.mean(np.abs(errors))))
            st.text("Max error: " + "\n" + str(np.max(np.abs(errors))))
            st.text("Estimated n: " + "\n" + str(n_est))
            st.text("Estimated p: " + "\n" + str(p_est))
            st.markdown("</div>", unsafe_allow_html=True)
        with col2:
            a = st.slider("Parameter n", min_value=1, max_value=100, value=int(n_est), step=1)
            b = st.slider("Parameter p", min_value=0.01, max_value=1.0, value=float(p_est), step=0.01)
        #manual fitting 
        pd = sp.stats.binom.pmf(x, a, b)
        ax.plot(x, pd, color='green', label='Manual')
        ax.legend()
        st.pyplot(fig)
    except NameError:
        st.error("No data provided. Enter comma-separated numbers or upload a CSV in the sidebar.")

if tab == "exponential":
    st.title("This is the exponential distribution")
    try:
        val = sp.stats.expon.fit(mdata_list)
        dist = sp.stats.expon(*val)
        x = np.linspace(mdata_list.min(), mdata_list.max(), 200)
        fit = dist.pdf(x)
        fig, ax = plt.subplots()
        ax.set_xlabel('Value')
        ax.set_ylabel('Probability Density')
        ax.plot(x, fit, label="Fitted", color='darkorange')
        ax.set_ylim(bottom=0, top=fit.max()*1.1)
        ax.hist(mdata_list, bins=30, density=True, label='Empirical', color='steelblue')
        #error calculator
        counts, bin_edges = np.histogram(mdata_list, bins=30, density=True)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        model_pred = dist.pdf(bin_centers)
        errors = abs(counts - model_pred)
        #stats 
        col1, col2 = st.columns(2)
        with col1:
            loc, scale = val
            st.markdown("<div class='stat-box'>", unsafe_allow_html=True)
            st.markdown("### Fit Stats")
            st.text("Avg error: " + "\n" + str(np.mean(np.abs(errors))))
            st.text("Max error: " + "\n" + str(np.max(np.abs(errors))))
            st.text("Fitting parameters (loc, scale): " + "\n" + str(loc) + "\n" + str(scale))
            st.markdown("</div>", unsafe_allow_html=True)
        with col2:
            a = st.slider("Parameter loc", min_value=float(mdata_list.min()), max_value=float(mdata_list.max()), value=float(val[0]), step=0.1)
            b = st.slider("Parameter scale", min_value=0.1, max_value=float(mdata_list.max()), value=float(val[1]), step=0.1)
        #manual fitting 
        pd = sp.stats.expon.pdf(x, a, b)
        ax.plot(x, pd, color='green', label='Manual')
        ax.legend()
        st.pyplot(fig)
    except NameError:
        st.error("No data provided. Enter comma-separated numbers or upload a CSV in the sidebar.")

if tab == "gamma":
    st.title("This is the gamma distribution")
    try:
        mdata_list = mdata_list[mdata_list > 0] 
        shape, loc, scale = sp.stats.gamma.fit(mdata_list, floc=0)
        dist = sp.stats.gamma(shape, loc=0, scale=scale)

        # Plot fitted curve
        x = np.linspace(mdata_list.min(), mdata_list.max(), 200)
        fit = dist.pdf(x)

        fig, ax = plt.subplots()
        ax.plot(x, fit, label='Fitted', color='darkorange')
        ax.set_ylim(bottom=0, top=fit.max()*1.1)
        ax.hist(mdata_list, bins=30, density=True, label='Empirical', color='steelblue')
        ax.set_xlabel('Value')
        ax.set_ylabel('Probability Density')

        # Error calculator
        counts, bin_edges = np.histogram(mdata_list, bins=30, density=True)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        model_pred = dist.pdf(bin_centers)
        errors = abs(counts - model_pred)

        # Stats + sliders
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("<div class='stat-box'>", unsafe_allow_html=True)
            st.markdown("### Fit Stats")
            st.text("Avg error: " + "\n" + str(np.mean(np.abs(errors))))
            st.text("Max error: " + "\n" + str(np.max(np.abs(errors))))
            st.text("Fitted (shape, scale): " + "\n" + str(shape) + "\n" + str(scale))
            st.markdown("</div>", unsafe_allow_html=True)

        with col2:
            a = st.slider("shape", 0.1, 10.0, float(shape), 0.1)
            c = st.slider("scale", 0.1, float(mdata_list.max()), float(scale), 0.1)

        # Manual fit line
        pd = sp.stats.gamma.pdf(x, a, loc=0, scale=c)
        ax.plot(x, pd, color='green', label='Manual')
        ax.legend()

        st.pyplot(fig)
    except NameError:
        st.error("No data provided. Enter comma-separated numbers or upload a CSV in the sidebar.")

if tab == "logistic":
    st.title("This is the logistic distribution")
    try:
        params = sp.stats.logistic.fit(mdata_list)
        fig, ax = plt.subplots()
        ax.hist(mdata_list, bins=30, density=True, alpha=0.8, label='Empirical', color='steelblue')
        x = np.linspace(mdata_list.min(), mdata_list.max(), 200)
        ax.plot(x, sp.stats.logistic.pdf(x, *params), color='darkorange', label='Fitted')
        ax.set_xlabel('Value')
        ax.set_ylabel('Probability Density')
        fit_pdf = sp.stats.logistic.pdf(x, *params)
        ax.set_ylim(bottom=0, top=fit_pdf.max()*1.1)
        #error calculator
        dist = sp.stats.logistic(*params)
        counts, bin_edges = np.histogram(mdata_list, bins=30, density=True)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        model_pred = dist.pdf(bin_centers)
        errors = abs(counts - model_pred)
        #stats 
        col1, col2 = st.columns(2)
        with col1:
            loc, scale = params
            st.markdown("<div class='stat-box'>", unsafe_allow_html=True)
            st.markdown("### Fit Stats")
            st.text("Avg error: " + "\n" + str(np.mean(np.abs(errors))))
            st.text("Max error: " + "\n" + str(np.max(np.abs(errors))))
            st.text("Fitting parameters (loc, scale): " + "\n" + str(loc) + "\n" + str(scale))
            st.markdown("</div>", unsafe_allow_html=True)
        with col2:
            a = st.slider("Parameter loc", min_value=float(mdata_list.min()), max_value=float(mdata_list.max()), value=float(params[0]), step=0.1)
            b = st.slider("Parameter scale", min_value=0.1, max_value=float(mdata_list.max()), value=float(params[1]), step=0.1)
        #manual fitting 
        pd = sp.stats.logistic.pdf(x, a, b)
        ax.plot(x, pd, color='green', label='Manual')
        ax.legend()
        st.pyplot(fig)
    except NameError:
        st.error("No data provided. Enter comma-separated numbers or upload a CSV in the sidebar.")

if tab == "lognormal":
    st.title("This is the lognormal distribution")
    try:
        mdata_list = mdata_list[mdata_list > 0]
        shape, loc, scale = sp.stats.lognorm.fit(mdata_list, floc=0)

        x = np.linspace(mdata_list.min(), mdata_list.max(), 400)
        fit = sp.stats.lognorm.pdf(x, shape, loc=0, scale=scale)
        params = (shape, loc, scale)
        fig, ax = plt.subplots()
        ax.plot(x, fit, label="Fitted", color='darkorange')
        ax.set_ylim(bottom=0, top=fit.max()*1.1)
        ax.hist(mdata_list, bins=30, density=True, label='Empirical', color='steelblue')
        ax.set_xlabel('Value')
        ax.set_ylabel('Probability Density')
        
        # ERROR CALCULATOR
        counts, bin_edges = np.histogram(mdata_list, bins=30, density=True)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        model_pred = sp.stats.lognorm.pdf(bin_centers, shape, loc=0, scale=scale)
        errors = np.abs(counts - model_pred)

        col1, col2 = st.columns(2)
        with col1:
            shape, loc, scale = params
            st.markdown("<div class='stat-box'>", unsafe_allow_html=True)
            st.markdown("### Fit Stats")
            st.text("Avg error: " + "\n" + str(np.mean(np.abs(errors))))
            st.text("Max error: " + "\n" + str(np.max(np.abs(errors))))
            st.text("Fitting parameters (shape, loc, scale): " + "\n" + str(shape) + "\n" + str(loc) + "\n" + str(scale))
            st.markdown("</div>", unsafe_allow_html=True)
        with col2:
            a = st.slider("shape", 0.01, 5.0, float(shape), 0.01)
            c = st.slider("scale", 0.01, float(scale * 3), float(scale), 0.01)

        # manual curve
        pd = sp.stats.lognorm.pdf(x, a, loc=0, scale=c)
        ax.plot(x, pd, "green", label="Manual")
        ax.legend()

        st.pyplot(fig)

    except NameError:
        st.error("No data provided. Enter comma-separated numbers or upload a CSV in the sidebar.")

if tab == "normal":
    st.title("This is the normal distribution")
    try:
        val = sp.stats.norm.fit(mdata_list)
        dist = sp.stats.norm(*val)
        x = np.linspace(mdata_list.min(), mdata_list.max(), 200)
        fit = dist.pdf(x)
        fig, ax = plt.subplots()
        ax.set_xlabel('Value')
        ax.set_ylabel('Probability Density')
        ax.plot(x, fit, label='Fitted', color='darkorange')
        ax.set_ylim(bottom=0, top=fit.max()*1.1)
        ax.hist(mdata_list, bins=30, density=True, label='Empirical', color='steelblue')
        #error calculator
        dist = sp.stats.norm(*val)
        counts, bin_edges = np.histogram(mdata_list, bins=30, density=True)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        model_pred = dist.pdf(bin_centers)
        errors = abs(counts - model_pred)
        #stats 
        col1, col2 = st.columns(2)
        with col1:
            mean, std = val
            st.markdown("<div class='stat-box'>", unsafe_allow_html=True)
            st.markdown("### Fit Stats")
            st.text("Avg error: " + "\n" + str(np.mean(np.abs(errors))))
            st.text("Max error: " + "\n" + str(np.max(np.abs(errors))))
            st.text("Fitting parameters (mean, std): " + "\n" + str(mean) + "\n" + str(std))
            st.markdown("</div>", unsafe_allow_html=True)
        with col2:
            a = st.slider("Parameter mean", min_value=float(mdata_list.min()), max_value=float(mdata_list.max()), value=float(val[0]), step=0.1)
            b = st.slider("Parameter std", min_value=0.1, max_value=float(mdata_list.max()), value=float(val[1]), step=0.1)
        #manual fitting 
        pd = sp.stats.norm.pdf(x, a, b)
        ax.plot(x, pd, color='green', label='Manual')
        ax.legend()
        st.pyplot(fig)
    except NameError:
        st.error("No data provided. Enter comma-separated numbers or upload a CSV in the sidebar.")

if tab == "pareto":
    st.title("This is the pareto distribution")
    try:
        mdata_list = mdata_list[mdata_list > 1]
        val = sp.stats.pareto.fit(mdata_list, floc = 0)
        shape_fit, loc_fit, scale_fit = val
        dist = sp.stats.pareto(*val)
        x = np.linspace(loc_fit, mdata_list.max(), 200)
        fit = dist.pdf(x)
        fig, ax = plt.subplots()
        ax.hist(mdata_list, bins=30, density=True, alpha=0.8, label='Empirical', color='steelblue')
        ax.plot(x, fit, label="Fitted Pareto", color='darkorange')
        ax.set_ylim(bottom=0, top=fit.max()*1.1)
        ax.set_xlabel('Value')
        ax.set_ylabel('Probability Density')
        # Error calculation
        counts, bin_edges = np.histogram(mdata_list, bins=30, density=True)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        model_pred = dist.pdf(bin_centers)
        errors = abs(counts - model_pred)
        # Streamlit display
        col1, col2 = st.columns(2)
        with col1:
            shape, loc, scale = val
            st.markdown("<div class='stat-box'>", unsafe_allow_html=True)
            st.markdown("### Fit Stats")
            st.text("Avg error: " + "\n" + str(np.mean(np.abs(errors))))
            st.text("Max error: " + "\n" + str(np.max(np.abs(errors))))
            st.text("Fitted parameters (shape, loc, scale): " + "\n" + str(shape) + "\n" + str(loc) + "\n" + str(scale))
            st.markdown("</div>", unsafe_allow_html=True)
        with col2:
            a_min = max(0.01, shape_fit * 0.5)
            a_max = shape_fit * 2
            a = st.slider("Shape (a)", a_min, a_max, float(shape_fit), 0.01)

            b_min = max(0.01, scale_fit * 0.5)
            b_max = scale_fit * 2
            b = st.slider("Scale (b)", b_min, b_max, float(scale_fit), 0.01)
        # Manual curve
        manual_pdf = sp.stats.pareto.pdf(x, a, loc=loc_fit, scale=b)
        ax.plot(x, manual_pdf, color='green', label="Manual Curve")
        ax.legend()
        st.pyplot(fig)
    except NameError:
        st.error("No data provided. Enter comma-separated numbers or upload a CSV in the sidebar.")

if tab == "poisson":
    st.title("This is the poisson distribution")
    try:
        mdata_int = np.round(mdata_list).astype(int)
        lam = mdata_int.mean()
        x = np.arange(0, int(mdata_int.max()) + 1)
        pmf = sp.stats.poisson.pmf(x, mu=lam)

        # Empirical pmf (probability mass) computed via histogram over integer bins
        bins = np.arange(0, int(mdata_int.max()) + 2)
        counts, edges = np.histogram(mdata_int, bins=bins, density=True)

        fig, ax = plt.subplots()
        ax.bar(x, counts, alpha=0.8, label='Empirical', color='steelblue')
        ax.plot(x, pmf, label='Fitted', color='darkorange')
        ax.set_ylim(bottom=0, top=pmf.max()*1.1)
        ax.set_xlabel('Value')
        ax.set_ylabel('Probability Density')
        ax.legend()
        #error calculator
        dist = sp.stats.poisson(lam)
        bins = np.arange(0, int(mdata_int.max()) + 2)
        counts, bin_edges = np.histogram(mdata_int, bins=bins, density=True)
        model_pred = dist.pmf(bins[:-1])
        errors = abs(counts - model_pred)
        #stats 
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("<div class='stat-box'>", unsafe_allow_html=True)
            st.markdown("### Fit Stats")
            st.text("Avg error: " + "\n" + str(np.mean(np.abs(errors))))
            st.text("Max error: " + "\n" + str(np.max(np.abs(errors))))
            st.text("Estimated λ: " + "\n" + str(lam))
            st.markdown("</div>", unsafe_allow_html=True)
        with col2:
            a = st.slider("Parameter λ", min_value=0.1, max_value=float(mdata_int.max()), value=float(lam), step=0.1)
        #manual fitting 
        pd = sp.stats.poisson.pmf(x, a)
        ax.plot(x, pd, color='green', label='Manual')
        ax.legend()
        st.pyplot(fig)
    
    except NameError:
        st.error("No data provided. Enter comma-separated numbers or upload a CSV in the sidebar.")

if tab == "power":
    st.title("This is the power distribution")
    try:
        val = sp.stats.powerlaw.fit(mdata_list)
        dist = sp.stats.powerlaw(*val)
        x = np.linspace(mdata_list.min(), mdata_list.max(), 200)
        fit = dist.pdf(x)
        fig, ax = plt.subplots()
        ax.plot(x, fit, label='Fitted', color='darkorange')
        ax.set_ylim(bottom=0, top=fit.max()*1.1)
        ax.hist(mdata_list, bins=30, density=True, label='Empirical', color='steelblue')
        ax.set_xlabel('Value')
        ax.set_ylabel('Probability Density')
        #error calculator
        dist = sp.stats.powerlaw(*val)
        counts, bin_edges = np.histogram(mdata_list, bins=30, density=True)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        model_pred = dist.pdf(bin_centers)
        errors = abs(counts - model_pred)
        #stats 
        col1, col2 = st.columns(2)
        with col1:
            shape, loc, scale = val
            st.markdown("<div class='stat-box'>", unsafe_allow_html=True)
            st.markdown("### Fit Stats")
            st.text("Avg error: " + "\n" + str(np.mean(np.abs(errors))))
            st.text("Max error: " + "\n" + str(np.max(np.abs(errors))))
            st.text("Fitting parameters (shape, loc, scale): " + "\n" + str(shape) + "\n" + str(loc) + "\n" + str(scale))
            st.markdown("</div>", unsafe_allow_html=True)
        with col2:
            a = st.slider("Parameter shape", min_value=0.1, max_value=10.0, value=float(val[0]), step=0.1)
            c = st.slider("Parameter scale", min_value=0.1, max_value=float(mdata_list.max()), value=float(val[2]), step=0.1)     
        b = float(mdata_list.min())
        #manual fitting 
        pd = sp.stats.powerlaw.pdf(x, a, b, c)
        ax.plot(x, pd, color='green', label='Manual')
        ax.legend()
        st.pyplot(fig)
    
    except NameError:
        st.error("No data provided. Enter comma-separated numbers or upload a CSV in the sidebar.")

