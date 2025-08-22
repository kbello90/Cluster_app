# app.py — Stock Clustering (K-Means & Hierarchical) with Analyst + Customer views
# Run: streamlit run app.py
import io
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from scipy.spatial.distance import cdist

# ---------------------------- Page config ----------------------------
st.set_page_config(page_title="Stock Clustering – K-Means & Hierarchical",
                   layout="wide", initial_sidebar_state="expanded")
sns.set_context("notebook")

RS = 42  # global random state

# ---------------------------- Helpers ----------------------------
NUMERIC_DEFAULTS = [
    "Current Price", "Price Change", "Volatility", "ROE", "Cash Ratio",
    "Net Cash Flow", "Net Income", "Earnings Per Share",
    "Estimated Shares Outstanding", "P/E Ratio", "P/B Ratio"
]
TICKER_GUESS = ["Ticker Symbol", "Ticker", "Symbol", "Security", "Name"]
SECTOR_GUESS = ["GICS Sector", "Sector", "Industry"]

def pick_first_existing(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def fit_agglomerative(X, n_clusters, linkage="average"):
    """Sklearn-compatible Agglomerative across versions."""
    try:
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage, metric="euclidean")
    except TypeError:
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage, affinity="euclidean")
    labels = model.fit_predict(X)
    return model, labels

def silhouette_sweep(X, algo="kmeans", linkage="average", k_range=range(2, 15)):
    scores = []
    for k in k_range:
        if algo == "kmeans":
            labels = KMeans(n_clusters=k, n_init=25, random_state=RS, algorithm="lloyd").fit_predict(X)
        else:
            labels = fit_agglomerative(X, n_clusters=k, linkage=linkage)[1]
        scores.append(silhouette_score(X, labels))
    return pd.DataFrame({"k": list(k_range), "silhouette": scores})

def best_k_by_silhouette(X, algo="kmeans", linkage="average", k_range=range(2, 15)):
    sweep = silhouette_sweep(X, algo=algo, linkage=linkage, k_range=k_range)
    best_idx = sweep["silhouette"].idxmax()
    return int(sweep.loc[best_idx, "k"]), float(sweep.loc[best_idx, "silhouette"]), sweep

def zscore(df):
    m = df.mean(numeric_only=True)
    s = df.std(numeric_only=True, ddof=0).replace(0, 1.0)
    return (df - m) / s

def _mean_of_existing(z, cols):
    cols = [c for c in cols if c in z.columns]
    if not cols:
        return pd.Series(0.0, index=z.index, dtype=float)
    return z[cols].mean(axis=1)

def make_trait_scores(z):
    # Intuitive scores (higher is "better") except Risk (higher = riskier)
    liquidity     = z["Cash Ratio"] if "Cash Ratio" in z.columns else pd.Series(0.0, index=z.index)
    profitability = _mean_of_existing(z, ["Net Income", "Earnings Per Share", "ROE"])
    risk          = z["Volatility"] if "Volatility" in z.columns else pd.Series(0.0, index=z.index)
    valuation     = -_mean_of_existing(z, ["P/E Ratio", "P/B Ratio"])  # higher = cheaper
    return pd.DataFrame({
        "Liquidity": liquidity,
        "Profitability": profitability,
        "Risk": risk,
        "Valuation": valuation
    })

def name_cluster(row):
    p, r, v, l = row["Profitability"], row["Risk"], row["Valuation"], row["Liquidity"]
    if (p > 0.3) and (r < 0.0) and (v >= 0.0): return "Stable Performers"
    if (p < -0.2) and (r > 0.2):               return "Speculative Growth"
    if (p < -0.4) and (r > 0.4):               return "Distressed Outliers"
    if (p > 0.3) and (v > 0.1):                return "Profitable Giants"
    if v > 0.1:                                 return "Value Tilt"
    if r > 0.2:                                 return "High Beta"
    return "Core Blend"

def centroid_distances(X_scaled, km_model):
    d = cdist(X_scaled, km_model.cluster_centers_, metric="euclidean")
    own = d[np.arange(len(d)), km_model.labels_]
    d_sorted = np.sort(d, axis=1)
    second = d_sorted[:, 1] if d_sorted.shape[1] > 1 else own
    return own, second, d

def representative_tickers(df_with_labels, d_matrix, label_col, ticker_col, k, topn=5):
    reps = {}
    for cid in range(k):
        mask = (df_with_labels[label_col] == cid).values
        if not mask.any():
            reps[cid] = []
            continue
        d_local = d_matrix[mask, cid]
        tmp = df_with_labels.loc[mask, [ticker_col]].copy()
        tmp["__d"] = d_local
        reps[cid] = list(tmp.sort_values("__d").head(topn)[ticker_col])
    return reps

def format_pct(x): return f"{x:.0%}"

# ---------------------------- Sidebar: Data ----------------------------
st.sidebar.header("Data & Prep")
uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])
use_sample = st.sidebar.checkbox("Use sample (if no upload)", value=(uploaded is None))

if uploaded is not None:
    df_raw = pd.read_csv(uploaded)
elif use_sample:
    # simple synthetic set if no file supplied (replace with your stock_data.csv if desired)
    rng = np.random.default_rng(RS)
    n = 340
    df_raw = pd.DataFrame({
        "Ticker Symbol": [f"T{str(i).zfill(3)}" for i in range(n)],
        "GICS Sector": rng.choice(
            ["Financials","Industrials","Health Care","Information Technology","Utilities","Energy","Materials","Real Estate"], n
        ),
        "Current Price": rng.lognormal(3.8, 0.6, n),
        "Price Change": rng.normal(0, 12, n),
        "Volatility": rng.uniform(0.8, 4.2, n),
        "ROE": rng.normal(20, 30, n),
        "Cash Ratio": rng.lognormal(3.5, 0.8, n),
        "Net Cash Flow": rng.normal(0, 5e9, n),
        "Net Income": rng.normal(8e8, 2e9, n),
        "Earnings Per Share": rng.normal(2.5, 10, n),
        "Estimated Shares Outstanding": rng.lognormal(20, 0.6, n),
        "P/E Ratio": np.abs(rng.normal(22, 25, n)),
        "P/B Ratio": rng.normal(1.6, 8, n)
    })
else:
    st.stop()

st.sidebar.success(f"Rows in file: {len(df_raw)}")

ticker_col = st.sidebar.selectbox(
    "Ticker column", [pick_first_existing(df_raw, TICKER_GUESS)] + list(df_raw.columns), index=0
)
sector_opt = st.sidebar.selectbox(
    "Sector column (optional)", [pick_first_existing(df_raw, SECTOR_GUESS)] + ["(none)"] + list(df_raw.columns), index=0
)
sector_col = None if sector_opt == "(none)" else sector_opt

numeric_candidates = [c for c in NUMERIC_DEFAULTS if c in df_raw.columns]
numeric_cols = st.sidebar.multiselect(
    "Numeric columns to cluster", options=list(df_raw.columns),
    default=(numeric_candidates if len(numeric_candidates) >= 2 else df_raw.select_dtypes(include=[np.number]).columns.tolist())
)

if len(numeric_cols) < 2:
    st.warning("Pick at least two numeric columns to proceed.")
    st.stop()

# Drop NA rows only on selected numeric columns to keep alignment
df = df_raw.dropna(subset=numeric_cols).copy()
subset = df[numeric_cols].copy()
scaler = StandardScaler().fit(subset)
X_scaled = scaler.transform(subset)
X_df_scaled = pd.DataFrame(X_scaled, columns=numeric_cols, index=df.index)

st.title("Stock Clustering – K-Means & Hierarchical")
st.caption(f"Rows used: **{len(df)}**  |  Features: **{len(numeric_cols)}**")

tabs = st.tabs([
    "Modeling (Analyst)", "Elbow & Silhouette", "PCA", "Profiles & Boxplots",
    "KMeans vs HC", "Insights", "Company Explorer", "Export"
])

# ---------------------------- Session state init ----------------------------
for key in ["km_model", "km_labels", "k_km", "hc_labels", "k_hc", "linkage"]:
    if key not in st.session_state:
        st.session_state[key] = None

# ---------------------------- 1) Modeling (Analyst) ----------------------------
with tabs[0]:
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("K-Means")
        use_best_km = st.checkbox("Use best silhouette k (K-Means)", value=True, key="use_best_km")
        k_km_slider = st.slider("k (K-Means)", 2, 15, 4, key="km_k_slider")
        if st.button("Fit K-Means", key="btn_fit_km"):
            if use_best_km:
                best_k, best_s, _ = best_k_by_silhouette(X_scaled, algo="kmeans")
                k = best_k
            else:
                k = k_km_slider
            km = KMeans(n_clusters=k, n_init=25, random_state=RS, algorithm="lloyd").fit(X_scaled)
            st.session_state.km_model = km
            st.session_state.km_labels = km.labels_
            st.session_state.k_km = k
            st.success(f"K-Means fitted (k={k}, silhouette={silhouette_score(X_scaled, km.labels_):.3f}).")

    with c2:
        st.subheader("Hierarchical (Agglomerative)")
        linkage = st.selectbox("Linkage", ["average", "complete", "single", "ward"], index=0, key="hc_linkage")
        use_best_hc = st.checkbox("Use best silhouette k (HC)", value=False, key="use_best_hc")
        k_hc_slider = st.slider("k (HC)", 2, 15, 4, key="hc_k_slider")
        if st.button("Fit Hierarchical", key="btn_fit_hc"):
            if use_best_hc:
                best_k, best_s, _ = best_k_by_silhouette(X_scaled, algo="hc", linkage=linkage)
                k = best_k
            else:
                k = k_hc_slider
            hc_model, hc_labels = fit_agglomerative(X_scaled, n_clusters=k, linkage=linkage)
            st.session_state.hc_labels = hc_labels
            st.session_state.k_hc = k
            st.session_state.linkage = linkage
            st.success(f"Hierarchical fitted (k={k}, linkage={linkage}, silhouette={silhouette_score(X_scaled, hc_labels):.3f}).")

# ---------------------------- 2) Elbow & Silhouette ----------------------------
with tabs[1]:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Silhouette vs k (K-Means)")
        sweep_km = silhouette_sweep(X_scaled, algo="kmeans")
        fig, ax = plt.subplots(figsize=(6,3))
        ax.plot(sweep_km["k"], sweep_km["silhouette"], marker="o")
        ax.set_xlabel("k"); ax.set_ylabel("silhouette"); ax.grid(alpha=.3)
        st.pyplot(fig, clear_figure=True)
    with c2:
        st.subheader("Silhouette vs k (Hierarchical)")
        link = st.session_state.linkage or "average"
        sweep_hc = silhouette_sweep(X_scaled, algo="hc", linkage=link)
        fig2, ax2 = plt.subplots(figsize=(6,3))
        ax2.plot(sweep_hc["k"], sweep_hc["silhouette"], color="tab:orange", marker="o")
        ax2.set_xlabel("k"); ax2.set_ylabel("silhouette"); ax2.set_title(f"Linkage: {link}"); ax2.grid(alpha=.3)
        st.pyplot(fig2, clear_figure=True)

# ---------------------------- 3) PCA ----------------------------
with tabs[2]:
    st.subheader("PCA (2D projection)")
    pca2 = PCA(n_components=2).fit(X_scaled)
    pcs = pca2.transform(X_scaled)
    exp = pca2.explained_variance_ratio_.sum()

    c1, c2 = st.columns(2)
    with c1:
        st.caption("Colored by K-Means")
        if st.session_state.km_labels is None:
            st.info("Fit K-Means first.")
        else:
            fig, ax = plt.subplots(figsize=(6,5))
            for k in np.unique(st.session_state.km_labels):
                m = st.session_state.km_labels == k
                ax.scatter(pcs[m, 0], pcs[m, 1], s=20, alpha=.7, label=f"KM{k}")
            ax.legend(frameon=False, markerscale=1.6)
            ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
            ax.set_title(f"Explained variance (PC1+PC2) ≈ {exp:.1%}")
            st.pyplot(fig, clear_figure=True)

    with c2:
        st.caption("Colored by Hierarchical")
        if st.session_state.hc_labels is None:
            st.info("Fit Hierarchical first.")
        else:
            fig, ax = plt.subplots(figsize=(6,5))
            for k in np.unique(st.session_state.hc_labels):
                m = st.session_state.hc_labels == k
                ax.scatter(pcs[m, 0], pcs[m, 1], s=20, alpha=.7, label=f"HC{k}")
            ax.legend(frameon=False, markerscale=1.6)
            ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
            ax.set_title(f"Explained variance (PC1+PC2) ≈ {exp:.1%}")
            st.pyplot(fig, clear_figure=True)

# ---------------------------- 4) Profiles & Boxplots ----------------------------
with tabs[3]:
    st.subheader("Cluster profiles (K-Means)")
    if st.session_state.km_labels is None:
        st.info("Fit K-Means first.")
    else:
        df1 = df.copy()
        df1["KM_segments"] = st.session_state.km_labels
        prof = df1.groupby("KM_segments")[numeric_cols].mean(numeric_only=True)
        st.dataframe(prof.style.highlight_max(axis=0, color="lightgreen"), use_container_width=True)

        st.markdown("#### Boxplots by cluster (select features)")
        to_plot = st.multiselect("Features", numeric_cols, default=numeric_cols[:min(8,len(numeric_cols))])
        tmp = df1[to_plot + ["KM_segments"]].melt(id_vars="KM_segments", var_name="feature", value_name="value")
        g = sns.FacetGrid(tmp, col="feature", col_wrap=4, sharex=False, sharey=False, height=2.3)
        g.map_dataframe(sns.boxplot, x="KM_segments", y="value")
        for ax in g.axes.flat: ax.set_xlabel(""); ax.set_ylabel("")
        st.pyplot(g.fig, clear_figure=True)

# ---------------------------- 5) KMeans vs HC ----------------------------
with tabs[4]:
    st.subheader("Cross-mapping (HC rows × KM cols)")
    if (st.session_state.km_labels is None) or (st.session_state.hc_labels is None):
        st.info("Fit both K-Means and Hierarchical to compare.")
    else:
        df2 = df.copy()
        df2["KM_segments"] = st.session_state.km_labels
        df2["HC_segments"] = st.session_state.hc_labels
        ct = pd.crosstab(df2["HC_segments"], df2["KM_segments"])
        st.dataframe(ct, use_container_width=True)
        fig, ax = plt.subplots(figsize=(6,4))
        sns.heatmap(ct, annot=True, fmt="d", cmap="YlGnBu", ax=ax)
        ax.set_xlabel("K-Means segments"); ax.set_ylabel("HC segments")
        st.pyplot(fig, clear_figure=True)

# ======== Customer-facing artifacts ========
# Build from K-Means (primary segmentation). Guard if missing.
if st.session_state.km_labels is not None:
    df_c = df.copy()
    df_c["KM_segments"] = st.session_state.km_labels

    # Scores
    z = zscore(df[numeric_cols]).fillna(0.0)
    scores = make_trait_scores(z)
    scores.index = df.index

    # Distances to centroids (for reps & migration)
    km_model = st.session_state.km_model
    own_d, second_d, dmat = centroid_distances(X_scaled, km_model)
    df_c["__dist"] = own_d
    df_c["__gap"] = second_d - own_d

    # Cluster names & reps
    cluster_scores = scores.groupby(df_c["KM_segments"]).mean()
    cluster_scores["Name"] = cluster_scores.apply(name_cluster, axis=1)
    k_current = int(st.session_state.k_km or len(np.unique(st.session_state.km_labels)))

    # Ticker fallback
    tick = ticker_col or (df.index.name or "Index")
    if tick not in df_c.columns:
        df_c[tick] = df_c.index

    reps = representative_tickers(df_c, dmat, "KM_segments", tick, k_current, topn=5)

# ---------------------------- 6) Insights (Customer) ----------------------------
with tabs[5]:
    st.subheader("Cluster Insights (K-Means)")
    if st.session_state.km_labels is None:
        st.info("Fit K-Means first.")
    else:
        counts = df_c["KM_segments"].value_counts().sort_index()
        ncols = min(4, max(1, len(counts)))
        cols = st.columns(ncols)
        # Cards
        for idx, cid in enumerate(counts.index):
            col = cols[idx % ncols]
            with col:
                st.markdown(f"**KM{cid} — {cluster_scores.loc[cid,'Name']}**  \nCount: {int(counts[cid])}")
                bars = cluster_scores.loc[cid, ["Liquidity","Profitability","Risk","Valuation"]]
                fig, ax = plt.subplots(figsize=(3.5,2.0))
                bars.plot(kind="barh", ax=ax, color=["#5bc0de","#5cb85c","#f0ad4e","#8a6d3b"])
                ax.set_xlim(-1.5, 1.5); ax.axvline(0, color="#aaa", lw=1)
                ax.set_yticklabels(ax.get_yticklabels(), fontsize=8)
                plt.tight_layout()
                st.pyplot(fig, clear_figure=True)
                st.caption("Representative tickers:")
                st.write(", ".join(map(str, reps.get(cid, []))) or "—")

        st.markdown("---")
        # Auto narrative
        bullets = []
        for cid in counts.index:
            share = counts[cid] / len(df_c)
            bullets.append(
                f"- **KM{cid} – {cluster_scores.loc[cid,'Name']}**: {format_pct(share)} of universe "
                f"(Valuation={cluster_scores.loc[cid,'Valuation']:.2f}, Risk={cluster_scores.loc[cid,'Risk']:.2f})."
            )
        st.markdown("**Auto-summary**")
        st.markdown("\n".join(bullets))

        # Sector heatmap (optional)
        if sector_col and sector_col in df_c.columns:
            st.markdown("#### Sector distribution by cluster")
            heat = pd.crosstab(df_c["KM_segments"], df_c[sector_col])
            fig, ax = plt.subplots(figsize=(min(12, 1+0.5*heat.shape[1]), 3.6))
            sns.heatmap(heat, annot=True, fmt="d", cmap="YlGnBu", ax=ax)
            ax.set_xlabel(sector_col); ax.set_ylabel("KM cluster")
            st.pyplot(fig, clear_figure=True)
        else:
            st.info("No sector column selected, skipping sector heatmap.")

# ---------------------------- 7) Company Explorer (Customer) ----------------------------
with tabs[6]:
    st.subheader("Company Explorer")
    if st.session_state.km_labels is None:
        st.info("Fit K-Means first.")
    else:
        left, right = st.columns([1.2, 1.8])

        with left:
            ticker_sel = st.selectbox("Pick a ticker", sorted(df_c[tick].astype(str)))
            row = df_c[df_c[tick].astype(str) == str(ticker_sel)].iloc[0]
            cid = int(row["KM_segments"])
            cname = cluster_scores.loc[cid, "Name"]
            st.markdown(f"**Cluster:** KM{cid} — {cname}")
            st.caption(f"Distance to centroid: {row['__dist']:.3f}  |  Migration gap: {row['__gap']:.3f}")

            # Feature z-scores for this item
            zrow = z.loc[row.name]
            zplot = zrow.sort_values(ascending=False)
            fig, ax = plt.subplots(figsize=(4.2, 3.2))
            zplot.plot(kind="barh", ax=ax, color="#6aa")
            ax.axvline(0, color="#888", lw=1)
            ax.set_title("Feature z-scores vs universe")
            plt.tight_layout()
            st.pyplot(fig, clear_figure=True)

            # Trait mini-card
            trow = make_trait_scores(z.loc[[row.name]]).iloc[0]
            st.markdown("**Trait scores** (higher=better; Risk: higher=riskier)")
            st.dataframe(pd.DataFrame(trow).T, use_container_width=True)

            # Nearest neighbors in same cluster
            st.markdown("**Nearest neighbors (same cluster)**")
            same = df_c[df_c["KM_segments"] == cid].copy()
            neigh = same.nsmallest(10, "__dist")[[tick, "__dist"]]
            st.dataframe(neigh.rename(columns={tick: "Ticker", "__dist": "Dist"}),
                         use_container_width=True, height=260)

        with right:
            # PCA scatter highlighting the selection
            st.caption("PCA (2D), colored by K-Means (selected ticker highlighted)")
            pc2 = PCA(n_components=2).fit(X_scaled)
            pc = pc2.transform(X_scaled)
            plot = pd.DataFrame(pc, columns=["PC1", "PC2"], index=df_c.index)
            plot["KM"] = df_c["KM_segments"]
            fig, ax = plt.subplots(figsize=(6.5, 5))
            for k in sorted(plot["KM"].unique()):
                d = plot[plot["KM"] == k]
                ax.scatter(d.PC1, d.PC2, s=18, alpha=.65, label=f"KM{k}")
            sel_xy = plot.loc[row.name, ["PC1", "PC2"]]
            ax.scatter([sel_xy.PC1], [sel_xy.PC2], s=140, c="yellow", edgecolors="black", marker="*", zorder=5,
                       label=str(ticker_sel))
            ax.legend(frameon=False, markerscale=1.6)
            st.pyplot(fig, clear_figure=True)

            # Simple what-if (adjust two features in raw units)
            st.markdown("**What-if** (tweak two features to see potential cluster migration)")
            f1 = st.selectbox("Feature 1", numeric_cols, index=0, key="what_if_f1")
            f2 = st.selectbox("Feature 2", numeric_cols, index=1, key="what_if_f2")
            v1 = st.slider(f"{f1} delta (raw units)", -subset[f1].std()*2, subset[f1].std()*2, 0.0, step=float(subset[f1].std()/20) if subset[f1].std() else 0.1, key="what_if_v1")
            v2 = st.slider(f"{f2} delta (raw units)", -subset[f2].std()*2, subset[f2].std()*2, 0.0, step=float(subset[f2].std()/20) if subset[f2].std() else 0.1, key="what_if_v2")

            x0 = subset.loc[row.name, :].copy()
            x0[f1] += v1; x0[f2] += v2
            x_scaled = scaler.transform([x0.values])
            new_label = st.session_state.km_model.predict(x_scaled)[0]
            st.info(f"If you change {f1} by {v1:+.2f} and {f2} by {v2:+.2f}, this stock would be in **KM{int(new_label)} ({cluster_scores.loc[int(new_label),'Name']})**.")

# ---------------------------- 8) Export ----------------------------
with tabs[7]:
    st.subheader("Export labeled data")
    if st.session_state.km_labels is None:
        st.info("Fit K-Means first to create labeled data.")
    else:
        out = df.copy()
        out["KM_segments"] = st.session_state.km_labels
        if st.session_state.hc_labels is not None:
            out["HC_segments"] = st.session_state.hc_labels
        # attach trait scores
        out = out.join(make_trait_scores(z), how="left")
        st.dataframe(out.head(), use_container_width=True)
        buf = io.BytesIO()
        out.to_csv(buf, index=False)
        st.download_button("⬇️ Download CSV", data=buf.getvalue(),
                           file_name="clustered_stocks.csv", mime="text/csv")
