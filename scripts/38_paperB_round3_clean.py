"""Paper B Round 3 clean estimation (2026-12-16):
1. Audits TermInMonths post-origination overwrite across LoanStatus and mod12.
2. Removes contaminated post-origination maturity (term_b / term_months) and product proxies
   from ALL primary regressions (Tables 3-6) and prediction models (Table 2, Appendix Tables A1-A3).
3. Adds narrow-bandwidth ($35k-$65k) DiD to Table 4 Panel A, PPML (Poisson FE) overall and
   size-interaction models to Table 6, and histogram data for Figure 1.

Uses scipy.sparse-accelerated alternating projections for fast exact multi-way FE estimation.
Usage: python scripts/38_paperB_round3_clean.py
"""
import sys
import os
import json
import time
import warnings
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import sparse
from sklearn.metrics import roc_auc_score
from _common import SBA_DIR, load_7a

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
t0 = time.perf_counter()

COVID_YM = 2020 * 12 + 3
OUT = {}

# ------------------------------------------------------------------ 1. Load data
d = pd.read_parquet(os.path.join(SBA_DIR, "loans_with_cap.parquet"))
print(f"Loaded loans_with_cap.parquet: {len(d):,} rows (FY{int(d.approval_fy.min())}-{int(d.approval_fy.max())})")

EXTRA = [
    "LoanStatus", "ApprovalFY", "InitialInterestRate",
    "BankFDICNumber", "BankNCUANumber", "BankZip", "BankState",
    "BorrZip", "BorrState", "SoldSecMrktInd",
    "GrossChargeOffAmount", "GrossApproval",
]
raw = pd.concat(
    [load_7a(years=f, usecols=EXTRA, drop_cancelled=True)[0]
     for f in ["FY2000_FY2009", "FY2010_FY2019"]],
    ignore_index=True,
).loc[d.index]

chk_fy = float((pd.to_numeric(raw["ApprovalFY"], errors="coerce").values == d["approval_fy"].values).mean())
chk_rt = float(np.isclose(pd.to_numeric(raw["InitialInterestRate"], errors="coerce").values, d["rate"].values).mean())
print(f"Alignment check: FY={chk_fy*100:.2f}%, Rate={chk_rt*100:.2f}%")
assert chk_fy > 0.999 and chk_rt > 0.999

d["fdic"] = pd.to_numeric(raw["BankFDICNumber"], errors="coerce").values
d["ncua"] = raw["BankNCUANumber"].notna().values
d["bank_state"] = raw["BankState"].values
d["borr_state"] = raw["BorrState"].values
d["sold"] = (raw["SoldSecMrktInd"] == "Y").astype(int).values
d["gross_co"] = pd.to_numeric(raw["GrossChargeOffAmount"], errors="coerce").fillna(0).values
d["gross_appr"] = pd.to_numeric(raw["GrossApproval"], errors="coerce").values
z5 = lambda s: s.astype(str).str.extract(r"(\d{5})")[0]
d["bzip"] = z5(raw["BorrZip"]).values
d["lzip"] = z5(raw["BankZip"]).values

# FDIC year-end assets (cached to SBA_DIR for reproducibility and speed)
fdic_cache = os.path.join(SBA_DIR, "fdic_assets_2008_2018.parquet")
if os.path.exists(fdic_cache):
    fd = pd.read_parquet(fdic_cache)
else:
    parts = []
    for yy in range(2008, 2019):
        url = (
            f"https://banks.data.fdic.gov/api/financials?filters=REPDTE:{yy}1231"
            f"&fields=CERT,ASSET&limit=10000&format=json"
        )
        js = json.load(urllib.request.urlopen(url, timeout=120))
        parts.append(pd.DataFrame([r["data"] for r in js["data"]]).assign(year=yy + 1))
        time.sleep(0.3)
    fd = pd.concat(parts, ignore_index=True)[["CERT", "ASSET", "year"]].rename(
        columns={"CERT": "fdic", "ASSET": "asset"}
    )
    fd.to_parquet(fdic_cache, index=False)

d = d.merge(fd, left_on=["fdic", "approval_fy"], right_on=["fdic", "year"], how="left").set_axis(d.index)
assets_bn = d["asset"] / 1e6
d["lender_type"] = np.select(
    [
        d["fdic"].notna() & (assets_bn < 1),
        d["fdic"].notna() & (assets_bn >= 1) & (assets_bn < 50),
        d["fdic"].notna() & (assets_bn >= 50),
        d["ncua"],
    ],
    ["small bank (<$1bn)", "mid bank ($1-50bn)", "large bank (>=$50bn)", "credit union"],
    default="non-bank / unmatched",
)

# Borrower-lender distance
zc = pd.read_csv(os.path.join(SBA_DIR, "2020_Gaz_zcta_national.txt"), sep="\t", dtype={"GEOID": str})
zc.columns = [c.strip() for c in zc.columns]
zc = zc.set_index("GEOID")[["INTPTLAT", "INTPTLONG"]]
la1, lo1 = zc.reindex(d["bzip"]).values.T
la2, lo2 = zc.reindex(d["lzip"]).values.T
r_rad = np.pi / 180
a_hav = np.sin((la2 - la1) * r_rad / 2) ** 2 + np.cos(la1 * r_rad) * np.cos(la2 * r_rad) * np.sin((lo2 - lo1) * r_rad / 2) ** 2
d["km"] = 2 * 6371 * np.arcsin(np.sqrt(a_hav))
d["dist_grp"] = pd.cut(d["km"], [-1, 25, 100, 500, 1e5], labels=["<=25km", "25-100km", "100-500km", ">500km"]).astype(str)
d["out_state"] = (d["bank_state"] != d["borr_state"]).astype(int)

# ------------------------------------------------------------------ 2. Main sample construction
ex = d["processing"].astype(str).str.contains("Express|CAPLine|Community Advantage", case=False, na=False)
base = d[(~ex) & d["prime"].notna() & d["approval_fy"].between(2009, 2019)].copy()
OUT["fixed_rate_share_FY2009_2019"] = float(base["is_fixed_rate"].mean())

v = base[base["is_fixed_rate"] == 0].copy()

def build_horizon(df_in, h):
    ok = (df_in["status"] == "CHGOFF") | (df_in["status"] == "P I F") | (df_in["obs_m"] >= h * 12)
    s = df_in[ok].copy()
    s["y"] = ((s["status"] == "CHGOFF") & (s["t_m"] <= h * 12)).astype(int)
    s["pre_covid"] = (s["approval_ym"] + h * 12 <= COVID_YM).astype(int)
    amt = np.expm1(s["log_amount"])
    s["amt"] = amt
    s["band"] = np.select([amt <= 25_000, amt <= 50_000], ["le25k", "25-50k"], "gt50k")
    s["spread"] = s["rate"] - s["prime"]
    s["spread_bin"] = (np.round(s["spread"] * 4) / 4).clip(-1, 6).astype(str)
    s["term_b"] = pd.cut(s["term_months"], [0, 36, 60, 84, 120, 240, 1e4]).astype(str)
    s["lender_year"] = s["lender_id"].astype(str) + "_" + s["approval_fy"].astype(str)
    return s

m = build_horizon(v, 5)
print(f"5y main sample: {len(m):,} loans; 5y charge-off rate: {m.y.mean()*100:.2f}%")
assert len(m) == 193_733
OUT["sample_summary"] = {
    "n": int(len(m)),
    "n_lenders": int(m["lender_id"].nunique()),
    "default_rate_pct": float(m["y"].mean() * 100),
    "at_cap_share_pct": float(m["at_cap"].mean() * 100),
    "median_km": float(m["km"].median()),
    "km_computable_pct": float(m["km"].notna().mean() * 100),
    "out_of_state_pct": float(m["out_state"].mean() * 100),
    "median_chargeoff_months": float(m.loc[m["y"] == 1, "t_m"].median()),
}

# ------------------------------------------------------------------ 3. Table 1 (all 7 rows summing to 193,733)
print("\n=== TABLE 1 (FULL 7 ROWS) ===")
b_tab1 = pd.cut(
    m["dist_to_cap"],
    [-99, -0.01, 0.01, 0.26, 0.51, 1.01, 2.01, 99],
    labels=[
        "Above ceiling",
        "At ceiling (±0.01)",
        "Below by 0.01–0.25",
        "Below by 0.26–0.50",
        "Below by 0.51–1.00",
        "Below by 1.01–2.00",
        "Below by > 2.00",
    ],
)
t1 = m.groupby(b_tab1, observed=True).agg(n=("y", "size"), mean_rate=("rate", "mean"), dr=("y", "mean")).reset_index()
t1.columns = ["bucket", "n", "mean_rate_pct", "default_rate_pct"]
t1["default_rate_pct"] *= 100
t1["share_loans_pct"] = t1["n"] / len(m) * 100
OUT["table1"] = t1.to_dict("records")
assert int(t1["n"].sum()) == 193_733
print(t1.to_string(index=False))

# Loss shares (R6)
co = m["gross_co"].values * m["y"].values
gl = co * m["guarantee_share"].values
appr = m["gross_appr"].values
OUT["loss_shares"] = {
    "share_loans": float(m["at_cap"].mean()),
    "share_amount": float(appr[m["at_cap"].values == 1].sum() / appr.sum()),
    "share_defaults": float(m["y"].values[m["at_cap"].values == 1].sum() / m["y"].sum()),
    "share_chargeoff_dollars": float(co[m["at_cap"].values == 1].sum() / co.sum()),
    "share_guaranteed_loss": float(gl[m["at_cap"].values == 1].sum() / gl.sum()),
    "total_chargeoff_musd": float(co.sum() / 1e6),
    "total_guaranteed_loss_musd": float(gl.sum() / 1e6),
}

# ------------------------------------------------------------------ 4. TermInMonths Post-Origination Diagnostic
print("\n=== TERM DIAGNOSTIC ===")
m["mod12"] = (m["term_months"] % 12 != 0).astype(int)
m["lt84"] = (m["term_months"] < 84).astype(int)
st_diag = m.groupby("status").agg(
    n=("y", "size"),
    y5_pct=("y", lambda s: s.mean() * 100),
    lt84_pct=("lt84", lambda s: s.mean() * 100),
    mod12_pct=("mod12", lambda s: s.mean() * 100),
    med_term=("term_months", "median"),
).reset_index()
print(st_diag.to_string(index=False))

sub_lt84 = m[(m["term_months"] < 84) & (m["amt"] > 50_000)].copy()
sub_lt84["sp275"] = (np.abs(sub_lt84["spread"] - 2.75) < 0.01).astype(int)
sub_lt84["sp225"] = (np.abs(sub_lt84["spread"] - 2.25) < 0.01).astype(int)
sub_lt84["gt225"] = (sub_lt84["spread"] > 2.26).astype(int)
lt84_by_st = sub_lt84.groupby(["status", "mod12"]).agg(
    n=("y", "size"),
    sp275_pct=("sp275", lambda s: s.mean() * 100),
    sp225_pct=("sp225", lambda s: s.mean() * 100),
    gt225_pct=("gt225", lambda s: s.mean() * 100),
    y5_pct=("y", lambda s: s.mean() * 100),
).reset_index()
print(lt84_by_st.to_string(index=False))

# Trend FY2009 vs FY2019 in whole-year PIF < 84m (>$50k) vs all < 84m (>$50k)
pif_clean_lt84 = sub_lt84[(sub_lt84["status"] == "P I F") & (sub_lt84["mod12"] == 0)]
trend_all = sub_lt84.groupby("approval_fy").agg(n=("y", "size"), gt225_pct=("gt225", lambda s: s.mean() * 100), sp225_pct=("sp225", lambda s: s.mean() * 100))
trend_pif = pif_clean_lt84.groupby("approval_fy").agg(n=("y", "size"), gt225_pct=("gt225", lambda s: s.mean() * 100), sp225_pct=("sp225", lambda s: s.mean() * 100))

auc_term_only = float(roc_auc_score(m["y"], -m["term_months"]))
auc_mod12_only = float(roc_auc_score(m["y"], m["mod12"]))
print(f"Univariate AUC(-term_months) = {auc_term_only:.4f}; AUC(mod12!=0) = {auc_mod12_only:.4f}")

OUT["term_diagnostic"] = {
    "by_status": st_diag.to_dict("records"),
    "lt84_gt50k_by_status_mod12": lt84_by_st.to_dict("records"),
    "trend_all_lt84_gt50k_fy2009_2019": trend_all.loc[[2009, 2012, 2015, 2019]].reset_index().to_dict("records"),
    "trend_pif_whole_lt84_gt50k_fy2009_2019": trend_pif.loc[[2009, 2012, 2015, 2019]].reset_index().to_dict("records"),
    "auc_term_only": auc_term_only,
    "auc_mod12_only": auc_mod12_only,
}

# ------------------------------------------------------------------ 5. Fast Sparse Multi-Way FE LPM & PPML
NUM = ["log_amount", "guarantee_share", "jobs", "has_collateral", "is_franchise"]
FES = ("lender_year", "naics4", "state")

def demean_fast(M, groups, tol=1e-8, it=80):
    M = np.ascontiguousarray(M, dtype=np.float64)
    n = M.shape[0]
    mats = []
    for g_ in groups:
        c = pd.factorize(g_)[0]
        k = c.max() + 1
        cnt = np.bincount(c).astype(np.float64)
        P = sparse.csr_matrix((np.ones(n), (c, np.arange(n))), shape=(k, n))
        mats.append((P, cnt, c))
    for _ in range(it):
        for P, cnt, c in mats:
            mu = (P @ M) / cnt[:, None]
            M -= mu[c]
        r = np.abs((mats[0][0] @ M[:, :1]) / mats[0][1][:, None]).max()
        if r < tol:
            break
    return M

def demean_weighted_fast(M, w, groups, tol=1e-10, it=250):
    M = np.ascontiguousarray(M, dtype=np.float64)
    w = np.ascontiguousarray(w, dtype=np.float64)
    n = M.shape[0]
    mats = []
    for g_ in groups:
        c = pd.factorize(g_)[0]
        k = c.max() + 1
        P = sparse.csr_matrix((w, (c, np.arange(n))), shape=(k, n))
        wsum = np.maximum(np.asarray(P.sum(axis=1)).ravel(), 1e-15)
        mats.append((P, wsum, c))
    for _ in range(it):
        mx = 0.0
        for P, wsum, c in mats:
            mu = (P @ M) / wsum[:, None]
            M -= mu[c]
            mx = max(mx, float(np.abs(mu).max()))
        if mx < tol:
            break
    return M

def lpm(df_in, xvars, fes=FES, use_term=False):
    df = df_in.dropna(subset=xvars + NUM + ["y"]).copy()
    cats = ["business_type", "business_age"] + (["term_b"] if use_term else [])
    D = pd.get_dummies(df[cats].astype(str), drop_first=True).astype(float)
    Xall = np.column_stack([df[xvars].astype(float).values, df[NUM].astype(float).values, D.values])
    Y = df["y"].astype(float).values[:, None]
    if fes:
        groups = [df[f].astype(object).where(df[f].notna(), "NA").astype(str).values for f in fes]
        Z = demean_fast(np.column_stack([Y, Xall]), groups)
        Yd, Xd = Z[:, :1], Z[:, 1:]
    else:
        Yd, Xd = Y - Y.mean(), Xall - Xall.mean(0)
    keep = Xd.std(0) > 1e-10
    Xd = Xd[:, keep]
    XtX_inv = np.linalg.pinv(Xd.T @ Xd)
    b = XtX_inv @ Xd.T @ Yd
    u = (Yd - Xd @ b)[:, 0]
    cl = pd.factorize(df["lender_id"].astype(str))[0]
    G = cl.max() + 1
    Pcl = sparse.csr_matrix((np.ones(len(df)), (cl, np.arange(len(df)))), shape=(G, len(df)))
    sc = Pcl @ (Xd * u[:, None])
    n, k = Xd.shape
    V = XtX_inv @ (sc.T @ sc) @ XtX_inv * (G / (G - 1)) * ((n - 1) / (n - k))
    names = [x for x, kk in zip(xvars, keep[:len(xvars)]) if kk]
    est = {
        nm: {"b_pp": float(b[i, 0] * 100), "se_pp": float(np.sqrt(V[i, i]) * 100), "t": float(b[i, 0] / np.sqrt(V[i, i]))}
        for i, nm in enumerate(names)
    }
    return {"n": int(len(df)), "clusters": int(G), "mean_y_pct": float(df["y"].mean() * 100), "coef": est}

def ppml_fe(df_in, xvars, fes=FES, max_irls=50, tol=1e-8):
    """Exact high-dimensional fixed-effects Poisson PML (Correia, Guimaraes, Zylkin 2020)."""
    df = df_in.dropna(subset=xvars + NUM + ["y"]).copy()
    # Iteratively drop observations in FE cells with zero total defaults (separated)
    for _ in range(30):
        n_before = len(df)
        for f in fes:
            key = df[f].astype(object).where(df[f].notna(), "NA").astype(str)
            ysum = df.groupby(key)["y"].transform("sum")
            df = df[ysum > 0]
        if len(df) == n_before:
            break
    df = df.copy()
    D = pd.get_dummies(df[["business_type", "business_age"]].astype(str), drop_first=True).astype(float)
    Xraw = np.column_stack([df[xvars].astype(float).values, df[NUM].astype(float).values, D.values])
    keep = Xraw.std(0) > 1e-10
    Xraw = Xraw[:, keep]
    nx = sum(keep[:len(xvars)])
    scales = np.ones(Xraw.shape[1])
    scales[nx:] = np.maximum(Xraw[:, nx:].std(0), 1.0)
    Xall = Xraw / scales[None, :]
    y = df["y"].astype(float).values
    groups = [df[f].astype(object).where(df[f].notna(), "NA").astype(str).values for f in fes]
    mu = np.full(len(df), max(y.mean(), 1e-4))
    eta = np.log(mu)
    b = np.zeros((Xall.shape[1], 1))
    ll_prev = -np.inf
    for _ in range(max_irls):
        w = np.maximum(mu, 1e-12)
        z = eta + (y - mu) / w
        Z = demean_weighted_fast(np.column_stack([z[:, None], Xall]), w, groups, tol=1e-9, it=150)
        zd, Xd = Z[:, :1], Z[:, 1:]
        WX = Xd * w[:, None]
        H = Xd.T @ WX
        b_new = np.linalg.solve(H + 1e-12 * np.eye(H.shape[0]), WX.T @ zd)
        z_minus_xb = z[:, None] - Xall @ b_new
        resid_fe = demean_weighted_fast(z_minus_xb, w, groups, tol=1e-9, it=150)
        eta_new = np.clip(z - resid_fe[:, 0], -30.0, 5.0)
        mu_new = np.exp(eta_new)
        ll = float(np.sum(y * eta_new - mu_new))
        step = 1.0
        while ll < ll_prev - 1e-6 and step > 1e-4:
            step *= 0.5
            eta_try = eta + step * (eta_new - eta)
            mu_try = np.exp(np.clip(eta_try, -30.0, 5.0))
            ll_try = float(np.sum(y * eta_try - mu_try))
            if ll_try >= ll:
                eta_new, mu_new, ll = eta_try, mu_try, ll_try
                break
        diff = float(np.max(np.abs(b_new - b)))
        b, eta, mu = b_new, eta_new, mu_new
        if diff < tol and abs(ll - ll_prev) < 1e-6:
            break
        ll_prev = ll

    w = np.maximum(mu, 1e-12)
    Xd = demean_weighted_fast(Xall, w, groups, tol=1e-10, it=200)
    H_inv = np.linalg.inv(Xd.T @ (Xd * w[:, None]))
    u = y - mu
    cl = pd.factorize(df["lender_id"].astype(str))[0]
    G = cl.max() + 1
    Pcl = sparse.csr_matrix((np.ones(len(df)), (cl, np.arange(len(df)))), shape=(G, len(df)))
    sc = Pcl @ (Xd * u[:, None])
    n, k = Xd.shape
    V = H_inv @ (sc.T @ sc) @ H_inv * (G / (G - 1)) * ((n - 1) / (n - k))
    names = [x for x, kk in zip(xvars, keep[:len(xvars)]) if kk]
    est = {}
    for i, nm in enumerate(names):
        bi = float(b[i, 0])
        sei = float(np.sqrt(V[i, i]))
        est[nm] = {"b_log": bi, "se_log": sei, "t": bi / sei, "irr": float(np.exp(bi))}
    max_grad = float(np.max(np.abs(Xd.T @ u)))
    return {"n": int(len(df)), "clusters": int(G), "mean_y_pct": float(y.mean() * 100), "max_grad": max_grad, "coef": est}

# ------------------------------------------------------------------ 6. Clean Table 2 (XGBoost without term_months/processing/revolver)
print("\n=== TABLE 2 (CLEAN XGBOOST WITHOUT MATURITY/PRODUCT PROXIES) ===")
CTRL_CLEAN = [
    "log_amount", "guarantee_share", "jobs", "has_collateral", "is_franchise",
    "business_type", "business_age", "naics4", "state", "lender_id",
]
m_xgb = m.copy()
for c in CTRL_CLEAN:
    if str(m_xgb[c].dtype) in ("object", "category"):
        m_xgb[c] = m_xgb[c].astype("category")

PAR_T2 = {
    "objective": "binary:logistic",
    "tree_method": "hist",
    "device": "cpu",
    "max_depth": 5,
    "eta": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 50,
    "verbosity": 0,
}
t2_rows = []
for fy in sorted(m_xgb["approval_fy"].dropna().unique()):
    s = m_xgb[m_xgb["approval_fy"] == fy]
    rng = np.random.default_rng(int(fy))
    fold = rng.integers(0, 5, len(s))
    yhat = np.empty(len(s))
    for k in range(5):
        tr, te = fold != k, fold == k
        A = xgb.QuantileDMatrix(s.iloc[np.flatnonzero(tr)][CTRL_CLEAN], label=s["y"].values[tr], enable_categorical=True)
        B = xgb.QuantileDMatrix(s.iloc[np.flatnonzero(te)][CTRL_CLEAN], enable_categorical=True, ref=A)
        yhat[te] = xgb.train(PAR_T2, A, num_boost_round=200).predict(B)
    res = s["y"].values - yhat
    g1, g0 = res[s["at_cap"].values == 1], res[s["at_cap"].values == 0]
    gap = float((g1.mean() - g0.mean()) * 100)
    se = float(np.sqrt(g1.var(ddof=1) / len(g1) + g0.var(ddof=1) / len(g0)) * 100)
    raw_gap = float((s.loc[s["at_cap"] == 1, "y"].mean() - s.loc[s["at_cap"] == 0, "y"].mean()) * 100)
    row = {
        "fy": int(fy),
        "n": int(len(s)),
        "prime": float(s["prime"].mean()),
        "share_at_cap_pct": float(s["at_cap"].mean() * 100),
        "raw_gap_pp": raw_gap,
        "controlled_gap_pp": gap,
        "se_pp": se,
        "t": gap / se,
    }
    t2_rows.append(row)
    print(f"  FY{row['fy']} n={row['n']:6,}  prime={row['prime']:.2f}  cap%={row['share_at_cap_pct']:4.1f}%  raw={raw_gap:+5.2f}  clean={gap:+5.2f} (se {se:.2f}, t {gap/se:5.2f})")
OUT["table2_clean"] = t2_rows

# ------------------------------------------------------------------ 7. Clean Table 3
print("\n=== TABLE 3 (CLEAN LPM WITHOUT TERM_B) ===")
t3 = {
    "controls_only": lpm(m, ["at_cap"], fes=()),
    "lender_fe": lpm(m, ["at_cap"], fes=("lender_id",)),
    "lender_year_fe": lpm(m, ["at_cap"], fes=("lender_year",)),
    "full_fe": lpm(m, ["at_cap"], fes=FES),
}
for k, r in t3.items():
    c = r["coef"]["at_cap"]
    print(f"  {k:16s}: {c['b_pp']:+.3f} pp (se {c['se_pp']:.3f}, t {c['t']:.2f})")
OUT["table3_clean"] = t3

# ------------------------------------------------------------------ 8. Clean Table 4 + Figure 1 histogram
print("\n=== TABLE 4 (CLEAN WITHOUT TERM_B) ===")
both = m.groupby("spread_bin")["at_cap"].transform(lambda x: 0 < x.mean() < 1)
nb = m[(m["amt"] > 35_000) & (m["amt"] <= 65_000) & m["spread_bin"].isin(["2.25", "2.75"])].copy()
nb["gt50"] = (nb["amt"] > 50_000).astype(int)
nb["s275"] = (nb["spread_bin"] == "2.75").astype(int)
nb["gt50_x_s275"] = nb["gt50"] * nb["s275"]

t4a = {
    "all_spread_band_fe": lpm(m, ["at_cap"], fes=("lender_year", "naics4", "state", "spread_bin", "band")),
    "mixed_cells": lpm(m[both], ["at_cap"], fes=("lender_year", "naics4", "state", "spread_bin", "band")),
    "narrow_did_35_65k": lpm(nb, ["gt50_x_s275", "gt50", "s275"], fes=FES),
}
for k, r in t4a.items():
    print(f"  Panel A {k}: n={r['n']:,}  {r['coef']}")

g = m[m["band"] == "gt50k"].copy()
sp = g["spread"]
g["sb"] = np.select(
    [sp < 2.0, sp < 2.24, sp < 2.26, sp < 2.74, sp < 2.76],
    ["lt2.00", "2.00-2.24", "2.25", "2.26-2.74", "2.75cap"],
    "gt2.75",
)
bnames = ["2.00-2.24", "2.25", "2.26-2.74", "2.75cap", "gt2.75"]
for nm in bnames:
    g["d_" + nm] = (g["sb"] == nm).astype(int)
t4b = lpm(g, ["d_" + nm for nm in bnames], fes=FES)
t4b_desc = g.groupby("sb").agg(n=("y", "size"), dr_pct=("y", lambda s: s.mean() * 100)).reindex(["lt2.00"] + bnames).reset_index()
print("  Panel B gradient:", t4b["coef"])
print(t4b_desc.to_string(index=False))

# Figure 1 Panel A histogram for loans > $50,000
sp_round = np.round(g["spread"] * 4) / 4
hist_bins = ["<1.00", "1.00", "1.25", "1.50", "1.75", "2.00", "2.25", "2.50", "2.75 (Cap)", ">2.75"]
g["hist_bin"] = np.select(
    [
        sp_round < 1.00,
        np.isclose(sp_round, 1.00),
        np.isclose(sp_round, 1.25),
        np.isclose(sp_round, 1.50),
        np.isclose(sp_round, 1.75),
        np.isclose(sp_round, 2.00),
        np.isclose(sp_round, 2.25),
        np.isclose(sp_round, 2.50),
        np.isclose(sp_round, 2.75),
    ],
    hist_bins[:-1],
    default=">2.75",
)
h_df = g.groupby("hist_bin").agg(n=("y", "size"), dr_pct=("y", lambda s: s.mean() * 100)).reindex(hist_bins).reset_index()
h_df["share_pct"] = h_df["n"] / len(g) * 100
OUT["table4_clean"] = {"panel_a": t4a, "panel_b": t4b, "panel_b_desc": t4b_desc.to_dict("records")}
OUT["fig1_hist_gt50k"] = h_df.to_dict("records")

# ------------------------------------------------------------------ 9. Clean Table 5 (Heterogeneity without term_b)
print("\n=== TABLE 5 (CLEAN HETEROGENEITY WITHOUT TERM_B) ===")
t5 = {}
m["small_all"] = (m["amt"] <= m["amt"].median()).astype(int)
m["at_cap_small"] = m["at_cap"] * m["small_all"]
t5["loan_size_all"] = lpm(m, ["at_cap", "at_cap_small", "small_all"], fes=FES)
t5["loan_size_all_rates"] = m.groupby(["small_all", "at_cap"])["y"].agg(["size", "mean"]).reset_index().to_dict("records")

g["small_g"] = (g["amt"] <= g["amt"].median()).astype(int)
g["at_cap_small_g"] = g["at_cap"] * g["small_g"]
t5["loan_size_gt50k"] = lpm(g, ["at_cap", "at_cap_small_g", "small_g"], fes=FES)

g["q"] = pd.qcut(g["amt"], 4, labels=False)
qvars = [f"cap_q{k}" for k in range(4)] + ["q1", "q2", "q3"]
for k in range(4):
    g[f"cap_q{k}"] = (g["at_cap"] * (g["q"] == k)).astype(int)
    g[f"q{k}"] = (g["q"] == k).astype(int)
t5["loan_size_gt50k_quartiles"] = lpm(g, qvars, fes=FES)

# Lender type (ref: large bank >= $50bn)
lt_levels = ["small bank (<$1bn)", "mid bank ($1-50bn)", "credit union", "non-bank / unmatched"]
s_lt = m.copy()
xv_lt = ["at_cap"]
for lev in lt_levels:
    nm = f"at_cap_x_{lev}"
    s_lt[nm] = s_lt["at_cap"] * (s_lt["lender_type"] == lev).astype(int)
    s_lt[f"main_{lev}"] = (s_lt["lender_type"] == lev).astype(int)
    xv_lt.append(nm)
xv_lt += [f"main_{lev}" for lev in lt_levels]
t5["lender_type"] = lpm(s_lt, xv_lt, fes=FES)

# Distance (ref: >500km)
s_dist = m[m["dist_grp"] != "nan"].copy()
d_levels = ["<=25km", "25-100km", "100-500km"]
xv_d = ["at_cap"]
for lev in d_levels:
    nm = f"at_cap_x_{lev}"
    s_dist[nm] = s_dist["at_cap"] * (s_dist["dist_grp"] == lev).astype(int)
    s_dist[f"main_{lev}"] = (s_dist["dist_grp"] == lev).astype(int)
    xv_d.append(nm)
xv_d += [f"main_{lev}" for lev in d_levels]
t5["distance"] = lpm(s_dist, xv_d, fes=FES)

# Out of state
s_os = m.copy()
s_os["at_cap_x_out_state"] = s_os["at_cap"] * s_os["out_state"]
t5["out_of_state"] = lpm(s_os, ["at_cap", "at_cap_x_out_state", "out_state"], fes=FES)

for k, r in t5.items():
    if isinstance(r, dict) and "coef" in r:
        print(f"  {k}: {r['coef']}")
OUT["table5_clean"] = t5

# ------------------------------------------------------------------ 10. Clean Table 6 (Robustness + PPML)
print("\n=== TABLE 6 (ROBUSTNESS + PPML) ===")
m3 = build_horizon(v, 3)
m["at_cap_05"] = (np.abs(m["rate"] - m["cap"]) < 0.05).astype(int)
m["at_cap_125"] = (np.abs(m["rate"] - m["cap"]) < 0.125).astype(int)
m["at_cap_stat"] = (np.abs(m["rate"] - m["cap_cfr"]) < 0.01).astype(int)
m["at_stat_only"] = ((m["at_cap_stat"] == 1) & (m["at_cap"] == 0)).astype(int)

g_loo = m.groupby("lender_id", observed=True)["at_cap"]
cnt_l, sm_l = g_loo.transform("size"), g_loo.transform("sum")
m["loo_share"] = np.where(cnt_l > 1, (sm_l - m["at_cap"]) / (cnt_l - 1).clip(lower=1), np.nan)
med_loo = float(np.nanmedian(m["loo_share"]))
m["selective"] = (m["loo_share"] < med_loo).astype(int)
m["at_cap_x_selective"] = m["at_cap"] * m["selective"]
m["at_cap_x_sold"] = m["at_cap"] * m["sold"]
m["plp"] = (m["processing"].astype(str) == "Preferred Lenders Program").astype(int)
m["at_cap_x_plp"] = m["at_cap"] * m["plp"]

t6 = {
    "main_clean": t3["full_fe"],
    "pre_covid_5y": lpm(m[m["pre_covid"] == 1], ["at_cap"], fes=FES),
    "covid_window_5y": lpm(m[m["pre_covid"] == 0], ["at_cap"], fes=FES),
    "horizon_3y_all": lpm(m3, ["at_cap"], fes=FES),
    "horizon_3y_pre_covid": lpm(m3[m3["pre_covid"] == 1], ["at_cap"], fes=FES),
    "tol_05": lpm(m, ["at_cap_05"], fes=FES),
    "tol_125": lpm(m, ["at_cap_125"], fes=FES),
    "whole_year_maturity": lpm(m[m["mod12"] == 0], ["at_cap"], fes=FES),
    "with_term_b_sensitivity": lpm(m, ["at_cap"], fes=FES, use_term=True),
    "statutory_cap_clean": lpm(m, ["at_cap_stat"], fes=FES),
    "joint_practical_stat_clean": lpm(m, ["at_cap", "at_stat_only"], fes=FES),
    "int_selective_clean": lpm(m, ["at_cap", "at_cap_x_selective", "selective"], fes=FES),
    "int_sold_clean": lpm(m, ["at_cap", "at_cap_x_sold", "sold"], fes=FES),
    "int_plp_clean": lpm(m, ["at_cap", "at_cap_x_plp", "plp"], fes=FES),
    "ppml_main": ppml_fe(m, ["at_cap"], fes=FES),
    "ppml_size": ppml_fe(m, ["at_cap", "at_cap_small", "small_all"], fes=FES),
}
for k, r in t6.items():
    print(f"  {k:28s}: n={r['n']:,}  {r['coef']}")
OUT["table6_clean"] = t6

# ------------------------------------------------------------------ 11. Clean Online Appendix (Tables A1-A3, leakage-free Stage 1 & Stage 2)
print("\n=== ONLINE APPENDIX (LEAKAGE-FREE STAGE 1 & STAGE 2) ===")
X1_CLEAN = [
    "approval_ym", "lender_id", "is_fixed_rate", "log_amount", "guarantee_share",
    "has_collateral", "business_type", "business_age", "naics4", "state", "jobs", "is_franchise",
]
X2_BASE = [c for c in X1_CLEAN if c != "approval_ym"] + ["approval_fy"]

d_app = d.copy()
for c in ["lender_id", "naics4", "state", "business_type", "business_age"]:
    d_app[c] = d_app[c].astype("category")

PAR_S1 = {
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "device": "cpu",
    "max_depth": 8,
    "eta": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 50,
    "verbosity": 0,
}
rng_s1 = np.random.default_rng(0)
fold_s1 = rng_s1.integers(0, 5, len(d_app))
rate_hat_clean = np.empty(len(d_app))
for k in range(5):
    tr_i, te_i = fold_s1 != k, fold_s1 == k
    A = xgb.QuantileDMatrix(d_app.loc[tr_i, X1_CLEAN], label=d_app.loc[tr_i, "rate"], enable_categorical=True)
    B = xgb.QuantileDMatrix(d_app.loc[te_i, X1_CLEAN], enable_categorical=True, ref=A)
    rate_hat_clean[te_i] = xgb.train(PAR_S1, A, num_boost_round=600).predict(B)
d_app["resid_clean"] = d_app["rate"] - rate_hat_clean
ss_r2 = 1.0 - float(((d_app["rate"] - rate_hat_clean) ** 2).sum() / ((d_app["rate"] - d_app["rate"].mean()) ** 2).sum())
print(f"Clean Stage 1 R2 = {ss_r2:.4f}, resid std = {d_app['resid_clean'].std():.3f}")

ok5_all = (d_app["status"] == "CHGOFF") | (d_app["status"] == "P I F") | (d_app["obs_m"] >= 60)
d5_all = d_app[ok5_all].copy()
d5_all["y"] = ((d5_all["status"] == "CHGOFF") & (d5_all["t_m"] <= 60)).astype(int)
tr_all = d5_all[d5_all["approval_fy"].between(2009, 2015)]
te_all = d5_all[d5_all["approval_fy"].isin([2016, 2017]) & ~d5_all["borrower_key"].isin(set(tr_all["borrower_key"]))].copy()

PAR_S2 = {
    "objective": "binary:logistic",
    "tree_method": "hist",
    "device": "cpu",
    "max_depth": 6,
    "eta": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 50,
    "verbosity": 0,
}

preds_all = {}
for tag, cols in [("base", X2_BASE), ("resid_clean", X2_BASE + ["resid_clean"]), ("raw_rate", X2_BASE + ["rate"])]:
    A = xgb.QuantileDMatrix(tr_all[cols], label=tr_all["y"], enable_categorical=True)
    B = xgb.QuantileDMatrix(te_all[cols], enable_categorical=True, ref=A)
    preds_all[tag] = xgb.train(PAR_S2, A, num_boost_round=300).predict(B)

y_te = te_all["y"].values
auc_base = float(roc_auc_score(y_te, preds_all["base"]))
auc_res = float(roc_auc_score(y_te, preds_all["resid_clean"]))
auc_raw = float(roc_auc_score(y_te, preds_all["raw_rate"]))
print(f"Table A1 (n={len(te_all):,}): Base={auc_base:.4f}, +resid_clean={auc_res:.4f} (d={auc_res-auc_base:+.4f}), +raw_rate={auc_raw:.4f} (d={auc_raw-auc_base:+.4f})")

# Table A2 bootstrap (B=1000, clustered by borrower)
bk_all = te_all["borrower_key"].astype(str).values
ub_all, inv_all = np.unique(bk_all, return_inverse=True)
idx_by_key = [np.where(inv_all == i)[0] for i in range(len(ub_all))]
rng_b = np.random.default_rng(42)
small_te = (te_all["log_amount"] < te_all["log_amount"].median()).values
boot_a2 = []
for _ in range(1000):
    pick = rng_b.integers(0, len(ub_all), len(ub_all))
    idx = np.concatenate([idx_by_key[i] for i in pick])
    yy = y_te[idx]
    if yy.sum() < 10 or yy.sum() == len(yy):
        continue
    da = roc_auc_score(yy, preds_all["resid_clean"][idx]) - roc_auc_score(yy, preds_all["base"][idx])
    row_b = [da]
    for mask_s in (small_te[idx], ~small_te[idx]):
        row_b.append(roc_auc_score(yy[mask_s], preds_all["resid_clean"][idx][mask_s]) - roc_auc_score(yy[mask_s], preds_all["base"][idx][mask_s]))
    boot_a2.append(row_b)
boot_a2 = np.array(boot_a2)
diff_a2 = boot_a2[:, 1] - boot_a2[:, 2]
t_a2 = []
for nm, arr in [
    ("dAUC_all", boot_a2[:, 0]),
    ("dAUC_small", boot_a2[:, 1]),
    ("dAUC_large", boot_a2[:, 2]),
    ("small_minus_large", diff_a2),
]:
    t_a2.append({
        "stat": nm,
        "mean": float(arr.mean()),
        "ci_lo": float(np.percentile(arr, 2.5)),
        "ci_hi": float(np.percentile(arr, 97.5)),
        "p_le0": float((arr <= 0).mean()),
    })
print("Table A2:", t_a2)

# Table A3 on ceiling sample (B=500, clustered by borrower)
m_app = d_app[(~ex) & d_app["prime"].notna() & d_app["approval_fy"].between(2009, 2019) & (d_app["is_fixed_rate"] == 0)].copy()
ok5_c = (m_app["status"] == "CHGOFF") | (m_app["status"] == "P I F") | (m_app["obs_m"] >= 60)
m_app = m_app[ok5_c].copy()
m_app["y"] = ((m_app["status"] == "CHGOFF") & (m_app["t_m"] <= 60)).astype(int)
amt_c = np.expm1(m_app["log_amount"])
m_app["small_loan"] = (amt_c <= amt_c.median()).astype(int)

tr_c = m_app[m_app["approval_fy"] <= 2015]
te_c = m_app[m_app["approval_fy"].isin([2016, 2017]) & ~m_app["borrower_key"].isin(set(tr_c["borrower_key"]))].copy()
preds_c = {}
for tag, cols in [("base", X2_BASE), ("resid_clean", X2_BASE + ["resid_clean"])]:
    A = xgb.QuantileDMatrix(tr_c[cols], label=tr_c["y"], enable_categorical=True)
    B = xgb.QuantileDMatrix(te_c[cols], enable_categorical=True, ref=A)
    preds_c[tag] = xgb.train(PAR_S2, A, num_boost_round=300).predict(B)
te_c["pb"] = preds_c["base"]
te_c["pr"] = preds_c["resid_clean"]
auc_c_base = float(roc_auc_score(te_c["y"], te_c["pb"]))
auc_c_res = float(roc_auc_score(te_c["y"], te_c["pr"]))
print(f"Table A3 ceiling sample (n={len(te_c):,}): base={auc_c_base:.4f}, +resid_clean={auc_c_res:.4f} (d={auc_c_res-auc_c_base:+.4f})")

bk_c = te_c["borrower_key"].astype(str).values
ub_c, inv_c = np.unique(bk_c, return_inverse=True)
rng_c = np.random.default_rng(7)
t_a3 = []
for var in ["small_loan", "lender_type", "out_state", "dist_grp"]:
    for lev in sorted(te_c[var].astype(object).where(te_c[var].notna(), "nan").astype(str).unique()):
        idx = np.flatnonzero(te_c[var].astype(object).where(te_c[var].notna(), "nan").astype(str).values == lev)
        if len(idx) < 3000 or te_c["y"].values[idx].sum() < 50:
            continue
        yy, pb_i, pr_i = te_c["y"].values[idx], te_c["pb"].values[idx], te_c["pr"].values[idx]
        d0 = float(roc_auc_score(yy, pr_i) - roc_auc_score(yy, pb_i))
        inv_i = inv_c[idx]
        uu = np.unique(inv_i)
        bs = []
        for _ in range(500):
            pick = rng_c.choice(uu, len(uu), replace=True)
            cnt = np.bincount(pick, minlength=len(ub_c))[inv_i]
            sel = np.repeat(np.arange(len(idx)), cnt)
            if yy[sel].sum() < 10:
                continue
            bs.append(roc_auc_score(yy[sel], pr_i[sel]) - roc_auc_score(yy[sel], pb_i[sel]))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        t_a3.append({
            "split": var,
            "level": lev,
            "n": int(len(idx)),
            "defaults": int(yy.sum()),
            "dAUC": d0,
            "ci_lo": float(lo),
            "ci_hi": float(hi),
        })
        print(f"  [{var}] {lev:24s} n={len(idx):6,}  dAUC={d0:+.4f} [{lo:+.4f}, {hi:+.4f}]")

OUT["appendix_clean"] = {
    "stage1_r2": ss_r2,
    "stage1_resid_std": float(d_app["resid_clean"].std()),
    "table_a1": {
        "n_test": int(len(te_all)),
        "auc_base": auc_base,
        "auc_resid_clean": auc_res,
        "d_auc_resid_clean": auc_res - auc_base,
        "auc_raw_rate": auc_raw,
        "d_auc_raw_rate": auc_raw - auc_base,
    },
    "table_a2": t_a2,
    "ceiling_test_n": int(len(te_c)),
    "ceiling_base_auc": auc_c_base,
    "ceiling_resid_auc": auc_c_res,
    "table_a3": t_a3,
}

out_path = os.path.join(SBA_DIR, "results_38_paperB_round3.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(OUT, f, indent=1, default=float)
print(f"\nSaved {out_path} in {time.perf_counter()-t0:.1f}s")
