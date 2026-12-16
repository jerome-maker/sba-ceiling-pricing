"""論文 B 第二輪驗證審查 M3（2026-12-16，docs/review_paperB_JRE_round2.md）。

表 5 的「at_cap × 低於中位數貸款」以全樣本金額中位數分組；但 ≤5 萬美元貸款的上限含加碼，
在上限代表利差更高，係數差異可能只是利率水準差異。這裡只用 >5 萬美元的貸款
（上限一律 prime + 2.75，在上限即利差 2.75），比較：
  A  重現表 5：全樣本、全樣本中位數分組
  B  只用 >5 萬，仍以全樣本中位數分組
  C  只用 >5 萬，以 >5 萬內的中位數分組
  D  只用 >5 萬，依 >5 萬內金額四分位分組，各組 at_cap 係數（交互作用形式）
  E  只用 >5 萬，分小／大兩組的利差梯度（參考組利差 < 2.00）
皆為放款機構×年、NAICS-4、州固定效果；標準誤依放款機構群集。估計函數與樣本建構沿用 35。
用 CPU：19 萬列的交替投影，搬到 GPU 沒有好處（全域規則第七節第 1 項）。
"""
import sys, os, json, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from _common import SBA_DIR, load_7a

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
t0 = time.perf_counter()
COVID_YM = 2020 * 12 + 3          # 2020-03
# 2026-12-16：Colab2025 的 pandas 被換成 2.2.3，讀不了 pandas 3 寫的 pickle；
# 改讀以 pandas 3.0.5 轉出的 parquet 副本（列數、索引與主要欄位加總已核對一致）。
d = pd.read_parquet(os.path.join(SBA_DIR, "loans_with_cap.parquet"))
ex = d["processing"].astype(str).str.contains("Express|CAPLine|Community Advantage", case=False, na=False)
base = d[(~ex) & d["prime"].notna() & d["approval_fy"].between(2009, 2019)].copy()
OUT = {"fixed_rate_share_FY2009_2019": float(base["is_fixed_rate"].mean())}
print(f"FY2009–2019 標準 7(a) 有 prime 的貸款 {len(base):,}；固定利率比例 {base.is_fixed_rate.mean()*100:.1f}%")
v = base[base["is_fixed_rate"] == 0].copy()


def sample(h):
    ok = (v["status"] == "CHGOFF") | (v["status"] == "P I F") | (v["obs_m"] >= h * 12)
    s = v[ok].copy()
    s["y"] = ((s["status"] == "CHGOFF") & (s["t_m"] <= h * 12)).astype(int)
    s["pre_covid"] = (s["approval_ym"] + h * 12 <= COVID_YM).astype(int)
    return s


m = sample(5)
print(f"五年主樣本 {len(m):,}（應為 193,733）；違約率 {m.y.mean()*100:.2f}%")
assert len(m) == 193_733
amt = np.expm1(m["log_amount"])
m["band"] = np.select([amt <= 25_000, amt <= 50_000], ["le25k", "25-50k"], "gt50k")
m["spread"] = m["rate"] - m["prime"]
m["spread_bin"] = (np.round(m["spread"] * 4) / 4).clip(-1, 6).astype(str)
m["term_b"] = pd.cut(m["term_months"], [0, 36, 60, 84, 120, 240, 1e4]).astype(str)
m["lender_year"] = m["lender_id"].astype(str) + "_" + m["approval_fy"].astype(str)
m["amt"] = amt

NUM = ["log_amount", "guarantee_share", "jobs", "has_collateral", "is_franchise"]
FES = ["lender_year", "naics4", "state"]


def demean(M, groups, tol=1e-8, it=300):
    M = M.copy()
    codes = [pd.factorize(g_)[0] for g_ in groups]
    for _ in range(it):
        for c in codes:
            cntc = np.bincount(c)
            for j in range(M.shape[1]):
                M[:, j] -= (np.bincount(c, weights=M[:, j]) / cntc)[c]
        if np.abs(np.bincount(codes[0], weights=M[:, 0]) / np.bincount(codes[0])).max() < tol:
            break
    return M


def lpm(df, xvars, extra_fes=()):
    df = df.dropna(subset=xvars + NUM + ["y"]).copy()
    D = pd.get_dummies(df[["business_type", "business_age", "term_b"]].astype(str), drop_first=True).astype(float)
    Xall = np.column_stack([df[xvars].astype(float).values, df[NUM].astype(float).values, D.values])
    groups = [df[f].astype(object).where(df[f].notna(), "NA").astype(str).values for f in list(FES) + list(extra_fes)]
    Z = demean(np.column_stack([df["y"].astype(float).values, Xall]), groups)
    Yd, Xd = Z[:, :1], Z[:, 1:]
    keep = Xd.std(0) > 1e-10
    Xd = Xd[:, keep]
    XtX_inv = np.linalg.pinv(Xd.T @ Xd)
    b = XtX_inv @ Xd.T @ Yd
    u = (Yd - Xd @ b)[:, 0]
    cl = pd.factorize(df["lender_id"].astype(str))[0]
    G = cl.max() + 1
    sc = np.zeros((G, Xd.shape[1]))
    np.add.at(sc, cl, Xd * u[:, None])
    n, k = Xd.shape
    V = XtX_inv @ (sc.T @ sc) @ XtX_inv * (G / (G - 1)) * ((n - 1) / (n - k))
    names = [x for x, kk in zip(xvars, keep[:len(xvars)]) if kk]
    return {nm: (float(b[i, 0] * 100), float(np.sqrt(V[i, i]) * 100)) for i, nm in enumerate(names)}, len(df), float(df["y"].mean())


def show(tag, res):
    est, n, ybar = res
    OUT[tag] = dict(n=n, mean_y_pct=ybar * 100, coef={k: dict(b_pp=b, se_pp=s, t=b / s) for k, (b, s) in est.items()})
    for k, (b, s) in est.items():
        print(f"  [{tag}] n={n:,} 違約率 {ybar*100:.2f}%  {k:14s} {b:+.3f} pp (se {s:.3f}, t {b/s:.2f})")



def inter(df, grp, tag):
    s = df.copy()
    s["at_cap_x"] = s["at_cap"] * s[grp]
    show(tag, lpm(s, ["at_cap", "at_cap_x", grp]))
    OUT[tag]["groups"] = s.groupby(grp).agg(n=("y", "size"), at_cap=("at_cap", "mean"), dr=("y", "mean")).reset_index().to_dict("records")


med_all = m["amt"].median()
m["small_all"] = (m["amt"] <= med_all).astype(int)
OUT["median_all"] = float(med_all)
print(f"全樣本金額中位數 {med_all:,.0f}；≤中位數中 ≤5 萬者占 {(m[m.small_all==1].band!='gt50k').mean()*100:.1f}%")
print("\n######## A 重現表 5")
inter(m, "small_all", "A_full_sample")
g = m[m.band == "gt50k"].copy()
med_g = g["amt"].median()
g["small_g"] = (g["amt"] <= med_g).astype(int)
OUT["median_gt50k"] = float(med_g)
print(f"\n>5 萬樣本 {len(g):,}；金額中位數 {med_g:,.0f}")
print("\n######## B >5 萬、全樣本中位數")
inter(g, "small_all", "B_gt50k_full_median")
print("\n######## C >5 萬、>5 萬內中位數")
inter(g, "small_g", "C_gt50k_own_median")
print("\n######## D >5 萬、四分位")
g["q"] = pd.qcut(g["amt"], 4, labels=False)
for k in range(4):
    g[f"cap_q{k}"] = (g["at_cap"] * (g["q"] == k)).astype(int)
    g[f"q{k}"] = (g["q"] == k).astype(int)
show("D_quartiles", lpm(g, [f"cap_q{k}" for k in range(4)] + ["q1", "q2", "q3"]))
OUT["D_quartiles"]["cuts"] = [float(x) for x in g.groupby("q")["amt"].agg(["min", "max"]).values.ravel()]
OUT["D_quartiles"]["groups"] = g.groupby("q").agg(n=("y", "size"), at_cap=("at_cap", "mean"), dr=("y", "mean")).reset_index().to_dict("records")
print("\n######## E 利差梯度，小／大分組")
sp = g["spread"]
g["sb"] = np.select([sp < 2.0, sp < 2.24, sp < 2.26, sp < 2.74, sp < 2.76], ["lt2.00", "2.00-2.24", "2.25", "2.26-2.74", "2.75cap"], "gt2.75")
names = ["2.00-2.24", "2.25", "2.26-2.74", "2.75cap", "gt2.75"]
for nm in names:
    g["d_" + nm] = (g["sb"] == nm).astype(int)
for lab, sub in [("small", g[g.small_g == 1]), ("large", g[g.small_g == 0])]:
    show(f"E_gradient_{lab}", lpm(sub.copy(), ["d_" + nm for nm in names]))
    OUT[f"E_gradient_{lab}"]["desc"] = sub.groupby("sb").agg(n=("y", "size"), dr=("y", "mean")).reset_index().to_dict("records")
json.dump(OUT, open(os.path.join(SBA_DIR, "results_37_paperB_M3.json"), "w", encoding="utf-8"), indent=1, default=float)
print(f"總耗時 {time.perf_counter()-t0:.0f} 秒（CPU）")
