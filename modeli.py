import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.diagnostic import het_breuschpagan, linear_rainbow
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

ALPHA = 0.05
SEED = 42


def label_point(ax, x, y, text, dx=6, dy=0, ha="left", fontsize=8):
    """Pikica in številka z vrednostjo (enak slog kot pri grafu CV povprečij)."""
    ax.plot(x, y, "o", color="black", ms=4, zorder=5)
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", va="center", ha=ha,
                fontsize=fontsize, zorder=6, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))


def fit_ols(formula, df, cluster=None):
    model = smf.ols(formula, data=df)

    if cluster is None:
        return model.fit()

    return model.fit(cov_type="cluster", cov_kwds={"groups": df[cluster]})


def _design(model):
    return pd.DataFrame(model.model.exog, columns=model.model.exog_names)


def coef_table_ols(model, interpretacije=None):
    X = _design(model)
    y_sd = np.std(model.model.endog, ddof=1)
    ci = model.conf_int(ALPHA)
    table = pd.DataFrame(
        {
            "β": model.params,
            "β (std)": model.params * X.std(ddof=1) / y_sd,
            "SE": model.bse,
            "t": model.tvalues,
            "p": model.pvalues,
            "95 % IZ spodaj": ci[0],
            "95 % IZ zgoraj": ci[1],
            "Učinek (%)": 100 * (np.exp(model.params) - 1),
        }
    )
    table.loc["Intercept", ["β (std)", "Učinek (%)"]] = np.nan
    table["Značilen"] = np.where(table["p"] < ALPHA, "da", "ne")
    table["Interpretacija"] = [(interpretacije or {}).get(name, "") for name in table.index]
    table.index.name = "Spremenljivka"
    return table


def fit_stats_ols(model):
    resid = model.resid
    return pd.Series(
        {
            "n": int(model.nobs),
            "k (prediktorjev)": int(model.df_model),
            "R²": model.rsquared,
            "prilagojen R²": model.rsquared_adj,
            "F": model.fvalue,
            "p (F)": model.f_pvalue,
            "AIC": model.aic,
            "BIC": model.bic,
            "RMSE": np.sqrt(np.mean(resid**2)),
            "MAE": np.mean(np.abs(resid)),
        }
    )


def vif_table(model):
    X = _design(model)
    cols = [c for c in X.columns if c != "Intercept"]
    if len(cols) < 2:
        return pd.DataFrame({"VIF": [1.0] * len(cols)}, index=pd.Index(cols, name="Spremenljivka"))
    vifs = [variance_inflation_factor(X.values, X.columns.get_loc(c)) for c in cols]
    return pd.DataFrame({"VIF": vifs}, index=pd.Index(cols, name="Spremenljivka"))


def assumptions_ols(model):
    resid = model.resid
    X = model.model.exog
    n = int(model.nobs)

    rainbow_f, rainbow_p = linear_rainbow(model)
    shapiro_w, shapiro_p = stats.shapiro(resid)
    bp_lm, bp_p, _, _ = het_breuschpagan(resid, X)
    dw = durbin_watson(resid)
    max_vif = vif_table(model)["VIF"].max()
    influence = model.get_influence()
    # studentizirani ostanki: |r| > 3 je osamelec v y
    n_outliers = int((np.abs(influence.resid_studentized_external) > 3).sum())
    # vzvod: h > 2p/n je nenavadna kombinacija x
    p_params = len(model.params)
    n_leverage = int((influence.hat_matrix_diag > 2 * p_params / n).sum())
    cooks = influence.cooks_distance[0]
    n_influential = int((cooks > 4 / n).sum())
    limit = int(0.05 * n)

    rows = [
        ("Linearnost povprečnega odziva", "Rainbow test", rainbow_f, rainbow_p, rainbow_p >= ALPHA,
         "p >= 0,05 -> linearna oblika ustrezna"),
        ("Konstantna varianca napak", "Breusch-Pagan", bp_lm, bp_p, bp_p >= ALPHA,
         "p >= 0,05 -> konstantna varianca"),
        ("Neodvisnost napak", "Durbin-Watson", dw, np.nan, 1.5 <= dw <= 2.5,
         "1,5-2,5 -> ni avtokorelacije"),
        ("Približna normalnost napak", "Shapiro-Wilk", shapiro_w, shapiro_p, shapiro_p >= ALPHA,
         "p >= 0,05 -> ostanki normalni"),
        ("Kolinearnost", "max VIF", max_vif, np.nan, max_vif < 5,
         "VIF < 5 -> ni problematične kolinearnosti"),
        ("Vplivne točke: studentizirani ostanki", "|r| > 3", n_outliers, np.nan, n_outliers <= limit,
         f"<= 5 % opazovanj ({limit}) -> sprejemljivo"),
        ("Vplivne točke: vzvod", f"h > 2p/n = {2 * p_params / n:.3f}", n_leverage, np.nan, n_leverage <= limit,
         f"<= 5 % opazovanj ({limit}) -> sprejemljivo"),
        ("Vplivne točke: Cook", "Cook D > 4/n", n_influential, np.nan, n_influential <= limit,
         f"<= 5 % opazovanj ({limit}) -> sprejemljivo"),
    ]
    table = pd.DataFrame(rows, columns=["Predpostavka", "Test", "Statistika", "p", "ok", "Kriterij"])
    table["Izpolnjena"] = np.where(table.pop("ok"), "da", "ne")
    return table.set_index("Predpostavka")


def plot_diagnostics_ols(model, title=""):
    fitted = model.fittedvalues
    resid = model.resid
    influence = model.get_influence()
    std_resid = influence.resid_studentized_internal
    cooks = influence.cooks_distance[0]
    n = len(resid)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    ax = axes[0, 0]
    ax.scatter(fitted, resid, alpha=0.6)
    ax.axhline(0, color="grey", ls="--")
    lowess = sm.nonparametric.lowess(resid, fitted)
    ax.plot(lowess[:, 0], lowess[:, 1], color="C3")
    ax.set(title="Ostanki vs. napovedane vrednosti", xlabel="Napovedana vrednost", ylabel="Ostanek")

    ax = axes[0, 1]
    sm.qqplot(std_resid, line="45", ax=ax, alpha=0.6)
    ax.set(title="Q-Q graf ostankov", xlabel="Teoretični kvantili", ylabel="Standardizirani ostanki")

    ax = axes[1, 0]
    ax.scatter(fitted, np.sqrt(np.abs(std_resid)), alpha=0.6)
    ax.set(title="Scale-location (homoskedastičnost)", xlabel="Napovedana vrednost",
           ylabel="√|standardizirani ostanek|")

    ax = axes[1, 1]
    ax.stem(np.arange(n), cooks, markerfmt=",")
    ax.axhline(4 / n, color="C3", ls="--", label="4/n")
    ax.set(title="Cookova razdalja", xlabel="Opazovanje", ylabel="Cook D")
    ax.legend()

    fig.suptitle(f"Diagnostika predpostavk - {title}" if title else "Diagnostika predpostavk")
    fig.tight_layout()
    return fig


# Logistična regresija

def fit_logit(formula, df, cluster=None):
    model = smf.logit(formula, data=df)

    if cluster is None:
        return model.fit(disp=0)

    return model.fit(disp=0, cov_type="cluster", cov_kwds={"groups": df[cluster]})


def coef_table_logit(model, interpretacije=None):
    ci = np.exp(model.conf_int(ALPHA))
    table = pd.DataFrame(
        {
            "β": model.params,
            "OR (e^β)": np.exp(model.params),
            "SE": model.bse,
            "Wald": (model.params / model.bse) ** 2,
            "p": model.pvalues,
            "OR 95 % IZ spodaj": ci[0],
            "OR 95 % IZ zgoraj": ci[1],
        }
    )
    table["Značilen"] = np.where(table["p"] < ALPHA, "da", "ne")
    table["Interpretacija"] = [(interpretacije or {}).get(name, "") for name in table.index]
    table.index.name = "Spremenljivka"
    return table


def _classification_metrics(y, p):
    return {
        "AUC": roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
        "Točnost": np.mean((p >= 0.5) == y),
        "Brier": brier_score_loss(y, p),
    }


def fit_stats_logit(model):
    y = model.model.endog
    p = model.predict()
    return pd.Series(
        {
            "n": int(model.nobs),
            "k (prediktorjev)": int(model.df_model),
            "pseudo-R² (McFadden)": model.prsquared,
            "LR χ²": model.llr,
            "p (LR)": model.llr_pvalue,
            "AIC": model.aic,
            "BIC": model.bic,
            **_classification_metrics(y, p),
        }
    )


def hosmer_lemeshow(y, p, groups=10):
    data = pd.DataFrame({"y": y, "p": p})
    data["g"] = pd.qcut(data["p"].rank(method="first"), groups, labels=False)
    agg = data.groupby("g").agg(obs=("y", "sum"), exp=("p", "sum"), n=("y", "size"))
    hl = (((agg["obs"] - agg["exp"]) ** 2) / (agg["exp"] * (1 - agg["exp"] / agg["n"]))).sum()
    return hl, 1 - stats.chi2.cdf(hl, groups - 2)


def box_tidwell(formula, df, continuous):
    data = df.copy()
    terms = []
    for col in continuous:
        shifted = data[col] + 1
        data[f"bt_{col}"] = shifted * np.log(shifted)
        terms.append(f"bt_{col}")
    model = smf.logit(f"{formula} + {' + '.join(terms)}", data=data).fit(disp=0)
    return pd.DataFrame(
        {"β (x*ln x)": model.params[terms].values, "p": model.pvalues[terms].values},
        index=pd.Index(continuous, name="Spremenljivka"),
    )


def assumptions_logit(model, formula, df, continuous):
    y = model.model.endog
    n = int(model.nobs)
    k = int(model.df_model)
    events = int(min(y.sum(), n - y.sum()))
    epv = events / k

    max_vif = vif_table(model)["VIF"].max()
    bt = box_tidwell(formula, df, continuous)
    hl, hl_p = hosmer_lemeshow(y, model.predict())
    cooks = model.get_influence().cooks_distance[0]
    n_influential = int((cooks > 4 / n).sum())

    rows = [
        ("Linearnost logita", "Box-Tidwell (min p)", bt["p"].min(), bt["p"].min(), bt["p"].min() >= ALPHA,
         "p >= 0,05 -> linearna povezava x z logitom"),
        ("Prileganje modela", "Hosmer-Lemeshow", hl, hl_p, hl_p >= ALPHA,
         "p >= 0,05 -> napovedi se ujemajo z opazovanji"),
        ("Velikost vzorca", "EPV (dogodki / prediktor)", epv, np.nan, epv >= 10,
         f">= 10 (manjši razred = {events})"),
        ("Multikolinearnost", "max VIF", max_vif, np.nan, max_vif < 5,
         "VIF < 5 -> ni problematične kolinearnosti"),
        ("Vplivne točke", "Cook D > 4/n", n_influential, np.nan, cooks.max() < 1,
         f"max Cook D = {cooks.max():.3f} < 1"),
        ("Neodvisnost opazovanj", "zasnova", np.nan, np.nan, False,
         "koraki iste iteracije -> preverjeno s cluster-robustnimi SE"),
    ]
    table = pd.DataFrame(rows, columns=["Predpostavka", "Test", "Statistika", "p", "ok", "Kriterij"])
    table["Izpolnjena"] = np.where(table.pop("ok"), "da", "ne")
    return table.set_index("Predpostavka")


# Ordinalna regresija

def fit_ordinal(formula, df):
    model = OrderedModel.from_formula(formula, data=df, distr="logit")
    return model.fit(method="bfgs", disp=0, maxiter=1000)


def _n_thresholds(model):
    return model.model.k_levels - 1


def coef_table_ordinal(model, interpretacije=None):
    n_thr = _n_thresholds(model)
    params, bse, pvalues = model.params[:-n_thr], model.bse[:-n_thr], model.pvalues[:-n_thr]
    ci = model.conf_int(ALPHA).iloc[:-n_thr]
    table = pd.DataFrame(
        {
            "β": params,
            "SE": bse,
            "p": pvalues,
            "OR (e^β)": np.exp(params),
            "OR 95 % IZ spodaj": np.exp(ci[0]),
            "OR 95 % IZ zgoraj": np.exp(ci[1]),
        }
    )
    table["Značilen"] = np.where(table["p"] < ALPHA, "da", "ne")
    table["Interpretacija"] = [(interpretacije or {}).get(name, "") for name in table.index]
    table.index.name = "Spremenljivka"
    return table


def thresholds_ordinal(model):
    n_thr = _n_thresholds(model)
    thr = model.model.transform_threshold_params(model.params)[1:-1]
    labels = model.params.index[-n_thr:]
    return pd.Series(thr, index=labels, name="Prag (logit)")


def _ordinal_null_llf(y_codes):
    counts = np.bincount(y_codes)
    counts = counts[counts > 0]
    return float(np.sum(counts * np.log(counts / counts.sum())))


def fit_stats_ordinal(model):
    y = model.model.endog.astype(int)
    probs = model.predict()
    pred = probs.argmax(axis=1)
    llnull = _ordinal_null_llf(y)
    lr = 2 * (model.llf - llnull)
    k = len(model.params) - _n_thresholds(model)
    return pd.Series(
        {
            "n": int(model.nobs),
            "k (prediktorjev)": k,
            "pseudo-R² (McFadden)": 1 - model.llf / llnull,
            "LR χ²": lr,
            "p (LR)": 1 - stats.chi2.cdf(lr, k),
            "AIC": model.aic,
            "BIC": model.bic,
            "Točnost": np.mean(pred == y),
            "MAE (razredi)": np.mean(np.abs(pred - y)),
        }
    )


def proportional_odds_test(formula, df):
    y_name, rhs = (part.strip() for part in formula.split("~"))
    codes = df[y_name].cat.codes
    levels = list(df[y_name].cat.categories)
    fits = []
    for j in range(len(levels) - 1):
        data = df.assign(_y=(codes > j).astype(int))
        fits.append(smf.logit(f"_y ~ {rhs}", data=data).fit(disp=0))

    cols = {}
    for j, fit in enumerate(fits):
        cols[f"β (Y > {levels[j]})"] = fit.params.drop("Intercept")
    table = pd.DataFrame(cols)
    first, last = fits[0], fits[-1]
    diff = (first.params - last.params).drop("Intercept")
    se = np.sqrt(first.bse**2 + last.bse**2).drop("Intercept")
    table["p (razlika)"] = 2 * (1 - stats.norm.cdf(np.abs(diff / se)))
    table["Izpolnjena"] = np.where(table["p (razlika)"] >= ALPHA, "da", "ne")
    table.index.name = "Spremenljivka"
    return table


def assumptions_ordinal(model, formula, df):
    y = model.model.endog.astype(int)
    k = len(model.params) - _n_thresholds(model)
    smallest = int(np.bincount(y).min())
    rhs = formula.split("~")[1]
    max_vif = vif_table(smf.ols(f"waiting ~ {rhs}", data=df).fit())["VIF"].max()
    po = proportional_odds_test(formula, df)

    rows = [
        ("Sorazmerni obeti", "Brant-like (min p)", po["p (razlika)"].min(), po["p (razlika)"].min(),
         po["p (razlika)"].min() >= ALPHA, "p >= 0,05 -> enak učinek pri vseh pragovih"),
        ("Velikost vzorca", "najmanjša kategorija / prediktor", smallest / k, np.nan, smallest / k >= 10,
         f">= 10 (najmanjša kategorija = {smallest})"),
        ("Multikolinearnost", "max VIF", max_vif, np.nan, max_vif < 5,
         "VIF < 5 -> ni problematične kolinearnosti"),
        ("Ordinalnost Y", "zasnova", np.nan, np.nan, True,
         "Brez < Zmerno < Visoko - naraven vrstni red"),
        ("Neodvisnost opazovanj", "zasnova", np.nan, np.nan, False,
         "koraki iste iteracije so lahko odvisni"),
    ]
    table = pd.DataFrame(rows, columns=["Predpostavka", "Test", "Statistika", "p", "ok", "Kriterij"])
    table["Izpolnjena"] = np.where(table.pop("ok"), "da", "ne")
    return table.set_index("Predpostavka")


# Krizna validacija

def _folds(df, k, seed, stratify=None):
    if stratify is not None:
        return StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(df, df[stratify])
    return KFold(n_splits=k, shuffle=True, random_state=seed).split(df)


def cross_validate(kind, formula, df, k=10, seed=SEED):
    y_name = formula.split("~")[0].strip()
    stratify = None if kind == "ols" else y_name
    oof = pd.Series(np.nan, index=df.index)
    rows = []

    for fold, (train, test) in enumerate(_folds(df, k, seed, stratify), start=1):
        tr, te = df.iloc[train], df.iloc[test]

        if kind == "ols":
            y = te[y_name].to_numpy()
            y_hat = smf.ols(formula, data=tr).fit().predict(te).to_numpy()
            oof.iloc[test] = y_hat
            metrics = {
                "R²": 1 - np.sum((y - y_hat) ** 2) / np.sum((y - y.mean()) ** 2),
                "RMSE": np.sqrt(np.mean((y - y_hat) ** 2)),
                "MAE": np.mean(np.abs(y - y_hat)),
            }
        elif kind == "logit":
            y = te[y_name].to_numpy()
            p = fit_logit(formula, tr).predict(te).to_numpy()
            oof.iloc[test] = p
            metrics = _classification_metrics(y, p)
        elif kind == "ordinal":
            y = te[y_name].cat.codes.to_numpy()
            pred = np.asarray(fit_ordinal(formula, tr).predict(te)).argmax(axis=1)
            oof.iloc[test] = pred
            metrics = {"Točnost": np.mean(pred == y), "MAE (razredi)": np.mean(np.abs(pred - y))}
        else:
            raise ValueError(f"Neznan tip modela: {kind}")

        rows.append({"fold": fold, **metrics})

    result = pd.DataFrame(rows).set_index("fold")
    result.attrs["oof"] = oof
    # R2 po foldih zelo niha (fold ima samo ~19 vrstic), zato racunam se R2 na vseh napovedih skupaj
    if kind == "ols":
        y_all = df[y_name]
        result.attrs["R² (OOF)"] = 1 - np.sum((y_all - oof) ** 2) / np.sum((y_all - y_all.mean()) ** 2)
    elif kind == "logit":
        result.attrs["AUC (OOF)"] = roc_auc_score(df[y_name], oof)
    return result


def cv_summary(cv):
    out = {f"{m} (CV)": f"{cv[m].mean():.3f} ± {cv[m].std(ddof=1):.3f}" for m in cv.columns}
    for key in ("R² (OOF)", "AUC (OOF)"):
        if key in cv.attrs:
            out[key] = f"{cv.attrs[key]:.3f}"
    return pd.Series(out)


def plot_cv_boxplots(cvs, metrics, title):
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 4.2), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        names = [n for n, cv in cvs.items() if metric in cv.columns]
        data = [cvs[n][metric] for n in names]
        ax.boxplot(data, tick_labels=names)
        # pikica in vrednost mediane za vsak model
        for pos, d in enumerate(data, start=1):
            label_point(ax, pos, np.median(d), f"{np.median(d):.3f}", dx=0, dy=9, ha="center")
        ax.set(title=metric, xlabel="Model", ylabel=metric)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


# Grafi

def plot_actual_vs_predicted(model, title="", back_transform=False):
    y = np.asarray(model.model.endog)
    y_hat = np.asarray(model.fittedvalues)
    label = "log(čakanje + 1)"
    if back_transform:
        y, y_hat, label = np.expm1(y), np.expm1(y_hat), "čakanje (h)"
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.scatter(y_hat, y, alpha=0.6)
    lim = [min(y.min(), y_hat.min()), max(y.max(), y_hat.max())]
    ax.plot(lim, lim, color="C3", ls="--", label="Popolna napoved (y = ŷ)")
    ax.set(title=f"Dejanske vs. napovedane vrednosti - {title}", xlabel=f"Napovedano: {label}",
           ylabel=f"Dejansko: {label}")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_coefficients(table, value="β (std)", title=""):
    t = table.drop(index="Intercept", errors="ignore").copy()
    if value == "β (std)":
        scale = t["β (std)"] / t["β"]
        t["lo"], t["hi"] = t["95 % IZ spodaj"] * scale, t["95 % IZ zgoraj"] * scale
    else:
        t["lo"], t["hi"] = t["95 % IZ spodaj"], t["95 % IZ zgoraj"]
    t = t.reindex(t[value].abs().sort_values().index)
    colors = np.where(t["p"] < ALPHA, "C0", "lightgrey")

    fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(t) + 1.5))
    ax.barh(t.index, t[value], color=colors, alpha=0.8)
    ax.errorbar(t[value], t.index, xerr=[t[value] - t["lo"], t["hi"] - t[value]], fmt="none",
                ecolor="black", capsize=3)
    ax.axvline(0, color="grey", lw=1)
    ax.set(title=f"Pomembnost spremenljivk - {title}", xlabel=f"{value} (95 % IZ)", ylabel="Spremenljivka")
    ax.text(0.99, 0.01, "siva = neznačilno (p >= 0,05)", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=8, color="grey")
    fig.tight_layout()
    return fig
