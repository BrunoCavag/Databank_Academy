from nbhelper import build, SETUP
import sys
M3 = sys.argv[1]

cells = [
("md", """
## Objetivos de la sesión (2 horas)

1. Construir un **scorecard** a partir de una logística sobre WoE: escalamiento por **PDO**, tabla de puntos, ejemplo de cálculo para un cliente, verificación de la escala y escalas alternativas.
2. Medir la **discriminación**: cómo se construye la curva ROC, qué significa el AUC, Gini, KS, CAP, tabla de ganancias, intervalos de confianza y estabilidad.
3. Medir y corregir la **calibración**: score de Brier y su descomposición, diagramas de confiabilidad, pruebas (binomial, Jeffreys, Hosmer-Lemeshow, Spiegelhalter), métodos de recalibración y bandas de **Vasicek** por cosecha.
4. **Análisis integrado:** comparar modelos que discriminan bien pero calibran mal, que calibran bien pero discriminan mal y que cumplen ambas cosas, y medir su impacto en el riesgo y en el negocio.
5. Elegir **puntos de corte** con varias metodologías (apetito, volumen, KS, punto de equilibrio marginal, utilidad, RAROC, swap set) y definir la población de **preaprobados**.

| Bloque | Tiempo | Contenido |
|---|---|---|
| 1 | 15 min | Del modelo al scorecard |
| 2 | 20 min | Discriminación |
| 3 | 25 min | Calibración y Vasicek |
| 4 | 20 min | Análisis: discriminación vs. calibración en el negocio |
| 5 | 30 min | Puntos de corte y preaprobados |
| 6 | 10 min | Ejercicios |
"""),
("code", SETUP + """
import warnings; warnings.filterwarnings("ignore")
from optbinning import BinningProcess, Scorecard
from optbinning.scorecard import ScorecardMonitoring
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss, log_loss, confusion_matrix
from scipy import stats
from scipy.optimize import brentq
app = pd.read_csv(DATA / "hc_application_sintetico.csv").drop_duplicates()
app["EDAD"] = -app.DAYS_BIRTH / 365.25
app["RCI"] = app.AMT_ANNUITY / (app.AMT_INCOME_TOTAL / 12)
app["OCCUPATION_TYPE"] = app.OCCUPATION_TYPE.fillna("Sin dato")
app["MES"] = app.FECHA_SOLICITUD.str[:7]
dev = app[app.FECHA_SOLICITUD < "2025-01"].copy(); oot = app[app.FECHA_SOLICITUD >= "2025-01"].copy()
VARS = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EDAD", "RCI", "DAYS_EMPLOYED", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
        "OCCUPATION_TYPE", "CODE_GENDER", "REGION_RATING_CLIENT", "AGENCIA_ID"]
CATS = [v for v in VARS if app[v].dtype == object]
params = {"EXT_SOURCE_1": {"monotonic_trend": "descending"}, "EXT_SOURCE_2": {"monotonic_trend": "descending"}, "EXT_SOURCE_3": {"monotonic_trend": "descending"},
          "EDAD": {"monotonic_trend": "descending"}, "RCI": {"monotonic_trend": "ascending"},
          "DAYS_EMPLOYED": {"special_codes": [365243], "monotonic_trend": "auto_asc_desc"}, "AGENCIA_ID": {"cat_cutoff": 0.003, "max_n_bins": 6}}
bp = BinningProcess(VARS, categorical_variables=CATS, binning_fit_params=params, min_bin_size=0.04, max_n_bins=8)
bp.fit(dev[VARS], dev.TARGET)
W_dev, W_oot = bp.transform(dev[VARS], metric="woe"), bp.transform(oot[VARS], metric="woe")
print(f"Desarrollo 2022-2024: {len(dev):,} solicitudes, tasa de malos {dev.TARGET.mean():.2%} | Fuera de tiempo 2025: {len(oot):,}, {oot.TARGET.mean():.2%}")
print("Variables:", VARS)
"""),

# ============================================================ 1. SCORECARD
("md", """
## 1. Del modelo al scorecard
### 1.1 Escalamiento por PDO
Con WoE $= \\ln(\\%buenos/\\%malos)$ y la logística $\\ln\\frac{p}{1-p} = \\alpha + \\sum_j \\beta_j\\, WoE_j$ (donde $p$ = probabilidad de **malo**), los odds **buenos:malos** cumplen $\\ln(\\text{odds}) = -(\\alpha + \\sum_j \\beta_j WoE_j)$.

El score es una transformación lineal de esos log-odds:
$$\\text{Score} = \\text{Offset} + \\text{Factor}\\cdot\\ln(\\text{odds}) \\qquad \\text{Factor} = \\frac{PDO}{\\ln 2} \\qquad \\text{Offset} = S_0 - \\text{Factor}\\cdot\\ln(\\text{odds}_0)$$

**Convención del caso:** 600 puntos ↔ odds 50:1 y **PDO = 20** (cada 20 puntos se duplican los odds). Los puntos del atributo $i$ de la variable $j$ (con $k$ variables) son
$$\\text{Puntos}_{ij} = -\\left(\\beta_j\\, WoE_{ij} + \\frac{\\alpha}{k}\\right)\\text{Factor} + \\frac{\\text{Offset}}{k}$$
"""),
("code", """
lr = LogisticRegression(C=1e6, max_iter=5000).fit(W_dev, dev.TARGET)
alpha, beta = lr.intercept_[0], pd.Series(lr.coef_[0], index=VARS)
print("Coeficientes sobre WoE (serían −1 si cada variable estuviera sola):"); print(beta.round(3).to_string())
PDO, S0, ODDS0 = 20, 600, 50
factor = PDO / np.log(2); offset = S0 - factor * np.log(ODDS0); k = len(VARS)
filas = []
for v in VARS:
    bt = bp.get_binned_variable(v).binning_table.build().drop(index="Totals")
    for _, r in bt.iterrows():
        if r["Count"] == 0: continue
        filas.append({"Variable": v, "Tramo": str(r["Bin"]), "Clientes": int(r["Count"]), "Tasa de malos": r["Event rate"], "WoE": r["WoE"],
                      "Puntos": -(beta[v] * r["WoE"] + alpha / k) * factor + offset / k})
tabla = pd.DataFrame(filas)
print(f"\\nFactor = {factor:.3f} | Offset = {offset:.2f} | Offset/k = {offset / k:.2f}")
tabla[tabla.Variable.isin(["EXT_SOURCE_2", "DAYS_EMPLOYED", "NAME_INCOME_TYPE"])].style.format({"Tasa de malos": "{:.1%}", "WoE": "{:+.3f}", "Puntos": "{:.1f}"}).hide(axis="index")
"""),
("code", """
def score_manual(W):
    return offset + factor * (-(alpha + W.values @ beta.values))
s_dev, s_oot = score_manual(W_dev), score_manual(W_oot)
puntos_oot = pd.DataFrame({v: -(beta[v] * W_oot[v].values + alpha / k) * factor + offset / k for v in VARS}, index=oot.index)
print(f"Diferencia máxima entre la suma de puntos y la fórmula: {np.abs(puntos_oot.sum(axis=1).values - s_oot).max():.2e}")
sc = Scorecard(binning_process=bp, estimator=LogisticRegression(C=1e6, max_iter=5000), scaling_method="pdo_odds",
               scaling_method_params={"pdo": PDO, "odds": ODDS0, "scorecard_points": S0}, intercept_based=False, reverse_scorecard=False)
sc.fit(dev[VARS], dev.TARGET)
s_ob = sc.score(oot[VARS])
print(f"Correlación score manual vs. optbinning.Scorecard: {np.corrcoef(s_oot, s_ob)[0, 1]:.6f} | medias {s_oot.mean():.1f} vs. {s_ob.mean():.1f}")
# Verificación de la escala: log-odds observados por tramo de score vs. la recta teórica
g = pd.DataFrame({"s": s_dev, "y": dev.TARGET.values}).assign(t=lambda d: pd.qcut(d.s, 20, labels=False)).groupby("t").agg(s=("s", "mean"), b=("y", "sum"), n=("y", "size"))
g["lnodds"] = np.log((g.n - g.b) / g.b)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
ax[0].hist(s_dev[dev.TARGET == 0], bins=50, alpha=.6, color=VERDE, density=True, label="Buenos"); ax[0].hist(s_dev[dev.TARGET == 1], bins=50, alpha=.6, color=ROJO, density=True, label="Malos")
ax[0].set_xlabel("Score (más alto = menos riesgo)"); ax[0].legend(); ax[0].set_title("Distribución del score por resultado (desarrollo)")
xs = np.linspace(g.s.min() - 5, g.s.max() + 5, 50)
ax[1].plot(g.s, g.lnodds, "o", color=AZUL, label="ln(odds) observado (20 tramos)"); ax[1].plot(xs, (xs - offset) / factor, color=ROJO, lw=2, label="recta teórica: (score − offset)/factor")
for sc_, od in [(560, 12.5), (600, 50)]:
    ax[1].annotate(f"{sc_} pts ↔ {od}:1", (sc_, np.log(od)), xytext=(sc_ - 45, np.log(od) + .4), arrowprops=dict(arrowstyle="->", color=GRIS), fontsize=10)
ax[1].set_xlabel("Score"); ax[1].set_ylabel("ln(odds buenos:malos)"); ax[1].legend(); ax[1].set_title("Verificación de la escala: +20 puntos = odds × 2")
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** los log-odds observados caen sobre la recta teórica: el score **es** una escala de log-odds. Subir 20 puntos duplica los odds; 560 puntos equivalen a 12,5:1 (PD ≈ 7,4 %), cerca del promedio de la cartera.

### 1.2 Ejemplo: el score de un cliente, variable por variable
"""),
("code", """
rng_pts = tabla.groupby("Variable").Puntos.agg(["min", "max"]); rng_pts["rango"] = rng_pts["max"] - rng_pts["min"]
rng_pts = rng_pts.sort_values("rango", ascending=False)
ordenado = np.argsort(s_oot)
cli_a, cli_r = oot.index[ordenado[int(len(oot) * .80)]], oot.index[ordenado[int(len(oot) * .03)]]
def ficha(idx):
    f = pd.DataFrame({"Valor": oot.loc[idx, VARS].astype(str).str[:22], "WoE": W_oot.loc[idx, VARS].values, "Coeficiente": beta.values, "Puntos": puntos_oot.loc[idx, VARS].values}, index=VARS)
    s = f.Puntos.sum(); odds_ = np.exp((s - offset) / factor)
    return f, s, odds_
for nombre, idx in [("Cliente A (percentil 80 del score)", cli_a), ("Cliente B (percentil 3 del score)", cli_r)]:
    f, s, od = ficha(idx)
    print(f"{nombre}: score {s:.0f} = suma de puntos | odds {od:.1f}:1 | PD de la escala {1 / (1 + od):.2%} | resultado real: {'malo' if oot.loc[idx, 'TARGET'] else 'bueno'}")
display(ficha(cli_a)[0].join(ficha(cli_r)[0][["Valor", "Puntos"]], rsuffix=" B").style.format({"WoE": "{:+.3f}", "Coeficiente": "{:.3f}", "Puntos": "{:.1f}", "Puntos B": "{:.1f}"}))
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
ax[0].barh(rng_pts.index[::-1], rng_pts.rango[::-1], color=AZUL); ax[0].set_title("Rango de puntos por variable (máx. − mín.)"); ax[0].set_xlabel("puntos")
fa, fb = ficha(cli_a)[0].Puntos, ficha(cli_r)[0].Puntos
orden = rng_pts.index[::-1]; yy = np.arange(len(orden))
ax[1].barh(yy + .2, fa[orden], .4, color=VERDE, label=f"Cliente A: {fa.sum():.0f} pts"); ax[1].barh(yy - .2, fb[orden], .4, color=ROJO, label=f"Cliente B: {fb.sum():.0f} pts")
ax[1].set_yticks(yy); ax[1].set_yticklabels(orden); ax[1].legend(); ax[1].set_title("Puntos por variable de dos clientes"); ax[1].set_xlabel("puntos")
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** el **rango de puntos** de cada variable es su peso efectivo en el scorecard: EXT_SOURCE_2 mueve 61 puntos, la agencia 48 y EXT_SOURCE_3 42; el género o el tipo de ingreso, menos de 10. El cliente B pierde puntos sobre todo en los scores externos: esas son sus **razones de rechazo** (sección 5).

### 1.3 Escalas alternativas: la escala no cambia el ordenamiento
"""),
("code", """
def escala(s0, odds0, pdo):
    f = pdo / np.log(2); o = s0 - f * np.log(odds0)
    return o + f * (-(alpha + W_oot.values @ beta.values))
filas = []
for nombre, s_ in [("600 ↔ 50:1, PDO 20 (caso)", s_oot), ("500 ↔ 20:1, PDO 40", escala(500, 20, 40)), ("700 ↔ 100:1, PDO 50", escala(700, 100, 50))]:
    filas.append({"escala": nombre, "mínimo": s_.min(), "mediana": np.median(s_), "máximo": s_.max(), "AUC 2025": roc_auc_score(oot.TARGET, -s_)})
mm = (s_oot - s_oot.min()) / (s_oot.max() - s_oot.min()) * 1000
filas.append({"escala": "min-max 0-1000", "mínimo": mm.min(), "mediana": np.median(mm), "máximo": mm.max(), "AUC 2025": roc_auc_score(oot.TARGET, -mm)})
display(pd.DataFrame(filas).set_index("escala").style.format({"mínimo": "{:.0f}", "mediana": "{:.0f}", "máximo": "{:.0f}", "AUC 2025": "{:.4f}"}))
print(sc.table(style="summary").groupby("Variable").Points.agg(["min", "max"]).round(1).head(4))
"""),
("md", """
**Lectura:** las cuatro escalas tienen el mismo AUC: la escala es una **convención de comunicación**. Se elige una y se documenta. En `optbinning.Scorecard`: `reverse_scorecard=False` → más puntos = menos riesgo; `intercept_based=True` deja el intercepto como una constante aparte; `scaling_method="min_max"` fija un rango.

**¿Por qué los coeficientes no son −1?** Con variables correlacionadas, la regresión reduce el peso de cada una para no contar dos veces la evidencia (la idea del WoE condicional de la sesión 3). Un coeficiente positivo sobre WoE es una alerta de multicolinealidad o de tramos inestables.

## 2. Discriminación
### 2.1 Cómo se construye la curva ROC: un ejemplo con 10 clientes
"""),
("code", """
toy = pd.DataFrame({"cliente": list("ABCDEFGHIJ"), "score": [652, 631, 618, 604, 597, 585, 570, 561, 548, 530], "malo": [0, 0, 1, 0, 0, 0, 1, 0, 1, 1]})
# Rechazar si score < corte. "Positivo" = malo. Barremos el corte de arriba hacia abajo.
pts = [(0, 0)]
nb, ng = toy.malo.sum(), (1 - toy.malo).sum()
for c in sorted(toy.score.unique()):
    rech = toy.score <= c
    pts.append((((toy.malo == 0) & rech).sum() / ng, ((toy.malo == 1) & rech).sum() / nb))
pts = sorted(set(pts))
# AUC por conteo de pares: proporción de pares (bueno, malo) en que el bueno tiene mayor score
buenos, malos = toy.score[toy.malo == 0].values, toy.score[toy.malo == 1].values
pares = [(b > m) + .5 * (b == m) for b in buenos for m in malos]
print(toy.set_index("cliente").T.to_string())
print(f"\\nPares bueno-malo: {len(pares)} | concordantes: {sum(pares):.0f} | AUC = {np.mean(pares):.3f} | sklearn: {roc_auc_score(toy.malo, -toy.score):.3f} | Gini = {2 * np.mean(pares) - 1:.3f}")
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.3, 1]})
for i, r in toy.iterrows():
    ax[0].scatter(r.score, 0, s=320, color=ROJO if r.malo else VERDE, zorder=3); ax[0].text(r.score, .035, r.cliente, ha="center", fontsize=11)
ax[0].axvline(583, color=AZUL, ls="--"); ax[0].text(583, -.05, "corte 583: rechazar a la izquierda", ha="center", color=AZUL)
ax[0].set_ylim(-.08, .08); ax[0].set_yticks([]); ax[0].set_xlabel("score"); ax[0].set_title("10 clientes ordenados por score (rojo = malo)")
x, y = zip(*pts)
ax[1].plot(x, y, "o-", color=AZUL, lw=2, drawstyle="steps-post"); ax[1].fill_between(x, y, step="post", alpha=.15, color=AZUL)
ax[1].plot([0, 1], [0, 1], "--", color=GRIS); ax[1].set_xlabel("% de buenos rechazados (FPR)"); ax[1].set_ylabel("% de malos rechazados (TPR)")
ax[1].set_title(f"ROC: cada corte es un punto; área = AUC {np.mean(pares):.3f}"); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** cada punto de corte da un par (% de buenos rechazados, % de malos rechazados). Unir los puntos de todos los cortes da la curva ROC. Su área es exactamente la proporción de **pares bueno-malo bien ordenados** (estadístico de Mann-Whitney): aquí 19 de 24 pares, AUC = 0,792 (Gini 0,583). El AUC responde: *si tomo al azar un bueno y un malo, ¿con qué probabilidad el bueno tiene mejor score?*

### 2.2 El AUC según la separación de las distribuciones
"""),
("code", """
rng = np.random.default_rng(0)
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
for a_, d in zip(ax, [0.35, 1.0, 1.8]):
    g_, b_ = rng.normal(d, 1, 20000), rng.normal(0, 1, 2000)
    auc_ = roc_auc_score(np.r_[np.zeros(20000), np.ones(2000)], -np.r_[g_, b_])
    xs = np.linspace(-4, 6, 300)
    a_.fill_between(xs, stats.norm.pdf(xs, d), alpha=.45, color=VERDE, label="buenos"); a_.fill_between(xs, stats.norm.pdf(xs), alpha=.45, color=ROJO, label="malos")
    a_.set_title(f"separación {d}: AUC {auc_:.2f} | Gini {2 * auc_ - 1:.2f}"); a_.set_yticks([])
ax[0].legend(); plt.tight_layout(); plt.show()
print(f"Teoría (normales con igual varianza): AUC = Φ(d/√2) → {', '.join(f'{stats.norm.cdf(d / np.sqrt(2)):.3f}' for d in [0.35, 1.0, 1.8])}")
"""),
("md", """
### 2.3 La familia de métricas de ordenamiento en el caso
| Métrica | Definición | Relación |
|---|---|---|
| AUC | Área bajo la ROC = P(score bueno > score malo) | — |
| Gini / Accuracy Ratio / Somers' D | 2·AUC − 1; área entre la CAP y la diagonal, sobre la del modelo perfecto | Equivalentes |
| KS | Máxima distancia entre las distribuciones acumuladas de buenos y malos | Un solo punto de la curva; KS ≤ Gini |
| Lift / captura | Tasa de malos del decil peor ÷ tasa promedio; % de malos en el peor X % | Lectura de negocio |
| Divergencia | $(\\mu_b-\\mu_m)^2 / \\tfrac{1}{2}(\\sigma_b^2+\\sigma_m^2)$ | Supone normalidad |
"""),
("code", """
def metricas(y, s):
    auc = roc_auc_score(y, -s)
    ks = stats.ks_2samp(s[y == 0], s[y == 1]).statistic
    dec = pd.qcut(s, 10, labels=False); top = y[dec == 0].mean() / y.mean()
    div = (s[y == 0].mean() - s[y == 1].mean()) ** 2 / (.5 * (s[y == 0].var() + s[y == 1].var()))
    cap10 = y[s <= np.quantile(s, .1)].sum() / y.sum()
    return {"AUC": auc, "Gini": 2 * auc - 1, "KS": ks, "Lift decil peor": top, "% malos en el 10 % peor": cap10, "Divergencia": div}
disc = pd.DataFrame({"Desarrollo (2022-2024)": metricas(dev.TARGET.values, s_dev), "Fuera de tiempo (2025)": metricas(oot.TARGET.values, s_oot)}).T
display(disc.style.format({"AUC": "{:.3f}", "Gini": "{:.3f}", "KS": "{:.3f}", "Lift decil peor": "{:.2f}", "% malos en el 10 % peor": "{:.1%}", "Divergencia": "{:.2f}"}))
def cap(y, s):
    o = np.argsort(s); yy = y[o]
    return np.r_[0, np.arange(1, len(y) + 1) / len(y)], np.r_[0, np.cumsum(yy) / yy.sum()]
y_o = oot.TARGET.values
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
for nombre, y_, s_, c in [("Desarrollo", dev.TARGET.values, s_dev, AZUL), ("2025", y_o, s_oot, ORO)]:
    fpr, tpr, _ = roc_curve(y_, -s_); ax[0].plot(fpr, tpr, color=c, lw=2, label=f"{nombre}: AUC {roc_auc_score(y_, -s_):.3f}")
    x_, y_c = cap(y_, s_); ax[1].plot(x_, y_c, color=c, lw=2, label=nombre)
x_, y_c = cap(y_o, s_oot); br = y_o.mean(); ax[1].plot([0, br, 1], [0, 1, 1], color=GRIS, lw=1.5, label="modelo perfecto")
ax[0].plot([0, 1], [0, 1], "--", color=GRIS); ax[0].set_title("Curva ROC"); ax[0].legend(); ax[0].set_xlabel("% buenos rechazados"); ax[0].set_ylabel("% malos rechazados")
ax[1].plot([0, 1], [0, 1], "--", color=GRIS); ax[1].set_title("Curva CAP: Gini = AR"); ax[1].set_xlabel("% de la población (score más bajo primero)"); ax[1].set_ylabel("% de malos capturados"); ax[1].legend()
ss = np.sort(s_oot); Fg = np.searchsorted(np.sort(s_oot[y_o == 0]), ss, side="right") / (y_o == 0).sum(); Fb = np.searchsorted(np.sort(s_oot[y_o == 1]), ss, side="right") / y_o.sum()
i_ks = np.argmax(Fb - Fg)
ax[2].plot(ss, Fb, color=ROJO, lw=2, label="malos (acumulado)"); ax[2].plot(ss, Fg, color=VERDE, lw=2, label="buenos (acumulado)")
ax[2].vlines(ss[i_ks], Fg[i_ks], Fb[i_ks], color=AZUL, lw=3, label=f"KS = {Fb[i_ks] - Fg[i_ks]:.3f} en score {ss[i_ks]:.0f}")
ax[2].set_title("KS (2025)"); ax[2].set_xlabel("score"); ax[2].legend(); plt.tight_layout(); plt.show()
s_ks = ss[i_ks]
"""),
("code", """
# Tabla de ganancias (gains table) por deciles de score, 2025
tg = pd.DataFrame({"s": s_oot, "y": y_o}).assign(decil=lambda d: pd.qcut(d.s, 10, labels=[f"D{i}" for i in range(1, 11)]))
gt = tg.groupby("decil", observed=True).agg(score_min=("s", "min"), score_max=("s", "max"), clientes=("y", "size"), malos=("y", "sum"))
gt["tasa de malos"] = gt.malos / gt.clientes
gt["% malos acum."] = gt.malos.cumsum() / gt.malos.sum(); gt["% buenos acum."] = (gt.clientes - gt.malos).cumsum() / (gt.clientes - gt.malos).sum()
gt["KS"] = gt["% malos acum."] - gt["% buenos acum."]; gt["lift"] = gt["tasa de malos"] / y_o.mean()
gt.style.format({"score_min": "{:.0f}", "score_max": "{:.0f}", "tasa de malos": "{:.2%}", "% malos acum.": "{:.1%}", "% buenos acum.": "{:.1%}", "KS": "{:.3f}", "lift": "{:.2f}"})
"""),
("md", """
### 2.4 Interpretación: intervalo de confianza, estabilidad y población evaluada
"""),
("code", """
rng = np.random.default_rng(1)
def auc_ic(y, s, B=300):
    n = len(y); a = [roc_auc_score(y[i], -s[i]) for i in (rng.integers(0, n, n) for _ in range(B))]
    return np.percentile(a, [2.5, 97.5])
app["SCORE"] = score_manual(bp.transform(app[VARS], metric="woe")); app["TRIM"] = pd.PeriodIndex(app.FECHA_SOLICITUD.str[:7], freq="M").asfreq("Q").astype(str)
filas = []
for t, d in app.groupby("TRIM"):
    lo, hi = auc_ic(d.TARGET.values, d.SCORE.values, 200)
    filas.append({"trimestre": t, "n": len(d), "tasa de malos": d.TARGET.mean(), "AUC": roc_auc_score(d.TARGET, -d.SCORE), "lo": lo, "hi": hi})
aq = pd.DataFrame(filas)
fig, ax = plt.subplots(figsize=(13, 4.2))
cols = [AZUL if t < "2025" else ORO for t in aq.trimestre]
ax.errorbar(range(len(aq)), aq.AUC, yerr=[aq.AUC - aq.lo, aq.hi - aq.AUC], fmt="none", ecolor=GRIS, capsize=4)
ax.scatter(range(len(aq)), aq.AUC, c=cols, s=60, zorder=3); ax.axhline(.7, color=ROJO, ls=":", label="umbral usual de aceptación (0,70)")
ax.set_ylim(.68, .85); ax.set_xticks(range(len(aq))); ax.set_xticklabels(aq.trimestre, rotation=45); ax.set_ylabel("AUC (IC 95 % bootstrap)"); ax.legend(loc="lower left")
ax.set_title("AUC por trimestre de originación (azul: desarrollo; oro: fuera de tiempo)"); plt.tight_layout(); plt.show()
lo, hi = auc_ic(y_o, s_oot)
aprob = s_oot >= np.quantile(s_oot, .3)
print(f"AUC 2025 = {roc_auc_score(y_o, -s_oot):.3f}, IC 95 % [{lo:.3f}; {hi:.3f}]")
print(f"AUC solo en el 70 % aprobado (población truncada): {roc_auc_score(y_o[aprob], -s_oot[aprob]):.3f}  <- el mismo modelo parece peor en una población más homogénea")
p_raw = lr.predict_proba(W_oot)[:, 1]
print(f"AUC del score: {roc_auc_score(y_o, -s_oot):.4f} | de la PD: {roc_auc_score(y_o, p_raw):.4f} | de la PD al cuadrado: {roc_auc_score(y_o, p_raw ** 2):.4f}  <- invariante a transformaciones monótonas")
"""),
("md", """
**Lectura:**
- **Por qué el AUC es la métrica estándar:** no depende de un punto de corte, no depende de la tasa de malos (compara pares), es invariante a cualquier transformación monótona del score (por eso **no mide calibración**) y tiene una interpretación probabilística directa. Gini = 2·AUC − 1 es la misma información en una escala de 0 a 1 que se usa en la banca (Accuracy Ratio).
- **Referencias habituales** en originación minorista: Gini < 0,40 débil; 0,40-0,60 bueno; > 0,60 muy bueno (sospechar fuga de información). Los umbrales dependen del producto y de la disponibilidad de buró.
- **Cuidados:** el AUC de una población truncada (solo aprobados) es menor; comparar AUC solo sobre la misma población y período; reportar siempre el intervalo de confianza; un AUC alto no dice nada sobre el nivel de la PD.

## 3. Calibración
### 3.1 Score de Brier, su descomposición y la recalibración
El **score de Brier** es el error cuadrático de la probabilidad: $BS = \\frac{1}{n}\\sum (p_i - y_i)^2$. La descomposición de Murphy (1973), agrupando por tramos de PD, separa tres componentes:
$$BS = \\underbrace{\\tfrac{1}{n}\\sum_k n_k(\\bar p_k-\\bar y_k)^2}_{\\text{confiabilidad (calibración, menor es mejor)}} - \\underbrace{\\tfrac{1}{n}\\sum_k n_k(\\bar y_k-\\bar y)^2}_{\\text{resolución (discriminación, mayor es mejor)}} + \\underbrace{\\bar y(1-\\bar y)}_{\\text{incertidumbre}}$$
El **Brier skill score** $BSS = 1 - BS/\\bar y(1-\\bar y)$ compara contra predecir la tasa promedio a todos.

**Métodos de recalibración** (ajustados en el 1S-2025, evaluados en el 2S-2025): (a) **intercepto**: desplaza el logit para que la PD media iguale la tendencia central objetivo; (b) **Platt / calibración logística**: logit$(y) = a + b\\cdot$logit$(p)$; (c) **isotónica**: función monótona no paramétrica; (d) **escala maestra**: se asigna a cada grado de score la tasa observada.
"""),
("code", """
p_dev, p_oot = lr.predict_proba(W_dev)[:, 1], lr.predict_proba(W_oot)[:, 1]
logit = lambda p: np.log(p / (1 - p)); sigm = lambda z: 1 / (1 + np.exp(-z))
print(f"Desarrollo: PD media {p_dev.mean():.2%} vs. observada {dev.TARGET.mean():.2%}")
print(f"2025:       PD media {p_oot.mean():.2%} vs. observada {oot.TARGET.mean():.2%}   <- 2025 es un año más benigno")
cal = (oot.FECHA_SOLICITUD < "2025-07").values; ev = ~cal
y_cal, y_ev = y_o[cal], y_o[ev]
delta = brentq(lambda d: sigm(logit(p_oot[cal]) + d).mean() - y_cal.mean(), -3, 3); p_int = sigm(logit(p_oot) + delta)
platt = LogisticRegression(C=1e6).fit(logit(p_oot[cal]).reshape(-1, 1), y_cal); p_platt = platt.predict_proba(logit(p_oot).reshape(-1, 1))[:, 1]
iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p_oot[cal], y_cal); p_iso = iso.predict(p_oot)
grados = np.quantile(s_dev, np.linspace(0, 1, 11)[1:-1])
g_oot = np.digitize(s_oot, grados)
pd_grado = pd.Series(y_cal).groupby(g_oot[cal]).mean(); p_esc = pd_grado.reindex(g_oot).values
print(f"Recalibración de intercepto: δ = {delta:+.3f} | Platt: a = {platt.intercept_[0]:+.3f}, b = {platt.coef_[0][0]:.3f}")
def murphy(y, p, nb=10):
    t = pd.DataFrame({"p": p, "y": y}).assign(k=lambda d: pd.qcut(d.p.rank(method="first"), nb, labels=False)).groupby("k").agg(n=("y", "size"), p=("p", "mean"), y=("y", "mean"))
    rel = (t.n * (t.p - t.y) ** 2).sum() / len(y); res = (t.n * (t.y - y.mean()) ** 2).sum() / len(y); unc = y.mean() * (1 - y.mean())
    return rel, res, unc
def hl_spieg(y, p):
    g = pd.DataFrame({"p": p, "y": y, "d": pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)}).groupby("d").agg(O=("y", "sum"), E=("p", "sum"), n=("y", "size"))
    hl = (((g.O - g.E) ** 2) / (g.E * (1 - g.E / g.n))).sum()
    z = ((y - p) * (1 - 2 * p)).sum() / np.sqrt(((1 - 2 * p) ** 2 * p * (1 - p)).sum())
    return hl, stats.chi2.sf(hl, 8), z, 2 * stats.norm.sf(abs(z))
filas = []
for nombre, pp in [("Original (desarrollo)", p_oot), ("Intercepto", p_int), ("Platt", p_platt), ("Isotónica", p_iso), ("Escala maestra (10 grados)", p_esc)]:
    q = pp[ev]; rel, res, unc = murphy(y_ev, q); hl, phl, z, pz = hl_spieg(y_ev, q); bs = brier_score_loss(y_ev, q)
    filas.append({"método": nombre, "PD media": q.mean(), "tasa observada": y_ev.mean(), "Brier": bs, "confiabilidad": rel, "resolución": res, "incertidumbre": unc,
                  "BSS": 1 - bs / unc, "log-loss": log_loss(y_ev, q), "HL p-valor": phl, "Spiegelhalter p": pz, "AUC": roc_auc_score(y_ev, q)})
calt = pd.DataFrame(filas).set_index("método")
display(calt.style.format({"PD media": "{:.2%}", "tasa observada": "{:.2%}", "Brier": "{:.5f}", "confiabilidad": "{:.5f}", "resolución": "{:.5f}", "incertidumbre": "{:.5f}",
                           "BSS": "{:.3f}", "log-loss": "{:.4f}", "HL p-valor": "{:.3f}", "Spiegelhalter p": "{:.3f}", "AUC": "{:.4f}"}))
"""),
("code", """
fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
for nombre, pp, c, m in [("Original", p_oot, ROJO, "o"), ("Intercepto", p_int, AZUL, "s"), ("Isotónica", p_iso, VERDE, "^")]:
    g = pd.DataFrame({"p": pp[ev], "y": y_ev}).assign(d=lambda t: pd.qcut(t.p, 10, labels=False, duplicates="drop")).groupby("d").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    se = np.sqrt(g.y * (1 - g.y) / g.n)
    ax[0].errorbar(g.p, g.y, yerr=1.96 * se, fmt=m + "-", color=c, label=nombre, capsize=3)
ax[0].plot([0, .35], [0, .35], "--", color=GRIS, label="calibración perfecta"); ax[0].set_xlabel("PD media predicha (decil)"); ax[0].set_ylabel("tasa de malos observada")
ax[0].legend(); ax[0].set_title("Diagrama de confiabilidad (2S-2025)")
ins = ax[0].inset_axes([.62, .08, .35, .25]); ins.hist(p_oot[ev], bins=40, color=GRIS); ins.set_title("distribución de la PD", fontsize=8); ins.tick_params(labelsize=7)
xs = np.linspace(.002, .5, 300); xo = np.sort(p_oot)
ax[1].plot(xs, sigm(logit(xs) + delta), color=AZUL, lw=2, label="Intercepto")
ax[1].plot(xs, platt.predict_proba(logit(xs).reshape(-1, 1))[:, 1], color=ORO, lw=2, label="Platt")
ax[1].plot(xs, iso.predict(xs), color=VERDE, lw=2, label="Isotónica")
ax[1].step(np.sort(p_oot), p_esc[np.argsort(p_oot)], color=ROJO, lw=1.5, where="post", label="Escala maestra")
ax[1].plot([0, .5], [0, .5], "--", color=GRIS); ax[1].set_xlim(0, .5); ax[1].set_ylim(0, .5)
ax[1].set_xlabel("PD original"); ax[1].set_ylabel("PD recalibrada"); ax[1].legend(); ax[1].set_title("Funciones de recalibración (ajustadas en 1S-2025)")
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** el modelo original sobreestima la PD de 2025 en todos los deciles. Las cuatro recalibraciones corrigen el nivel; el **intercepto** no cambia el orden (mismo AUC) y es la más usada porque preserva el scorecard aprobado. La isotónica y la escala maestra son escalonadas y pueden crear empates o sobreajustar con pocos datos.

### 3.2 Pruebas de calibración por grado: binomial y Jeffreys
La prueba de Jeffreys (usada por el BCE en la validación de modelos IRB) construye un intervalo bayesiano para la tasa de malos de cada grado: $DR \\sim Beta(D + \\tfrac12,\\; N - D + \\tfrac12)$. Si la PD del grado queda **debajo** del intervalo, la PD está subestimada.
"""),
("code", """
pd_dev_grado = pd.Series(dev.TARGET.values).groupby(np.digitize(s_dev, grados)).mean()
filas = []
for gk in range(10):
    m = g_oot == gk; N, D = m.sum(), y_o[m].sum(); PDg = pd_dev_grado[gk]
    lo, hi = stats.beta.ppf([.025, .975], D + .5, N - D + .5)
    pbin = stats.binom.sf(D - 1, N, PDg)
    filas.append({"grado": f"G{gk + 1}" + (" (mejor)" if gk == 9 else " (peor)" if gk == 0 else ""), "N": N, "malos": D, "PD del grado (desarrollo)": PDg, "tasa observada 2025": D / N,
                  "Jeffreys 2,5 %": lo, "Jeffreys 97,5 %": hi, "p binomial (H0: PD correcta, cola superior)": pbin,
                  "resultado": "PD subestimada" if PDg < lo else ("PD sobreestimada" if PDg > hi else "consistente")})
pd.DataFrame(filas).set_index("grado").style.format({"PD del grado (desarrollo)": "{:.2%}", "tasa observada 2025": "{:.2%}", "Jeffreys 2,5 %": "{:.2%}", "Jeffreys 97,5 %": "{:.2%}", "p binomial (H0: PD correcta, cola superior)": "{:.3f}"})
"""),
("md", """
**Lectura:** con la PD de desarrollo (escala de largo plazo), 2025 muestra tasas menores en casi todos los grados: la PD es **conservadora**, no subestimada. Para el capital (TTC) eso puede ser aceptable; para provisiones NIIF 9 (PIT) no.

### 3.3 Cosechas y bandas de Vasicek: ¿cómo se ve una base calibrada?
La prueba binomial supone que los incumplimientos son **independientes**. En la realidad, todos los clientes dependen del ciclo económico. El modelo de Vasicek (1987, 2002), base de la fórmula de Basilea II, introduce un factor sistémico $Z$ con correlación $\\rho$:
$$DR \\mid Z = \\Phi\\left(\\frac{\\Phi^{-1}(PD) - \\sqrt{\\rho}\\,Z}{\\sqrt{1-\\rho}}\\right) \\qquad \\Rightarrow \\qquad q_\\alpha(DR) = \\Phi\\left(\\frac{\\Phi^{-1}(PD) + \\sqrt{\\rho}\\,\\Phi^{-1}(\\alpha)}{\\sqrt{1-\\rho}}\\right)$$
Si $\\Phi^{-1}(DR_t)$ fluctúa con varianza $\\rho/(1-\\rho)$, podemos **estimar** $\\rho$ con la serie de tasas de malos de las cosechas y construir bandas para la tasa observada de cada cosecha mensual (sumando también el ruido binomial de una cosecha finita).
"""),
("code", """
W_all = bp.transform(app[VARS], metric="woe"); app["PD"] = lr.predict_proba(W_all)[:, 1]
coh = app.groupby("MES").agg(n=("TARGET", "size"), RD=("TARGET", "mean"), PD=("PD", "mean")).reset_index()
# rho por momentos: var(Φ⁻¹(RD)) ≈ ρ/(1−ρ), descontando el ruido binomial de cosechas de ~1 250 clientes
zr = stats.norm.ppf(coh.RD); var_bin = (coh.RD * (1 - coh.RD) / coh.n / stats.norm.pdf(zr) ** 2).mean()
v = max(zr.var() - var_bin, 1e-4); rho = v / (1 + v)
print(f"ρ estimado con 48 cosechas: {rho:.3f} (Basilea, minorista 'otros', usa entre 0,03 y 0,16: más conservador)")
def bandas_vasicek(pd_, n, rho, qs=(.005, .025, .975, .995), sims=20000, seed=0):
    r = np.random.default_rng(seed); Z = r.standard_normal(sims)
    out = []
    for p, nn in zip(pd_, n):
        pc = stats.norm.cdf((stats.norm.ppf(p) - np.sqrt(rho) * Z) / np.sqrt(1 - rho))
        out.append(np.quantile(r.binomial(nn, pc) / nn, qs))
    return np.array(out)
RHO = rho
vb = bandas_vasicek(coh.PD.values, coh.n.values, RHO)
bb = np.array([stats.binom.ppf([.005, .995], n_, p_) / n_ for p_, n_ in zip(coh.PD, coh.n)])
coh["dentro99"] = (coh.RD >= vb[:, 0]) & (coh.RD <= vb[:, 3]); coh["dentro_bin"] = (coh.RD >= bb[:, 0]) & (coh.RD <= bb[:, 1])
# Versión mal calibrada: la misma PD con el logit desplazado −0,8 (subestima)
pd_sub = sigm(logit(app.PD) - .8); coh["PD_sub"] = pd_sub.groupby(app.MES).mean().values
vs = bandas_vasicek(coh.PD_sub.values, coh.n.values, RHO)
coh["dentro99_sub"] = (coh.RD >= vs[:, 0]) & (coh.RD <= vs[:, 3])
x = np.arange(len(coh)); fig, ax = plt.subplots(2, 1, figsize=(14, 9.4))
for a_, col_pd, b_, titulo in [(ax[0], "PD", vb, f"Base calibrada (TTC): PD del modelo vs. tasa observada por cosecha · ρ = {RHO:.3f}"),
                               (ax[1], "PD_sub", vs, "Base mal calibrada: la misma PD desplazada hacia abajo (subestima)")]:
    a_.fill_between(x, b_[:, 0], b_[:, 3], color=AZUL, alpha=.12, label="banda Vasicek 99 %"); a_.fill_between(x, b_[:, 1], b_[:, 2], color=AZUL, alpha=.22, label="banda Vasicek 95 %")
    a_.plot(x, coh[col_pd], color=AZUL, lw=2.5, label="PD promedio del modelo")
    fuera = ~((coh.RD >= b_[:, 0]) & (coh.RD <= b_[:, 3]))
    a_.plot(x, coh.RD, color=ORO, lw=1.5, marker="o", ms=4, label="tasa de malos observada (RD)"); a_.scatter(x[fuera], coh.RD[fuera], color=ROJO, s=60, zorder=4, label="fuera de la banda 99 %")
    a_.axvline(35.5, color=GRIS, ls=":"); a_.set_title(titulo); a_.set_ylabel("tasa"); a_.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax[0].plot(x, bb[:, 0], "--", color=ROJO, lw=1, label="banda binomial 99 % (sin factor sistémico)"); ax[0].plot(x, bb[:, 1], "--", color=ROJO, lw=1)
ax[0].legend(ncol=3, fontsize=9, loc="upper right")
for a_ in ax: a_.set_xticks(x[::3]); a_.set_xticklabels(coh.MES[::3], rotation=45)
ax[0].text(36, ax[0].get_ylim()[0] + .003, "fuera de tiempo →", color=GRIS)
plt.tight_layout(); plt.show()
print(f"Cosechas dentro de la banda Vasicek 99 %: calibrada {coh.dentro99.sum()}/48 | subestimada {coh.dentro99_sub.sum()}/48 | binomial 99 % (calibrada): {coh.dentro_bin.sum()}/48")
"""),
("code", """
app["AÑO"] = app.FECHA_SOLICITUD.str[:4]
an = app.groupby("AÑO").agg(n=("TARGET", "size"), PD=("PD", "mean"), RD=("TARGET", "mean")).reset_index()
vb_a = bandas_vasicek(an.PD.values, an.n.values, RHO)
an["Vasicek 2,5 %"], an["Vasicek 97,5 %"] = vb_a[:, 1], vb_a[:, 2]
an["binomial 2,5 %"] = [stats.binom.ppf(.025, n_, p_) / n_ for n_, p_ in zip(an.n, an.PD)]; an["binomial 97,5 %"] = [stats.binom.ppf(.975, n_, p_) / n_ for n_, p_ in zip(an.n, an.PD)]
an["resultado"] = np.where((an.RD >= an["Vasicek 2,5 %"]) & (an.RD <= an["Vasicek 97,5 %"]), "consistente", "fuera")
an.set_index("AÑO").style.format({"PD": "{:.2%}", "RD": "{:.2%}", "Vasicek 2,5 %": "{:.2%}", "Vasicek 97,5 %": "{:.2%}", "binomial 2,5 %": "{:.2%}", "binomial 97,5 %": "{:.2%}"})
"""),
("md", """
**Lectura:**
- La **tasa observada** sigue el ciclo (4 % a inicios de 2022, 11-12 % en 2023, 5-6 % en 2025), mientras que la **PD** del modelo (TTC, desarrollada sobre 2022-2024) es casi plana. Una base calibrada TTC no tiene la PD igual a la tasa observada cada mes: tiene las tasas observadas **dentro de las bandas** que admite el ciclo.
- La banda **binomial** (rojo punteado) es demasiado estrecha: supone clientes independientes y rechaza la calibración en 12 de las 48 cosechas, aunque la PD sea la correcta en promedio del ciclo. La banda de **Vasicek** incorpora la correlación con el ciclo y es la referencia correcta para evaluar una PD TTC.
- Con la PD desplazada hacia abajo, 18 cosechas (las de 2022-2024, sobre todo 2023) quedan **por encima** de la banda: es la señal de una PD subestimada, que es la más peligrosa para provisiones, capital y precios.
- Para una PD **PIT** (provisiones NIIF 9), las bandas deben construirse con la PD condicionada al ciclo, y el objetivo es que la PD siga a la tasa observada.

## 4. Análisis: discriminación vs. calibración en el negocio
Comparamos cuatro modelos en el **2S-2025** (las recalibraciones usan el 1S-2025):

| Modelo | Cómo se construye | Qué representa |
|---|---|---|
| **A1. Discrimina bien, sobreestima** | Scorecard entrenado con `class_weight="balanced"` | Práctica común (balancear clases) que destruye la calibración |
| **A2. Discrimina bien, subestima** | Scorecard con el logit desplazado −0,9 | PD calibrada a una cartera más benigna |
| **B. Calibra bien, discrimina mal** | Logística con 4 variables débiles, intercepto recalibrado | Modelo simple sin información de buró |
| **C. Discrimina y calibra** | Scorecard con intercepto recalibrado | Modelo objetivo |

**Supuestos económicos (Módulo 1):** margen neto sobre el monto de un crédito bueno 8,25 % (55 % de saldo promedio × 15 % de margen); pérdida de un crédito malo 60 % del monto (EAD 80 % × LGD 75 %). Política: **aprobar si la PD del modelo < PD de equilibrio** $= m/(m+L) = 12,1\\%$.
"""),
("code", """
MARGEN, PERDIDA, LGD, EADF = 0.55 * 0.15, 0.75 * 0.80, 0.75, 0.80
PD_EQ = MARGEN / (MARGEN + PERDIDA)
monto = oot.AMT_CREDIT.values
lr_bal = LogisticRegression(C=1e6, max_iter=5000, class_weight="balanced").fit(W_dev, dev.TARGET); p_A1 = lr_bal.predict_proba(W_oot)[:, 1]
p_A2 = sigm(logit(p_oot) - .9)
DEB = ["NAME_INCOME_TYPE", "REGION_RATING_CLIENT", "CODE_GENDER", "NAME_EDUCATION_TYPE"]
lr_deb = LogisticRegression(C=1e6, max_iter=5000).fit(W_dev[DEB], dev.TARGET); p_B0 = lr_deb.predict_proba(W_oot[DEB])[:, 1]
dB = brentq(lambda d: sigm(logit(p_B0[cal]) + d).mean() - y_cal.mean(), -3, 3); p_B = sigm(logit(p_B0) + dB)
p_C = p_int
MODELOS = {"A1. Discrimina, sobreestima": p_A1, "A2. Discrimina, subestima": p_A2, "B. Calibra, discrimina mal": p_B, "C. Discrimina y calibra": p_C}
COLS = {"A1. Discrimina, sobreestima": ORO, "A2. Discrimina, subestima": ROJO, "B. Calibra, discrimina mal": GRIS, "C. Discrimina y calibra": VERDE}
ye, me = y_ev, monto[ev]
def kpis(p):
    q = p[ev]; a = q < PD_EQ
    perdida_real = (ye * me * PERDIDA)[a].sum(); el = (q * me * PERDIDA)[a].sum()
    util = (me * np.where(ye == 0, MARGEN, -PERDIDA))[a].sum()
    rel, res, unc = murphy(ye, q)
    return {"AUC": roc_auc_score(ye, q), "Gini": 2 * roc_auc_score(ye, q) - 1, "PD media": q.mean(), "tasa observada": ye.mean(), "Brier": brier_score_loss(ye, q), "confiabilidad": rel,
            "aprobación": a.mean(), "tasa de malos aprobados": ye[a].mean(), "buenos rechazados": ((ye == 0) & ~a).sum(), "malos aprobados": (ye[a] == 1).sum(),
            "utilidad realizada (S/ MM)": util / 1e6, "pérdida esperada (S/ MM)": el / 1e6, "pérdida real (S/ MM)": perdida_real / 1e6, "cobertura EL/pérdida": el / perdida_real}
res4 = pd.DataFrame({k_: kpis(v_) for k_, v_ in MODELOS.items()}).T
display(res4.style.format({"AUC": "{:.3f}", "Gini": "{:.3f}", "PD media": "{:.2%}", "tasa observada": "{:.2%}", "Brier": "{:.4f}", "confiabilidad": "{:.4f}", "aprobación": "{:.1%}",
                           "tasa de malos aprobados": "{:.2%}", "buenos rechazados": "{:,.0f}", "malos aprobados": "{:,.0f}", "utilidad realizada (S/ MM)": "{:.2f}",
                           "pérdida esperada (S/ MM)": "{:.2f}", "pérdida real (S/ MM)": "{:.2f}", "cobertura EL/pérdida": "{:.2f}"}))
fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
for nombre, p in MODELOS.items():
    q = p[ev]; fpr, tpr, _ = roc_curve(ye, q); ax[0].plot(fpr, tpr, color=COLS[nombre], lw=2, label=f"{nombre}: AUC {roc_auc_score(ye, q):.3f}")
    g = pd.DataFrame({"p": q, "y": ye}).assign(d=lambda t: pd.qcut(t.p.rank(method="first"), 10, labels=False)).groupby("d").mean()
    ax[1].plot(g.p, g.y, "o-", color=COLS[nombre], lw=2, label=nombre)
ax[0].plot([0, 1], [0, 1], "--", color=GRIS); ax[0].legend(fontsize=9); ax[0].set_title("Discriminación: ROC (2S-2025)"); ax[0].set_xlabel("% buenos rechazados"); ax[0].set_ylabel("% malos rechazados")
ax[1].plot([0, .6], [0, .6], "--", color=GRIS); ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].legend(fontsize=9)
ax[1].set_title("Calibración por deciles (escala log)"); ax[1].set_xlabel("PD media predicha"); ax[1].set_ylabel("tasa observada"); plt.tight_layout(); plt.show()
"""),
("code", """
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
nombres = list(MODELOS); cc = [COLS[n] for n in nombres]; et = [n.split(".")[0] for n in nombres]
ax[0].bar(et, res4["utilidad realizada (S/ MM)"], color=cc); ax[0].set_title("Utilidad realizada de la política (S/ MM)"); ax[0].axhline(0, color="k", lw=.8)
ax[1].bar(et, res4["aprobación"] * 100, color=cc); ax2 = ax[1].twinx(); ax2.plot(et, res4["tasa de malos aprobados"] * 100, "o-", color=AZUL, lw=2); ax2.set_ylabel("tasa de malos aprobados (%)", color=AZUL)
ax[1].set_title("Aprobación (barras, %) y tasa de malos (línea)"); ax[1].set_ylabel("aprobación (%)"); ax2.grid(False)
ax[2].bar(et, res4["cobertura EL/pérdida"], color=cc); ax[2].axhline(1, color="k", ls="--"); ax[2].set_title("Pérdida esperada / pérdida real (provisión)")
for a_ in ax: a_.tick_params(axis="x", labelsize=11)
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura del impacto:**
- **A1 (sobreestima):** ordena igual de bien que C, pero con una PD media de ~38 % solo el 13 % pasa la política: rechaza miles de buenos clientes, pierde volumen y utilidad y constituye provisiones muy por encima de la pérdida real. Un modelo entrenado con clases balanceadas **debe recalibrarse** antes de usarse para decisiones.
- **A2 (subestima):** aprueba a casi todos, incluidos clientes con PD real por encima del equilibrio; la provisión cubre solo una fracción de la pérdida real y el precio no cubre el riesgo. Es el error más peligroso: la pérdida aparece después, cuando la cartera ya está colocada.
- **B (discrimina mal):** el nivel promedio es correcto, pero no separa a los clientes: aprueba al 98 % porque casi nadie supera el 12,1 %, la tasa de malos aprobados es la más alta y la provisión cubre solo ~80 % de la pérdida de los aprobados, porque los clientes riesgosos reciben una PD cercana al promedio. La calibración global perfecta no salva a un modelo que no ordena.
- **C:** la única que maximiza la utilidad con una provisión que cubre la pérdida.

### 4.1 Precio basado en riesgo y selección adversa
Supongamos que el banco fija una **prima de riesgo** = PD × pérdida, y que un competidor usa el modelo C. Cada cliente toma la oferta más barata. ¿Qué cartera se queda el banco con cada modelo?
"""),
("code", """
prima = {n: p[ev] * PERDIDA for n, p in MODELOS.items()}
filas = []
for n in ["A2. Discrimina, subestima", "B. Calibra, discrimina mal"]:
    gana = prima[n] < prima["C. Discrimina y calibra"]
    ing = prima[n][gana] * me[gana]; perd = (ye * me * PERDIDA)[gana]
    filas.append({"modelo del banco": n, "% del mercado que gana": gana.mean(), "tasa de malos de su cartera": ye[gana].mean(), "PD esperada de su cartera": MODELOS[n][ev][gana].mean(),
                  "prima cobrada (S/ MM)": ing.sum() / 1e6, "pérdida real (S/ MM)": perd.sum() / 1e6, "resultado de riesgo (S/ MM)": (ing.sum() - perd.sum()) / 1e6})
display(pd.DataFrame(filas).set_index("modelo del banco").style.format({"% del mercado que gana": "{:.1%}", "tasa de malos de su cartera": "{:.2%}", "PD esperada de su cartera": "{:.2%}",
                                                                    "prima cobrada (S/ MM)": "{:.2f}", "pérdida real (S/ MM)": "{:.2f}", "resultado de riesgo (S/ MM)": "{:.2f}"}))
dC = pd.qcut(pd.Series(p_C[ev]).rank(method="first"), 10, labels=False)
t = pd.DataFrame({"d": dC, "real": ye * PERDIDA, "B": prima["B. Calibra, discrimina mal"], "C": prima["C. Discrimina y calibra"]}).groupby("d").mean() * 100
fig, ax = plt.subplots(figsize=(11, 4.4)); xx = np.arange(10)
ax.bar(xx - .2, t.B, .4, color=GRIS, label="prima del modelo B"); ax.bar(xx + .2, t.C, .4, color=VERDE, label="prima del modelo C"); ax.plot(xx, t.real, "o-", color=ROJO, lw=2, label="pérdida real")
ax.set_xticks(xx); ax.set_xticklabels([f"D{i + 1}" for i in xx]); ax.set_xlabel("decil de riesgo real (según C): D1 = menor riesgo"); ax.set_ylabel("% del monto")
ax.set_title("Subsidio cruzado: con B, los buenos clientes pagan de más y los riesgosos de menos"); ax.legend(); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** con un modelo que no discrimina (B), el banco cobra a todos una prima parecida al promedio: los clientes de bajo riesgo encuentran un precio mejor en el competidor y se van; se queda con los riesgosos, a los que cobra menos de lo que pierden (**selección adversa**, la "maldición del ganador"). Con un modelo que subestima (A2), gana más mercado justamente por ser más barato, y pierde dinero en cada cliente adicional.

## 5. Puntos de corte
Trabajamos con la población de 2025 y la PD recalibrada (intercepto). Rechazar si el score es menor que el corte.
### 5.1 La curva de estrategia y la tasa de malos marginal
"""),
("code", """
cortes = np.arange(np.floor(np.percentile(s_oot, 1)), np.ceil(np.percentile(s_oot, 90)), 1.0)
def politica(c, s=s_oot, y=y_o, m=monto):
    a = s >= c
    return {"corte": c, "aprobación": a.mean(), "tasa de malos aprobados": y[a].mean() if a.any() else np.nan, "malos rechazados": y[~a].sum() / y.sum(),
            "buenos rechazados": ((y == 0) & ~a).sum() / (y == 0).sum(), "utilidad (S/ MM)": (m * np.where(y == 0, MARGEN, -PERDIDA))[a].sum() / 1e6}
curva = pd.DataFrame([politica(c) for c in cortes])
# tasa de malos marginal: clientes en una ventana de ±5 puntos alrededor del corte
marg = np.array([y_o[np.abs(s_oot - c) <= 5].mean() for c in cortes]); pd_marg = np.array([p_C[np.abs(s_oot - c) <= 5].mean() for c in cortes])
c_marg = cortes[np.argmax(pd_marg < PD_EQ)]
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
ax[0].plot(curva.aprobación * 100, curva["tasa de malos aprobados"] * 100, color=AZUL, lw=2.5)
for c_ in [520, 540, 560, 580]:
    r = curva.loc[(curva.corte - c_).abs().idxmin()]; ax[0].plot(r.aprobación * 100, r["tasa de malos aprobados"] * 100, "o", color=ROJO); ax[0].annotate(f"corte {c_}", (r.aprobación * 100, r["tasa de malos aprobados"] * 100), xytext=(-60, 8), textcoords="offset points")
ax[0].set_xlabel("tasa de aprobación (%)"); ax[0].set_ylabel("tasa de malos de los aprobados (%)"); ax[0].set_title("Curva de estrategia (2025): volumen vs. riesgo")
ax[1].plot(cortes, marg * 100, color=ORO, lw=1.5, label="tasa de malos marginal observada (±5 pts)"); ax[1].plot(cortes, pd_marg * 100, color=AZUL, lw=2, label="PD marginal recalibrada")
ax[1].plot(cortes, curva["tasa de malos aprobados"] * 100, color=VERDE, lw=2, label="tasa de malos promedio de los aprobados")
ax[1].axhline(PD_EQ * 100, color=ROJO, ls="--", label=f"PD de equilibrio {PD_EQ:.1%}"); ax[1].axvline(c_marg, color=ROJO, ls=":")
ax[1].set_xlabel("corte"); ax[1].set_ylabel("%"); ax[1].legend(fontsize=9); ax[1].set_title(f"Marginal vs. promedio: el corte de equilibrio es {c_marg:.0f}")
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** la **tasa de malos promedio** de los aprobados es baja aunque el **cliente marginal** (el que está en el corte) tenga una PD muy superior. La decisión de mover el corte se toma con la tasa **marginal**: conviene aprobar un cliente adicional mientras su PD sea menor que la PD de equilibrio $m/(m+L)$, es decir, mientras sus odds buenos:malos superen $L/m$ = 7,3:1.

### 5.2 Seis metodologías para fijar el corte
"""),
("code", """
def corte_para(cond):
    ok = curva[cond(curva)]
    return ok.corte.min() if len(ok) else np.nan
c_apetito = corte_para(lambda d: d["tasa de malos aprobados"] <= 0.04)
c_volumen = curva.loc[(curva.aprobación - 0.80).abs().idxmin(), "corte"]
c_util = curva.loc[curva["utilidad (S/ MM)"].idxmax(), "corte"]
# RAROC con capital regulatorio de Basilea (minorista 'otros')
def k_basel(pd_, lgd=LGD):
    pd_ = np.clip(pd_, 3e-4, .999); w = (1 - np.exp(-35 * pd_)) / (1 - np.exp(-35)); r = .03 * w + .16 * (1 - w)
    return lgd * (stats.norm.cdf((stats.norm.ppf(pd_) + np.sqrt(r) * stats.norm.ppf(.999)) / np.sqrt(1 - r)) - pd_)
OPEX = 0.01
raroc_cli = (MARGEN * (1 - p_C) - PERDIDA * p_C - OPEX) / (k_basel(p_C) * EADF)
HURDLE = 0.15
raroc_marg = np.array([np.nanmean(raroc_cli[np.abs(s_oot - c) <= 5]) for c in cortes])
c_raroc = cortes[np.argmax(raroc_marg >= HURDLE)]
METODOS = {"1. Apetito: tasa de malos ≤ 4 %": c_apetito, "2. Volumen: aprobación del 80 %": c_volumen, "3. KS máximo (= Youden)": round(s_ks),
           "4. Equilibrio marginal (PD = 12,1 %)": c_marg, "5. Máxima utilidad observada": c_util, f"6. RAROC marginal ≥ {HURDLE:.0%}": c_raroc}
tabm = pd.DataFrame([dict(método=k_, **politica(v_)) for k_, v_ in METODOS.items()]).set_index("método")
display(tabm.style.format({"corte": "{:.0f}", "aprobación": "{:.1%}", "tasa de malos aprobados": "{:.2%}", "malos rechazados": "{:.1%}", "buenos rechazados": "{:.1%}", "utilidad (S/ MM)": "{:.2f}"}))
fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
ax[0].plot(cortes, curva["utilidad (S/ MM)"], color=VERDE, lw=2.5)
colm = [AZUL, ORO, GRIS, ROJO, VERDE, "#6A4C93"]
for (k_, v_), c_ in zip(METODOS.items(), colm):
    ax[0].axvline(v_, color=c_, ls="--", lw=1.5, label=f"{k_.split(':')[0]}: {v_:.0f}")
ax[0].set_xlabel("corte"); ax[0].set_ylabel("utilidad 2025 (S/ MM)"); ax[0].set_title("Utilidad según el corte y los cortes de cada metodología"); ax[0].legend(fontsize=8)
ax[1].plot(cortes, raroc_marg * 100, color="#6A4C93", lw=2, label="RAROC del cliente marginal"); ax[1].axhline(HURDLE * 100, color=ROJO, ls="--", label=f"tasa mínima {HURDLE:.0%}")
ax[1].axvline(c_raroc, color=ROJO, ls=":"); ax[1].set_ylim(-60, 200); ax[1].set_xlabel("corte"); ax[1].set_ylabel("RAROC (%)"); ax[1].legend(); ax[1].set_title("RAROC con capital de Basilea (minorista 'otros')")
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura de las metodologías:**
1. **Apetito de riesgo:** el corte más bajo que mantiene la tasa de malos de los aprobados por debajo del límite del apetito (Módulo 1). Simple, comunicable; ignora la rentabilidad.
2. **Volumen:** fija la aprobación según la meta comercial; el riesgo queda como resultado.
3. **KS / Youden:** maximiza la separación estadística (TPR − FPR); ignora que un malo cuesta mucho más que lo que gana un bueno. Útil solo como referencia.
4. **Equilibrio marginal:** aprobar mientras la PD del cliente marginal sea menor que $m/(m+L)$. Es la regla económica correcta si la PD está **calibrada**.
5. **Máxima utilidad observada:** busca el máximo de la curva de utilidad con datos históricos; debe coincidir (aproximadamente) con el equilibrio marginal. Depende de los supuestos de margen y pérdida.
6. **RAROC:** exige además que el cliente marginal remunere el capital. Es más conservador que el equilibrio contable.

### 5.3 Sensibilidad e incertidumbre del corte
"""),
("code", """
margenes, perdidas = np.array([.05, .065, .0825, .10, .12]), np.array([.45, .525, .60, .675, .75])
heat = np.zeros((len(perdidas), len(margenes)))
for i, L_ in enumerate(perdidas):
    for j, m_ in enumerate(margenes):
        u = [(monto * np.where(y_o == 0, m_, -L_))[s_oot >= c].sum() for c in cortes]
        heat[i, j] = (s_oot >= cortes[int(np.argmax(u))]).mean()
rng = np.random.default_rng(2); boot = []
for _ in range(200):
    i = rng.integers(0, len(y_o), len(y_o)); vv = monto[i] * np.where(y_o[i] == 0, MARGEN, -PERDIDA); ss_ = s_oot[i]
    o = np.argsort(-ss_); cum = np.cumsum(vv[o]); boot.append(ss_[o][np.argmax(cum)])
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
im = ax[0].imshow(heat * 100, cmap="RdYlGn", origin="lower", aspect="auto")
for i in range(len(perdidas)):
    for j in range(len(margenes)): ax[0].text(j, i, f"{heat[i, j]:.0%}", ha="center", va="center", fontsize=11)
ax[0].set_xticks(range(len(margenes))); ax[0].set_xticklabels([f"{m:.2%}" for m in margenes]); ax[0].set_yticks(range(len(perdidas))); ax[0].set_yticklabels([f"{l:.1%}" for l in perdidas])
ax[0].set_xlabel("margen de un bueno (% del monto)"); ax[0].set_ylabel("pérdida de un malo (% del monto)"); ax[0].set_title("Aprobación óptima según los supuestos económicos")
ax[1].hist(boot, bins=25, color=AZUL); ax[1].axvline(c_util, color=ROJO, ls="--", label=f"corte óptimo {c_util:.0f}")
ax[1].set_title(f"Bootstrap del corte óptimo: IC 90 % [{np.percentile(boot, 5):.0f}; {np.percentile(boot, 95):.0f}]"); ax[1].set_xlabel("corte"); ax[1].legend()
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** el corte óptimo es sensible a los supuestos de margen y pérdida (por eso se acuerda con Finanzas) y tiene incertidumbre estadística de varios puntos de score. La curva de utilidad es **plana** cerca del óptimo: moverse unos puntos cambia poco la utilidad pero bastante la aprobación, lo que deja espacio a la decisión comercial.

### 5.4 Swap set: el nuevo scorecard frente a la política anterior
Comparamos con una política anterior basada solo en EXT_SOURCE_2 y EXT_SOURCE_3 (un score de buró), **a la misma tasa de aprobación**.
"""),
("code", """
VIEJO = ["EXT_SOURCE_2", "EXT_SOURCE_3"]
lr_v = LogisticRegression(C=1e6).fit(W_dev[VIEJO], dev.TARGET); s_v = -lr_v.decision_function(W_oot[VIEJO])
apr = (s_oot >= c_util).mean(); c_v = np.quantile(s_v, 1 - apr)
nuevo_ap, viejo_ap = s_oot >= c_util, s_v >= c_v
sw = pd.DataFrame({"nuevo": np.where(nuevo_ap, "aprueba", "rechaza"), "viejo": np.where(viejo_ap, "aprueba", "rechaza"), "y": y_o})
mat = sw.groupby(["viejo", "nuevo"]).y.agg(clientes="size", tasa_malos="mean")
display(mat.style.format({"tasa_malos": "{:.2%}"}))
print(f"Aprobación de ambas políticas: {apr:.1%} | tasa de malos aprobados: anterior {y_o[viejo_ap].mean():.2%} vs. nueva {y_o[nuevo_ap].mean():.2%}")
print(f"Swap-in (aprobados solo por el nuevo): {(nuevo_ap & ~viejo_ap).sum():,} con tasa de malos {y_o[nuevo_ap & ~viejo_ap].mean():.2%}")
print(f"Swap-out (rechazados solo por el nuevo): {(~nuevo_ap & viejo_ap).sum():,} con tasa de malos {y_o[~nuevo_ap & viejo_ap].mean():.2%}")
"""),
("md", """
**Lectura:** con la misma aprobación, el nuevo scorecard **intercambia** clientes: los que entran (swap-in) tienen menos riesgo que los que salen (swap-out). Es el análisis que se presenta al comité para aprobar un cambio de score: muestra cuántos clientes cambian de decisión y por qué la nueva política es mejor. En la práctica, los rechazados por la política anterior no tienen resultado observado y requieren **inferencia de rechazados** (Módulo 8).

### 5.5 Bandas de decisión, tabla de odds y zona gris
"""),
("code", """
bandas = pd.cut(s_oot, [-np.inf, c_util - 20, c_util, c_util + 20, c_util + 40, np.inf], labels=["E: rechazo", "D: revisión", "C: aprobar con monto reducido", "B: aprobar", "A: aprobar + candidato a preaprobado"])
tb = pd.DataFrame({"banda": bandas, "y": y_o, "pd": p_C, "monto": monto}).groupby("banda", observed=True).agg(
    clientes=("y", "size"), tasa_malos=("y", "mean"), PD_recalibrada=("pd", "mean"), monto_MM=("monto", lambda m: m.sum() / 1e6))
tb["% clientes"] = tb.clientes / tb.clientes.sum(); tb["EL % (PD × 60 %)"] = tb.PD_recalibrada * PERDIDA
display(tb.style.format({"tasa_malos": "{:.2%}", "PD_recalibrada": "{:.2%}", "monto_MM": "{:,.1f}", "% clientes": "{:.1%}", "EL % (PD × 60 %)": "{:.2%}"}))
odds = pd.DataFrame({"score": np.arange(500, 681, 20)})
odds["odds buenos:malos"] = np.exp((odds.score - offset) / factor); odds["PD de la escala"] = 1 / (1 + odds["odds buenos:malos"])
odds["PD recalibrada 2025"] = sigm(logit(odds["PD de la escala"]) + delta)
odds.style.format({"odds buenos:malos": "{:,.1f}:1", "PD de la escala": "{:.2%}", "PD recalibrada 2025": "{:.2%}"}).hide(axis="index")
"""),
("md", """
### 5.6 Clientes preaprobados
Un **preaprobado** es una oferta que el banco hace **sin que el cliente la pida**, normalmente sin revisión humana. Por eso el corte es más exigente que el de originación:
- no hay analista que detecte casos dudosos;
- los que **responden** a la oferta suelen ser más riesgosos que el promedio (selección adversa en la respuesta);
- el monto ofrecido debe respetar la **capacidad de pago**.

Usamos la base de 2025 como proxy de una base de clientes. Reglas: score ≥ corte de preaprobado, antigüedad laboral ≥ 1 año (o pensionista), RCI actual ≤ 35 % (capacidad) y un monto ofrecido mínimo de S/ 3 000. Monto ofrecido: la cuota libre hasta un RCI de 35 %, a 36 meses con TEA 25 %, con un tope de S/ 60 000.

**Corte de preaprobado por valor esperado por oferta:** $VE = r \\cdot [\\,M\\cdot(m(1-PD_r) - L\\cdot PD_r)\\,] - c$, con tasa de respuesta $r$ = 6 %, PD de los que responden $PD_r = 1{,}5 \\times PD$ y costo por oferta $c$ = S/ 5. El corte final es el **mayor** entre el corte económico ($VE > 0$) y el de **apetito**: tasa de malos de los preaprobados ≤ 2 %, más estricta que la de originación porque no hay revisión humana.
"""),
("code", """
i_m = 1.25 ** (1 / 12) - 1; anualidad = (1 - (1 + i_m) ** -36) / i_m
ing_m = oot.AMT_INCOME_TOTAL.values / 12
cuota_libre = np.clip(0.35 * ing_m - oot.AMT_ANNUITY.values, 0, None); monto_of = np.minimum(cuota_libre * anualidad, 60000)
RESP, AS, COSTO = 0.06, 1.5, 5.0
ve = RESP * monto_of * (MARGEN * (1 - AS * p_C) - PERDIDA * AS * p_C) - COSTO
cortes_pre = np.arange(520, 660, 1.0)
ve_marg = np.array([ve[(np.abs(s_oot - c) <= 5) & (monto_of > 0)].mean() for c in cortes_pre])
c_ve = cortes_pre[np.argmax(ve_marg > 0)]
tm_acum = np.array([y_o[s_oot >= c].mean() for c in cortes_pre]); c_ap = cortes_pre[np.argmax(tm_acum <= 0.02)]
c_pre = max(c_ve, c_ap)
print(f"(a) Corte económico (VE marginal > 0): {c_ve:.0f} | (b) corte de apetito (tasa de malos de preaprobados ≤ 2 %): {c_ap:.0f} → corte de preaprobado = {c_pre:.0f}")
reglas = [("Base 2025", np.ones(len(oot), bool)), (f"Score ≥ {c_pre:.0f}", s_oot >= c_pre), ("Antigüedad ≥ 1 año o pensionista", (oot.DAYS_EMPLOYED.values <= -365) | (oot.DAYS_EMPLOYED.values == 365243)), ("RCI actual ≤ 35 %", oot.RCI.values <= .35),
          ("Monto ofrecido ≥ S/ 3 000", monto_of >= 3000)]
m_acum = np.ones(len(oot), bool); emb = []
for nombre, m_ in reglas:
    m_acum &= m_; emb.append({"regla": nombre, "clientes": m_acum.sum(), "tasa de malos": y_o[m_acum].mean()})
emb = pd.DataFrame(emb); pre = m_acum
display(emb.set_index("regla").style.format({"clientes": "{:,.0f}", "tasa de malos": "{:.2%}"}))
print(f"Preaprobados: {pre.sum():,} ({pre.mean():.1%} de la base) | tasa de malos {y_o[pre].mean():.2%} | PD media {p_C[pre].mean():.2%} | monto medio S/ {monto_of[pre].mean():,.0f} | "
      f"monto total ofrecido S/ {monto_of[pre].sum() / 1e6:,.1f} MM | VE de la campaña S/ {ve[pre].sum() / 1e3:,.0f} mil")
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
ax[0].barh(emb.regla[::-1], emb.clientes[::-1], color=[VERDE if i == len(emb) - 1 else AZUL for i in range(len(emb))][::-1])
for i, (c_, t_) in enumerate(zip(emb.clientes[::-1], emb["tasa de malos"][::-1])): ax[0].text(c_, i, f" {c_:,}  ({t_:.1%})", va="center", fontsize=9)
ax[0].set_title("Embudo de preaprobados (tasa de malos)"); ax[0].set_xlim(0, len(oot) * 1.35)
ax[1].plot(cortes_pre, ve_marg, color=VERDE, lw=2); ax[1].axhline(0, color="k", lw=.8); ax[1].axvline(c_ve, color=ORO, ls="--", label=f"corte económico {c_ve:.0f}"); ax[1].axvline(c_pre, color=ROJO, ls="--", label=f"corte de preaprobado (apetito 2 %) {c_pre:.0f}")
ax[1].axvline(c_util, color=GRIS, ls=":", label=f"corte de originación {c_util:.0f}"); ax[1].set_xlabel("score"); ax[1].set_ylabel("S/ por oferta"); ax[1].legend(fontsize=9); ax[1].set_title("Valor esperado de la oferta marginal")
ax[2].hist(monto_of[pre], bins=30, color=AZUL); ax[2].set_title("Monto ofrecido a los preaprobados (S/)"); ax[2].set_xlabel("S/")
plt.tight_layout(); plt.show()
seg = pd.DataFrame({"tipo": oot.NAME_INCOME_TYPE.values, "pre": pre, "y": y_o}).groupby("tipo").agg(base=("pre", "size"), preaprobados=("pre", "sum"))
seg["% preaprobado"] = seg.preaprobados / seg.base
seg["tasa de malos preaprobados"] = pd.Series(y_o[pre]).groupby(oot.NAME_INCOME_TYPE.values[pre]).mean()
seg.sort_values("% preaprobado", ascending=False).style.format({"% preaprobado": "{:.1%}", "tasa de malos preaprobados": "{:.2%}"})
"""),
("md", """
**Lectura:** el corte económico (548) ya es más exigente que el de originación (537) por el costo de la campaña y la selección adversa; el apetito del 2 % lo sube a 570. El resultado: ~5 000 preaprobados (un tercio de la base) con tasa de malos de 1,8 % y un monto medio de S/ 19 400. La regla de capacidad de pago (RCI) elimina además a clientes de bajo riesgo pero sin espacio para una cuota adicional. Los pensionistas, con PD baja, concentran buena parte de los preaprobados.

## 6. Razones de rechazo y monitoreo
"""),
("code", """
max_pts = tabla.groupby("Variable").Puntos.max()
def razones(idx, n=3):
    return (max_pts - puntos_oot.loc[idx]).sort_values(ascending=False).head(n)
rechazado = oot.index[np.argmin(s_oot)]
print(f"Solicitante {oot.loc[rechazado, 'SK_ID_CURR']}: score {s_oot.min():.0f} (corte {c_util:.0f}). Principales razones (puntos perdidos vs. el máximo):")
print(razones(rechazado).round(1).to_string())
mon = ScorecardMonitoring(scorecard=sc, psi_method="cart", psi_n_bins=10, verbose=False)
mon.fit(oot[VARS], oot.TARGET, dev[VARS], dev.TARGET)
print(f"\\nPSI del score (2025 vs. desarrollo): {mon.psi_table().loc['Totals', 'PSI']:.4f}")
mon.psi_variable_table(style="summary").sort_values("PSI", ascending=False).head(6)
"""),
("md", """
## 7. Ejercicios
1. Cambia la escala a 500 puntos ↔ odds 20:1 y PDO = 40. ¿Cambia el AUC? ¿Qué cambia en la tabla de puntos?
2. Calcula el AUC de la sección 2.1 a mano si el cliente C fuera bueno y el G malo.
3. Recalibra el intercepto a la tasa de malos de todo el período 2022-2025 (enfoque TTC) y repite las pruebas de Jeffreys por grado.
4. Repite las bandas de Vasicek con ρ = 0,10. ¿Cuántas cosechas quedan fuera de la banda con la PD subestimada?
5. En la sección 4, recalibra el modelo A1 con Platt en el 1S-2025. ¿Cuánto mejora la utilidad?
6. Recalcula el corte de preaprobados con una tasa de respuesta del 4 % y un costo por oferta de S/ 6.
"""),
]

build(f"{M3}/notebooks/M03_S04_Scorecard_Calibracion_y_Decisiones.ipynb",
      "Módulo 3 · Sesión 4: Construcción del scorecard, discriminación, calibración y decisiones",
      "Laboratorio: PDO, AUC/Gini/KS, Brier, recalibración, Vasicek, impacto en el negocio, metodologías de corte y preaprobados",
      cells)
