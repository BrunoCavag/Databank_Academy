from nbhelper import build, SETUP
import sys
M3 = sys.argv[1]

cells = [
("md", """
## Objetivos de la sesión (2 horas)

1. Entender a fondo el **Weight of Evidence (WoE)** y el **Information Value (IV)**: definición, cálculo, derivación bayesiana, relación con la logística, interpretación, problemas (celdas vacías, sobreajuste, fuga de información) e historia en el riesgo de crédito.
2. Dominar **optbinning**: formulación como problema de optimización, restricciones, códigos especiales, categóricas, objetivos **binarios, continuos y multiclase**, binning por tramos lineales (*piecewise*), 2D, `BinningProcess` y exportación.
3. Dominar **fastwoe**: WoE con **inferencia estadística** (errores estándar, IC, IV con test), WoE condicional, alta cardinalidad, explicaciones por cliente, recalibración (`finetune`), `JointWoe`, multiclase y gráficos de desempeño.
4. **Benchmark** en un problema de predicción de default: modelo sin WoE (variables crudas y transformadas) vs. optbinning vs. fastwoe, fuera de tiempo.

| Bloque | Tiempo | Contenido |
|---|---|---|
| 1 | 35 min | WoE e IV: teoría, cálculo y diagnóstico |
| 2 | 30 min | optbinning |
| 3 | 30 min | fastwoe |
| 4 | 20 min | Benchmark fuera de tiempo |
| 5 | 5 min | Ejercicios |

> **Instalación:** `pip install optbinning fastwoe`. optbinning usa OR-Tools (solver CP/MIP); fastwoe usa scikit-learn.
"""),
("code", SETUP + """
import warnings, time, copy; warnings.filterwarnings("ignore")
import optbinning, fastwoe
from optbinning import OptimalBinning, OptimalBinning2D, BinningProcess, ContinuousOptimalBinning, MulticlassOptimalBinning, OptimalPWBinning
from fastwoe import FastWoe, WoePreprocessor, WeightOfEvidence, JointWoe, plot_performance
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from scipy.stats import ks_2samp
from scipy.special import logit, expit
plt.rcParams["figure.dpi"] = 110
print("optbinning", optbinning.__version__, "| fastwoe", fastwoe.__version__)
app = pd.read_csv(DATA / "hc_application_sintetico.csv").drop_duplicates()
app["EDAD"] = -app.DAYS_BIRTH / 365.25
app["RCI"] = app.AMT_ANNUITY / (app.AMT_INCOME_TOTAL / 12)
for c in ["OCCUPATION_TYPE", "COMERCIO_ALIADO"]: app[c] = app[c].fillna("Sin dato")
dev = app[app.FECHA_SOLICITUD < "2025-01"].copy(); oot = app[app.FECHA_SOLICITUD >= "2025-01"].copy()
y_dev, y_oot = dev.TARGET.values, oot.TARGET.values
print(f"desarrollo 2022-2024: {len(dev):,} (tasa de malos {y_dev.mean():.2%}) | fuera de tiempo 2025: {len(oot):,} ({y_oot.mean():.2%})")
"""),
# ===================================================================== 1. WoE e IV
("md", """
## 1. Weight of Evidence e Information Value

### 1.1 Definición
Para un tramo (bin) $i$ de una variable, con $g_i$ y $b_i$ la **proporción de los buenos** y la **proporción de los malos** de toda la cartera que caen en ese tramo:
$$WoE_i = \\ln\\frac{g_i}{b_i} = \\ln\\frac{G_i / G}{B_i / B} = \\underbrace{\\ln\\frac{G_i}{B_i}}_{\\text{log-odds bueno:malo del tramo}} - \\underbrace{\\ln\\frac{G}{B}}_{\\text{log-odds de la cartera}}$$

- **WoE > 0:** el tramo tiene **menos** riesgo que el promedio; **WoE < 0:** más riesgo (convención clásica y de optbinning).
- El WoE es la **diferencia de log-odds** entre el tramo y la cartera: está en la misma escala que la regresión logística.

### 1.2 La interpretación bayesiana (Turing y Good)
Por el teorema de Bayes, para un cliente que cae en el tramo $i$:
$$\\underbrace{\\ln\\frac{P(\\text{bueno}\\mid i)}{P(\\text{malo}\\mid i)}}_{\\text{log-odds posterior}} = \\underbrace{\\ln\\frac{P(\\text{bueno})}{P(\\text{malo})}}_{\\text{log-odds a priori}} + \\underbrace{\\ln\\frac{P(i\\mid\\text{bueno})}{P(i\\mid\\text{malo})}}_{WoE_i}$$

El WoE es exactamente **cuánto cambia la evidencia** a favor de "bueno" al observar el tramo. Si las variables fueran condicionalmente independientes, los WoE de varias variables **se sumarían** (es el clasificador *naive Bayes*): esa es la base histórica de los scorecards aditivos.

### 1.3 Cálculo paso a paso
"""),
("code", """
def woe_iv(df, var, target="TARGET", suavizado=0.0):
    t = df.groupby(var, observed=True)[target].agg(n="size", malos="sum")
    t["buenos"] = t.n - t.malos
    G, Bm = t.buenos.sum(), t.malos.sum()
    t["%buenos"] = (t.buenos + suavizado) / (G + suavizado * len(t)); t["%malos"] = (t.malos + suavizado) / (Bm + suavizado * len(t))
    t["tasa_malos"] = t.malos / t.n
    t["WoE"] = np.log(t["%buenos"] / t["%malos"])
    t["IV_tramo"] = (t["%buenos"] - t["%malos"]) * t.WoE
    return t
t = woe_iv(dev, "NAME_INCOME_TYPE").sort_values("WoE")
display(t.style.format({"%buenos": "{:.1%}", "%malos": "{:.1%}", "tasa_malos": "{:.2%}", "WoE": "{:+.3f}", "IV_tramo": "{:.4f}"}))
print(f"IV total de NAME_INCOME_TYPE = {t.IV_tramo.sum():.4f}")
fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
ax[0].barh(t.index, t["%buenos"], 0.4, color=VERDE, label="% de los buenos"); ax[0].barh(np.arange(len(t)) + 0.4, t["%malos"], 0.4, color=ROJO, label="% de los malos")
ax[0].set_title("1) Distribución de buenos y malos"); ax[0].legend(fontsize=9)
ax[1].barh(t.index, t.tasa_malos, color=GRIS); ax[1].axvline(y_dev.mean(), color="k", ls="--"); ax[1].set_title("2) Tasa de malos por tramo")
ax[2].barh(t.index, t.WoE, color=[VERDE if w > 0 else ROJO for w in t.WoE]); ax[2].axvline(0, color="k"); ax[2].set_title("3) WoE = ln(%buenos / %malos)")
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** los pensionistas concentran el 18,8 % de los buenos pero solo el 8,0 % de los malos: WoE = ln(18,8/8,0) = +0,86 (bajo riesgo). Los trabajadores dependientes (*Working*) tienen más proporción de malos que de buenos: WoE negativo.

### 1.4 Verificación de la identidad bayesiana y relación con el log-odds
"""),
("code", """
p_cart = y_dev.mean(); lo_prior = np.log((1 - p_cart) / p_cart)
t["log_odds_tramo"] = np.log(t.buenos / t.malos); t["prior + WoE"] = lo_prior + t.WoE
display(t[["tasa_malos", "log_odds_tramo", "WoE", "prior + WoE"]].style.format({"tasa_malos": "{:.2%}", "log_odds_tramo": "{:+.4f}", "WoE": "{:+.4f}", "prior + WoE": "{:+.4f}"}))
print(f"log-odds bueno:malo de la cartera (prior) = {lo_prior:.4f}")
# WoE de una variable numérica por deciles
b = pd.qcut(dev.EXT_SOURCE_2, 10); tw = woe_iv(dev.assign(T=b), "T")
tw["x"] = dev.groupby(b, observed=True).EXT_SOURCE_2.mean().values
fig, ax = plt.subplots(1, 2, figsize=(15, 4.2))
ax[0].bar(range(10), tw.tasa_malos, color=GRIS); ax[0].set_xticks(range(10), [f"D{i+1}" for i in range(10)]); ax[0].set_title("EXT_SOURCE_2 por deciles: tasa de malos"); ax[0].axhline(p_cart, color="k", ls="--")
ax[1].plot(tw.x, tw.WoE, "o-", color=AZUL, lw=2.5); ax[1].axhline(0, color="k", lw=.7); ax[1].set_title("WoE por decil: casi lineal en el score"); ax[1].set_xlabel("EXT_SOURCE_2 (media del decil)")
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** el log-odds de cada tramo es exactamente el log-odds de la cartera más el WoE. Para EXT_SOURCE_2, el WoE sube de forma casi lineal con el score: un decil del score externo vale casi siempre el mismo "salto" de evidencia.

### 1.5 WoE y regresión logística
Si se ajusta una logística de $P(\\text{malo})$ sobre **una sola** variable WoE, el coeficiente es exactamente **−1** y el intercepto es el log-odds malo:bueno de la cartera (la logística "re-descubre" la identidad bayesiana). Con varias variables, los coeficientes se apartan de −1: cuánto, depende de la correlación entre ellas.
"""),
("code", """
def woe_map(df, var, bins=None):
    s = df[var] if bins is None else pd.qcut(df[var], bins, duplicates="drop")
    t_ = woe_iv(df.assign(_b=s), "_b"); return s.map(t_.WoE).astype(float)
X1 = pd.DataFrame({"WoE_ingreso": woe_map(dev, "NAME_INCOME_TYPE")})
m1 = LogisticRegression(C=1e9, max_iter=2000).fit(X1, y_dev)
print(f"Una sola variable WoE: coeficiente = {m1.coef_[0][0]:+.4f} | intercepto = {m1.intercept_[0]:+.4f} (log-odds malo:bueno = {-lo_prior:+.4f})")
Xm = pd.DataFrame({"WoE_ingreso": X1.WoE_ingreso, "WoE_ext2": woe_map(dev.assign(E2=dev.EXT_SOURCE_2.fillna(-1)), "E2", 10), "WoE_ext3": woe_map(dev.assign(E3=dev.EXT_SOURCE_3.fillna(-1)), "E3", 10), "WoE_edad": woe_map(dev, "EDAD", 10)})
mm = LogisticRegression(C=1e9, max_iter=2000).fit(Xm, y_dev)
print("Varias variables WoE: coeficientes", dict(zip(Xm.columns, mm.coef_[0].round(3))))
print("Correlación entre WoE_ingreso y WoE_edad:", round(Xm.WoE_ingreso.corr(Xm.WoE_edad), 3))
"""),
("md", """
**Lectura:** solo, el WoE de ingreso entra con −1,000 exacto. En el modelo conjunto su coeficiente baja (en valor absoluto) porque su información se solapa con la de la edad (los pensionistas son mayores): la logística corrige el doble conteo que haría la suma directa de WoE. Un coeficiente cercano a −1 significa que la variable aporta evidencia propia; cercano a 0, que su evidencia ya está en otras.

### 1.6 Celdas sin malos (o sin buenos): el WoE explota
"""),
("code", """
chico = dev.sample(400, random_state=5)
t0 = woe_iv(chico, "OCCUPATION_TYPE"); t1 = woe_iv(chico, "OCCUPATION_TYPE", suavizado=0.5)
cmp_ = pd.DataFrame({"clientes": t0.n, "malos": t0.malos, "WoE sin suavizar": t0.WoE, "WoE con +0,5": t1.WoE}).sort_values("malos")
display(cmp_.head(6).style.format({"WoE sin suavizar": "{:+.3f}", "WoE con +0,5": "{:+.3f}"}))
print(f"IV sin suavizar = {t0.IV_tramo.replace([np.inf, -np.inf], np.nan).sum():.3f} (ignorando infinitos) | IV con +0,5 = {t1.IV_tramo.sum():.3f}")
"""),
("md", """
**Lectura:** con una muestra de 400 clientes, varias ocupaciones no tienen malos: su WoE es $\\ln(g/0) = +\\infty$. Soluciones: **suavizar** (sumar 0,5 a buenos y malos, como el ajuste de Haldane-Anscombe o el estimador de Firth de la sesión 1), **fusionar** el tramo con su vecino o imponer un **tamaño mínimo** por tramo (lo que hacen optbinning y fastwoe).

### 1.7 Information Value
$$IV = \\sum_i (g_i - b_i)\\, WoE_i = \\sum_i (g_i - b_i)\\ln\\frac{g_i}{b_i} = D_{KL}(g\\,\\|\\,b) + D_{KL}(b\\,\\|\\,g)$$

El IV es la **divergencia de Kullback-Leibler simétrica** (la *divergencia J* de Kullback, 1959) entre la distribución de los buenos y la de los malos a lo largo de los tramos. Cada término es no negativo: un tramo aporta IV si tiene una proporción de buenos distinta a la de malos, en cualquier dirección.

| IV | Poder predictivo (regla práctica, Siddiqi 2006) |
|---|---|
| < 0,02 | Ninguno |
| 0,02 – 0,10 | Débil |
| 0,10 – 0,30 | Medio |
| 0,30 – 0,50 | Fuerte |
| > 0,50 | Sospechoso: revisar fuga de información o sobreajuste |
"""),
("code", """
tw["KL(g||b)"] = tw["%buenos"] * np.log(tw["%buenos"] / tw["%malos"]); tw["KL(b||g)"] = tw["%malos"] * np.log(tw["%malos"] / tw["%buenos"])
print(f"EXT_SOURCE_2 (10 deciles): IV = {tw.IV_tramo.sum():.4f} = KL(g||b) {tw['KL(g||b)'].sum():.4f} + KL(b||g) {tw['KL(b||g)'].sum():.4f}")
cand = {"EXT_SOURCE_2": 10, "EXT_SOURCE_3": 10, "EXT_SOURCE_1": 10, "EDAD": 10, "RCI": 10, "AMT_CREDIT": 10, "AMT_INCOME_TOTAL": 10, "CNT_CHILDREN": None,
        "NAME_INCOME_TYPE": None, "NAME_EDUCATION_TYPE": None, "OCCUPATION_TYPE": None, "CODE_GENDER": None, "FLAG_OWN_CAR": None, "REGION_RATING_CLIENT": None, "CANAL": None, "NAME_FAMILY_STATUS": None}
filas = []
for v, nb in cand.items():
    s = dev[v].fillna(-1) if nb else dev[v]
    s = pd.qcut(s, nb, duplicates="drop") if nb else s
    tt = woe_iv(dev.assign(_b=s), "_b", suavizado=0.5); w = s.map(tt.WoE).astype(float)
    filas.append({"variable": v, "IV": tt.IV_tramo.sum(), "Gini univariado": abs(2 * roc_auc_score(y_dev, -w) - 1)})
ivg = pd.DataFrame(filas).sort_values("IV", ascending=False)
fig, ax = plt.subplots(1, 2, figsize=(16, 4.6))
ax[0].bar(range(10), tw.IV_tramo, color=AZUL); ax[0].set_xticks(range(10), [f"D{i+1}" for i in range(10)]); ax[0].set_title("Contribución al IV por decil de EXT_SOURCE_2: los extremos aportan más")
col_iv = [ROJO if v > 0.5 else VERDE if v > 0.3 else AZUL if v > 0.1 else ORO if v > 0.02 else GRIS for v in ivg.IV]
ax[1].scatter(ivg.IV, ivg["Gini univariado"], s=80, c=col_iv)
for _, r in ivg.iterrows(): ax[1].annotate(r.variable, (r.IV, r["Gini univariado"]), fontsize=8, xytext=(4, 2), textcoords="offset points")
for x_, lab in [(0.02, "0,02"), (0.1, "0,10"), (0.3, "0,30"), (0.5, "0,50")]: ax[1].axvline(x_, color=GRIS, ls=":", lw=1)
ax[1].set_xscale("log"); ax[1].set_xlabel("IV (escala log)"); ax[1].set_ylabel("Gini univariado"); ax[1].set_title("IV y Gini miden lo mismo con distinta escala")
plt.tight_layout(); plt.show()
ivg.style.format({"IV": "{:.4f}", "Gini univariado": "{:.3f}"})
"""),
("md", """
### 1.8 El IV depende de cómo se discretiza
Más tramos casi siempre dan **más IV**, incluso en una variable de puro ruido: el IV es una estimación con **sesgo positivo** que crece con el número de tramos y baja con el número de malos.
"""),
("code", """
rng = np.random.default_rng(0); dev["RUIDO"] = rng.normal(size=len(dev))
nbins = [2, 3, 5, 10, 20, 50, 100, 200]; res_b = []
for k in nbins:
    for v in ["EXT_SOURCE_2", "RUIDO"]:
        res_b.append({"tramos": k, "variable": v, "IV": woe_iv(dev.assign(_b=pd.qcut(dev[v], k, duplicates="drop")), "_b", suavizado=0.5).IV_tramo.sum()})
rb = pd.DataFrame(res_b).pivot(index="tramos", columns="variable", values="IV")
n_b, n_g = y_dev.sum(), (1 - y_dev).sum(); n_ef = n_b * n_g / (n_b + n_g)
fig, ax = plt.subplots(1, 2, figsize=(15, 4.2))
ax[0].plot(rb.index, rb.EXT_SOURCE_2, "o-", color=AZUL, lw=2.5); ax[0].set_xscale("log"); ax[0].set_title("EXT_SOURCE_2: el IV sube con los tramos"); ax[0].set_xlabel("número de tramos")
ax[1].plot(rb.index, rb.RUIDO, "o-", color=ROJO, lw=2.5, label="IV observado (ruido)"); ax[1].plot(nbins, [(k - 1) / n_ef for k in nbins], "k--", label="(k − 1) / n_ef: esperado por azar")
ax[1].set_xscale("log"); ax[1].set_title("Variable de puro ruido: IV > 0 solo por azar"); ax[1].set_xlabel("número de tramos"); ax[1].legend()
plt.tight_layout(); plt.show()
display(rb.style.format("{:.4f}"))
"""),
("md", """
### 1.9 IV demasiado alto: fuga de información y sobreajuste
Un IV > 0,5 debe investigarse. Dos causas típicas: (1) **fuga**: la variable contiene información posterior a la decisión (días de atraso, cobranza); (2) **sobreajuste**: categorías con muy pocos clientes cuya tasa de malos es casi puro ruido (el problema de las target statistics del Módulo 5).
"""),
("code", """
def iv_dev_oot(var):
    t_d = woe_iv(dev, var, suavizado=0.5); w_o = oot[var].map(t_d.WoE)
    t_o = woe_iv(oot.assign(_b=oot[var]), "_b", suavizado=0.5)
    return t_d.IV_tramo.sum(), t_o.IV_tramo.sum(), roc_auc_score(y_oot, -w_o.fillna(0))
rng = np.random.default_rng(3)
dev["ATRASO_POSTERIOR"] = np.where(dev.TARGET == 1, rng.choice(["0", "1-30", "31-90", "90+"], len(dev), p=[.15, .25, .3, .3]), rng.choice(["0", "1-30", "31-90", "90+"], len(dev), p=[.85, .12, .025, .005]))
oot["ATRASO_POSTERIOR"] = np.where(oot.TARGET == 1, rng.choice(["0", "1-30", "31-90", "90+"], len(oot), p=[.15, .25, .3, .3]), rng.choice(["0", "1-30", "31-90", "90+"], len(oot), p=[.85, .12, .025, .005]))
filas = []
for v, causa in [("NAME_INCOME_TYPE", "normal"), ("AGENCIA_ID", "alta cardinalidad (180)"), ("EMPLEADOR_ID", "alta cardinalidad (~2 900)"), ("ATRASO_POSTERIOR", "fuga: información posterior")]:
    a, b_, auc_ = iv_dev_oot(v); filas.append({"variable": v, "causa": causa, "IV desarrollo": a, "IV 2025 (recalculado)": b_, "AUC 2025 con WoE de desarrollo": auc_})
pd.DataFrame(filas).set_index("variable").style.format({"IV desarrollo": "{:.3f}", "IV 2025 (recalculado)": "{:.3f}", "AUC 2025 con WoE de desarrollo": "{:.3f}"})
"""),
("md", """
**Lectura:** `EMPLEADOR_ID` con una categoría por empleador tiene un IV de desarrollo de 0,70, pero con ~2 900 categorías y ~3 900 malos el IV esperado **por puro azar** es $(k-1)/n_{ef} \approx 0{,}8$: casi todo ese IV es ruido de empleadores con 1-5 clientes. Hay señal real (AUC 2025 de 0,605), pero el IV no la mide bien. `ATRASO_POSTERIOR` tiene un IV gigantesco y "funciona" en 2025 porque **contiene el resultado**: es fuga de información y nunca está disponible al momento de la decisión. El IV alto es una alarma, no una virtud.

### 1.10 Ventajas y desventajas del enfoque WoE

| Ventajas | Desventajas |
|---|---|
| Escala de log-odds: compatible con la logística y con los puntos del scorecard | Se pierde información dentro de cada tramo; saltos en los cortes |
| Captura no linealidades con un modelo lineal | El WoE se estima con error, mayor en tramos pequeños |
| Faltantes y códigos especiales como tramos propios, sin imputar | Supone que el efecto es constante dentro del tramo |
| Neutraliza outliers | La suma directa de WoE cuenta dos veces la evidencia de variables correlacionadas |
| Permite imponer monotonicidad (explicabilidad, regulación) | Requiere recalibrar si cambia la distribución de buenos y malos |
| Variables categóricas sin dummies; IV para seleccionar | El IV depende de la discretización y se infla con muchos tramos |
"""),
# ===================================================================== 2. optbinning
("md", """
## 2. optbinning: binning óptimo con programación matemática
**optbinning** (Guillermo Navas-Palencia, 2019; *"Optimal binning: mathematical programming formulation"*, arXiv:2001.08025) formula la discretización como un problema de **optimización**:

1. **Pre-binning:** un árbol CART (o MDLP, cuantiles, uniforme) propone hasta `max_n_prebins` cortes candidatos.
2. **Optimización:** un solver de programación con restricciones (**CP**, por defecto), entera mixta (**MIP**) o *LocalSolver* elige qué cortes conservar para **maximizar el IV** (u otra divergencia: Jensen-Shannon, Hellinger, triangular) **sujeto a restricciones**: tendencia monotónica, tamaño mínimo/máximo de tramo, número de tramos, diferencia mínima de tasas, p-valor máximo entre tramos, regularización (`gamma`).

| Clase | Para qué |
|---|---|
| `OptimalBinning` | Objetivo binario (PD) |
| `ContinuousOptimalBinning` | Objetivo continuo (LGD, EAD, monto, ingreso) |
| `MulticlassOptimalBinning` | Objetivo multiclase (bucket de atraso, estado) |
| `OptimalBinning2D` / `ContinuousOptimalBinning2D` | Interacciones entre dos variables |
| `OptimalPWBinning` / `ContinuousOptimalPWBinning` | Tramos **lineales por partes** en lugar de escalones |
| `OptimalBinningSketch` / `BinningProcessSketch` | Datos masivos o en flujo (*streaming*) |
| `SBOptimalBinning` | Binning bajo incertidumbre (escenarios) |
| `MDLP` | Discretización por mínima longitud de descripción |
| `BinningProcess` | Todas las variables, con criterios de selección |
| `Scorecard` / `ScorecardMonitoring` | Scorecard con escala de puntos y monitoreo (sesión 4) |
| Contrafactuales | "¿Qué tendría que cambiar para ser aprobado?" |

### 2.1 Del pre-binning a la solución óptima
"""),
("code", """
x_e = dev.EXT_SOURCE_2.values
pre = OptimalBinning(name="EXT_SOURCE_2", monotonic_trend=None, max_n_prebins=20, min_prebin_size=0.02, solver="cp").fit(x_e, y_dev)
opt = OptimalBinning(name="EXT_SOURCE_2", monotonic_trend="descending", max_n_prebins=20, min_prebin_size=0.02, min_bin_size=0.05, solver="cp").fit(x_e, y_dev)
bt_pre, bt_opt = pre.binning_table.build(), opt.binning_table.build()
print(f"Sin restricciones: {len(pre.splits) + 1} tramos, IV {bt_pre.loc['Totals', 'IV']:.4f} | Monotónico + 5 % mínimo: {len(opt.splits) + 1} tramos, IV {bt_opt.loc['Totals', 'IV']:.4f}")
print("Cortes óptimos:", np.round(opt.splits, 3))
opt.binning_table.plot(metric="woe", show_bin_labels=True)
opt.information(print_level=1)
"""),
("md", """
### 2.2 Tendencias monotónicas
`monotonic_trend` acepta `auto`, `auto_heuristic`, `auto_asc_desc`, `ascending`, `descending`, `concave`, `convex`, `peak`, `peak_heuristic`, `valley`, `valley_heuristic` o `None`.
"""),
("code", """
res = []
for tendencia in ["auto_asc_desc", "descending", "peak", "valley", "convex", "ascending"]:
    ob = OptimalBinning(name="EDAD", dtype="numerical", solver="cp", monotonic_trend=tendencia, min_bin_size=0.05)
    ob.fit(dev.EDAD.values, y_dev)
    bt = ob.binning_table.build()
    res.append({"monotonic_trend": tendencia, "estado": ob.status, "n_tramos": len(ob.splits) + 1, "IV": bt.loc["Totals", "IV"]})
display(pd.DataFrame(res).set_index("monotonic_trend").style.format({"IV": "{:.4f}"}))
ob_edad = OptimalBinning(name="EDAD", dtype="numerical", solver="cp", monotonic_trend="descending", min_bin_size=0.05).fit(dev.EDAD.values, y_dev)
ob_edad.binning_table.build(); ob_edad.binning_table.plot(metric="event_rate", show_bin_labels=True)
"""),
("md", """
**Lectura:** como el riesgo ya baja con la edad, `auto_asc_desc`, `descending`, `peak` y `valley` llegan a la misma solución. `convex` obliga a una curvatura y pierde IV; `ascending`, la tendencia **equivocada**, destruye casi todo el poder predictivo: el solver respeta la restricción aunque sea absurda. La tendencia debe venir del negocio y de los datos.

### 2.3 Códigos especiales, faltantes y restricciones estadísticas
"""),
("code", """
sin_especial = OptimalBinning(name="DAYS_EMPLOYED", dtype="numerical", monotonic_trend="auto_asc_desc").fit(dev.DAYS_EMPLOYED.values, y_dev)
con_especial = OptimalBinning(name="DAYS_EMPLOYED", dtype="numerical", monotonic_trend="auto_asc_desc",
                              special_codes=[365243], min_bin_size=0.05, max_pvalue=0.05, max_pvalue_policy="consecutive").fit(dev.DAYS_EMPLOYED.values, y_dev)
print("SIN declarar el código especial:"); display(sin_especial.binning_table.build()[["Bin", "Count", "Event rate", "WoE"]].tail(4))
print("CON special_codes=[365243], tamaño mínimo 5 % y p-valor máximo 0,05 entre tramos consecutivos:")
display(con_especial.binning_table.build()[["Bin", "Count", "Event rate", "WoE", "IV"]])
ob_ext1 = OptimalBinning(name="EXT_SOURCE_1", dtype="numerical", monotonic_trend="descending").fit(dev.EXT_SOURCE_1.values, y_dev)
print("EXT_SOURCE_1 (56 % faltante): el faltante es un tramo propio con su propio WoE")
display(ob_ext1.binning_table.build()[["Bin", "Count (%)", "Event rate", "WoE"]].tail(3))
con_especial.binning_table.analysis(pvalue_test="chi2", print_output=True)
"""),
("md", """
**Lectura:** sin declarar el código, los 8 064 pensionistas (365243 días) quedan **mezclados** en el último tramo. Declarado como especial, tiene su propio WoE (bajo riesgo) y el resto se discretiza limpiamente. `max_pvalue` fusiona tramos consecutivos cuyas tasas no difieren significativamente. El **quality score** combina IV, significancia entre tramos y homogeneidad.

### 2.4 Variables categóricas y alta cardinalidad
"""),
("code", """
ob_occ = OptimalBinning(name="OCCUPATION_TYPE", dtype="categorical", solver="mip", cat_cutoff=0.02, min_bin_size=0.04).fit(dev.OCCUPATION_TYPE.values, y_dev)
display(ob_occ.binning_table.build()[["Bin", "Count (%)", "Event rate", "WoE"]])
filas = []
for nombre, kw in [("por defecto", {}), ("cat_cutoff=0,001 + máx. 6 tramos", {"cat_cutoff": 0.001, "max_n_bins": 6, "min_bin_size": 0.05})]:
    ob_emp = OptimalBinning(name="EMPLEADOR_ID", dtype="categorical", **kw).fit(dev.EMPLEADOR_ID.values, y_dev)
    w_o = ob_emp.transform(oot.EMPLEADOR_ID.values, metric="woe")
    filas.append({"configuración": nombre, "tramos": len(ob_emp.binning_table.build()) - 3, "IV desarrollo": ob_emp.binning_table.build().loc["Totals", "IV"], "AUC 2025": roc_auc_score(y_oot, -w_o)})
pd.DataFrame(filas).set_index("configuración").style.format({"IV desarrollo": "{:.3f}", "AUC 2025": "{:.3f}"})
"""),
("md", """
**Lectura:** con la configuración por defecto, `EMPLEADOR_ID` alcanza un IV de **2,02**, imposible para una variable real: optbinning agrupa empleadores pequeños según su tasa observada y "aprende" el ruido. Sola, la variable ordena parecido en 2025 (AUC 0,593 vs. 0,571), pero dentro de un modelo multivariado ese WoE sobreajustado domina la logística y arruina el modelo (ver el benchmark: AUC de desarrollo 0,88 y de 2025 0,72). Con `cat_cutoff` y pocos tramos, el IV es realista (0,20).

### 2.5 Objetivo continuo: `ContinuousOptimalBinning` para LGD
Mismo enfoque, pero maximizando la diferencia de **medias** del objetivo entre tramos. Lo usamos con la LGD de los créditos castigados del panel mensual (LGD = 1 − recuperos / monto castigado).
"""),
("code", """
panel = pd.read_csv(DATA / "cartera_panel_mensual.csv.gz")
g = panel.groupby("id_credito").agg(castigo=("monto_castigo", "sum"), rec=("recupero", "sum"), producto=("producto", "first"), monto=("monto_desembolsado", "first"),
                                    tasa=("tasa_anual", "first"), plazo=("plazo_meses", "first"))
lgd = g[g.castigo > 0].assign(LGD=lambda d: (1 - d.rec / d.castigo).clip(0, 1))
print(f"{len(lgd):,} créditos castigados | LGD media {lgd.LGD.mean():.1%}")
cob_m = ContinuousOptimalBinning(name="monto", dtype="numerical", monotonic_trend="auto").fit(lgd.monto.values, lgd.LGD.values)
cob_p = ContinuousOptimalBinning(name="producto", dtype="categorical").fit(lgd.producto.values, lgd.LGD.values)
display(cob_p.binning_table.build()[["Bin", "Count", "Mean", "Std", "WoE", "IV"]])
display(cob_m.binning_table.build()[["Bin", "Count", "Mean", "Std", "WoE", "IV"]])
cob_m.binning_table.plot(show_bin_labels=True)
"""),
("md", """
**Lectura:** en el binning continuo, la columna "WoE" es la diferencia entre la media del tramo y la media global, y el "IV" la suma de sus valores absolutos ponderados. Las diferencias son pequeñas: por producto, el solver agrupa vehicular e hipotecario (pocos castigos) con tarjeta; por monto, solo los créditos más grandes (> 50 000, típicamente con garantía) tienen una LGD claramente menor (66,8 % vs. ~78 %). Es la base de una **tabla de LGD por segmentos** (Módulo 9).

### 2.6 Objetivo multiclase: `MulticlassOptimalBinning`
Objetivo: el peor atraso en los primeros 12 meses del crédito (0 = al día, 1 = atraso de 1 a 60 días, 2 = más de 60 días).
"""),
("code", """
p12 = panel[panel.mob <= 12].groupby("id_credito").agg(peor=("dias_atraso", "max"), tasa=("tasa_anual", "first"))
p12["clase"] = np.select([p12.peor == 0, p12.peor <= 60], [0, 1], 2)
print(p12.clase.value_counts(normalize=True).sort_index().round(3).to_dict())
mob_ = MulticlassOptimalBinning(name="tasa_anual", monotonic_trend="auto").fit(p12.tasa.values, p12.clase.values)
display(mob_.binning_table.build())
mob_.binning_table.plot(show_bin_labels=True)
"""),
("md", """
**Lectura:** cada tramo de tasa tiene una tasa de evento por clase; las tasas más altas (segmentos de mayor riesgo) concentran los atrasos graves. Útil para modelos de **matrices de transición** o de *roll rates* (Módulo 9).

### 2.7 Binning lineal por partes: `OptimalPWBinning`
En lugar de un escalón por tramo, ajusta una **recta** dentro de cada tramo (con continuidad opcional). Reduce los saltos en los cortes manteniendo la monotonía.
"""),
("code", """
pw = OptimalPWBinning(name="EDAD", objective="l2", degree=1, continuous=True, monotonic_trend="descending").fit(dev.EDAD.values, y_dev)
grid = np.linspace(dev.EDAD.min(), dev.EDAD.max(), 400)
p_pw = pw.transform(grid, metric="event_rate"); p_st = ob_edad.transform(grid, metric="event_rate")
b_ = pd.qcut(dev.EDAD, 25); emp = dev.groupby(b_, observed=True).agg(x=("EDAD", "mean"), p=("TARGET", "mean"))
plt.figure(figsize=(10, 4.3)); plt.plot(emp.x, emp.p, "o", color=GRIS, label="tasa observada (25 tramos)")
plt.plot(grid, p_st, color=AZUL, lw=2.5, label="OptimalBinning: escalones"); plt.plot(grid, p_pw, color=ROJO, lw=2.5, label="OptimalPWBinning: lineal por partes")
plt.xlabel("EDAD"); plt.ylabel("tasa de malos"); plt.legend(); plt.title("Escalones vs. tramos lineales"); plt.show()
print(f"AUC 2025 (solo edad): escalones {roc_auc_score(y_oot, ob_edad.transform(oot.EDAD.values, metric='event_rate')):.4f} | lineal por partes {roc_auc_score(y_oot, pw.transform(oot.EDAD.values, metric='event_rate')):.4f}")
"""),
("md", """
### 2.8 Divergencias, solvers y otras opciones
"""),
("code", """
filas = []
for div in ["iv", "js", "hellinger", "triangular"]:
    for solver in ["cp", "mip"]:
        t0_ = time.time(); ob = OptimalBinning(name="RCI", monotonic_trend="ascending", divergence=div, solver=solver, min_bin_size=0.05).fit(dev.RCI.values, y_dev); dt = time.time() - t0_
        filas.append({"divergencia": div, "solver": solver, "tramos": len(ob.splits) + 1, "IV": ob.binning_table.build().loc["Totals", "IV"], "segundos": dt})
display(pd.DataFrame(filas).set_index(["divergencia", "solver"]).style.format({"IV": "{:.4f}", "segundos": "{:.2f}"}))
# cortes del usuario, redondeo y exportación
ob_u = OptimalBinning(name="RCI", monotonic_trend="ascending", user_splits=[0.2, 0.35, 0.5, 0.75, 1.0], user_splits_fixed=[False, True, False, False, True], split_digits=2).fit(dev.RCI.values, y_dev)
print("Cortes con user_splits (0,35 y 1,0 fijos) y split_digits=2:", ob_u.splits)
ob_u.to_json("rci_binning.json"); print("Exportado a JSON:", open("rci_binning.json").read()[:180], "...")
"""),
("md", """
**Lectura:** en la RCI, las cuatro divergencias y los dos solvers llegan a la misma solución en milisegundos; con variables más ruidosas pueden diferir. `user_splits` permite partir de cortes de negocio (fijando algunos) y `to_json` deja el binning listo para producción y documentación.

### 2.9 Binning 2D y `BinningProcess`
"""),
("code", """
ob2d = OptimalBinning2D(name_x="EXT_SOURCE_2", name_y="RCI", monotonic_trend_x="descending", monotonic_trend_y="ascending", min_bin_size=0.04, max_n_bins=12)
ob2d.fit(dev.EXT_SOURCE_2.fillna(dev.EXT_SOURCE_2.median()).values, dev.RCI.values, y_dev)
print(f"IV 2D = {ob2d.binning_table.build().loc['Totals', 'IV']:.4f}")
VARS = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EDAD", "RCI", "DAYS_EMPLOYED", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_REQ_CREDIT_BUREAU_YEAR", "REGION_RATING_CLIENT", "CNT_CHILDREN",
        "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "OCCUPATION_TYPE", "CODE_GENDER", "FLAG_OWN_CAR", "CANAL", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE",
        "AGENCIA_ID", "EMPLEADOR_ID", "COMERCIO_ALIADO"]
CATS = ["NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "OCCUPATION_TYPE", "CODE_GENDER", "FLAG_OWN_CAR", "CANAL", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "AGENCIA_ID", "EMPLEADOR_ID", "COMERCIO_ALIADO"]
PARAMS = {"EXT_SOURCE_2": {"monotonic_trend": "descending"}, "EXT_SOURCE_3": {"monotonic_trend": "descending"}, "EXT_SOURCE_1": {"monotonic_trend": "descending"},
          "EDAD": {"monotonic_trend": "descending"}, "RCI": {"monotonic_trend": "ascending"},
          "DAYS_EMPLOYED": {"special_codes": [365243], "monotonic_trend": "auto_asc_desc"},
          "AGENCIA_ID": {"cat_cutoff": 0.003, "max_n_bins": 6}, "EMPLEADOR_ID": {"cat_cutoff": 0.001, "max_n_bins": 6}, "COMERCIO_ALIADO": {"cat_cutoff": 0.005}}
bp = BinningProcess(VARS, categorical_variables=CATS, binning_fit_params=PARAMS, min_bin_size=0.03,
                    selection_criteria={"iv": {"min": 0.02, "max": 1.0}, "quality_score": {"min": 0.01}})
bp.fit(dev[VARS], y_dev)
resumen = bp.summary().sort_values("iv", ascending=False)
resumen[["name", "dtype", "selected", "n_bins", "iv", "js", "quality_score"]].style.format({"iv": "{:.4f}", "js": "{:.4f}", "quality_score": "{:.3f}"})
"""),
("md", """
> **Detalle de la API:** `special_codes` en `BinningProcess` se aplica a **todas** las variables (y si es un diccionario, define grupos con nombre). Para un código de una sola variable, pásalo en `binning_fit_params`.

## 3. fastwoe: WoE con inferencia estadística
**fastwoe** (xRiskLab, 2025) parte de otra pregunta: el WoE es una **estimación**, ¿qué tan precisa es? Construye el WoE sobre el `TargetEncoder` de scikit-learn y agrega:

| Componente | Qué hace |
|---|---|
| `FastWoe` | Codificador WoE con binning `kbins`, `tree` o `faiss_kmeans`; monotonía (`monotonic_cst`); códigos especiales; categorías no vistas (`unseen`) |
| Inferencia | SE e IC del WoE por tramo; IV con SE (método delta), IC y p-valor; salidas `woe_norm` y `wald` |
| `conditional=True` | WoE condicional con la regla de la cadena de Good: evita el doble conteo |
| `WoePreprocessor` | Reduce la cardinalidad (`max_categories`, `top_p`, `min_count`) |
| `predict_proba` / `predict_ci` | Probabilidad (naive Bayes) con intervalo de confianza |
| `WeightOfEvidence` | Explicación por cliente: contribución de cada variable y nivel de evidencia |
| `finetune` | Recalibra los WoE con datos nuevos manteniendo los tramos |
| `JointWoe` / `SoftmaxWoe` | WoE ajustados conjuntamente (logística L2 sobre los tramos) y versión multiclase en cadena |
| `fastwoe.metrics`, `plot_performance` | Somers' D, contribuciones al Gini, curvas CAP |

> **Convención de signo distinta:** en fastwoe, **WoE > 0 significa más riesgo** (log-odds de incumplir del tramo menos el de la cartera), al revés que en optbinning.

$$SE(WoE_i) = \\sqrt{\\frac{1}{\\text{malos}_i} + \\frac{1}{\\text{buenos}_i}} \\qquad IC_{95\\%} = WoE_i \\pm 1{,}96\\, SE$$

### 3.1 Métodos de binning y resumen
"""),
("code", """
Xf_cols = ["EXT_SOURCE_2", "EDAD", "RCI", "DAYS_EMPLOYED", "OCCUPATION_TYPE", "NAME_INCOME_TYPE"]
filas = []
for nombre, kw in [("kbins (cuantiles)", dict(binning_method="kbins")), ("tree", dict(binning_method="tree", tree_kwargs={"min_samples_leaf": 1000})),
                   ("tree + monotonía + especiales", dict(binning_method="tree", tree_kwargs={"min_samples_leaf": 1000}, monotonic_cst={"EXT_SOURCE_2": -1, "RCI": 1, "EDAD": -1}, special_codes=[365243]))]:
    t0_ = time.time(); f_ = FastWoe(random_state=0, **kw).fit(dev[Xf_cols], y_dev); dt = time.time() - t0_
    filas.append({"configuración": nombre, "segundos": dt, "AUC 2025 (naive Bayes)": roc_auc_score(y_oot, f_.predict_proba(oot[Xf_cols])[:, 1]),
                  "IV EXT_SOURCE_2": f_.get_iv_analysis().set_index("feature").loc["EXT_SOURCE_2", "iv"]})
fw = f_
display(pd.DataFrame(filas).set_index("configuración").style.format({"segundos": "{:.2f}", "AUC 2025 (naive Bayes)": "{:.4f}", "IV EXT_SOURCE_2": "{:.4f}"}))
fw.get_binning_summary()
"""),
("md", """
### 3.2 WoE con intervalos de confianza
"""),
("code", """
fig, ax = plt.subplots(1, 2, figsize=(16, 4.4))
for a_, var in zip(ax, ["RCI", "OCCUPATION_TYPE"]):
    m = fw.get_mapping(var); m = m.sort_values("woe") if var == "OCCUPATION_TYPE" else m
    x = np.arange(len(m)); a_.errorbar(x, m.woe, yerr=[m.woe - m.woe_ci_lower, m.woe_ci_upper - m.woe], fmt="o", color=AZUL, capsize=4, ms=7)
    a_.axhline(0, color=GRIS, lw=.8); a_.set_xticks(x); a_.set_xticklabels(m.category.astype(str), rotation=35, ha="right", fontsize=8)
    a_.set_title(f"WoE de {var} con IC 95 % (fastwoe: + = más riesgo)")
plt.tight_layout(); plt.show()
fw.get_mapping("OCCUPATION_TYPE")[["category", "count", "event_rate", "woe", "woe_se", "woe_ci_lower", "woe_ci_upper"]].style.format(
    {"event_rate": "{:.2%}", "woe": "{:+.3f}", "woe_se": "{:.3f}", "woe_ci_lower": "{:+.3f}", "woe_ci_upper": "{:+.3f}"})
"""),
("md", """
**Lectura:** las ocupaciones con pocos clientes tienen intervalos amplios que cruzan el cero: no hay evidencia de que su riesgo difiera del promedio. Si dos tramos vecinos tienen intervalos muy solapados, conviene fusionarlos.

### 3.3 Salidas de `transform`: WoE, WoE normalizado, Wald e intervalos
"""),
("code", """
muestra = oot[Xf_cols].head(3)
salidas = {o: fw.transform(muestra, output=o).iloc[:, :3] for o in ["woe", "woe_norm", "wald", "woe_lower_ci", "woe_upper_ci"]}
pd.concat(salidas, axis=1).round(3)
"""),
("md", """
`woe_norm` = WoE / SE (cuántos errores estándar se aleja de cero la evidencia de ese tramo), `wald` = (WoE + log-odds a priori) / SE. Sirven como variables alternativas cuando se quiere ponderar por precisión.

### 3.4 IV con error estándar, test de significancia y sesgo de ruido
fastwoe calcula el SE del IV por el método delta y contrasta $n_{ef} \\cdot IV \\sim \\chi^2_{k-1}$ bajo la hipótesis "sin poder predictivo", con $n_{ef} = n_{malos} n_{buenos} / (n_{malos} + n_{buenos})$. Bajo esa hipótesis $E[IV] \\approx (k-1)/n_{ef}$.
"""),
("code", """
rng = np.random.default_rng(0); Xr = dev[["NAME_INCOME_TYPE", "AGENCIA_ID"]].copy()
for k in [30, 300, 3000]: Xr[f"RUIDO_{k}"] = rng.integers(0, k, len(dev)).astype(str)
fw_r = FastWoe(random_state=0).fit(Xr, y_dev)
iv = fw_r.get_iv_analysis()
iv["IV esperado por azar"] = (iv.n_categories - 1) / n_ef
display(iv[["feature", "n_categories", "iv", "iv_se", "iv_ci_lower", "iv_ci_upper", "iv_pvalue", "iv_significance", "IV esperado por azar"]].style.format(
    {"iv": "{:.4f}", "iv_se": "{:.4f}", "iv_ci_lower": "{:.4f}", "iv_ci_upper": "{:.4f}", "iv_pvalue": "{:.3g}", "IV esperado por azar": "{:.4f}"}))
fig, ax = plt.subplots(figsize=(10, 4)); ivs = iv.set_index("feature")
ax.bar(ivs.index, ivs.iv, color=[VERDE if s == "Significant" else ROJO for s in ivs.iv_significance], yerr=1.96 * ivs.iv_se, capsize=4)
ax.plot(ivs.index, ivs["IV esperado por azar"], "k_", ms=40, mew=2, label="IV esperado por azar"); ax.legend(); ax.set_title("IV con IC 95 %: verde = significativo, rojo = no significativo")
plt.xticks(rotation=15); plt.show()
"""),
("md", """
**Lectura:** las variables de ruido con 300 y 3 000 categorías tienen IV de 0,087 ("débil") y 0,379 (¡"fuerte"!) según la regla práctica, pero el test dice que no son significativas: su IV coincide con el esperado por azar. Con el test, la selección por IV deja de elegir ruido en variables de alta cardinalidad.

### 3.5 WoE condicional: evitar el doble conteo
Sumar WoE marginales supone independencia condicional (*naive Bayes*). fastwoe implementa la **regla de la cadena de Good**: el peso de cada variable se mide dentro de la población definida por las anteriores.
"""),
("code", """
d = pd.DataFrame({"pensionista": np.where(dev.DAYS_EMPLOYED == 365243, "si", "no"), "mayor_55": np.where(dev.EDAD > 55, "si", "no")})
marg = FastWoe(random_state=0).fit(d, y_dev)
cond = FastWoe(conditional=True, conditional_order=["pensionista", "mayor_55"], random_state=0).fit(d, y_dev)
print(cond.export_text())
print("IV marginal:", marg.get_iv_analysis().set_index("feature").iv.round(4).to_dict())
print("IV condicional:", cond.get_iv_analysis().set_index("feature").iv_conditional.round(4).to_dict())
"""),
("md", """
**Lectura:** "mayor de 55" tiene un IV marginal parecido al de "pensionista", pero dado que el cliente es pensionista casi no aporta evidencia adicional. El orden cambia la atribución, no el score total.

### 3.6 Alta cardinalidad y categorías no vistas
"""),
("code", """
pre_e = WoePreprocessor(max_categories=40, min_count=100)
Xe_dev = pre_e.fit_transform(dev[["EMPLEADOR_ID"]]); Xe_oot = pre_e.transform(oot[["EMPLEADOR_ID"]])
display(pre_e.get_reduction_summary(dev[["EMPLEADOR_ID"]]))
fw_e = FastWoe(unseen="prior", random_state=0).fit(Xe_dev, y_dev)
display(fw_e.get_iv_analysis()[["feature", "n_categories", "iv", "iv_ci_lower", "iv_ci_upper", "iv_significance"]])
print(f"AUC 2025 solo con EMPLEADOR_ID (WoE con WoePreprocessor): {roc_auc_score(y_oot, fw_e.predict_proba(Xe_oot)[:, 1]):.3f}")
"""),
("md", """
### 3.7 Explicación por cliente e intervalos para la predicción
`WeightOfEvidence` descompone la evidencia de cada cliente por variable; `predict_ci` propaga la incertidumbre de los WoE hasta la PD.
"""),
("code", """
expl = WeightOfEvidence(fw, dev[Xf_cols], pd.Series(y_dev), feature_names=Xf_cols)
cli = oot[Xf_cols].iloc[[0]]; r = expl.explain(cli)
print({k: r[k] for k in ["predicted_proba", "total_woe", "interpretation"]})
contr = pd.Series(r["feature_contributions"]).sort_values()
ci = np.asarray(fw.predict_ci(oot[Xf_cols].head(8))); p8 = fw.predict_proba(oot[Xf_cols].head(8))[:, 1]
fig, ax = plt.subplots(1, 2, figsize=(15, 4))
ax[0].barh(contr.index, contr.values, color=[ROJO if v > 0 else VERDE for v in contr]); ax[0].axvline(0, color="k"); ax[0].set_title("Contribución de cada variable al WoE total (+ = más riesgo)")
ax[1].errorbar(range(8), p8, yerr=[p8 - ci[:, 0], ci[:, 1] - p8], fmt="o", color=AZUL, capsize=5); ax[1].set_title("PD con IC 95 % para 8 clientes de 2025"); ax[1].set_xlabel("cliente")
ax[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}")); plt.tight_layout(); plt.show()
"""),
("md", """
### 3.8 Recalibración con datos nuevos: `finetune`
`finetune` conserva los tramos y recalcula los WoE (y opcionalmente el prior) con datos recientes. Lo probamos con el primer semestre de 2025 y evaluamos en el segundo.
"""),
("code", """
s1 = (oot.FECHA_SOLICITUD < "2025-07").values
fw_ft = copy.deepcopy(fw); fw_ft.finetune(oot[s1][Xf_cols], y_oot[s1], update_prior=True)
p_orig, p_ft = fw.predict_proba(oot[~s1][Xf_cols])[:, 1], fw_ft.predict_proba(oot[~s1][Xf_cols])[:, 1]
pd.DataFrame({"PD media": [p_orig.mean(), p_ft.mean()], "tasa observada 2S-2025": [y_oot[~s1].mean()] * 2,
              "AUC": [roc_auc_score(y_oot[~s1], p_orig), roc_auc_score(y_oot[~s1], p_ft)], "log-loss": [log_loss(y_oot[~s1], p_orig), log_loss(y_oot[~s1], p_ft)]},
             index=["WoE de desarrollo", "finetune con 1S-2025"]).style.format({"PD media": "{:.2%}", "tasa observada 2S-2025": "{:.2%}", "AUC": "{:.4f}", "log-loss": "{:.4f}"})
"""),
("md", """
### 3.9 `JointWoe`, multiclase y curvas CAP
`JointWoe` ajusta los pesos de todos los tramos **a la vez** con una logística L2 sobre los tramos codificados: corrige el doble conteo del naive Bayes y sigue produciendo una tabla de pesos por tramo. FastWoe también acepta objetivos **multiclase** (uno contra el resto).
"""),
("code", """
jw = JointWoe(C=1.0).fit(dev[Xf_cols], y_dev)
p_nb, p_jw = fw.predict_proba(oot[Xf_cols])[:, 1], jw.predict_proba(oot[Xf_cols])[:, 1]
print(f"AUC 2025: FastWoe naive Bayes {roc_auc_score(y_oot, p_nb):.4f} | JointWoe {roc_auc_score(y_oot, p_jw):.4f}")
print(f"PD media 2025: naive Bayes {p_nb.mean():.2%} | JointWoe {p_jw.mean():.2%} | observada {y_oot.mean():.2%}")
fig = plot_performance(y_oot, [p_nb, p_jw], labels=["FastWoe (naive Bayes)", "JointWoe"], show_plot=False, figsize=(7, 4.5))[0]
plt.show()
yc = p12.clase.values; Xc = pd.DataFrame({"tasa": p12.tasa.values})
fm = FastWoe(random_state=0).fit(Xc, yc)
print("Multiclase (peor atraso a 12 meses) - probabilidades de los 3 primeros créditos:"); print(np.round(fm.predict_proba(Xc.head(3)), 3))
"""),
("md", """
### 3.10 optbinning vs. fastwoe

| | **optbinning** | **fastwoe** |
|---|---|---|
| Filosofía | Diseñar los tramos óptimos bajo restricciones | Estimar el WoE con su incertidumbre |
| Motor | Programación con restricciones / entera mixta (OR-Tools) | `TargetEncoder` de scikit-learn + árbol / cuantiles |
| Convención WoE | ln(%buenos/%malos): + = menos riesgo | log-odds relativo de incumplir: + = más riesgo |
| Restricciones | Monotonía (11 tipos), tamaño, p-valor, número de tramos, gamma | Monotonía (−1/0/+1), tamaño de hoja |
| Objetivos | Binario, continuo, multiclase; 2D; lineal por partes | Binario, multiclase |
| Inferencia | Tests entre tramos, quality score | SE/IC del WoE, IV con IC y p-valor, IC de la PD |
| Dependencia | Doble conteo resuelto por la logística | WoE condicional (Good), JointWoe |
| Producción | `BinningProcess`, `Scorecard`, `ScorecardMonitoring`, JSON, sketch | Pipeline sklearn, `finetune`, explicador por cliente |
| Ventajas | Control fino, estándar de la industria, documentación regulatoria | Inferencia, alta cardinalidad sin sobreajuste, rapidez |
| Desventajas | Más lento con muchas categorías; sin IC del WoE | API en beta; menos restricciones; convención de signo distinta |

## 4. Benchmark: predicción de default fuera de tiempo
**Problema:** predecir el incumplimiento de las solicitudes de 2025 con un modelo desarrollado en 2022-2024. Mismas 22 variables candidatas para todos (incluidas las de alta cardinalidad cuando el método puede tratarlas).

| Modelo | Tratamiento de variables |
|---|---|
| **Benchmark sin WoE** | Logística regularizada sobre variables crudas transformadas: imputación de mediana, indicadores de faltante y de pensionista, logaritmos, recorte de la RCI, estandarización y one-hot de categóricas de baja cardinalidad (las de alta cardinalidad no se pueden usar) |
| optbinning por defecto | `BinningProcess` sin restricciones + logística |
| optbinning ajustado | Monotonía, códigos especiales, `cat_cutoff`, tamaño mínimo, selección por IV y quality score + logística |
| fastwoe naive Bayes | `FastWoe` (kbins) + `WoePreprocessor`; suma de WoE |
| fastwoe + logística | WoE de fastwoe (árbol, monotonía, especiales) como variables de una logística |
| fastwoe IV significativo | Igual, solo variables con IV significativo (p < 0,05) |
| JointWoe | Pesos de tramos ajustados conjuntamente |
"""),
("code", """
def ks(y, p): return ks_2samp(p[y == 1], p[y == 0]).statistic
def psi(a, b, bins=10):
    q = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1))); q[0], q[-1] = -np.inf, np.inf
    e = np.histogram(a, q)[0] / len(a); o = np.histogram(b, q)[0] / len(b); e, o = np.clip(e, 1e-6, None), np.clip(o, 1e-6, None)
    return np.sum((o - e) * np.log(o / e))
RES, PRED = {}, {}
def registrar(nombre, p_dev, p_oot, seg, nvars):
    PRED[nombre] = p_oot
    RES[nombre] = {"variables": nvars, "AUC 2025": roc_auc_score(y_oot, p_oot), "Gini 2025": 2 * roc_auc_score(y_oot, p_oot) - 1, "KS 2025": ks(y_oot, p_oot),
                   "log-loss 2025": log_loss(y_oot, p_oot), "Brier 2025": brier_score_loss(y_oot, p_oot), "PD media 2025": p_oot.mean(),
                   "AUC desarrollo": roc_auc_score(y_dev, p_dev), "PSI del score": psi(p_dev, p_oot), "segundos": seg}
NUM = [v for v in VARS if v not in CATS]; BAJA = [c for c in CATS if c not in ["AGENCIA_ID", "EMPLEADOR_ID", "COMERCIO_ALIADO"]]; ALTA = ["AGENCIA_ID", "EMPLEADOR_ID", "COMERCIO_ALIADO"]
def crudas(d):
    X = d[NUM + BAJA].copy()
    X["PENSIONISTA"] = (X.DAYS_EMPLOYED == 365243).astype(int); X["ANTIG"] = np.where(X.DAYS_EMPLOYED == 365243, 0, -X.DAYS_EMPLOYED / 365.25)
    for c in ["EXT_SOURCE_1", "EXT_SOURCE_3"]: X[c + "_NA"] = X[c].isna().astype(int)
    X["LOG_INGRESO"] = np.log(X.AMT_INCOME_TOTAL); X["LOG_CREDITO"] = np.log(X.AMT_CREDIT); X["RCI"] = X.RCI.clip(upper=3)
    return X.drop(columns=["DAYS_EMPLOYED", "AMT_INCOME_TOTAL", "AMT_CREDIT"])
Xr_d, Xr_o = crudas(dev), crudas(oot); med = Xr_d.median(numeric_only=True); Xr_d, Xr_o = Xr_d.fillna(med), Xr_o.fillna(med)
nums = [c for c in Xr_d if c not in BAJA]
t0_ = time.time()
raw = make_pipeline(ColumnTransformer([("n", StandardScaler(), nums), ("c", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01), BAJA)]), LogisticRegression(C=1.0, max_iter=3000)).fit(Xr_d, y_dev)
registrar("Benchmark sin WoE (crudas transformadas)", raw.predict_proba(Xr_d)[:, 1], raw.predict_proba(Xr_o)[:, 1], time.time() - t0_, len(nums) + len(BAJA))
# optbinning por defecto
t0_ = time.time(); bp0 = BinningProcess(VARS, categorical_variables=CATS).fit(dev[VARS], y_dev)
W0d, W0o = bp0.transform(dev[VARS], metric="woe"), bp0.transform(oot[VARS], metric="woe"); lr0 = LogisticRegression(C=1e6, max_iter=3000).fit(W0d, y_dev)
registrar("optbinning por defecto + logística", lr0.predict_proba(W0d)[:, 1], lr0.predict_proba(W0o)[:, 1], time.time() - t0_, len(VARS))
# optbinning ajustado (bp de la sección 2.9)
t0_ = time.time(); bp_b = BinningProcess(VARS, categorical_variables=CATS, binning_fit_params=PARAMS, min_bin_size=0.03, selection_criteria={"iv": {"min": 0.02, "max": 1.0}, "quality_score": {"min": 0.01}}).fit(dev[VARS], y_dev)
W1d, W1o = bp_b.transform(dev[VARS], metric="woe"), bp_b.transform(oot[VARS], metric="woe"); lr1 = LogisticRegression(C=1e6, max_iter=3000).fit(W1d, y_dev)
registrar("optbinning ajustado + selección + logística", lr1.predict_proba(W1d)[:, 1], lr1.predict_proba(W1o)[:, 1], time.time() - t0_, len(bp_b.get_support(names=True)))
# fastwoe
pre_b = WoePreprocessor(max_categories=40, min_count=100)
def fw_in(d, fit=False):
    X = d[VARS].copy(); X[ALTA] = pre_b.fit_transform(d[ALTA]) if fit else pre_b.transform(d[ALTA]); return X
Fd, Fo = fw_in(dev, True), fw_in(oot)
t0_ = time.time(); fk = FastWoe(binning_method="kbins", unseen="prior", random_state=0).fit(Fd, y_dev)
registrar("fastwoe naive Bayes (kbins)", fk.predict_proba(Fd)[:, 1], fk.predict_proba(Fo)[:, 1], time.time() - t0_, len(VARS))
t0_ = time.time(); ft = FastWoe(binning_method="tree", tree_kwargs={"min_samples_leaf": 800}, unseen="prior", special_codes=[365243], random_state=0,
                               monotonic_cst={"EXT_SOURCE_1": -1, "EXT_SOURCE_2": -1, "EXT_SOURCE_3": -1, "EDAD": -1, "RCI": 1}).fit(Fd, y_dev)
Td, To = ft.transform(Fd), ft.transform(Fo); lr2 = LogisticRegression(C=1e6, max_iter=3000).fit(Td, y_dev)
registrar("fastwoe (árbol + monotonía) + logística", lr2.predict_proba(Td)[:, 1], lr2.predict_proba(To)[:, 1], time.time() - t0_, len(VARS))
iv_b = ft.get_iv_analysis(); sig = iv_b[iv_b.iv_pvalue < 0.05].feature.tolist()
lr3 = LogisticRegression(C=1e6, max_iter=3000).fit(Td[sig], y_dev)
registrar("fastwoe IV significativo + logística", lr3.predict_proba(Td[sig])[:, 1], lr3.predict_proba(To[sig])[:, 1], np.nan, len(sig))
t0_ = time.time(); jwb = JointWoe(C=1.0).fit(Fd, y_dev)
registrar("fastwoe JointWoe", jwb.predict_proba(Fd)[:, 1], jwb.predict_proba(Fo)[:, 1], time.time() - t0_, len(VARS))
bench = pd.DataFrame(RES).T
bench.style.format({"variables": "{:.0f}", "AUC 2025": "{:.4f}", "Gini 2025": "{:.4f}", "KS 2025": "{:.4f}", "log-loss 2025": "{:.4f}", "Brier 2025": "{:.5f}",
                    "PD media 2025": "{:.2%}", "AUC desarrollo": "{:.4f}", "PSI del score": "{:.4f}", "segundos": "{:.1f}"}, na_rep="—").background_gradient(subset=["AUC 2025"], cmap="Greens")
"""),
("code", """
# Incertidumbre: IC bootstrap del AUC 2025 y de la diferencia contra el benchmark
rng = np.random.default_rng(1); B = 300; idx = [rng.integers(0, len(y_oot), len(y_oot)) for _ in range(B)]
base = PRED["Benchmark sin WoE (crudas transformadas)"]; filas = []
for nombre, p_ in PRED.items():
    aucs = np.array([roc_auc_score(y_oot[i], p_[i]) for i in idx]); dif = np.array([roc_auc_score(y_oot[i], p_[i]) - roc_auc_score(y_oot[i], base[i]) for i in idx])
    filas.append({"modelo": nombre, "AUC": roc_auc_score(y_oot, p_), "IC 2,5 %": np.percentile(aucs, 2.5), "IC 97,5 %": np.percentile(aucs, 97.5),
                  "Δ vs. benchmark": dif.mean(), "P(Δ > 0)": (dif > 0).mean()})
ic = pd.DataFrame(filas).set_index("modelo")
fig, ax = plt.subplots(1, 2, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1.3, 1]})
o = ic.sort_values("AUC").index; cols_ = [GRIS if "Benchmark" in n else AZUL if "optbinning" in n else ROJO for n in o]
ax[0].barh(o, ic.loc[o, "AUC"], xerr=[ic.loc[o, "AUC"] - ic.loc[o, "IC 2,5 %"], ic.loc[o, "IC 97,5 %"] - ic.loc[o, "AUC"]], color=cols_, capsize=4)
ax[0].set_xlim(0.70, 0.80); ax[0].set_title("AUC 2025 con IC bootstrap 95 % (gris: sin WoE; azul: optbinning; rojo: fastwoe)"); ax[0].tick_params(axis="y", labelsize=9)
for nombre, col in [("Benchmark sin WoE (crudas transformadas)", GRIS), ("optbinning ajustado + selección + logística", AZUL), ("fastwoe JointWoe", ROJO), ("fastwoe naive Bayes (kbins)", ORO)]:
    p_ = PRED[nombre]; q = pd.qcut(p_, 10, labels=False, duplicates="drop")
    cal = pd.DataFrame({"p": p_, "y": y_oot, "q": q}).groupby("q").mean(); ax[1].plot(cal.p, cal.y, "o-", color=col, label=nombre.split(" (")[0], lw=2)
ax[1].plot([0, .35], [0, .35], "k--", lw=1); ax[1].set_xlabel("PD predicha (decil)"); ax[1].set_ylabel("tasa observada 2025"); ax[1].set_title("Calibración por deciles"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
ic.style.format({"AUC": "{:.4f}", "IC 2,5 %": "{:.4f}", "IC 97,5 %": "{:.4f}", "Δ vs. benchmark": "{:+.4f}", "P(Δ > 0)": "{:.0%}"})
"""),
("md", """
**Lectura del benchmark:**
- **El WoE bien hecho supera al modelo sin WoE** por más de un punto de AUC fuera de tiempo. La ganancia viene de tres fuentes: no linealidades capturadas por los tramos, faltantes y códigos especiales tratados como tramos propios, y sobre todo el uso de las **categóricas de alta cardinalidad** (agencia, empleador, comercio), que el modelo crudo no puede usar.
- **optbinning por defecto es el peor modelo:** el empleador sin `cat_cutoff` sobreajusta (IV de desarrollo enorme, AUC de desarrollo inflado, caída fuera de tiempo). Las restricciones no son un adorno: son lo que hace que el binning generalice.
- **optbinning ajustado** logra el desempeño de los mejores con muchas menos variables (selección por IV y quality score), y con tramos monotónicos y documentables.
- **fastwoe** llega al mismo nivel con muy poco ajuste: `WoePreprocessor` controla la alta cardinalidad y el test de IV descarta las variables no significativas. Su versión naive Bayes ordena bien pero **sobreestima la PD** (doble conteo de evidencia): hay que pasar por una logística o por `JointWoe` para tener una PD calibrada.
- Las diferencias entre los mejores modelos WoE caben dentro del IC bootstrap: la elección entre librerías depende más de gobierno, documentación e inferencia que de un punto de AUC.

## 5. Ejercicios
1. Repite el benchmark **sin** las variables de alta cardinalidad. ¿Cuánto de la ventaja del WoE sobre el modelo crudo se explica por ellas?
2. En optbinning, cambia `divergence="js"` en el `BinningProcess` ajustado. ¿Cambian los tramos y el AUC?
3. En fastwoe, compara `binning_method="kbins"` y `"tree"` en el modelo con logística. ¿Cuál es más estable (PSI)?
4. Usa `finetune` con el 1S-2025 sobre el modelo `ft` y vuelve a evaluar el 2S-2025. ¿Mejora la calibración?
5. Construye con `ContinuousOptimalBinning` una tabla de LGD por plazo del crédito. ¿Tiene sentido de negocio la tendencia?
"""),
]

build(f"{M3}/notebooks/M03_S03_WoE_IV_optbinning_y_fastwoe.ipynb",
      "Módulo 3 · Sesión 3: Weight of Evidence, Information Value y binning óptimo con optbinning y fastwoe",
      "Laboratorio: WoE/IV desde cero, diagnóstico del IV, optbinning (binario, continuo, multiclase, piecewise, 2D), fastwoe (inferencia, condicional, finetune, JointWoe) y benchmark fuera de tiempo",
      cells)
