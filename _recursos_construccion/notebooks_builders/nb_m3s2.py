from nbhelper import build, SETUP
import sys
M3 = sys.argv[1]

cells = [
("md", """
## Objetivos de la sesión (2 horas)

1. Entender qué es la **multicolinealidad**, cómo se diagnostica (correlación, VIF, número de condición) y su impacto en **modelos lineales y logísticos**, con simulaciones y con la cartera.
2. Aplicar **regularización ridge (L2), lasso (L1) y elastic net**: geometría, trayectorias, validación cruzada, estabilidad y la importancia de estandarizar.
3. Comparar métodos de **selección de variables**: filtros, agrupamiento de variables correlacionadas, stepwise AIC/BIC (y su inestabilidad), L1, **stability selection**, permutación, y el sesgo de seleccionar con todos los datos.
4. Aplicar **métodos avanzados**: **splines** (bases, nudos, sobreajuste) e **interacciones** con varias metodologías: término producto con test LR, modelos segmentados, árboles sobre residuos, **WoE 2D con `OptimalBinning2D`** de optbinning y splines bivariados.

| Bloque | Tiempo | Contenido |
|---|---|---|
| 1 | 25 min | Multicolinealidad: simulación, diagnóstico y consecuencias |
| 2 | 30 min | Regularización ridge, lasso y elastic net |
| 3 | 30 min | Selección de variables |
| 4 | 25 min | Métodos avanzados: splines e interacciones |
| 5 | 10 min | Ejercicios |
"""),
("code", SETUP + """
import warnings; warnings.filterwarnings("ignore")
import statsmodels.api as sm, sklearn
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, cross_val_score
plt.rcParams["figure.dpi"] = 110

NUEVA_API = tuple(int(v) for v in sklearn.__version__.split(".")[:2]) >= (1, 8)
def logit_pen(C=1.0, l1_ratio=0.0, **kw):
    \"\"\"Logística penalizada compatible con scikit-learn antiguo (penalty=) y >= 1.8 (l1_ratio=).\"\"\"
    if NUEVA_API:
        return LogisticRegression(C=C, l1_ratio=l1_ratio, solver="saga", max_iter=5000, **kw)
    pen = "l2" if l1_ratio == 0 else "l1" if l1_ratio == 1 else "elasticnet"
    return LogisticRegression(C=C, penalty=pen, l1_ratio=l1_ratio if pen == "elasticnet" else None, solver="saga", max_iter=5000, **kw)

app = pd.read_csv(DATA / "hc_application_sintetico.csv").drop_duplicates()
app["EDAD"] = -app.DAYS_BIRTH / 365.25
app["ANTIG"] = np.where(app.DAYS_EMPLOYED == 365243, 0, -app.DAYS_EMPLOYED / 365.25)
app["PENSIONISTA"] = (app.DAYS_EMPLOYED == 365243).astype(int)
app["RCI"] = app.AMT_ANNUITY / (app.AMT_INCOME_TOTAL / 12)
app["LTI"] = app.AMT_CREDIT / app.AMT_INCOME_TOTAL
app["LOG_INGRESO"] = np.log(app.AMT_INCOME_TOTAL); app["LOG_CREDITO"] = np.log(app.AMT_CREDIT)
app["LOG_CUOTA"] = np.log(app.AMT_ANNUITY); app["LOG_BIEN"] = np.log(app.AMT_GOODS_PRICE.fillna(app.AMT_CREDIT))
for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]:
    app[c + "_F"] = app[c].fillna(app[c].median()); app[c + "_NA"] = app[c].isna().astype(int)
app["EXT_PROM"] = app[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1).fillna(0.5)
app["HOMBRE"] = (app.CODE_GENDER == "M").astype(int); app["SIN_AUTO"] = (app.FLAG_OWN_CAR == "N").astype(int)
app["EDU_SUP"] = (app.NAME_EDUCATION_TYPE == "Higher education").astype(int)
app["DIGITAL"] = (app.CANAL == "Digital").astype(int); app["RETAIL"] = (app.CANAL == "Retail aliado").astype(int)
CANDIDATAS = ["EXT_SOURCE_1_F", "EXT_SOURCE_2_F", "EXT_SOURCE_3_F", "EXT_SOURCE_1_NA", "EXT_SOURCE_3_NA", "EXT_PROM", "EDAD", "ANTIG", "PENSIONISTA",
              "RCI", "LTI", "LOG_INGRESO", "LOG_CREDITO", "LOG_CUOTA", "LOG_BIEN", "AMT_REQ_CREDIT_BUREAU_YEAR", "CNT_CHILDREN",
              "REGION_RATING_CLIENT", "HOMBRE", "SIN_AUTO", "EDU_SUP", "DIGITAL", "RETAIL"]
dev = app[app.FECHA_SOLICITUD < "2025-01"]; oot = app[app.FECHA_SOLICITUD >= "2025-01"]       # desarrollo vs. fuera de tiempo
print(f"{len(CANDIDATAS)} variables candidatas | desarrollo: {len(dev):,} | fuera de tiempo (2025): {len(oot):,}")
"""),
# ============================================================ 1. MULTICOLINEALIDAD
("md", """
## 1. Multicolinealidad

**Definición:** existe multicolinealidad cuando una variable explicativa se puede predecir (casi) exactamente a partir de las demás. En el extremo (colinealidad perfecta) la matriz $X^\\top X$ es singular y los coeficientes no están identificados; en la práctica es una cuestión de **grado**.

**De dónde viene en riesgo de crédito:**
- Variables que miden lo mismo: monto del crédito, precio del bien y cuota (`LOG_CREDITO`, `LOG_BIEN`, `LOG_CUOTA`).
- Ratios construidos con otras variables del modelo: `RCI` = cuota / ingreso, `LTI` = crédito / ingreso.
- Promedios o sumas que incluyen a sus componentes: `EXT_PROM` contiene a `EXT_SOURCE_2`.
- Dummies redundantes (trampa de las dummies), edad y antigüedad laboral, saldo y línea de tarjeta.

**Qué hace (y qué no hace):**
- **No sesga** los coeficientes ni empeora las predicciones dentro de la población de desarrollo.
- **Infla la varianza** de los coeficientes: en una regresión lineal, $\\text{Var}(\\hat\\beta_j) = \\dfrac{\\sigma^2}{n\\,\\text{Var}(x_j)} \\cdot \\dfrac{1}{1 - R_j^2}$. El segundo factor es el **VIF**.
- En la **logística** ocurre lo mismo con $(X^\\top W X)^{-1}$ en lugar de $(X^\\top X)^{-1}$: la matriz de información ponderada por $p_i(1-p_i)$ queda casi singular.

### 1.1 Simulación: dos variables correlacionadas
Generamos $x_1, x_2$ con correlación $\\rho$ y un modelo verdadero $\\eta = -2{,}5 + 0{,}5\\,x_1 + 0{,}5\\,x_2$. Estimamos 300 veces el modelo lineal (sobre $\\eta$ + ruido) y el logístico (sobre $y$ Bernoulli).
"""),
("code", """
rng = np.random.default_rng(0)
def simular(rho, n=2000, R=300):
    lin, log_ = [], []
    for _ in range(R):
        x1 = rng.normal(size=n); x2 = rho * x1 + np.sqrt(1 - rho ** 2) * rng.normal(size=n)
        X = sm.add_constant(np.column_stack([x1, x2])); eta = -2.5 + 0.5 * x1 + 0.5 * x2
        lin.append(sm.OLS(eta + rng.normal(scale=1.0, size=n), X).fit().params[1:])
        y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
        log_.append(sm.Logit(y, X).fit(disp=0).params[1:])
    return np.array(lin), np.array(log_)
rhos = [0.0, 0.5, 0.8, 0.9, 0.95, 0.99]
sims = {r: simular(r) for r in rhos}
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
for r, c in [(0.0, GRIS), (0.95, ROJO)]:
    ax[0].scatter(sims[r][1][:, 0], sims[r][1][:, 1], s=8, alpha=.5, color=c, label=f"ρ = {r}")
ax[0].axvline(0.5, color="k", lw=.6); ax[0].axhline(0.5, color="k", lw=.6); ax[0].set_xlabel("β̂₁"); ax[0].set_ylabel("β̂₂")
ax[0].set_title("Logística: estimaciones de β₁ y β₂ (300 muestras)"); ax[0].legend()
vif_teo = [1 / (1 - r ** 2) for r in rhos]
ax[1].plot(rhos, [sims[r][0][:, 0].std() for r in rhos], "o-", color=AZUL, lw=2.5, label="regresión lineal")
ax[1].plot(rhos, [sims[r][1][:, 0].std() for r in rhos], "o-", color=ROJO, lw=2.5, label="regresión logística")
ax[1].set_xlabel("correlación ρ entre x₁ y x₂"); ax[1].set_ylabel("desv. estándar de β̂₁"); ax[1].set_title("La incertidumbre crece con ρ"); ax[1].legend()
base_l, base_g = sims[0.0][0][:, 0].std(), sims[0.0][1][:, 0].std()
ax[2].plot(rhos, vif_teo, "k--", lw=2, label="VIF teórico = 1/(1 − ρ²)")
ax[2].plot(rhos, [(sims[r][0][:, 0].std() / base_l) ** 2 for r in rhos], "o", color=AZUL, ms=9, label="lineal (simulado)")
ax[2].plot(rhos, [(sims[r][1][:, 0].std() / base_g) ** 2 for r in rhos], "s", color=ROJO, ms=8, label="logística (simulado)")
ax[2].set_yscale("log"); ax[2].set_xlabel("ρ"); ax[2].set_ylabel("Var(β̂₁) / Var(β̂₁ | ρ = 0)"); ax[2].set_title("El VIF explica la inflación de la varianza"); ax[2].legend()
plt.tight_layout(); plt.show()
sim_tab = pd.DataFrame({"ρ": rhos, "VIF teórico": vif_teo,
    "sd β̂₁ lineal": [sims[r][0][:, 0].std() for r in rhos], "sd β̂₁ logística": [sims[r][1][:, 0].std() for r in rhos],
    "sd (β̂₁ + β̂₂) logística": [sims[r][1].sum(1).std() for r in rhos], "% β̂₁ < 0 (logística)": [(sims[r][1][:, 0] < 0).mean() for r in rhos]}).set_index("ρ")
sim_tab.style.format({"VIF teórico": "{:.1f}", "sd β̂₁ lineal": "{:.3f}", "sd β̂₁ logística": "{:.3f}", "sd (β̂₁ + β̂₂) logística": "{:.3f}", "% β̂₁ < 0 (logística)": "{:.0%}"})
"""),
("md", """
**Lectura:**
- Con $\\rho = 0{,}95$ las estimaciones se alinean sobre una **recta de pendiente negativa**: si $\\hat\\beta_1$ sale alto, $\\hat\\beta_2$ sale bajo. Los datos identifican bien la **suma** $\\beta_1 + \\beta_2$ (su desviación casi no cambia), pero no cómo se reparte entre las dos variables.
- La varianza de cada coeficiente crece exactamente como el **VIF**, en la regresión lineal y en la logística.
- En la logística el problema es mayor que en la lineal con el mismo $n$: cada cliente aporta información $p_i(1-p_i) \\approx 0{,}07$ (PD baja), así que la información efectiva es pequeña. Con $\\rho = 0{,}99$ el coeficiente sale **negativo** en una fracción de las muestras aunque el verdadero sea +0,5.

### 1.2 Las predicciones no se ven afectadas
"""),
("code", """
rng = np.random.default_rng(1); n = 2000
xt1 = rng.normal(size=500); xt2 = 0.99 * xt1 + np.sqrt(1 - 0.99 ** 2) * rng.normal(size=500); Xt = sm.add_constant(np.column_stack([xt1, xt2]))
coefs, preds = [], []
for _ in range(200):
    x1 = rng.normal(size=n); x2 = 0.99 * x1 + np.sqrt(1 - 0.99 ** 2) * rng.normal(size=n); X = sm.add_constant(np.column_stack([x1, x2]))
    y = (rng.random(n) < 1 / (1 + np.exp(-(-2.5 + 0.5 * x1 + 0.5 * x2)))).astype(int)
    m = sm.Logit(y, X).fit(disp=0); coefs.append(m.params[1]); preds.append(m.predict(Xt))
coefs, preds = np.array(coefs), np.array(preds)
cv_coef = coefs.std() / abs(coefs.mean()); cv_pred = (preds.std(0) / preds.mean(0)).mean()
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].hist(coefs, bins=30, color=ROJO); ax[0].axvline(0.5, color="k", ls="--"); ax[0].set_title(f"β̂₁ con ρ = 0,99: coef. de variación {cv_coef:.0%}"); ax[0].set_xlabel("β̂₁")
o = np.argsort(preds.mean(0)); ax[1].fill_between(range(500), np.percentile(preds, 5, 0)[o], np.percentile(preds, 95, 0)[o], color=AZUL, alpha=.3, label="banda 5-95 % entre muestras")
ax[1].plot(preds.mean(0)[o], color=AZUL, lw=2, label="PD media"); ax[1].set_title(f"PD de 500 clientes nuevos: coef. de variación medio {cv_pred:.0%}"); ax[1].set_xlabel("clientes ordenados por PD"); ax[1].legend()
plt.tight_layout(); plt.show()
print(f"Coeficiente de variación del coeficiente: {cv_coef:.0%} | de la PD predicha: {cv_pred:.0%}")
"""),
("md", """
**Lectura:** el coeficiente varía enormemente entre muestras, pero la PD predicha para clientes con la misma estructura de correlación es estable. El problema aparece si en producción la correlación **cambia** (por ejemplo, una nueva política que desacopla monto y precio del bien): entonces las predicciones extrapolan con coeficientes absurdos.

### 1.3 Diagnóstico en la cartera
**Diagnósticos:**
- Correlación por pares (|ρ| > 0,7 suele ser alerta), que no detecta combinaciones de tres o más variables.
- **VIF** $= 1/(1 - R_j^2)$, donde $R_j^2$ es el $R^2$ de regresar $x_j$ contra las demás. VIF > 5-10 indica problema.
- **Número de condición** $\\kappa = \\sigma_{max}/\\sigma_{min}$ de la matriz de diseño estandarizada: > 30 sugiere colinealidad severa. Los autovalores pequeños señalan **qué combinación** de variables es casi constante.
"""),
("code", """
num = ["EXT_SOURCE_2_F", "EXT_PROM", "EDAD", "ANTIG", "PENSIONISTA", "RCI", "LTI", "LOG_INGRESO", "LOG_CREDITO", "LOG_CUOTA", "LOG_BIEN"]
corr = dev[num].corr()
Xv = sm.add_constant(StandardScaler().fit_transform(dev[num]))
vif = pd.Series([variance_inflation_factor(Xv, i) for i in range(1, Xv.shape[1])], index=num).sort_values(ascending=False)
fig, ax = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw={"width_ratios": [1.25, 1]})
im = ax[0].imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1); ax[0].set_xticks(range(len(num))); ax[0].set_xticklabels(num, rotation=60, ha="right", fontsize=9)
ax[0].set_yticks(range(len(num))); ax[0].set_yticklabels(num, fontsize=9); ax[0].grid(False)
for i in range(len(num)):
    for j in range(len(num)):
        if abs(corr.values[i, j]) > 0.5 and i != j: ax[0].text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
plt.colorbar(im, ax=ax[0], shrink=.8); ax[0].set_title("Correlaciones entre candidatas numéricas")
cols = [ROJO if v > 10 else ORO if v > 5 else AZUL for v in vif.values]
ax[1].barh(vif.index[::-1], vif.values[::-1], color=cols[::-1]); ax[1].set_xscale("log"); ax[1].axvline(5, color=ORO, ls="--"); ax[1].axvline(10, color=ROJO, ls="--")
ax[1].set_title("VIF (escala log)"); ax[1].set_xlabel("VIF")
plt.tight_layout(); plt.show()
ev, evec = np.linalg.eigh(np.corrcoef(dev[num].values, rowvar=False))
print(f"Número de condición (estandarizado): {np.linalg.cond(Xv):.1f}")
print(f"Autovalor más pequeño de la matriz de correlación: {ev[0]:.4f}. Combinación casi constante:")
print(pd.Series(evec[:, 0], index=num)[lambda s: s.abs() > 0.2].round(2).to_string())
"""),
("md", """
**Lectura:** `LOG_CREDITO`, `LOG_BIEN` y `LOG_CUOTA` son casi la misma información (el monto del crédito); `RCI` y `LTI` se construyen con ellas y con el ingreso. El autovalor más pequeño identifica la combinación casi constante: `LOG_CREDITO − LOG_BIEN` ≈ constante, porque el crédito financia casi siempre el precio del bien.

### 1.4 Consecuencia en la cartera: coeficientes inestables
Estimemos el mismo modelo en 200 muestras bootstrap, con y sin las variables redundantes.
"""),
("code", """
rng = np.random.default_rng(0)
def boot_coefs(cols, B=200, n=8000):
    out, pr = [], []
    ref = dev.sample(2000, random_state=99)
    for _ in range(B):
        s = dev.sample(n, replace=True, random_state=int(rng.integers(1e9)))
        m = sm.Logit(s.TARGET, sm.add_constant(s[cols])).fit(disp=0)
        out.append(m.params[cols]); pr.append(m.predict(sm.add_constant(ref[cols])))
    return pd.DataFrame(out), np.array(pr)
con, pr_con = boot_coefs(["EXT_SOURCE_2_F", "EXT_PROM", "LOG_CREDITO", "LOG_BIEN", "LOG_CUOTA", "LOG_INGRESO"])
sin, pr_sin = boot_coefs(["EXT_PROM", "LOG_CREDITO", "LOG_INGRESO"])
res = pd.DataFrame({"media (con redundantes)": con.mean(), "desv. (con redundantes)": con.std(), "% signo negativo (con)": (con < 0).mean(),
                    "media (sin)": sin.mean(), "desv. (sin)": sin.std()})
fig, ax = plt.subplots(1, 2, figsize=(15, 4.3))
ax[0].hist(con.LOG_CREDITO, bins=30, color=ROJO, alpha=.7, label="con redundantes"); ax[0].hist(sin.LOG_CREDITO, bins=30, color=AZUL, alpha=.8, label="sin redundantes")
ax[0].axvline(0, color="k", lw=1); ax[0].set_title("Coeficiente de LOG_CREDITO en 200 bootstraps"); ax[0].legend()
ax[1].scatter(con.LOG_CREDITO, con.LOG_BIEN, s=10, color=ROJO, alpha=.6); ax[1].set_xlabel("β LOG_CREDITO"); ax[1].set_ylabel("β LOG_BIEN")
ax[1].set_title(f"Las gemelas se compensan: correlación de los β = {np.corrcoef(con.LOG_CREDITO, con.LOG_BIEN)[0, 1]:.2f}")
plt.tight_layout(); plt.show()
print(f"Desv. media de la PD predicha entre bootstraps: con redundantes {pr_con.std(0).mean():.4f} | sin redundantes {pr_sin.std(0).mean():.4f}")
res.style.format({c: "{:.3f}" for c in res.columns if "%" not in c} | {"% signo negativo (con)": "{:.0%}"})
"""),
("md", """
**Lectura:** con variables redundantes, los coeficientes de los montos tienen desviaciones varias veces mayores y su **signo cambia** entre muestras; los de las gemelas se compensan (correlación cercana a −1). La PD predicha casi no cambia. El modelo predice igual, pero ningún comité aprobaría un scorecard donde "más monto" a veces suma y a veces resta riesgo.

| Remedio | Cómo | Costo |
|---|---|---|
| Eliminar redundantes | Criterio de negocio + VIF + agrupamiento de variables | Perder algo de información |
| Construir ratios o índices | `RCI`, `LTI`, componentes principales | Interpretación (PCA) |
| Regularizar | Ridge / elastic net (sección 2) | Coeficientes sesgados hacia 0 |
| WoE y binning | Discretizar y elegir una variable por concepto (sesión 3) | Pérdida de granularidad |
| Recolectar más datos | Aumenta la información total | No siempre posible |
"""),
# ============================================================ 2. REGULARIZACIÓN
("md", """
## 2. Regularización: ridge, lasso y elastic net
Maximizamos una log-verosimilitud **penalizada**:
$$\\max_\\beta \\; \\ell(\\beta) - \\lambda\\left[\\alpha \\|\\beta\\|_1 + \\tfrac{1-\\alpha}{2}\\|\\beta\\|_2^2\\right], \\qquad C = 1/\\lambda \\text{ en scikit-learn}$$

| Penalización | Historia | Efecto | Uso típico |
|---|---|---|---|
| **Ridge (L2)**, α = 0 | Tikhonov (1943) en problemas inversos; Hoerl y Kennard (1970) en regresión | Encoge todos los coeficientes, no los anula | Multicolinealidad, estabilidad |
| **Lasso (L1)**, α = 1 | Tibshirani (1996); LARS de Efron et al. (2004) | Anula coeficientes: **selecciona variables** | Selección con muchas candidatas |
| **Elastic net**, 0 < α < 1 | Zou y Hastie (2005); glmnet de Friedman, Hastie y Tibshirani (2010) | Selecciona y reparte el peso entre correlacionadas | Grupos de variables correlacionadas |

**Interpretación bayesiana:** ridge es el estimador MAP con un prior normal sobre β; lasso, con un prior de Laplace (Módulo 6).

> Las variables deben **estandarizarse** antes de penalizar; si no, la penalización depende de las unidades.

### 2.1 Geometría: por qué el lasso produce ceros
Penalizar equivale a maximizar la verosimilitud **sujeta** a $\\|\\beta\\|_2^2 \\le t$ (un círculo) o $\\|\\beta\\|_1 \\le t$ (un rombo). Las curvas de nivel de la verosimilitud tocan el rombo, con mucha frecuencia, en una **esquina**, donde un coeficiente vale exactamente cero.
"""),
("code", """
sub2 = dev.sample(6000, random_state=3)
Z = StandardScaler().fit_transform(sub2[["EXT_SOURCE_2_F", "EXT_SOURCE_3_F"]]); yz = sub2.TARGET.values
mle2 = sm.Logit(yz, sm.add_constant(Z)).fit(disp=0).params
b0 = mle2[0]
g1 = np.linspace(-0.9, 0.25, 160); g2 = np.linspace(-0.9, 0.25, 160)
LL = np.array([[np.sum(yz * (b0 + a * Z[:, 0] + b * Z[:, 1]) - np.logaddexp(0, b0 + a * Z[:, 0] + b * Z[:, 1])) for a in g1] for b in g2])
fig, ax = plt.subplots(1, 2, figsize=(14, 6))
for a_, nombre, t in [(ax[0], "Ridge: ‖β‖₂² ≤ t", "l2"), (ax[1], "Lasso: ‖β‖₁ ≤ t", "l1")]:
    a_.contour(g1, g2, LL, levels=np.sort(LL.max() - np.array([2, 8, 20, 40, 70, 110])), colors=GRIS, linewidths=1)
    a_.plot(*mle2[1:], "*", color=ROJO, ms=16, label="MLE")
    r = 0.35
    if t == "l2":
        th = np.linspace(0, 2 * np.pi, 200); a_.fill(r * np.cos(th), r * np.sin(th), color=AZUL, alpha=.25)
        cand = [(r * np.cos(x), r * np.sin(x)) for x in np.linspace(0, 2 * np.pi, 2000)]
    else:
        a_.fill([r, 0, -r, 0], [0, r, 0, -r], color=AZUL, alpha=.25)
        s_ = np.linspace(0, 1, 500); cand = [(r * (1 - u), -r * u) for u in s_] + [(-r * u, -r * (1 - u)) for u in s_] + [(-r * (1 - u), r * u) for u in s_] + [(r * u, r * (1 - u)) for u in s_]
    ll_c = [np.sum(yz * (b0 + a * Z[:, 0] + b * Z[:, 1]) - np.logaddexp(0, b0 + a * Z[:, 0] + b * Z[:, 1])) for a, b in cand[::4]]
    best = cand[::4][int(np.argmax(ll_c))]; a_.plot(*best, "o", color=AZUL, ms=11, label=f"solución penalizada ({best[0]:+.2f}, {best[1]:+.2f})")
    a_.axhline(0, color="k", lw=.7); a_.axvline(0, color="k", lw=.7); a_.set_aspect("equal"); a_.set_title(nombre)
    a_.set_xlabel("β EXT_SOURCE_2 (estand.)"); a_.set_ylabel("β EXT_SOURCE_3 (estand.)"); a_.legend(loc="upper left", fontsize=9)
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** con el mismo "presupuesto" $t$, ridge reparte el peso entre las dos variables (punto sobre el círculo con ambos coeficientes distintos de cero) mientras que el lasso, al tocar el rombo cerca de una esquina, concentra el peso. Con más variables, las esquinas y aristas del rombo se multiplican y aparecen muchos ceros exactos.

### 2.2 Variables gemelas: ridge reparte, lasso elige una, elastic net agrupa
Simulamos cuatro variables: dos gemelas ($\\rho = 0{,}95$) con efecto real, una variable independiente con efecto y una variable de ruido.
"""),
("code", """
rng = np.random.default_rng(5); n = 3000
g_a = rng.normal(size=n); g_b = 0.95 * g_a + np.sqrt(1 - 0.95 ** 2) * rng.normal(size=n); x_ind = rng.normal(size=n); ruido = rng.normal(size=n)
Xg = np.column_stack([g_a, g_b, x_ind, ruido]); yg = (rng.random(n) < 1 / (1 + np.exp(-(-2.3 + 0.4 * g_a + 0.4 * g_b + 0.5 * x_ind)))).astype(int)
etiquetas = ["gemela A", "gemela B", "independiente", "ruido"]; colores = [AZUL, "#4C8BF5", VERDE, GRIS]
Cs_g = np.logspace(-3, 1, 30)
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5), sharey=True)
for a_, (nombre, l1r) in zip(ax, [("Ridge (L2)", 0.0), ("Elastic net (α = 0,5)", 0.5), ("Lasso (L1)", 1.0)]):
    path = np.array([logit_pen(C, l1r).fit(Xg, yg).coef_[0] for C in Cs_g])
    for j in range(4): a_.plot(np.log10(Cs_g), path[:, j], lw=2.5, color=colores[j], label=etiquetas[j])
    a_.axhline(0, color="k", lw=.6); a_.set_title(nombre); a_.set_xlabel("log10(C)  (← más penalización)")
ax[0].set_ylabel("coeficiente"); ax[0].legend(); plt.suptitle("Verdad: gemelas 0,4 y 0,4; independiente 0,5; ruido 0", weight="bold"); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** ridge mantiene a las dos gemelas con pesos parecidos en todo el camino. El lasso deja entrar primero a una gemela y retrasa a la otra: con penalización intermedia **elige una de las dos** (cuál, depende de la muestra). Elastic net las hace entrar juntas (*grouping effect*, Zou y Hastie 2005). Ninguno incluye la variable de ruido hasta penalizaciones muy pequeñas.

### 2.3 Trayectorias en la cartera (23 candidatas)
"""),
("code", """
sub = dev.sample(20000, random_state=1)
Xs = StandardScaler().fit_transform(sub[CANDIDATAS]); ys = sub.TARGET.values
Cs = np.logspace(-3.5, 0.5, 18)
destacar = {"EXT_PROM": ROJO, "EXT_SOURCE_2_F": AZUL, "LOG_CREDITO": ORO, "LOG_BIEN": VERDE, "EDAD": "#7B2D8E", "RCI": "#E4572E"}
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8), sharey=True)
paths = {}
for a, (nombre, l1r) in zip(ax, [("L2 (ridge)", 0.0), ("Elastic net (α = 0,5)", 0.5), ("L1 (lasso)", 1.0)]):
    path = np.array([logit_pen(C, l1r).fit(Xs, ys).coef_[0] for C in Cs]); paths[nombre] = path
    for j, v in enumerate(CANDIDATAS):
        a.plot(np.log10(Cs), path[:, j], lw=2.4 if v in destacar else 1, color=destacar.get(v, "#C9CED6"), label=v if v in destacar else None)
    a.axhline(0, color="black", lw=.6); a.set_title(nombre); a.set_xlabel("log10(C)  (← más penalización)")
ax[0].set_ylabel("coeficiente (variables estandarizadas)"); ax[2].legend(fontsize=9, loc="lower left")
plt.suptitle("Trayectorias de coeficientes según la penalización", weight="bold"); plt.tight_layout(); plt.show()
nz = pd.DataFrame({k: (np.abs(v) > 1e-6).sum(1) for k, v in paths.items()}, index=np.round(np.log10(Cs), 2))
print("Número de coeficientes distintos de cero por nivel de penalización:"); print(nz.T.iloc[:, ::3].to_string())
"""),
("md", """
### 2.4 Elegir la penalización por validación cruzada
"""),
("code", """
cv = StratifiedKFold(5, shuffle=True, random_state=0)
grid = []
for l1r in [0.0, 0.5, 1.0]:
    for C in np.logspace(-3, 0.5, 10):
        sc = cross_val_score(make_pipeline(StandardScaler(), logit_pen(C, l1r)), sub[CANDIDATAS], ys, cv=cv, scoring="neg_log_loss")
        grid.append((l1r, C, -sc.mean(), sc.std() / np.sqrt(5)))
g = pd.DataFrame(grid, columns=["l1_ratio", "C", "logloss_cv", "se"])
best = g.loc[g.logloss_cv.idxmin()]
plt.figure(figsize=(10, 4.3))
for l1r, col, nm in [(0.0, AZUL, "ridge"), (0.5, ORO, "elastic net"), (1.0, ROJO, "lasso")]:
    gg = g[g.l1_ratio == l1r]; plt.errorbar(np.log10(gg.C), gg.logloss_cv, yerr=gg.se, fmt="o-", color=col, lw=2, capsize=3, label=nm)
plt.axhline(best.logloss_cv + best.se, color=GRIS, ls="--", label="mínimo + 1 SE"); plt.xlabel("log10(C)  (← más penalización)"); plt.ylabel("log-loss de validación cruzada")
plt.title("Validación cruzada (5 folds) sobre 20 000 clientes"); plt.legend(); plt.show()
print(f"Mejor combinación: l1_ratio = {best.l1_ratio}, C = {best.C:.4f}, log-loss = {best.logloss_cv:.5f}")
mejor = make_pipeline(StandardScaler(), logit_pen(best.C, best.l1_ratio)).fit(dev[CANDIDATAS], dev.TARGET)
coef = pd.Series(mejor[-1].coef_[0], index=CANDIDATAS)
print(f"Variables con coeficiente distinto de cero: {(coef.abs() > 1e-6).sum()} de {len(CANDIDATAS)}")
print(f"AUC fuera de tiempo: {roc_auc_score(oot.TARGET, mejor.predict_proba(oot[CANDIDATAS])[:, 1]):.4f}")
"""),
("md", """
**Lectura:** con mucha penalización el log-loss se deteriora rápido (el modelo queda sub-ajustado); con poca, la curva se aplana. Con 20 000 clientes y 23 variables la penalización óptima es suave: la regularización aporta más **estabilidad** que poder predictivo. La regla de **un error estándar** elige el modelo más penalizado cuyo error está dentro de 1 SE del mínimo: más simple y casi igual de bueno.

### 2.5 Ridge estabiliza los coeficientes
Repetimos el bootstrap de la sección 1.4 con el modelo de variables redundantes, ahora con ridge.
"""),
("code", """
rng = np.random.default_rng(0); cols_r = ["EXT_SOURCE_2_F", "EXT_PROM", "LOG_CREDITO", "LOG_BIEN", "LOG_CUOTA", "LOG_INGRESO"]
sc_r = StandardScaler().fit(dev[cols_r]); out = {"MLE": [], "ridge C = 0,01": [], "ridge C = 0,001": []}
for _ in range(100):
    s = dev.sample(8000, replace=True, random_state=int(rng.integers(1e9))); Xb = sc_r.transform(s[cols_r])
    out["MLE"].append(sm.Logit(s.TARGET, sm.add_constant(Xb)).fit(disp=0).params[1:])
    out["ridge C = 0,01"].append(logit_pen(0.01, 0.0).fit(Xb, s.TARGET).coef_[0]); out["ridge C = 0,001"].append(logit_pen(0.001, 0.0).fit(Xb, s.TARGET).coef_[0])
fig, ax = plt.subplots(figsize=(11, 4.3)); w = 0.27; xi = np.arange(len(cols_r))
for k, (nm, col) in enumerate([("MLE", ROJO), ("ridge C = 0,01", ORO), ("ridge C = 0,001", AZUL)]):
    arr = np.array(out[nm]); ax.bar(xi + (k - 1) * w, arr.std(0), w, color=col, label=nm)
ax.set_xticks(xi, cols_r, rotation=15); ax.set_ylabel("desv. del coeficiente estandarizado"); ax.set_title("Variabilidad de los coeficientes en 100 bootstraps"); ax.legend(); plt.show()
pd.DataFrame({nm: np.array(v).mean(0) for nm, v in out.items()}, index=cols_r).style.format("{:+.3f}").set_caption("Coeficiente medio (variables estandarizadas)")
"""),
("md", """
**Lectura:** ridge reduce la variabilidad de los coeficientes de las gemelas en un orden de magnitud y les da signos razonables y parecidos, a cambio de **encoger** (sesgar) los efectos hacia cero. Es el compromiso sesgo-varianza.

### 2.6 La escala importa: sin estandarizar, el lasso elige por unidades
"""),
("code", """
m_crudo = logit_pen(0.002, 1.0).fit(sub[CANDIDATAS], ys)
m_est = make_pipeline(StandardScaler(), logit_pen(0.002, 1.0)).fit(sub[CANDIDATAS], ys)
esc = pd.DataFrame({"desv. estándar de la variable": sub[CANDIDATAS].std(), "lasso sin estandarizar": m_crudo.coef_[0], "lasso estandarizado": m_est[-1].coef_[0]})
esc["elegida (sin estand.)"] = esc["lasso sin estandarizar"].abs() > 1e-6; esc["elegida (estand.)"] = esc["lasso estandarizado"].abs() > 1e-6
esc[esc["elegida (sin estand.)"] | esc["elegida (estand.)"]].style.format({"desv. estándar de la variable": "{:.3f}", "lasso sin estandarizar": "{:+.4f}", "lasso estandarizado": "{:+.4f}"})
"""),
("md", """
**Lectura:** sin estandarizar, el lasso favorece variables con mucha dispersión (edad, antigüedad en años) porque necesitan coeficientes pequeños, y castiga a las de escala chica (los scores externos, entre 0 y 1, o las dummies). Con las mismas C, los conjuntos elegidos son distintos. `StandardScaler` dentro del pipeline (ajustado solo en desarrollo) es obligatorio.

| | Ridge (L2) | Lasso (L1) | Elastic net |
|---|---|---|---|
| **Ventajas** | Estable con colinealidad; solución única; siempre converge | Modelos dispersos e interpretables; selección automática | Combina ambos; agrupa correlacionadas; funciona con p > n |
| **Desventajas** | No selecciona: todas las variables quedan | Elige una al azar entre gemelas; inestable; máximo n variables | Dos hiperparámetros |
| **Usos en riesgo** | Scorecards con variables correlacionadas, calibración estable | Depurar cientos de variables de buró o transaccionales | Datos alternativos, muchas variables agrupadas |
"""),
# ============================================================ 3. SELECCIÓN
("md", """
## 3. Selección de variables

| Enfoque | Ejemplo | Ventaja | Riesgo |
|---|---|---|---|
| **Criterio de negocio** | Excluir variables no explicables o prohibidas | Interpretabilidad, cumplimiento | Sesgo del experto |
| **Filtro** | IV, Gini univariado, correlación | Rápido, entendible | Ignora redundancia e interacciones |
| **Agrupamiento** | Clusters de variables correlacionadas; elegir una por grupo | Elimina redundancia con criterio | Umbral arbitrario |
| **Wrapper** | Stepwise forward/backward con AIC/BIC | Considera el modelo conjunto | Inestable, sobreajuste, p-valores sesgados |
| **Embebido** | L1 / elastic net | Selección y estimación a la vez | Elige una al azar entre correlacionadas |
| **Estabilidad** | Stability selection (L1 + submuestreo; Meinshausen y Bühlmann 2010) | Robusto, controla falsos positivos | Costo computacional |

> **Regla de oro:** toda selección se hace **solo con datos de desarrollo**. Seleccionar con todos los datos y luego validar infla el desempeño (fuga de información).

### 3.1 Filtro y agrupamiento de variables correlacionadas
"""),
("code", """
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import squareform
filtro = pd.DataFrame({"gini_univariado": [abs(2 * roc_auc_score(dev.TARGET, dev[c]) - 1) for c in CANDIDATAS]}, index=CANDIDATAS).sort_values("gini_univariado", ascending=False)
dist = 1 - dev[CANDIDATAS].corr(method="spearman").abs()
Lk = linkage(squareform(dist.values, checks=False), "average")
fig, ax = plt.subplots(1, 2, figsize=(17, 5.5))
ax[0].barh(filtro.index[::-1], filtro.gini_univariado[::-1], color=AZUL); ax[0].set_title("Filtro: Gini univariado"); ax[0].set_xlabel("|Gini|")
dendrogram(Lk, labels=CANDIDATAS, orientation="right", ax=ax[1], color_threshold=0.5, leaf_font_size=9); ax[1].axvline(0.5, color=ROJO, ls="--")
ax[1].set_title("Agrupamiento por correlación (corte en |ρ| = 0,5)"); ax[1].set_xlabel("1 − |ρ Spearman|")
plt.tight_layout(); plt.show()
cl = pd.Series(fcluster(Lk, 0.5, "distance"), index=CANDIDATAS)
rep = filtro.join(cl.rename("cluster")).reset_index(names="variable").sort_values("gini_univariado", ascending=False).groupby("cluster").first()
print("Representante de cada cluster (mayor Gini):", rep.variable.tolist())
"""),
("md", """
**Lectura:** el filtro pone arriba a `EXT_PROM` y a los scores externos, que son redundantes entre sí: elegir el "top 8 por Gini" llena el modelo de variables que dicen lo mismo. El dendrograma agrupa las gemelas (montos, scores, edad-pensionista-antigüedad) y permite elegir **una por grupo**, típicamente la de mayor poder o la más fácil de explicar.

### 3.2 Stepwise con AIC y BIC
"""),
("code", """
def forward_stepwise(df, y, cands, criterio="aic", max_vars=15, registrar=False):
    sel, actual, hist = [], np.inf, []
    while len(sel) < max_vars:
        mejores = []
        for c in [c for c in cands if c not in sel]:
            m = sm.Logit(y, sm.add_constant(df[sel + [c]])).fit(disp=0)
            mejores.append((getattr(m, criterio), c))
        val, c = min(mejores)
        if val >= actual: break
        sel.append(c); actual = val; hist.append((c, val))
    return (sel, hist) if registrar else sel
step_aic, h_aic = forward_stepwise(dev, dev.TARGET, CANDIDATAS, "aic", registrar=True)
step_bic, h_bic = forward_stepwise(dev, dev.TARGET, CANDIDATAS, "bic", registrar=True)
print("Stepwise AIC:", step_aic); print("Stepwise BIC:", step_bic)
auc_path = [roc_auc_score(oot.TARGET, sm.Logit(dev.TARGET, sm.add_constant(dev[step_aic[:k]])).fit(disp=0).predict(sm.add_constant(oot[step_aic[:k]]))) for k in range(1, len(step_aic) + 1)]
fig, ax = plt.subplots(1, 2, figsize=(16, 4.6))
ax[0].plot(range(1, len(h_aic) + 1), [v for _, v in h_aic], "o-", color=AZUL, lw=2, label="AIC"); ax[0].plot(range(1, len(h_bic) + 1), [v for _, v in h_bic], "s-", color=ROJO, lw=2, label="BIC")
ax[0].set_xticks(range(1, len(h_aic) + 1), [c for c, _ in h_aic], rotation=60, ha="right", fontsize=9); ax[0].set_title("Criterio al agregar cada variable (forward)"); ax[0].legend()
ax[1].plot(range(1, len(auc_path) + 1), auc_path, "o-", color=VERDE, lw=2.5); ax[1].axvline(len(step_bic), color=ROJO, ls="--", label=f"BIC se detiene ({len(step_bic)})")
ax[1].set_xticks(range(1, len(auc_path) + 1), step_aic, rotation=60, ha="right", fontsize=9); ax[1].set_title("AUC fuera de tiempo a lo largo del camino AIC"); ax[1].legend()
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** las primeras 5-6 variables aportan casi todo el AUC fuera de tiempo; las siguientes mejoran el AIC dentro de la muestra pero no el desempeño en 2025. BIC penaliza más ($\\ln n$ por parámetro frente a 2) y se detiene antes.

### 3.3 El stepwise es inestable
Repetimos el stepwise BIC en 15 muestras bootstrap de 10 000 clientes: ¿se eligen siempre las mismas variables?
"""),
("code", """
rng = np.random.default_rng(11); frec_sw = pd.Series(0.0, index=CANDIDATAS); tam = []
for b in range(15):
    s = dev.sample(10000, replace=True, random_state=int(rng.integers(1e9)))
    sel = forward_stepwise(s, s.TARGET, CANDIDATAS, "bic", max_vars=12); frec_sw[sel] += 1; tam.append(len(sel))
frec_sw /= 15
frec_sw.sort_values().plot(kind="barh", color=[VERDE if v >= 0.8 else ORO if v >= 0.3 else GRIS for v in frec_sw.sort_values()], figsize=(9, 6))
plt.axvline(0.8, color=ROJO, ls="--"); plt.title(f"Frecuencia de selección del stepwise BIC en 15 bootstraps (tamaño: {min(tam)} a {max(tam)} variables)"); plt.xlabel("frecuencia"); plt.show()
"""),
("md", """
**Lectura:** un núcleo de variables aparece siempre (scores externos, edad, RCI), pero hay una zona gris de variables que entran en algunas muestras y no en otras, y las gemelas se turnan. Un modelo elegido con una sola corrida de stepwise es, en parte, producto del azar del muestreo.

### 3.4 Stability selection
L1 en 60 submuestras de la mitad de los datos, para varios niveles de penalización; se conservan las variables seleccionadas en al menos el 80 % de las submuestras.
"""),
("code", """
rng = np.random.default_rng(42); B = 60
Xd = StandardScaler().fit_transform(dev[CANDIDATAS]); yd = dev.TARGET.values
estab_C = {}
for C in [0.003, 0.01, 0.03]:
    frec = np.zeros(len(CANDIDATAS))
    for _ in range(B):
        idx = rng.choice(len(yd), len(yd) // 2, replace=False)
        frec += (np.abs(logit_pen(C=C, l1_ratio=1.0).fit(Xd[idx], yd[idx]).coef_[0]) > 1e-6)
    estab_C[C] = frec / B
estab_df = pd.DataFrame(estab_C, index=CANDIDATAS); estab = estab_df[0.01]
o = estab.sort_values().index
fig, ax = plt.subplots(figsize=(10, 6.5)); w = 0.27; yi = np.arange(len(o))
for k, (C, col) in enumerate([(0.003, AZUL), (0.01, ORO), (0.03, ROJO)]): ax.barh(yi + (k - 1) * w, estab_df.loc[o, C], w, color=col, label=f"C = {C}")
ax.set_yticks(yi, o, fontsize=9); ax.axvline(0.8, color="k", ls="--"); ax.set_title("Stability selection: frecuencia de selección de L1 (60 submuestras)"); ax.legend(); plt.show()
print("Variables estables (≥ 80 % con C = 0,01):", estab[estab >= 0.8].index.tolist())
"""),
("md", """
**Lectura:** las variables con señal real se seleccionan casi siempre, aun con mucha penalización; las redundantes o débiles solo aparecen cuando la penalización es baja. El umbral del 80 % da un conjunto compacto y reproducible.

### 3.5 Importancia por permutación (y su trampa con colinealidad)
"""),
("code", """
full = make_pipeline(StandardScaler(), logit_pen(C=1.0, l1_ratio=0.0)).fit(dev[CANDIDATAS], dev.TARGET)
pi = permutation_importance(full, oot[CANDIDATAS], oot.TARGET, scoring="roc_auc", n_repeats=5, random_state=0)
perm = pd.Series(pi.importances_mean, index=CANDIDATAS)
sin_gem = [c for c in CANDIDATAS if c not in ["LOG_BIEN", "LOG_CUOTA", "EXT_PROM"]]
full2 = make_pipeline(StandardScaler(), logit_pen(C=1.0, l1_ratio=0.0)).fit(dev[sin_gem], dev.TARGET)
perm2 = pd.Series(permutation_importance(full2, oot[sin_gem], oot.TARGET, scoring="roc_auc", n_repeats=5, random_state=0).importances_mean, index=sin_gem)
top = perm.sort_values(ascending=False).index[:12]
fig, ax = plt.subplots(1, 2, figsize=(16, 4.8))
ax[0].barh(top[::-1], perm[top][::-1], color=[ROJO if c in ["LOG_CREDITO", "LOG_BIEN"] else AZUL for c in top[::-1]]); ax[0].set_title("Modelo con todas las candidatas: ΔAUC al permutar")
t2 = perm2.sort_values(ascending=False).index[:12]; ax[1].barh(t2[::-1], perm2[t2][::-1], color=AZUL); ax[1].set_title("Sin LOG_BIEN, LOG_CUOTA ni EXT_PROM")
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** en el modelo completo, `LOG_CREDITO` aparece entre las más importantes porque, al permutarla, se rompe el equilibrio con su gemela `LOG_BIEN` (coeficientes grandes y de signo opuesto). Al quitar las redundantes, su importancia cae a casi cero: era un **artefacto de la multicolinealidad**, no información real.

### 3.6 Comparación fuera de tiempo
"""),
("code", """
def evaluar(cols, nombre):
    m = sm.Logit(dev.TARGET, sm.add_constant(dev[cols])).fit(disp=0)
    p = m.predict(sm.add_constant(oot[cols]))
    return {"modelo": nombre, "n_vars": len(cols), "AIC_dev": m.aic, "AUC_oot": roc_auc_score(oot.TARGET, p), "logloss_oot": log_loss(oot.TARGET, p)}
estables = estab[estab >= 0.8].index.tolist(); top_filtro = filtro.index[:8].tolist()
comp_sel = pd.DataFrame([evaluar(CANDIDATAS, "Todas"), evaluar(top_filtro, "Top 8 por Gini univariado"), evaluar(rep.variable.tolist(), "Un representante por cluster"),
              evaluar(step_aic, "Stepwise AIC"), evaluar(step_bic, "Stepwise BIC"), evaluar(estables, "Stability selection (≥ 80 %)")]).set_index("modelo")
comp_sel.style.format({"AIC_dev": "{:,.1f}", "AUC_oot": "{:.4f}", "logloss_oot": "{:.5f}"})
"""),
("md", """
### 3.7 El sesgo de seleccionar con todos los datos
Agregamos 200 variables de **puro ruido** y elegimos las 10 más correlacionadas con el target. Si la selección se hace con **todos** los datos antes de la validación cruzada, el AUC estimado es optimista; si se hace dentro de cada fold, es honesto.
"""),
("code", """
def top_k(X, y, k=10): return np.argsort(-np.abs([np.corrcoef(X[:, j], y)[0, 1] for j in range(X.shape[1])]))[:k]
auc_mal, auc_bien = [], []
for rep_ in range(10):                                          # 10 repeticiones para promediar el azar
    rng = np.random.default_rng(100 + rep_); n_r = 800
    Xn = rng.normal(size=(n_r, 200)); yn = (rng.random(n_r) < 0.2).astype(int)        # el target no depende de ninguna variable
    sel_all = top_k(Xn, yn)
    for f_, h_ in StratifiedKFold(5, shuffle=True, random_state=rep_).split(Xn, yn):
        m = LogisticRegression(max_iter=1000).fit(Xn[f_][:, sel_all], yn[f_]); auc_mal.append(roc_auc_score(yn[h_], m.predict_proba(Xn[h_][:, sel_all])[:, 1]))
        s_in = top_k(Xn[f_], yn[f_]); m = LogisticRegression(max_iter=1000).fit(Xn[f_][:, s_in], yn[f_]); auc_bien.append(roc_auc_score(yn[h_], m.predict_proba(Xn[h_][:, s_in])[:, 1]))
plt.figure(figsize=(7, 3.8)); plt.bar(["Selección con todos\\nlos datos (incorrecto)", "Selección dentro de\\ncada fold (correcto)"], [np.mean(auc_mal), np.mean(auc_bien)], color=[ROJO, VERDE])
plt.axhline(0.5, color="k", ls="--"); plt.ylabel("AUC de validación cruzada"); plt.title("200 variables de ruido, ninguna con información (10 repeticiones)"); plt.ylim(0.4, 0.75)
for i, v in enumerate([np.mean(auc_mal), np.mean(auc_bien)]): plt.text(i, v + 0.01, f"{v:.3f}", ha="center")
plt.show()
"""),
("md", """
**Lectura:** con variables que no tienen ninguna información, la selección hecha con todos los datos "encuentra" un AUC claramente mayor a 0,5; dentro de cada fold, el AUC vuelve a la zona de 0,5 (lo que corresponde a un modelo sin información). La selección es parte del modelo y debe validarse junto con él (Hastie, Tibshirani y Friedman, *ESL*, sección 7.10.2).

## 4. Métodos avanzados para modelos logísticos
### 4.1 Splines: qué son
Un **spline de regresión** reemplaza $\\beta x$ por una combinación de funciones base: $f(x) = \\sum_{k=1}^{K} \\gamma_k B_k(x)$, donde las $B_k$ son polinomios por tramos (B-splines) definidos entre **nudos**. El modelo sigue siendo una logística (lineal en los $\\gamma_k$), pero el log-odds puede tomar cualquier forma suave.
- **Grado** (típicamente 3, cúbico): continuidad de la función y de sus dos primeras derivadas en los nudos.
- **Número de nudos**: controla la flexibilidad (grados de libertad = nudos + grado − 1). Pocos nudos: casi lineal; muchos: sobreajuste.
- **Splines naturales / extrapolación constante**: fuera del rango de los datos el efecto no explota.
- En `scikit-learn`: `SplineTransformer`; en `statsmodels`: `bs()` y `cr()` en fórmulas; los GAM (`pygam`, `mgcv` en R) eligen la suavidad con penalización.
"""),
("code", """
x_ = np.linspace(0, 1, 400)[:, None]
st = SplineTransformer(n_knots=6, degree=3).fit(x_); Bs = st.transform(x_)
dev_e = dev[["EXT_SOURCE_2_F"]].values; m_sp = make_pipeline(SplineTransformer(n_knots=6, degree=3), logit_pen(C=10)).fit(dev_e, dev.TARGET)
gam = m_sp[-1].coef_[0]
fig, ax = plt.subplots(1, 2, figsize=(16, 4.6))
for k in range(Bs.shape[1]): ax[0].plot(x_, Bs[:, k], lw=2)
for kn in st.bsplines_[0].t[3:-3]: ax[0].axvline(kn, color=GRIS, ls=":", lw=1)
ax[0].set_title(f"Base B-spline cúbica: 6 nudos → {Bs.shape[1]} funciones"); ax[0].set_xlabel("EXT_SOURCE_2")
Bd = m_sp[0].transform(x_)
for k in range(Bd.shape[1]): ax[1].plot(x_, gam[k] * Bd[:, k], lw=1, color=GRIS)
ax[1].plot(x_, Bd @ gam + m_sp[-1].intercept_[0], color=ROJO, lw=3, label="log-odds = Σ γₖ Bₖ(x) + β₀")
b_ = pd.qcut(dev.EXT_SOURCE_2_F, 20); emp = dev.groupby(b_, observed=True).agg(x=("EXT_SOURCE_2_F", "mean"), p=("TARGET", "mean"))
ax[1].plot(emp.x, np.log(emp.p / (1 - emp.p)), "o", color=AZUL, label="logit empírico (20 tramos)")
ax[1].set_title("Cada base ponderada por su coeficiente; la suma es la curva"); ax[1].set_xlabel("EXT_SOURCE_2"); ax[1].legend()
plt.tight_layout(); plt.show()
"""),
("md", """
### 4.2 Splines en la cartera: dónde ayudan y cuántos nudos usar
"""),
("code", """
base = ["EXT_SOURCE_2_F", "EXT_SOURCE_3_F", "EXT_SOURCE_3_NA", "EDAD", "PENSIONISTA", "RCI", "ANTIG"]
dev_c = dev.assign(RCI=dev.RCI.clip(upper=3)); oot_c = oot.assign(RCI=oot.RCI.clip(upper=3))
def modelo(var_spline=None, n_knots=6):
    otras = [b for b in base if b != var_spline]
    pasos = [("num", StandardScaler(), otras)]
    if var_spline: pasos.append(("spl", SplineTransformer(n_knots=n_knots, degree=3, extrapolation="constant"), [var_spline]))
    return make_pipeline(ColumnTransformer(pasos), logit_pen(C=10)).fit(dev_c, dev_c.TARGET)
res, mods = [], {}
for v in [None, "RCI", "EXT_SOURCE_2_F", "EDAD"]:
    mods[v] = modelo(v); p_ = mods[v].predict_proba(oot_c)[:, 1]
    res.append({"modelo": "Todo lineal" if v is None else f"Spline en {v}", "AUC_oot": roc_auc_score(oot_c.TARGET, p_), "logloss_oot": log_loss(oot_c.TARGET, p_)})
display(pd.DataFrame(res).set_index("modelo").style.format({"AUC_oot": "{:.4f}", "logloss_oot": "{:.5f}"}))
fig, ax = plt.subplots(1, 3, figsize=(18, 4.4))
for a_, var, rng_ in [(ax[0], "EXT_SOURCE_2_F", (0.05, 0.95)), (ax[1], "RCI", (0.02, 2.0))]:
    grid_v = np.linspace(*rng_, 100); perfil = pd.DataFrame({c: [dev_c[c].median()] * 100 for c in base}).assign(**{var: grid_v})
    for nombre, v, col in [("lineal", None, GRIS), ("spline", var, ROJO)]:
        pp = mods[v].predict_proba(perfil)[:, 1]; a_.plot(grid_v, np.log(pp / (1 - pp)), color=col, lw=2.5, label=nombre)
    a_.set_xlabel(var); a_.set_ylabel("log-odds (resto en la mediana)"); a_.legend(); a_.set_title(f"Efecto de {var}")
knots, ll_tr, ll_oot = [3, 4, 6, 8, 12, 20, 30], [], []
for k in knots:
    m_k = modelo("RCI", n_knots=k); ll_tr.append(log_loss(dev_c.TARGET, m_k.predict_proba(dev_c)[:, 1])); ll_oot.append(log_loss(oot_c.TARGET, m_k.predict_proba(oot_c)[:, 1]))
ax[2].plot(knots, (np.array(ll_tr) - ll_tr[0]) * 1e4, "o-", color=AZUL, lw=2, label="desarrollo")
ax[2].plot(knots, (np.array(ll_oot) - ll_oot[0]) * 1e4, "s-", color=ROJO, lw=2, label="fuera de tiempo")
ax[2].axhline(0, color="k", lw=.6); ax[2].set_xlabel("número de nudos del spline de RCI"); ax[2].set_ylabel("Δ log-loss vs. 3 nudos (× 10⁻⁴)"); ax[2].set_title("Más nudos: mejora dentro, no fuera"); ax[2].legend()
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** el spline mejora `EXT_SOURCE_2`, cuyo efecto se acelera en los extremos, y **no** mejora `RCI`, cuya no linealidad es leve y ruidosa. Al aumentar los nudos el log-loss de desarrollo siempre baja, pero el de fuera de tiempo no: es sobreajuste. Lección: agrega flexibilidad solo donde la evidencia fuera de tiempo lo justifica; cada grado de libertad extra es algo más que monitorear y explicar.

### 4.3 Interacciones: varias metodologías
Una **interacción** existe cuando el efecto de una variable depende del valor de otra: $\\eta = \\beta_0 + \\beta_1 x_1 + \\beta_2 x_2 + \\beta_{12}\\, x_1 x_2$. Hay varias formas de detectarlas y modelarlas:

| Método | Idea | Pros | Contras |
|---|---|---|---|
| **Término producto + test LR** | Agregar $x_1 x_2$ y contrastar con razón de verosimilitud | Simple, inferencia clara | Solo captura interacciones lineales × lineales; multiplicidad de tests |
| **Modelos segmentados** | Un modelo por segmento (p. ej., pensionistas / no) | Interacción con todas las variables a la vez | Menos datos por modelo |
| **Árboles sobre residuos** | Un árbol poco profundo sobre los residuos de la logística | Descubre interacciones no previstas | Exploratorio; requiere validar |
| **WoE 2D (`OptimalBinning2D`)** | Binning óptimo conjunto de dos variables; una sola variable WoE | Captura interacciones no lineales, monotonía, interpretable en tabla | Más bins, menos datos por celda |
| **Splines bivariados / GAM** | Superficie suave $f(x_1, x_2)$ (productos tensoriales) | Flexible y suave | Más parámetros, menos interpretable |
| **Estadístico H / SHAP interacciones** | Medir interacciones en un modelo de boosting (Módulos 4 y 7) | Usa modelos potentes | Requiere un modelo de caja negra |

#### (a) Término producto: cribado de pares en la cartera
"""),
("code", """
import itertools
vars_i = ["EXT_SOURCE_2_F", "EXT_SOURCE_3_F", "EDAD", "RCI", "PENSIONISTA", "ANTIG", "DIGITAL", "HOMBRE"]
m0 = sm.Logit(dev.TARGET, sm.add_constant(dev[vars_i])).fit(disp=0); filas = []
for a, b in itertools.combinations(vars_i, 2):
    prod = dev[a] * dev[b]
    if prod.std() == 0 or abs(np.corrcoef(prod, dev[a])[0, 1]) > 0.999: continue
    try: m1 = sm.Logit(dev.TARGET, sm.add_constant(dev[vars_i].assign(I=prod))).fit(disp=0)
    except Exception: continue
    LR = 2 * (m1.llf - m0.llf); filas.append({"par": f"{a} × {b}", "LR": LR, "p_valor": stats.chi2.sf(LR, 1), "coef": m1.params["I"]})
cribado = pd.DataFrame(filas).sort_values("LR", ascending=False).reset_index(drop=True)
k_tests = len(cribado); cribado["p_Bonferroni"] = (cribado.p_valor * k_tests).clip(upper=1)
print(f"Se probaron {k_tests} pares; umbral de Bonferroni: {0.05 / k_tests:.4f}")
cribado.head(8).style.format({"LR": "{:.2f}", "p_valor": "{:.4f}", "coef": "{:+.3f}", "p_Bonferroni": "{:.3f}"})
"""),
("md", """
**Lectura:** el mejor par tiene p ≈ 0,003, que parece significativo, pero tras probar 27 pares no sobrevive a la corrección de **Bonferroni**. Probar interacciones "a ciegas" infla los falsos positivos; conviene partir de hipótesis de negocio y validar fuera de tiempo. En esta cartera los efectos son esencialmente aditivos.

#### (b) Modelos segmentados: pensionistas vs. no pensionistas
"""),
("code", """
vs = ["EXT_SOURCE_2_F", "EXT_SOURCE_3_F", "EDAD", "RCI"]
seg = {nm: sm.Logit(d.TARGET, sm.add_constant(d[vs])).fit(disp=0) for nm, d in [("pensionistas", dev[dev.PENSIONISTA == 1]), ("no pensionistas", dev[dev.PENSIONISTA == 0])]}
tab_seg = pd.DataFrame({nm: m.params[vs] for nm, m in seg.items()}).join(pd.DataFrame({f"SE {nm}": m.bse[vs] for nm, m in seg.items()}))
tab_seg["z diferencia"] = (tab_seg["pensionistas"] - tab_seg["no pensionistas"]) / np.sqrt(tab_seg["SE pensionistas"] ** 2 + tab_seg["SE no pensionistas"] ** 2)
pred_seg = pd.concat([seg["pensionistas"].predict(sm.add_constant(oot[oot.PENSIONISTA == 1][vs])), seg["no pensionistas"].predict(sm.add_constant(oot[oot.PENSIONISTA == 0][vs]))]).reindex(oot.index)
m_un = sm.Logit(dev.TARGET, sm.add_constant(dev[vs + ["PENSIONISTA"]])).fit(disp=0)
print(f"AUC fuera de tiempo: un modelo con dummy {roc_auc_score(oot.TARGET, m_un.predict(sm.add_constant(oot[vs + ['PENSIONISTA']]))):.4f} | dos modelos segmentados {roc_auc_score(oot.TARGET, pred_seg):.4f}")
tab_seg.style.format("{:+.3f}")
"""),
("md", """
**Lectura:** el coeficiente de EXT_SOURCE_3 difiere entre segmentos (z = 2,6), pero dos modelos separados no mejoran el AUC fuera de tiempo frente a un solo modelo con la dummy de pensionista (0,753 en ambos casos): la diferencia no compensa partir la muestra.

#### (c) Árbol sobre los residuos de la logística
Un árbol poco profundo ajustado a los residuos $y - \\hat p$ busca regiones donde la logística aditiva se equivoca de forma sistemática: si las particiones combinan dos variables, son candidatas a interacción.
"""),
("code", """
from sklearn.tree import DecisionTreeRegressor, export_text
m_ad = sm.Logit(dev.TARGET, sm.add_constant(dev[vars_i])).fit(disp=0); resid = dev.TARGET - m_ad.predict(sm.add_constant(dev[vars_i]))
arbol = DecisionTreeRegressor(max_depth=2, min_samples_leaf=2000, random_state=0).fit(dev[vars_i], resid)
print(export_text(arbol, feature_names=vars_i, decimals=3))
hojas = pd.DataFrame({"hoja": arbol.apply(dev[vars_i]), "resid": resid}).groupby("hoja").resid.agg(["mean", "size"])
print("Residuo medio por hoja (en puntos de PD):"); print((hojas.assign(mean=hojas["mean"] * 100)).round(3).to_string())
"""),
("md", """
**Lectura:** el árbol parte **solo por EXT_SOURCE_2**: los clientes con score muy bajo (≤ 0,27) tienen una tasa de malos 2,8 pp mayor que la que predice la logística, y los de score entre 0,27 y 0,44 una 1,6 pp menor. No es una interacción (no combina dos variables): es la **no linealidad** de EXT_SOURCE_2 que el spline de la sección 4.2 corrige. El árbol sobre residuos es un diagnóstico general de lo que le falta al modelo aditivo.

#### (d) WoE 2D con `OptimalBinning2D` (optbinning)
`OptimalBinning2D` busca la partición óptima **conjunta** de dos variables (maximizando el IV, con restricciones de tamaño mínimo y opcionalmente de monotonía) y devuelve **una sola variable WoE** que resume la combinación. Es la forma "scorecard" de capturar interacciones: el resultado sigue siendo una tabla que el comité puede leer.
"""),
("code", """
from optbinning import OptimalBinning, OptimalBinning2D
x_e, x_r, yb = dev.EXT_SOURCE_2_F.values, dev.RCI.clip(upper=3).values, dev.TARGET.values
ob2 = OptimalBinning2D(name_x="EXT_SOURCE_2", name_y="RCI", dtype_x="numerical", dtype_y="numerical", min_bin_size=0.03, monotonic_trend_x="descending", monotonic_trend_y="ascending")
ob2.fit(x_e, x_r, yb)
ob_e = OptimalBinning(name="EXT2", monotonic_trend="descending").fit(x_e, yb); ob_r = OptimalBinning(name="RCI", monotonic_trend="auto_asc_desc").fit(x_r, yb)
t2 = ob2.binning_table.build(); t_e = ob_e.binning_table.build(); t_r = ob_r.binning_table.build()
print(f"Estado: {ob2.status} | bins 2D: {len(t2) - 3} | IV 2D = {t2.loc['Totals', 'IV']:.3f} | IV EXT2 = {t_e.loc['Totals', 'IV']:.3f} | IV RCI = {t_r.loc['Totals', 'IV']:.3f}")
ob2.binning_table.plot(metric="event_rate")
"""),
("code", """
# ¿la variable WoE 2D aporta sobre las dos WoE univariadas?
w2_d, w2_o = ob2.transform(x_e, x_r, metric="woe"), ob2.transform(oot.EXT_SOURCE_2_F.values, oot.RCI.clip(upper=3).values, metric="woe")
we_d, we_o = ob_e.transform(x_e, metric="woe"), ob_e.transform(oot.EXT_SOURCE_2_F.values, metric="woe")
wr_d, wr_o = ob_r.transform(x_r, metric="woe"), ob_r.transform(oot.RCI.clip(upper=3).values, metric="woe")
def auc_woe(cols_d, cols_o):
    m = sm.Logit(dev.TARGET, sm.add_constant(np.column_stack(cols_d))).fit(disp=0)
    return roc_auc_score(oot.TARGET, m.predict(sm.add_constant(np.column_stack(cols_o)))), m.llf
r1 = auc_woe([we_d, wr_d], [we_o, wr_o]); r2 = auc_woe([w2_d], [w2_o]); r3 = auc_woe([we_d, wr_d, w2_d], [we_o, wr_o, w2_o])
pd.DataFrame({"AUC fuera de tiempo": [r1[0], r2[0], r3[0]], "log-verosimilitud dev": [r1[1], r2[1], r3[1]]},
             index=["WoE EXT2 + WoE RCI (aditivo)", "WoE 2D (EXT2 × RCI)", "WoE 1D + WoE 2D"]).style.format({"AUC fuera de tiempo": "{:.4f}", "log-verosimilitud dev": "{:,.1f}"})
"""),
("md", """
**Lectura:** en esta cartera el IV conjunto (0,660) no supera al de EXT_SOURCE_2 sola (0,665): con las restricciones de monotonía y tamaño mínimo, la partición 2D no encuentra una región de riesgo que las dos variables no expliquen por separado. La variable 2D sola rinde menos (AUC 0,721 vs. 0,729) y agregarla a las WoE univariadas no aporta: no hay interacción fuerte entre score externo y endeudamiento. Para ver qué pasa cuando **sí** la hay, simulamos un caso conocido.

#### (e) Caso simulado con interacción real
El riesgo se dispara solo cuando se combinan score externo bajo **y** endeudamiento alto: $\\eta = -3 - s + 0{,}3\\,r + 2{,}2\\cdot\\mathbb{1}\\{s < 0{,}35 \\text{ y } r > 0{,}7\\}$. Comparamos seis formas de modelarlo.
"""),
("code", """
rng = np.random.default_rng(3); n_s = 30000
s_ = rng.uniform(0, 1, n_s); r_ = rng.gamma(2, 0.3, n_s).clip(max=2.5)
eta_s = -3.0 - 1.0 * s_ + 0.3 * r_ + 2.2 * ((s_ < 0.35) & (r_ > 0.7)); y_s = (rng.random(n_s) < 1 / (1 + np.exp(-eta_s))).astype(int)
tr_i, te_i = np.arange(n_s) < 20000, np.arange(n_s) >= 20000
res_i = {}
def ajustar(nombre, Xtr, Xte):
    m = sm.Logit(y_s[tr_i], sm.add_constant(Xtr)).fit(disp=0); res_i[nombre] = roc_auc_score(y_s[te_i], m.predict(sm.add_constant(Xte)))
ajustar("aditivo (s, r)", np.column_stack([s_, r_])[tr_i], np.column_stack([s_, r_])[te_i])
ajustar("término producto s × r", np.column_stack([s_, r_, s_ * r_])[tr_i], np.column_stack([s_, r_, s_ * r_])[te_i])
o1_s = OptimalBinning(monotonic_trend="descending").fit(s_[tr_i], y_s[tr_i]); o2_s = OptimalBinning(monotonic_trend="auto").fit(r_[tr_i], y_s[tr_i])
W1 = lambda m: np.column_stack([o1_s.transform(s_[m], metric="woe"), o2_s.transform(r_[m], metric="woe")])
ajustar("WoE 1D aditivo (s, r)", W1(tr_i), W1(te_i))
ob_s = OptimalBinning2D(name_x="score", name_y="RCI").fit(s_[tr_i], r_[tr_i], y_s[tr_i])
ajustar("WoE 2D (OptimalBinning2D)", ob_s.transform(s_[tr_i], r_[tr_i], metric="woe"), ob_s.transform(s_[te_i], r_[te_i], metric="woe"))
spl2 = make_pipeline(SplineTransformer(n_knots=5, degree=3), sklearn.preprocessing.PolynomialFeatures(2, interaction_only=True, include_bias=False))
Ztr = spl2.fit_transform(np.column_stack([s_, r_])[tr_i]); Zte = spl2.transform(np.column_stack([s_, r_])[te_i])
m_t = logit_pen(C=1.0).fit(Ztr, y_s[tr_i]); res_i["splines bivariados (producto tensorial)"] = roc_auc_score(y_s[te_i], m_t.predict_proba(Zte)[:, 1])
seg_m = {k: sm.Logit(y_s[tr_i & msk], sm.add_constant(np.column_stack([s_, r_])[tr_i & msk])).fit(disp=0) for k, msk in [("bajo", s_ < 0.35), ("alto", s_ >= 0.35)]}
p_seg_s = np.where(s_[te_i] < 0.35, seg_m["bajo"].predict(sm.add_constant(np.column_stack([s_, r_])[te_i])), seg_m["alto"].predict(sm.add_constant(np.column_stack([s_, r_])[te_i])))
res_i["segmentado (score < 0,35)"] = roc_auc_score(y_s[te_i], p_seg_s)
res_i["verdadero (modelo generador)"] = roc_auc_score(y_s[te_i], eta_s[te_i])
display(pd.Series(res_i, name="AUC en prueba").to_frame().style.format("{:.4f}"))
print(f"IV 2D = {ob_s.binning_table.build().loc['Totals', 'IV']:.3f}")
ob_s.binning_table.plot(metric="event_rate")
"""),
("md", """
**Lectura:** el modelo aditivo pierde poder porque reparte el efecto de la combinación entre las dos variables. El término producto lineal recupera solo una parte, porque la interacción real es una **región** (score bajo y RCI alta), no un producto. El **WoE 2D** es el método que más se acerca al AUC del modelo verdadero: su mapa de tasas de malos muestra directamente la región de riesgo y se puede presentar al comité como una tabla. Los splines bivariados son flexibles pero necesitan más datos para estimar la superficie.

### 4.4 Otros métodos avanzados (panorama)

| Método | Idea | Cuándo |
|---|---|---|
| **Firth** (sesión 1) | Verosimilitud penalizada con el prior de Jeffreys | Eventos raros, separación |
| **Modelos segmentados** | Un scorecard por segmento (nuevos/recurrentes, producto) | Poblaciones con comportamientos distintos |
| **GAM / splines** | Log-odds aditivo y no lineal | No linealidades fuertes con interpretabilidad |
| **WoE + logística** (sesión 3) | Discretización óptima con monotonicidad | Estándar de la industria para scorecards |
| **Logística bayesiana** (Módulo 6) | Priors sobre los coeficientes | Poca data, conocimiento experto |
| **Restricciones de signo** | Coeficientes con el signo esperado | Requisito regulatorio o de negocio |
| **Reject inference** | Incorporar a los rechazados | Sesgo de selección en originación |

## 5. Ejercicios
1. Elimina las variables con VIF > 10 y vuelve a estimar. ¿Se estabilizan los signos en el bootstrap?
2. Repite la simulación de la sección 1.1 con n = 500 y n = 20 000. ¿Cómo cambia la desviación de β̂₁ para ρ = 0,95?
3. Repite la stability selection con umbral 60 % y 90 %. ¿Cómo cambia el conjunto estable y el AUC fuera de tiempo?
4. Agrega un spline a `EDAD` con 4 y 10 nudos. ¿Mejora el log-loss fuera de tiempo?
5. Construye un `OptimalBinning2D` para `EDAD × EXT_SOURCE_3` (el par con mayor LR en el cribado). ¿Aporta sobre las WoE univariadas?
6. En el caso simulado, cambia el umbral de la interacción a 0,6 y compara de nuevo los cinco métodos.
"""),
]

build(f"{M3}/notebooks/M03_S02_Multicolinealidad_Regularizacion_y_Seleccion.ipynb",
      "Módulo 3 · Sesión 2: Multicolinealidad, regularización, selección de variables y métodos avanzados",
      "Laboratorio: simulación y diagnóstico de colinealidad, ridge/lasso/elastic net, stepwise y su inestabilidad, stability selection, splines e interacciones (incluido WoE 2D con optbinning)",
      cells)
