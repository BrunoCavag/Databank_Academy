from nbhelper import build, SETUP
import sys
M4 = sys.argv[1]

cells = [
("md", """
## Objetivos de la sesión (2 horas)

1. Entender a fondo el **sesgo**, la **varianza**, la **estabilidad** y la **convergencia** de los modelos, y cómo afectan a la logística y a los árboles, con simulaciones donde conocemos la PD verdadera.
2. Dominar el **bootstrap** (Efron, 1979): historia, qué problema resuelve, aplicaciones en riesgo y cuándo **no** funciona.
3. Entender el **bagging** (Breiman, 1996): cómo se descubrió, por qué funciona y su conexión con sesgo y varianza.
4. Entender el **random forest** (Breiman, 2001): qué lo diferencia del bagging, por qué funciona, sus fortalezas y su uso en la investigación y la industria.

| Bloque | Tiempo | Contenido |
|---|---|---|
| 1 | 30 min | Sesgo, varianza, estabilidad y convergencia |
| 2 | 25 min | Bootstrap |
| 3 | 25 min | Bagging |
| 4 | 30 min | Random forest |
| 5 | 10 min | Ejercicios |

> El puente hacia el boosting (AdaBoost) se ve al inicio de la sesión 3.
"""),
("code", SETUP + """
import warnings, time; warnings.filterwarnings("ignore")
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from scipy import stats
app = pd.read_csv(DATA / "hc_application_sintetico.csv").drop_duplicates()
app["EDAD"] = -app.DAYS_BIRTH / 365.25
app["RCI"] = app.AMT_ANNUITY / (app.AMT_INCOME_TOTAL / 12)
app["EXT1"] = app.EXT_SOURCE_1.fillna(-1); app["EXT2"] = app.EXT_SOURCE_2.fillna(-1); app["EXT3"] = app.EXT_SOURCE_3.fillna(-1)
app["ANTIG"] = np.where(app.DAYS_EMPLOYED == 365243, -1, -app.DAYS_EMPLOYED / 365.25)
app["LTI"] = app.AMT_CREDIT / app.AMT_INCOME_TOTAL
FEATS = ["EXT1", "EXT2", "EXT3", "EDAD", "RCI", "ANTIG", "LTI", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_REQ_CREDIT_BUREAU_YEAR", "REGION_RATING_CLIENT", "CNT_CHILDREN"]
dev = app[app.FECHA_SOLICITUD < "2025-01"]; oot = app[app.FECHA_SOLICITUD >= "2025-01"]
X, y, Xo, yo = dev[FEATS].values, dev.TARGET.values, oot[FEATS].values, oot.TARGET.values
rng = np.random.default_rng(0)
sigm = lambda z: 1 / (1 + np.exp(-z))
def logistica(): return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
print(X.shape, Xo.shape)
"""),

# ===================================================================== 1. SESGO Y VARIANZA
("md", """
## 1. Sesgo, varianza, estabilidad y convergencia
### 1.1 Las definiciones
Entrenamos un modelo $\\hat f$ con una muestra $\\mathcal{D}$ (que podría haber sido otra). Para un cliente con características $x$ y PD verdadera $f(x)$:
$$E_{\\mathcal{D}}\\big[(\\hat f(x) - f(x))^2\\big] = \\underbrace{\\big(E_{\\mathcal{D}}[\\hat f(x)] - f(x)\\big)^2}_{\\text{sesgo}^2} + \\underbrace{E_{\\mathcal{D}}\\big[(\\hat f(x) - E_{\\mathcal{D}}[\\hat f(x)])^2\\big]}_{\\text{varianza}}$$
- **Sesgo:** cuánto se equivoca el modelo **en promedio** (sobre todas las muestras posibles). Aparece cuando el modelo es demasiado rígido para la forma verdadera (una logística lineal frente a un riesgo en U).
- **Varianza:** cuánto **cambia** la predicción de un mismo cliente cuando se entrena con otra muestra. Aparece cuando el modelo es demasiado flexible (un árbol profundo que se adapta al ruido).
- **Error irreducible:** aun conociendo $f(x)$, el default de un cliente individual es aleatorio (Bernoulli). Ningún modelo lo elimina.
- **Estabilidad:** un modelo es estable si pequeños cambios en los datos producen pequeños cambios en sus predicciones (y en su estructura). Es la otra cara de la varianza.
- **Convergencia (consistencia):** qué pasa cuando $n \\to \\infty$. La varianza de casi todos los modelos cae con $n$; el **sesgo de un modelo mal especificado no** (una logística lineal nunca dibujará una U).

Para **ver** el sesgo y la varianza hace falta conocer la PD verdadera, así que empezamos con una simulación.
"""),
("code", """
def f_true(x):                                   # PD verdadera: pico de riesgo en x ≈ 0,25 y escalón en x > 0,7
    return sigm(-3.0 + 2.5 * np.exp(-((x - 0.25) / 0.08) ** 2) + 1.5 * (x > 0.7))
xg = np.linspace(0, 1, 200)
def muestra(n, seed):
    r = np.random.default_rng(seed); x = r.uniform(0, 1, n); return x, (r.random(n) < f_true(x)).astype(int)
MODELOS_1D = {"Logística lineal": lambda: LogisticRegression(C=1e6),
              "Árbol poco profundo (2 niveles)": lambda: DecisionTreeClassifier(max_depth=2),
              "Árbol moderado (hojas ≥ 100)": lambda: DecisionTreeClassifier(min_samples_leaf=100),
              "Árbol profundo (hojas ≥ 20)": lambda: DecisionTreeClassifier(min_samples_leaf=20)}
R, N1 = 100, 3000
curvas = {k: np.array([m().fit(*(lambda x, y_: (x[:, None], y_))(*muestra(N1, s))).predict_proba(xg[:, None])[:, 1] for s in range(R)]) for k, m in MODELOS_1D.items()}
def bv(P): return ((P.mean(0) - f_true(xg)) ** 2).mean(), P.var(0).mean()
tab_bv = pd.DataFrame({k: dict(zip(["sesgo²", "varianza"], bv(P))) for k, P in curvas.items()}).T; tab_bv["error total"] = tab_bv.sum(1)
display(tab_bv.style.format("{:.5f}"))
fig, ax = plt.subplots(1, 4, figsize=(19, 4.3), sharey=True)
for a_, (k, P) in zip(ax, curvas.items()):
    for p_ in P[:12]: a_.plot(xg, p_ * 100, color=GRIS, lw=.7, alpha=.7)
    a_.plot(xg, P.mean(0) * 100, color=AZUL, lw=2.5, label="promedio de los modelos"); a_.plot(xg, f_true(xg) * 100, "k--", lw=1.8, label="PD verdadera")
    a_.set_title(f"{k}\\nsesgo² {tab_bv.loc[k, 'sesgo²'] * 1e4:.1f} · varianza {tab_bv.loc[k, 'varianza'] * 1e4:.1f} (×10⁻⁴)", fontsize=10); a_.set_xlabel("x"); a_.set_ylim(0, 60)
ax[0].set_ylabel("PD (%)"); ax[0].legend(fontsize=8, loc="upper right"); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** cada línea gris es el modelo entrenado con **otra muestra** de 3 000 clientes; la línea azul es su promedio y la punteada, la PD verdadera.
- **Logística lineal:** todas las líneas son casi iguales (varianza mínima), pero su promedio está muy lejos de la verdad: **sesgo alto**. No puede dibujar ni el pico ni el escalón.
- **Árbol de 2 niveles:** capta el escalón pero no el pico: todavía sesgado, poca varianza.
- **Árbol moderado:** buen equilibrio.
- **Árbol profundo:** su promedio sigue casi perfectamente a la verdad (**sesgo bajo**), pero cada árbol individual es muy ruidoso (**varianza alta**). Este es el candidato ideal para **promediar** (bagging, sección 3).

### 1.2 El compromiso sesgo-varianza según la complejidad
"""),
("code", """
hojas_min = [1500, 800, 400, 200, 100, 50, 25, 12, 6, 3]
filas = []
for h in hojas_min:
    P = np.array([DecisionTreeClassifier(min_samples_leaf=h).fit(*(lambda x, y_: (x[:, None], y_))(*muestra(N1, s))).predict_proba(xg[:, None])[:, 1] for s in range(60)])
    b, v = bv(P); filas.append({"hojas ≥": h, "sesgo²": b, "varianza": v, "total": b + v})
cx = pd.DataFrame(filas); b_lr, v_lr = bv(curvas["Logística lineal"])
fig, ax = plt.subplots(figsize=(11, 4.3)); xx = np.arange(len(cx))
ax.plot(xx, cx["sesgo²"] * 1e4, "o-", color=AZUL, lw=2.5, label="sesgo²"); ax.plot(xx, cx["varianza"] * 1e4, "s-", color=ROJO, lw=2.5, label="varianza"); ax.plot(xx, cx["total"] * 1e4, "D-", color="k", lw=2.5, label="error total")
ax.axhline((b_lr + v_lr) * 1e4, color=ORO, ls="--", lw=2, label="error total de la logística lineal")
k_opt = cx.total.idxmin(); ax.axvline(k_opt, color=VERDE, ls=":", lw=2)
ax.set_xticks(xx); ax.set_xticklabels(cx["hojas ≥"]); ax.set_xlabel("mínimo de clientes por hoja (← más simple | más complejo →)"); ax.set_ylabel("× 10⁻⁴")
ax.set_title(f"Compromiso sesgo-varianza en árboles: óptimo con hojas ≥ {cx['hojas ≥'][k_opt]}"); ax.legend(); plt.show()
"""),
("md", """
**Lectura:** al hacer el árbol más complejo, el sesgo cae y la varianza sube: el error total tiene forma de U. El árbol óptimo está en el medio. La logística lineal queda muy por encima porque su error es casi todo **sesgo**, y ese sesgo no se corrige con más datos (sección 1.3).

### 1.3 Convergencia: qué pasa cuando hay más datos
"""),
("code", """
ns = [500, 1000, 3000, 10000, 30000]; filas = []
for n_ in ns:
    for k in ["Logística lineal", "Árbol moderado (hojas ≥ 100)", "Árbol profundo (hojas ≥ 20)"]:
        P = np.array([MODELOS_1D[k]().fit(*(lambda x, y_: (x[:, None], y_))(*muestra(n_, 1000 + s))).predict_proba(xg[:, None])[:, 1] for s in range(40)])
        b, v = bv(P); filas.append({"n": n_, "modelo": k, "sesgo²": b, "varianza": v})
cv_ = pd.DataFrame(filas)
fig, ax = plt.subplots(1, 2, figsize=(15, 4.4))
for k, c in [("Logística lineal", ORO), ("Árbol moderado (hojas ≥ 100)", VERDE), ("Árbol profundo (hojas ≥ 20)", ROJO)]:
    d_ = cv_[cv_.modelo == k]; ax[0].plot(d_.n, d_["sesgo²"], "o-", color=c, lw=2, label=k); ax[1].plot(d_.n, d_["varianza"], "o-", color=c, lw=2, label=k)
n_ref = np.array(ns); v0 = cv_[(cv_.modelo == "Logística lineal") & (cv_.n == 500)]["varianza"].iloc[0]
ax[1].plot(n_ref, v0 * 500 / n_ref, "k:", label="referencia ∝ 1/n")
for a_, t_ in zip(ax, ["Sesgo²: la logística mal especificada no converge a la verdad", "Varianza: cae con n salvo si el árbol crece con los datos"]):
    a_.set_xscale("log"); a_.set_yscale("log"); a_.set_xlabel("tamaño de la muestra n"); a_.set_title(t_, fontsize=11); a_.legend(fontsize=9)
plt.tight_layout(); plt.show()
cv_.pivot(index="n", columns="modelo", values=["sesgo²", "varianza"]).style.format("{:.2e}")
"""),
("md", """
**Lectura:**
- La **varianza** de la logística cae como $1/n$. La de los árboles con un tamaño mínimo de hoja **fijo** casi no cae: con más datos el árbol no estima mejor sus hojas, sino que crea **más** hojas del mismo tamaño. El árbol profundo es el más variable para cualquier $n$.
- El **sesgo** de la logística lineal queda **constante**: con 30 000 clientes sigue sin poder dibujar la U. Es un modelo **mal especificado**: converge, pero a la respuesta equivocada.
- El sesgo del árbol moderado **sí** baja con $n$ (con más datos puede tener más hojas útiles y dibujar mejor la forma). Para que un árbol sea **consistente**, el tamaño de sus hojas debe crecer con $n$ (en número de clientes) y a la vez cubrir regiones cada vez más pequeñas. Por eso la logística necesita que el analista especifique la forma (WoE, splines, Módulo 3) y los árboles no.

### 1.4 La cartera real: estabilidad de la PD y de la estructura
Sin conocer la PD verdadera no podemos medir el sesgo, pero sí la **varianza**: entrenamos cada modelo con 30 submuestras de 15 000 clientes y comparamos las PD de los mismos 500 clientes de 2025.
"""),
("code", """
clientes = Xo[:500]; res, preds_real = [], {}
for nombre, mk in [("Logística (12 variables)", logistica), ("Árbol profundidad 2", lambda: DecisionTreeClassifier(max_depth=2, min_samples_leaf=20)),
                   ("Árbol profundidad 6", lambda: DecisionTreeClassifier(max_depth=6, min_samples_leaf=20)), ("Árbol profundidad 10", lambda: DecisionTreeClassifier(max_depth=10, min_samples_leaf=20)),
                   ("Árbol sin límite", lambda: DecisionTreeClassifier(min_samples_leaf=20))]:
    P, A = [], []
    for b in range(30):
        idx = np.random.default_rng(b).choice(len(y), 15000, replace=False); m_ = mk().fit(X[idx], y[idx])
        P.append(m_.predict_proba(clientes)[:, 1]); A.append(roc_auc_score(yo, m_.predict_proba(Xo)[:, 1]))
    P = np.array(P); preds_real[nombre] = P
    res.append({"modelo": nombre, "desv. media de la PD (pp)": P.std(0).mean() * 100, "AUC 2025 medio": np.mean(A), "desv. del AUC 2025": np.std(A)})
display(pd.DataFrame(res).set_index("modelo").style.format({"desv. media de la PD (pp)": "{:.2f}", "AUC 2025 medio": "{:.4f}", "desv. del AUC 2025": "{:.4f}"}))
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for a_, nombre in zip(ax, ["Logística (12 variables)", "Árbol sin límite"]):
    P = preds_real[nombre]; a_.scatter(P[0] * 100, P[1] * 100, s=10, alpha=.6, color=AZUL if "Log" in nombre else ROJO)
    a_.plot([0, 60], [0, 60], "k--", lw=1); a_.set_xlim(0, 60); a_.set_ylim(0, 60)
    a_.set_title(f"{nombre}: PD del mismo cliente con dos muestras\\ncorrelación {np.corrcoef(P[0], P[1])[0, 1]:.2f}"); a_.set_xlabel("PD con la muestra A (%)"); a_.set_ylabel("PD con la muestra B (%)")
plt.tight_layout(); plt.show()
"""),
("code", """
estructuras, coefs = [], []
for b in range(50):
    i = np.random.default_rng(100 + b).choice(len(y), 3000, replace=False)
    t = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X[i], y[i]).tree_
    estructuras.append({"raíz": FEATS[t.feature[0]], "umbral raíz": t.threshold[0], "hijo izq.": FEATS[t.feature[t.children_left[0]]], "hijo der.": FEATS[t.feature[t.children_right[0]]]})
    coefs.append(logistica().fit(X[i], y[i])[-1].coef_[0])
e = pd.DataFrame(estructuras); cf = pd.DataFrame(coefs, columns=FEATS)
print(f"50 árboles de profundidad 3 con 3 000 clientes distintos cada uno: raíz {e['raíz'].value_counts().to_dict()}, umbral entre {e['umbral raíz'].min():.3f} y {e['umbral raíz'].max():.3f}")
signo = (np.sign(cf) == np.sign(cf.mean())).mean()
fig, ax = plt.subplots(1, 3, figsize=(18, 4.3))
ax[0].hist(e["umbral raíz"], bins=20, color=ROJO); ax[0].set_title("Árbol: umbral de la raíz (EXT2) en 50 muestras"); ax[0].set_xlabel("corte")
pd.concat([e["hijo izq."].value_counts().rename("hijo izquierdo"), e["hijo der."].value_counts().rename("hijo derecho")], axis=1).fillna(0).plot(kind="bar", ax=ax[1], color=[AZUL, ORO])
ax[1].set_title("Árbol: variable elegida en el segundo nivel"); ax[1].tick_params(axis="x", rotation=45)
signo.sort_values().plot(kind="barh", ax=ax[2], color=[VERDE if v >= 0.9 else ORO for v in signo.sort_values()])
ax[2].axvline(0.9, color="k", ls=":"); ax[2].set_title("Logística: % de muestras con el signo habitual"); ax[2].set_xlim(0.4, 1.02)
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:**
- La **logística** es muy estable: la PD de un mismo cliente casi no cambia entre muestras, y los coeficientes de las variables importantes mantienen su signo en todas las muestras (solo las variables débiles cambian de signo). Su problema es el **sesgo**: no capta formas ni interacciones que no se le especifiquen.
- El **árbol** es inestable: la raíz es siempre EXT2 (la variable dominante), pero su **umbral** se mueve mucho y la variable del **segundo nivel** cambia de una muestra a otra. Con un árbol sin límite, la PD de un mismo cliente puede pasar de 5 % a 40 % según la muestra.
- Esa inestabilidad tiene consecuencias prácticas: segmentos y reglas que cambian en cada recalibración, PD poco confiables por cliente y un AUC que varía entre muestras. **Promediar** muchos árboles (bagging, random forest) ataca justamente la varianza.

## 2. El bootstrap
### 2.1 Historia y problema que resuelve
- **1949-1958: jackknife** (Quenouille, Tukey): recalcular un estadístico dejando fuera un caso a la vez para estimar su sesgo y su error estándar.
- **1979: bootstrap** (Bradley Efron, *"Bootstrap methods: another look at the jackknife"*, Annals of Statistics): **remuestrear con reemplazo** los datos para simular "otras muestras" de la población y obtener la **distribución muestral** de cualquier estadístico, sin fórmulas.
- **1987-1993:** intervalos BCa (Efron), libro *An Introduction to the Bootstrap* (Efron y Tibshirani, 1993); bootstrap por bloques para series de tiempo (Künsch, 1989).
- **1996-2001:** Breiman lo usa para **construir modelos**: bagging y random forest.

**El problema:** para la media existe una fórmula del error estándar ($s/\\sqrt n$); para el AUC, el KS, el Gini, una mediana, un percentil de pérdida o la diferencia de AUC entre dos modelos, no hay fórmulas simples. El bootstrap las reemplaza por cómputo.

### 2.2 La mecánica: 63,2 % y fuera de bolsa (OOB)
Una muestra bootstrap tiene $n$ extracciones **con reemplazo**. La probabilidad de que un caso **no** sea elegido es $(1 - 1/n)^n \\to e^{-1} \\approx 0{,}368$: cada muestra contiene ~**63,2 %** de casos distintos; el 36,8 % restante queda **fuera de bolsa** (*out-of-bag*, OOB).
"""),
("code", """
n = len(y)
unicos = [len(np.unique(rng.integers(0, n, n))) / n for _ in range(200)]
print(f"Fracción de casos distintos por muestra bootstrap: {np.mean(unicos):.4f} (teoría: 1 − e⁻¹ = {1 - np.exp(-1):.4f})")
fig, ax = plt.subplots(1, 2, figsize=(15, 3.9), gridspec_kw={"width_ratios": [1.3, 1]})
r10 = np.random.default_rng(4); cuentas = np.array([np.bincount(r10.integers(0, 10, 10), minlength=10) for _ in range(5)])
im = ax[0].imshow(cuentas, cmap="Blues", vmin=0, vmax=4)
for i in range(5):
    for j in range(10): ax[0].text(j, i, cuentas[i, j], ha="center", va="center", color="white" if cuentas[i, j] >= 2 else (ROJO if cuentas[i, j] == 0 else "k"), fontsize=12, fontweight="bold")
ax[0].set_xticks(range(10)); ax[0].set_xticklabels([f"C{j + 1}" for j in range(10)]); ax[0].set_yticks(range(5)); ax[0].set_yticklabels([f"muestra {i + 1}" for i in range(5)])
ax[0].set_title("Veces que cada cliente aparece en 5 muestras bootstrap (0 en rojo = fuera de bolsa)"); ax[0].grid(False)
nn = np.unique(np.logspace(0.3, 4, 40).astype(int)); ax[1].plot(nn, (1 - 1 / nn) ** nn, "o-", color=AZUL, ms=3)
ax[1].axhline(np.exp(-1), color=ROJO, ls="--", label="e⁻¹ = 0,368"); ax[1].set_xscale("log"); ax[1].set_xlabel("n"); ax[1].set_ylabel("P(caso fuera de la muestra)"); ax[1].legend(); ax[1].set_title("(1 − 1/n)ⁿ → e⁻¹")
plt.tight_layout(); plt.show()
print("Fracción OOB por muestra (ver la figura):", [(c == 0).mean() for c in cuentas])
"""),
("md", """
### 2.3 Aplicación: intervalos de confianza para métricas de validación
Entrenamos una logística en desarrollo y medimos su desempeño en 2025. ¿Qué tan precisos son el AUC, el Gini y el KS? ¿La diferencia con un árbol es real?
"""),
("code", """
lr_full = logistica().fit(X, y); p_lr = lr_full.predict_proba(Xo)[:, 1]
arbol_p = DecisionTreeClassifier(min_samples_leaf=50, ccp_alpha=1.2e-4, random_state=0).fit(X, y); p_ar = arbol_p.predict_proba(Xo)[:, 1]
def ks(y_, p_): return stats.ks_2samp(p_[y_ == 1], p_[y_ == 0]).statistic
B = 500; idx_b = [rng.integers(0, len(yo), len(yo)) for _ in range(B)]
boot = pd.DataFrame([{"AUC": roc_auc_score(yo[i], p_lr[i]), "KS": ks(yo[i], p_lr[i]), "ΔAUC logística − árbol": roc_auc_score(yo[i], p_lr[i]) - roc_auc_score(yo[i], p_ar[i])} for i in idx_b])
boot["Gini"] = 2 * boot.AUC - 1
auc0 = roc_auc_score(yo, p_lr); n1, n0 = yo.sum(), (1 - yo).sum(); q1, q2 = auc0 / (2 - auc0), 2 * auc0 ** 2 / (1 + auc0)
se_hm = np.sqrt((auc0 * (1 - auc0) + (n1 - 1) * (q1 - auc0 ** 2) + (n0 - 1) * (q2 - auc0 ** 2)) / (n1 * n0))
punt = {"AUC": auc0, "Gini": 2 * auc0 - 1, "KS": ks(yo, p_lr), "ΔAUC logística − árbol": auc0 - roc_auc_score(yo, p_ar)}
tb = pd.DataFrame({"estimación": punt, "error estándar bootstrap": boot.std(), "IC 95 % (2,5 %)": boot.quantile(.025), "IC 95 % (97,5 %)": boot.quantile(.975)})
display(tb.style.format("{:.4f}"))
print(f"AUC: error estándar analítico (Hanley y McNeil, 1982) = {se_hm:.4f} vs. bootstrap = {boot.AUC.std():.4f}")
print(f"P(ΔAUC ≤ 0) en el bootstrap = {(boot['ΔAUC logística − árbol'] <= 0).mean():.3f}  → la ventaja de la logística sobre el árbol podado es significativa")
fig, ax = plt.subplots(1, 3, figsize=(17, 3.9))
for a_, col, c in zip(ax, ["AUC", "KS", "ΔAUC logística − árbol"], [AZUL, ORO, VERDE]):
    a_.hist(boot[col], bins=35, color=c, alpha=.85); a_.axvline(punt[col], color="k", lw=2); a_.axvline(boot[col].quantile(.025), color=ROJO, ls="--"); a_.axvline(boot[col].quantile(.975), color=ROJO, ls="--")
    a_.set_title(f"{col}: {punt[col]:.3f}, IC 95 % [{boot[col].quantile(.025):.3f}; {boot[col].quantile(.975):.3f}]", fontsize=11)
plt.tight_layout(); plt.show()
"""),
("md", """
**Aplicaciones del bootstrap en riesgo de crédito:**
- Intervalos de confianza de AUC, Gini y KS en la validación (Módulos 2 y 3).
- Comparar dos modelos sobre los **mismos** clientes (bootstrap pareado de la diferencia de AUC).
- Intervalos de la tasa de malos por grado o por banda; estabilidad de la selección de variables (Módulo 3, sesión 2).
- Incertidumbre de la pérdida esperada o de un percentil de pérdidas de una cartera.
- Construir modelos: **bagging** y **random forest** (secciones 3 y 4), con validación OOB gratuita.

### 2.4 Cuándo el bootstrap **no** funciona
"""),
("code", """
# (a) Estadísticos extremos: el máximo
r_ = np.random.default_rng(1); ing = r_.lognormal(10.8, 0.5, 200)
mx = np.array([ing[r_.integers(0, 200, 200)].max() for _ in range(2000)])
print(f"(a) Máximo del ingreso (n = 200): el {np.mean(mx == ing.max()):.1%} de las réplicas bootstrap repite exactamente el máximo de la muestra (teoría: 1 − e⁻¹ = 63,2 %)")
# (b) Muestras muy pequeñas y asimétricas: cobertura real del IC percentil de la media
cob = {}
for n_ in [10, 30, 100, 1000]:
    ok = 0
    for s in range(300):
        rr = np.random.default_rng(s); m_ = rr.lognormal(0, 1.2, n_)
        bm = m_[rr.integers(0, n_, (500, n_))].mean(1); lo, hi = np.quantile(bm, [.025, .975]); ok += lo <= np.exp(1.2 ** 2 / 2) <= hi
    cob[n_] = ok / 300
print("(b) Cobertura real del IC 95 % bootstrap de la media de una pérdida lognormal:", {k: f"{v:.0%}" for k, v in cob.items()})
# (c) Datos dependientes: tasa de malos mensual (48 cosechas, autocorrelada)
rd = app.assign(MES=app.FECHA_SOLICITUD.str[:7]).groupby("MES").TARGET.mean().values; T = len(rd)
naive = np.std([rd[np.random.default_rng(s).integers(0, T, T)].mean() for s in range(2000)])
def bloques(serie, L_, seed):
    rr = np.random.default_rng(seed); ini = rr.integers(0, T - L_ + 1, int(np.ceil(T / L_))); return np.concatenate([serie[i:i + L_] for i in ini])[:T]
bloq = np.std([bloques(rd, 6, s).mean() for s in range(2000)])
ac1 = np.corrcoef(rd[:-1], rd[1:])[0, 1]
print(f"(c) Tasa de malos mensual: autocorrelación de orden 1 = {ac1:.2f} | error estándar de la media: bootstrap ingenuo {naive * 100:.3f} pp vs. bootstrap por bloques de 6 meses {bloq * 100:.3f} pp ({bloq / naive:.1f} veces)")
fig, ax = plt.subplots(1, 3, figsize=(17, 3.9))
ax[0].hist(mx, bins=40, color=ROJO); ax[0].axvline(ing.max(), color="k", ls="--"); ax[0].set_title(f"(a) Bootstrap del máximo: {np.mean(mx == ing.max()):.0%} de las réplicas = máximo observado", fontsize=10)
ax[1].bar([str(k) for k in cob], [v * 100 for v in cob.values()], color=[ROJO if v < .9 else VERDE for v in cob.values()]); ax[1].axhline(95, color="k", ls="--")
ax[1].set_ylim(60, 100); ax[1].set_xlabel("n"); ax[1].set_ylabel("cobertura real (%)"); ax[1].set_title("(b) Muestras pequeñas y asimétricas: el IC 95 % cubre menos", fontsize=10)
ax[2].plot(rd * 100, "o-", color=AZUL, ms=3); ax[2].set_title(f"(c) Serie dependiente (ρ₁ = {ac1:.2f}): el bootstrap ingenuo subestima el error", fontsize=10); ax[2].set_xlabel("mes"); ax[2].set_ylabel("tasa de malos (%)")
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:**

| Situación | Qué pasa | Alternativa |
|---|---|---|
| **Estadísticos extremos** (máximo, mínimo, percentil 99,9 de pérdidas con pocos datos) | La réplica bootstrap no puede superar el máximo observado; ~63 % de las réplicas lo repiten | Teoría de valores extremos, m-out-of-n bootstrap |
| **Muestras muy pequeñas y asimétricas** (pérdidas, LGD de pocos castigos) | Los intervalos cubren menos que lo nominal | BCa, bootstrap studentizado, más datos |
| **Datos dependientes** (series de tiempo, cosechas, clientes del mismo grupo) | El bootstrap ingenuo trata los datos como independientes y **subestima** el error | Bootstrap por bloques, por conglomerados (cliente, cosecha) |
| **Población distinta** (fuera de tiempo, otro segmento) | El bootstrap solo representa la muestra que se tiene | Validación fuera de tiempo; no hay sustituto |
| **Datos con selección** (solo aprobados) | Replica el sesgo de selección | Inferencia de rechazados (Módulo 8) |

## 3. Bagging
### 3.1 Cómo se descubrió
Leo Breiman estudiaba por qué algunos procedimientos (árboles, selección de variables por stepwise, redes neuronales) eran **inestables**: un cambio pequeño en los datos producía un modelo muy distinto. Su idea (informe técnico de 1994; *"Bagging predictors"*, Machine Learning, 1996): si el procedimiento es inestable, **entrenarlo en muchas muestras bootstrap y promediar** debería estabilizarlo. El nombre viene de **b**ootstrap **agg**regat**ing**. Breiman también mostró que para procedimientos **estables** (como la regresión lineal o la logística), el bagging casi no ayuda.

### 3.2 Algoritmo y por qué funciona
Para $b = 1, \\dots, B$: tomar una muestra bootstrap, entrenar un árbol profundo $\\hat f_b$. Predecir con el promedio $\\hat f_{bag}(x) = \\frac{1}{B}\\sum_b \\hat f_b(x)$.

Si cada árbol tiene varianza $\\sigma^2$ y la correlación entre dos árboles es $\\rho$:
$$\\text{Var}\\big(\\hat f_{bag}(x)\\big) = \\rho\\,\\sigma^2 + \\frac{1-\\rho}{B}\\,\\sigma^2$$
- El promedio tiene el **mismo valor esperado** que un árbol: el **sesgo no cambia** (por eso se promedian árboles profundos, de bajo sesgo).
- La **varianza baja**: el segundo término desaparece al crecer $B$.
- El primer término **no** desaparece: la correlación entre árboles es el límite. Random forest (sección 4) ataca ese límite.

### 3.3 La prueba con la PD verdadera
"""),
("code", """
def bag_1d(x, y_, B=100, seed=0, base=lambda: DecisionTreeClassifier(min_samples_leaf=20)):
    r = np.random.default_rng(seed); P = np.zeros(len(xg))
    for b in range(B):
        i = r.integers(0, len(x), len(x)); P += base().fit(x[i, None], y_[i]).predict_proba(xg[:, None])[:, 1]
    return P / B
R2 = 40
bag_curvas = np.array([bag_1d(*muestra(N1, s), seed=s) for s in range(R2)])
bag_lr = np.array([bag_1d(*muestra(N1, s), B=25, seed=s, base=lambda: LogisticRegression(C=1e6)) for s in range(R2)])
cmp_bv = pd.DataFrame({"Árbol profundo": bv(curvas["Árbol profundo (hojas ≥ 20)"][:R2]), "Bagging de 100 árboles profundos": bv(bag_curvas),
                       "Logística lineal": bv(curvas["Logística lineal"][:R2]), "Bagging de 25 logísticas": bv(bag_lr)}, index=["sesgo²", "varianza"]).T
cmp_bv["error total"] = cmp_bv.sum(1); display(cmp_bv.style.format("{:.5f}"))
fig, ax = plt.subplots(1, 3, figsize=(18, 4.4), gridspec_kw={"width_ratios": [1, 1, 1.1]})
for a_, P, t_ in [(ax[0], curvas["Árbol profundo (hojas ≥ 20)"], "Un árbol profundo por muestra"), (ax[1], bag_curvas, "Bagging de 100 árboles por muestra")]:
    for p_ in P[:12]: a_.plot(xg, p_ * 100, color=GRIS, lw=.8, alpha=.8)
    a_.plot(xg, f_true(xg) * 100, "k--", lw=1.8); a_.set_ylim(0, 60); a_.set_title(t_); a_.set_xlabel("x")
ax[0].set_ylabel("PD (%)")
xx = np.arange(len(cmp_bv)); ax[2].bar(xx - .2, cmp_bv["sesgo²"] * 1e4, .4, color=AZUL, label="sesgo²"); ax[2].bar(xx + .2, cmp_bv["varianza"] * 1e4, .4, color=ROJO, label="varianza")
ax[2].set_xticks(xx); ax[2].set_xticklabels(["árbol", "bagging\\nárboles", "logística", "bagging\\nlogísticas"]); ax[2].set_ylabel("× 10⁻⁴"); ax[2].legend(); ax[2].set_title("El bagging baja la varianza del árbol y no cambia la logística")
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** el bagging reduce mucho la varianza del árbol profundo y deja su sesgo casi igual: las curvas grises se juntan alrededor de la verdad. No la elimina: los árboles entrenados con muestras bootstrap de la **misma** muestra están correlacionados (el piso $\\rho\\sigma^2$). En la logística, en cambio, el bagging no cambia nada: es un procedimiento **estable** y su error es sesgo, que promediar no corrige. **El bagging mejora a los modelos inestables y de bajo sesgo**, que es exactamente el perfil del árbol profundo de la sección 1.

### 3.4 Bagging desde cero en la cartera
"""),
("code", """
def bagging_desde_cero(X, y, Xt, B=100, **kw):
    n = len(y); pred_t = np.zeros((B, len(Xt))); oob_sum = np.zeros(n); oob_cnt = np.zeros(n)
    for b in range(B):
        idx = rng.integers(0, n, n); oob = np.setdiff1d(np.arange(n), idx)
        arbol = DecisionTreeClassifier(random_state=b, **kw).fit(X[idx], y[idx])
        pred_t[b] = arbol.predict_proba(Xt)[:, 1]
        oob_sum[oob] += arbol.predict_proba(X[oob])[:, 1]; oob_cnt[oob] += 1
    return pred_t, oob_sum / np.maximum(oob_cnt, 1), oob_cnt
t0 = time.time()
pred_t, p_oob, cnt = bagging_desde_cero(X, y, Xo, B=100, min_samples_leaf=50)
print(f"Bagging de 100 árboles en {time.time() - t0:.0f} s | cada caso fue OOB en {cnt.mean():.1f} árboles en promedio (≈ 36,8)")
Bs = [1, 2, 5, 10, 20, 50, 100]
auc_B = [roc_auc_score(yo, pred_t[:b].mean(0)) for b in Bs]
print(f"AUC OOB (desarrollo) = {roc_auc_score(y, p_oob):.4f} | AUC fuera de tiempo con 100 árboles = {auc_B[-1]:.4f}")
s2 = pred_t.var(axis=0).mean(); rho = np.mean([np.corrcoef(pred_t[i], pred_t[i + 1])[0, 1] for i in range(0, 98, 2)])
teo = [rho * s2 + (1 - rho) * s2 / b for b in Bs]
emp = [np.mean([pred_t[rng.choice(100, b, replace=False)].mean(0) for _ in range(10)], axis=0) for b in Bs]
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].plot(Bs, auc_B, "o-", color=AZUL); ax[0].set_xscale("log"); ax[0].set_xlabel("número de árboles B"); ax[0].set_ylabel("AUC fuera de tiempo"); ax[0].set_title("Bagging: el AUC sube y se estabiliza con B")
ax[1].plot(Bs, teo, "o-", color=ROJO, label=f"ρσ² + (1−ρ)σ²/B  (ρ = {rho:.2f})"); ax[1].axhline(rho * s2, color=GRIS, ls="--", label="piso ρσ²")
ax[1].set_xscale("log"); ax[1].set_xlabel("B"); ax[1].set_ylabel("varianza de la PD promediada"); ax[1].legend(); ax[1].set_title("La correlación entre árboles limita la reducción de varianza")
plt.tight_layout(); plt.show()
"""),
("code", """
# ¿A quién ayuda el bagging en la cartera? Modelos estables vs. inestables
filas = []
for nombre, base, bag in [("Logística", logistica(), BaggingClassifier(logistica(), n_estimators=30, n_jobs=-1, random_state=0)),
                          ("Árbol de profundidad 3", DecisionTreeClassifier(max_depth=3), BaggingClassifier(DecisionTreeClassifier(max_depth=3), n_estimators=100, n_jobs=-1, random_state=0)),
                          ("Árbol profundo (hojas ≥ 50)", DecisionTreeClassifier(min_samples_leaf=50, random_state=0), BaggingClassifier(DecisionTreeClassifier(min_samples_leaf=50), n_estimators=100, n_jobs=-1, random_state=0)),
                          ("Árbol sin límite (hojas ≥ 1)", DecisionTreeClassifier(random_state=0), BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, n_jobs=-1, random_state=0))]:
    a1 = roc_auc_score(yo, base.fit(X, y).predict_proba(Xo)[:, 1]); a2 = roc_auc_score(yo, bag.fit(X, y).predict_proba(Xo)[:, 1])
    filas.append({"modelo base": nombre, "AUC 2025 solo": a1, "AUC 2025 con bagging": a2, "ganancia": a2 - a1})
sk_bag = BaggingClassifier(DecisionTreeClassifier(min_samples_leaf=50), n_estimators=100, oob_score=True, n_jobs=-1, random_state=0).fit(X, y)
print(f"scikit-learn BaggingClassifier (100 árboles, hojas ≥ 50): AUC 2025 = {roc_auc_score(yo, sk_bag.predict_proba(Xo)[:, 1]):.4f}")
pd.DataFrame(filas).set_index("modelo base").style.format({"AUC 2025 solo": "{:.4f}", "AUC 2025 con bagging": "{:.4f}", "ganancia": "{:+.4f}"})
"""),
("md", """
**Lectura:** cuanto más inestable el modelo base, más gana con el bagging: la logística no gana nada, el árbol de profundidad 3 gana poco (su error es sobre todo sesgo) y los árboles profundos ganan mucho. El árbol sin límite, que solo tiene AUC ~0,55 por sí solo, se vuelve competitivo al promediar 100 de ellos.

## 4. Random forest
### 4.1 Qué es y qué lo diferencia del bagging
**Historia:** Ho (1995, *random decision forests*) y Amit y Geman (1997, *randomized trees*) propusieron sortear variables al construir árboles; Breiman (2001, *"Random forests"*, Machine Learning 45) unió esa idea con el bagging y dio la teoría.

**Random forest = bagging + sorteo de variables en cada partición:** en cada nodo de cada árbol solo se evalúan $m < p$ variables elegidas al azar (`max_features`; por defecto $\\sqrt p$ en clasificación). Si una variable domina (EXT2), en el bagging todos los árboles empiezan con ella y se parecen mucho ($\\rho$ alta). Con el sorteo, muchos nodos **no pueden** usar EXT2 y deben explorar otras variables: los árboles se **decorrelacionan** y el promedio reduce más la varianza.

**Breiman (2001):** el error de generalización del bosque está acotado por $PE^* \\le \\bar\\rho\\,(1 - s^2)/s^2$, donde $s$ es la **fuerza** (precisión) de los árboles individuales y $\\bar\\rho$ su correlación. `max_features` mueve ambas: menos variables por nodo → menor correlación pero árboles individuales más débiles.
"""),
("code", """
res, raices = [], {}
for mf in [1, 2, 3, 6, len(FEATS)]:
    rf_ = RandomForestClassifier(n_estimators=200, max_features=mf, min_samples_leaf=50, n_jobs=-1, random_state=0, oob_score=True).fit(X, y)
    arb = np.array([t.predict_proba(Xo[:3000])[:, 1] for t in rf_.estimators_[:40]])
    c = np.corrcoef(arb); rho_rf = c[np.triu_indices_from(c, 1)].mean()
    fuerza = np.mean([roc_auc_score(yo, t.predict_proba(Xo)[:, 1]) for t in rf_.estimators_[:40]])
    raices[mf] = pd.Series([FEATS[t.tree_.feature[0]] for t in rf_.estimators_]).value_counts()
    res.append({"max_features": mf, "ρ entre árboles": rho_rf, "AUC de un árbol (fuerza)": fuerza, "AUC OOB": roc_auc_score(y, rf_.oob_decision_function_[:, 1]), "AUC 2025": roc_auc_score(yo, rf_.predict_proba(Xo)[:, 1])})
mft = pd.DataFrame(res).set_index("max_features")
display(mft.style.format("{:.4f}").set_caption("max_features = 12 equivale a bagging"))
fig, ax = plt.subplots(1, 2, figsize=(15, 4.4))
a2 = ax[0].twinx(); xx = np.arange(len(mft))
ax[0].plot(xx, mft["ρ entre árboles"], "o-", color=ROJO, lw=2.5, label="ρ entre árboles"); a2.plot(xx, mft["AUC de un árbol (fuerza)"], "s-", color=ORO, lw=2.5, label="AUC de un árbol")
a2.plot(xx, mft["AUC 2025"], "D-", color=AZUL, lw=2.5, label="AUC del bosque"); ax[0].set_xticks(xx); ax[0].set_xticklabels(mft.index); ax[0].set_xlabel("max_features")
ax[0].set_ylabel("ρ", color=ROJO); a2.set_ylabel("AUC 2025"); a2.grid(False); ax[0].set_title("Fuerza vs. correlación (Breiman, 2001)")
h1, l1 = ax[0].get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels(); ax[0].legend(h1 + h2, l1 + l2, fontsize=9, loc="center right")
rz = pd.DataFrame({"bagging (max_features = 12)": raices[len(FEATS)], "random forest (max_features = 3)": raices[3]}).fillna(0) / 200 * 100
rz.sort_values("random forest (max_features = 3)").plot(kind="barh", ax=ax[1], color=[GRIS, VERDE]); ax[1].set_xlabel("% de los 200 árboles")
ax[1].set_title("Variable de la raíz de cada árbol"); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** en el bagging, prácticamente todos los árboles empiezan con EXT2; en el random forest con `max_features = 3`, la raíz se reparte entre varias variables. La correlación entre árboles baja, la fuerza individual también, y el AUC del bosque es máximo en un valor intermedio, cerca de $\\sqrt{p} \\approx 3$.

### 4.2 Convergencia con el número de árboles y error OOB
"""),
("code", """
ns_arb = [5, 10, 25, 50, 100, 200, 400]; curva = {"Random forest (max_features = 3)": [], "Bagging (max_features = 12)": []}
for nombre, mf in [("Random forest (max_features = 3)", 3), ("Bagging (max_features = 12)", len(FEATS))]:
    m_ = RandomForestClassifier(n_estimators=5, max_features=mf, min_samples_leaf=50, warm_start=True, oob_score=True, n_jobs=-1, random_state=0)
    for k in ns_arb:
        m_.set_params(n_estimators=k); m_.fit(X, y)
        curva[nombre].append((roc_auc_score(y, np.nan_to_num(m_.oob_decision_function_[:, 1], nan=y.mean())), roc_auc_score(yo, m_.predict_proba(Xo)[:, 1])))
fig, ax = plt.subplots(figsize=(10, 4))
for (nombre, v), c in zip(curva.items(), [VERDE, GRIS]):
    ax.plot(ns_arb, [a for a, _ in v], "o-", color=c, lw=2, label=f"{nombre}: OOB"); ax.plot(ns_arb, [b for _, b in v], "s--", color=c, lw=2, label=f"{nombre}: 2025")
ax.set_xscale("log"); ax.set_xlabel("número de árboles"); ax.set_ylabel("AUC"); ax.legend(fontsize=9); ax.set_title("Más árboles nunca empeoran: el AUC converge (Breiman, teorema 1.2)"); plt.show()
"""),
("md", """
**Lectura:** el AUC sube rápido hasta ~100 árboles y luego se estabiliza: agregar árboles **no produce sobreajuste** (el error converge a un límite; Breiman, 2001). El AUC OOB sigue de cerca al de 2025: es una validación interna casi gratuita. El random forest supera al bagging con cualquier número de árboles.

### 4.3 Fortaleza: robustez a variables irrelevantes
Agregamos variables de **ruido puro** (sin relación con el default) y vemos cuánto se degrada cada modelo.
"""),
("code", """
filas = []
for k in [0, 10, 30, 60]:
    rr = np.random.default_rng(k); Xn = np.hstack([X, rr.normal(size=(len(X), k))]); Xon = np.hstack([Xo, rr.normal(size=(len(Xo), k))])
    for nombre, m_ in [("Árbol podado", DecisionTreeClassifier(min_samples_leaf=50, ccp_alpha=1.2e-4, random_state=0)), ("Logística", logistica()),
                       ("Bagging", RandomForestClassifier(n_estimators=150, max_features=None, min_samples_leaf=50, n_jobs=-1, random_state=0)),
                       ("Random forest", RandomForestClassifier(n_estimators=150, max_features="sqrt", min_samples_leaf=50, n_jobs=-1, random_state=0))]:
        filas.append({"variables de ruido": k, "modelo": nombre, "AUC 2025": roc_auc_score(yo, m_.fit(Xn, y).predict_proba(Xon)[:, 1])})
rb = pd.DataFrame(filas).pivot(index="variables de ruido", columns="modelo", values="AUC 2025")
display(rb.style.format("{:.4f}"))
fig, ax = plt.subplots(figsize=(10, 4))
for col, c in zip(["Árbol podado", "Logística", "Bagging", "Random forest"], [GRIS, ORO, AZUL, VERDE]): ax.plot(rb.index, rb[col], "o-", color=c, lw=2.5, label=col)
ax.set_xlabel("variables de ruido agregadas a las 12 reales"); ax.set_ylabel("AUC 2025"); ax.legend(); ax.set_title("Robustez a variables irrelevantes"); plt.show()
"""),
("md", """
**Lectura:** el resultado es instructivo:
- El **árbol** y el **bagging** casi no se afectan: en cada nodo evalúan todas las variables y siempre eligen una real.
- El **random forest** con $m = \\sqrt p$ pierde casi un punto de AUC con 60 variables de ruido y queda **por debajo del bagging**: con 72 candidatas y 8 sorteadas por nodo, muchos nodos solo pueden elegir entre variables de ruido. Es el costo del sorteo que lo decorrelaciona.
- La **logística** regularizada resiste bien (los coeficientes de ruido son casi cero).
- Lección práctica: el random forest es robusto a **algunas** variables irrelevantes, pero con muchas conviene **depurar variables** o subir `max_features`.

### 4.4 Importancia de variables: impureza (MDI) vs. permutación
"""),
("code", """
rr = np.random.default_rng(99); RUIDO = [f"RUIDO_{i + 1}" for i in range(5)]
Xr, Xor = np.hstack([X, rr.normal(size=(len(X), 5))]), np.hstack([Xo, rr.normal(size=(len(Xo), 5))]); F2 = FEATS + RUIDO
rf = RandomForestClassifier(n_estimators=300, max_features=3, min_samples_leaf=50, n_jobs=-1, random_state=0).fit(Xr, y)
mdi = pd.Series(rf.feature_importances_, index=F2)
perm = pd.Series(permutation_importance(rf, Xor, yo, scoring="roc_auc", n_repeats=5, random_state=0, n_jobs=-1).importances_mean, index=F2)
fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))
o = mdi.sort_values(); ax[0].barh(o.index, o.values, color=[ROJO if v in RUIDO else AZUL for v in o.index]); ax[0].set_title("MDI (reducción de Gini en entrenamiento)\\nrojo = variables de ruido puro")
o = perm.sort_values(); ax[1].barh(o.index, o.values, color=[ROJO if v in RUIDO else ORO for v in o.index]); ax[1].set_title("Permutación (caída de AUC en 2025)"); ax[1].axvline(0, color="k", lw=.8)
plt.tight_layout(); plt.show()
print(f"Importancia MDI total del ruido: {mdi[RUIDO].sum():.1%} | importancia por permutación total del ruido: {perm[RUIDO].sum():+.4f}")
"""),
("md", """
**Lectura:** la importancia **MDI** le asigna a cinco variables de ruido puro una importancia comparable a la de variables reales (sesgo hacia variables continuas con muchos cortes posibles). La importancia **por permutación fuera de tiempo** las deja en cero. Para el gobierno de modelos, reportar permutación (y SHAP, Módulo 7).

### 4.5 Calibración y comparación final
"""),
("code", """
rf12 = RandomForestClassifier(n_estimators=300, max_features=3, min_samples_leaf=50, n_jobs=-1, random_state=0)
comp, P_ = {}, {}
for nombre, m_ in [("Árbol podado (1 árbol)", DecisionTreeClassifier(min_samples_leaf=50, ccp_alpha=1.2e-4, random_state=0)), ("Logística (12 variables crudas)", logistica()),
                   ("Bagging (100 árboles)", BaggingClassifier(DecisionTreeClassifier(min_samples_leaf=50), n_estimators=100, n_jobs=-1, random_state=0)), ("Random forest (300 árboles)", rf12)]:
    t0 = time.time(); m_.fit(X, y); p = m_.predict_proba(Xo)[:, 1]; P_[nombre] = p
    comp[nombre] = {"AUC 2025": roc_auc_score(yo, p), "Brier": brier_score_loss(yo, p), "log-loss": log_loss(yo, p), "PD media": p.mean(), "tasa observada": yo.mean(), "segundos": time.time() - t0}
display(pd.DataFrame(comp).T.style.format({"AUC 2025": "{:.4f}", "Brier": "{:.5f}", "log-loss": "{:.4f}", "PD media": "{:.2%}", "tasa observada": "{:.2%}", "segundos": "{:.1f}"}))
fig, ax = plt.subplots(figsize=(7, 5.2))
for (nombre, p), c in zip(P_.items(), [GRIS, ORO, AZUL, VERDE]):
    g = pd.DataFrame({"p": p, "y": yo}).assign(d=lambda t: pd.qcut(t.p.rank(method="first"), 10, labels=False)).groupby("d").mean(); ax.plot(g.p * 100, g.y * 100, "o-", color=c, lw=2, label=nombre)
ax.plot([0, 35], [0, 35], "k--", lw=1); ax.set_xlabel("PD media predicha (%)"); ax.set_ylabel("tasa observada 2025 (%)"); ax.legend(fontsize=9); ax.set_title("Calibración por deciles (2025)"); plt.show()
"""),
("md", """
**Lectura:** los ensembles mejoran mucho al árbol individual y el random forest es el mejor de los tres modelos de árboles. Todos sobreestiman la PD de 2025 (un año más benigno), como en el Módulo 3: hay que recalibrar. El random forest promedia PD de hojas y tiende a **comprimir** las probabilidades hacia el centro; la logística sobre WoE del Módulo 3 (0,772) sigue siendo un rival fuerte en esta cartera.

### 4.6 Los hiperparámetros del random forest

| Parámetro (`RandomForestClassifier`) | Qué controla | Recomendación práctica |
|---|---|---|
| `n_estimators` | Número de árboles | 300-1 000; más nunca empeora, solo cuesta tiempo |
| `max_features` | Variables sorteadas por nodo (decorrelación) | $\\sqrt p$; probar $p/3$ y $\\log_2 p$; subir si hay mucho ruido |
| `min_samples_leaf` / `max_depth` | Tamaño de las hojas (varianza y calibración) | Hojas de 20-100 clientes en PD; árboles profundos |
| `max_samples` | Tamaño de cada muestra bootstrap | 50-100 %; menor = árboles más distintos y más rápido |
| `class_weight` | Costos / desbalance | `"balanced_subsample"` o pesos L/m; recalibrar después |
| `oob_score` | Validación OOB | Activar siempre |

## 5. Ejercicios
1. En la simulación de la sección 1.1, cambia la PD verdadera por una función lineal en el logit. ¿Qué modelo gana ahora el compromiso sesgo-varianza?
2. Calcula con bootstrap un IC 95 % de la tasa de malos de cada decil de la logística en 2025. ¿Qué deciles tienen intervalos que se solapan?
3. Repite el bagging con árboles de profundidad 3 y 100 árboles. ¿Por qué gana menos que con árboles profundos?
4. ¿Qué `max_features` minimiza el log-loss OOB? ¿Coincide con el que maximiza el AUC?
5. Calibra el random forest con regresión isotónica ajustada en el 1S-2025 y evalúa en el 2S-2025.
"""),
]

build(f"{M4}/notebooks/M04_S02_Ensembles_Bootstrap_Bagging_y_Random_Forest.ipynb",
      "Módulo 4 · Sesión 2: Ensemble learning: bootstrap, bagging y random forests",
      "Laboratorio: sesgo, varianza, estabilidad y convergencia; bootstrap y sus límites; bagging desde cero; random forest, robustez, importancia y calibración",
      cells)
