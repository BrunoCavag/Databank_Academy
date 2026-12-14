from nbhelper import build, SETUP
import sys
M4 = sys.argv[1]

cells = [
("md", """
## Objetivos de la sesión (2 horas)

Entender a fondo los árboles de decisión e implementar los elementos centrales de **CART** (*Classification and Regression Trees*, Breiman, Friedman, Olshen y Stone, 1984):

1. **Por qué árboles:** características, ventajas frente a otros modelos, historia y ejemplos donde capturan **no linealidades e interacciones** que una logística no ve.
2. **Impureza** (Gini, entropía, error), la **bondad de una partición** $\\Delta i(s,t)$ y cómo se encuentra la partición óptima, a mano y en código.
3. **Priors y costos de mala clasificación**, clave en riesgo de crédito.
4. **Poda por costo-complejidad:** sobreajuste de árboles grandes, *weakest link*, validación cruzada y regla de 1-SE.
5. **Surrogate splits** para valores faltantes, comparados con otras estrategias.

Todo se implementa **desde cero** en NumPy y se verifica contra `scikit-learn`, que implementa CART.

| Bloque | Tiempo | Contenido |
|---|---|---|
| 1 | 20 min | Por qué árboles: características, no linealidades, interacciones, historia |
| 2 | 25 min | Impureza y partición óptima; CART desde cero |
| 3 | 15 min | Priors, costos y categóricas |
| 4 | 25 min | Sobreajuste y poda por costo-complejidad |
| 5 | 20 min | Surrogates y valores faltantes |
| 6 | 15 min | Importancia, uso en crédito y ejercicios |
"""),
("code", SETUP + """
import warnings, time; warnings.filterwarnings("ignore")
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss
app = pd.read_csv(DATA / "hc_application_sintetico.csv").drop_duplicates()
app["EDAD"] = -app.DAYS_BIRTH / 365.25
app["RCI"] = app.AMT_ANNUITY / (app.AMT_INCOME_TOTAL / 12)
app["LTI"] = app.AMT_CREDIT / app.AMT_INCOME_TOTAL
app["EXT2"] = app.EXT_SOURCE_2.fillna(app.EXT_SOURCE_2.median()); app["EXT3"] = app.EXT_SOURCE_3.fillna(app.EXT_SOURCE_3.median())
app["PENSIONISTA"] = (app.DAYS_EMPLOYED == 365243).astype(int)
FEATS = ["EXT2", "EXT3", "EDAD", "RCI", "PENSIONISTA", "AMT_REQ_CREDIT_BUREAU_YEAR"]
dev = app[app.FECHA_SOLICITUD < "2025-01"]; oot = app[app.FECHA_SOLICITUD >= "2025-01"]
X, y = dev[FEATS].values, dev.TARGET.values
Xo, yo = oot[FEATS].values, oot.TARGET.values
sigm = lambda z: 1 / (1 + np.exp(-z))
print(X.shape, f"tasa de malos: {y.mean():.2%}")
"""),

# ====================================================================== 1. POR QUÉ ÁRBOLES
("md", """
## 1. Por qué árboles
### 1.1 Anatomía de un árbol: partición recursiva del espacio
Un árbol divide el espacio de variables con **preguntas binarias** ("¿EXT2 ≤ 0,37?"). Cada nodo es un subconjunto de clientes; los nodos terminales (**hojas**) forman una partición, y cada hoja asigna una **PD** (la proporción de malos de la hoja). Cada camino de la raíz a una hoja es una **regla** del tipo "si … y … entonces PD = x %".
"""),
("code", """
arb2 = DecisionTreeClassifier(max_depth=3, min_samples_leaf=1000, random_state=0).fit(dev[["EXT2", "EDAD"]], y)
fig, ax = plt.subplots(1, 2, figsize=(16, 5.6), gridspec_kw={"width_ratios": [1.15, 1]})
plot_tree(arb2, feature_names=["EXT2", "EDAD"], filled=True, proportion=True, impurity=False, ax=ax[0], fontsize=8, precision=3)
ax[0].set_title(f"Árbol de profundidad 3: raíz, nodos internos y {arb2.get_n_leaves()} hojas")
gx, ge = np.meshgrid(np.linspace(0, 0.85, 300), np.linspace(21, 69, 300))
pz = arb2.predict_proba(np.column_stack([gx.ravel(), ge.ravel()]))[:, 1].reshape(gx.shape)
im = ax[1].contourf(gx, ge, pz * 100, levels=30, cmap="RdYlGn_r"); plt.colorbar(im, ax=ax[1], label="PD de la hoja (%)")
mu = dev.sample(1500, random_state=0); ax[1].scatter(mu.EXT2, mu.EDAD, c=np.where(mu.TARGET == 1, ROJO, "k"), s=np.where(mu.TARGET == 1, 10, 2), alpha=.5)
for t in range(arb2.tree_.node_count):
    if arb2.tree_.children_left[t] != -1: print(f"nodo {t}: {['EXT2', 'EDAD'][arb2.tree_.feature[t]]} <= {arb2.tree_.threshold[t]:.3f}")
ax[1].set_xlabel("EXT2"); ax[1].set_ylabel("EDAD"); ax[1].set_title("El mismo árbol como partición del plano en rectángulos")
plt.tight_layout(); plt.show()
print(export_text(arb2, feature_names=["EXT2", "EDAD"], decimals=3))
"""),
("md", """
**Características principales de un árbol (CART):**
- **No paramétrico:** no supone una forma funcional (lineal, monótona, logística); la forma la deciden los datos.
- **Partición binaria recursiva y codiciosa (*greedy*):** en cada nodo elige la mejor pregunta sin mirar más adelante.
- **Predicción constante por tramos:** la PD es la misma dentro de cada hoja.
- **Invariante a transformaciones monótonas** de las variables: solo importa el orden de los valores, no su escala.
- **Interacciones automáticas:** una partición dentro de otra es una interacción.
- **Variables mixtas** (numéricas y categóricas) y **faltantes** (surrogates) sin preparación previa.

### 1.2 Ejemplo 1: un efecto no lineal (forma de U)
Simulamos la **utilización de la línea de tarjeta**: el riesgo es alto cuando la utilización es muy baja (clientes inactivos o que usan la tarjeta solo en emergencias) y cuando la línea está casi llena (sobreendeudamiento), y bajo en la zona media. Una logística con la variable en forma lineal solo puede dibujar una curva monótona.
"""),
("code", """
rng = np.random.default_rng(10); n_u = 40000
u = rng.uniform(0, 1, n_u)
eta_u = -3.3 + 10 * (u - 0.5) ** 2
y_u = (rng.random(n_u) < sigm(eta_u)).astype(int)
tr_u, te_u = np.arange(n_u) < 30000, np.arange(n_u) >= 30000
lr_u = LogisticRegression(C=1e6).fit(u[tr_u, None], y_u[tr_u])
tree_u = DecisionTreeClassifier(min_samples_leaf=800, random_state=0).fit(u[tr_u, None], y_u[tr_u])
ug = np.linspace(0, 1, 400)
b_ = pd.cut(u[tr_u], 30); emp = pd.DataFrame({"u": u[tr_u], "y": y_u[tr_u]}).groupby(b_, observed=True).mean()
fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
ax[0].plot(emp.u, emp.y * 100, "o", color=GRIS, label="tasa observada (30 tramos)")
ax[0].plot(ug, sigm(-3.3 + 10 * (ug - 0.5) ** 2) * 100, "k--", lw=1.5, label="PD verdadera")
ax[0].plot(ug, lr_u.predict_proba(ug[:, None])[:, 1] * 100, color=AZUL, lw=2.5, label="logística (lineal en u)")
ax[0].step(ug, tree_u.predict_proba(ug[:, None])[:, 1] * 100, color=ROJO, lw=2.5, where="mid", label=f"árbol ({tree_u.get_n_leaves()} hojas)")
ax[0].set_xlabel("utilización de la línea"); ax[0].set_ylabel("PD (%)"); ax[0].legend(); ax[0].set_title("Efecto en U: el árbol lo captura, la logística no")
res_u = {"logística lineal": roc_auc_score(y_u[te_u], lr_u.predict_proba(u[te_u, None])[:, 1]), "árbol": roc_auc_score(y_u[te_u], tree_u.predict_proba(u[te_u, None])[:, 1]),
         "PD verdadera": roc_auc_score(y_u[te_u], eta_u[te_u])}
ax[1].bar(list(res_u), list(res_u.values()), color=[AZUL, ROJO, GRIS]); ax[1].set_ylim(0.4, max(res_u.values()) + 0.05); ax[1].axhline(0.5, color="k", lw=.8)
for i, v in enumerate(res_u.values()): ax[1].text(i, v + 0.005, f"{v:.3f}", ha="center")
ax[1].set_title("AUC en la muestra de prueba"); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** la logística con la utilización en forma lineal tiene un AUC cercano a 0,5: la pendiente promedio es casi nula porque el riesgo baja y luego sube. El árbol, sin que nadie le diga la forma, encuentra los tramos y se acerca al AUC de la PD verdadera. En una logística habría que **especificar** la no linealidad (tramos/WoE, polinomios o splines, Módulo 3); el árbol la **descubre**.

### 1.3 Ejemplo 2: una interacción (una región de riesgo)
El riesgo sube mucho solo cuando el **score es bajo y la RCI es alta a la vez** (la misma estructura de la sesión 2 del Módulo 3). Una logística aditiva no puede representar una región rectangular.
"""),
("code", """
rng = np.random.default_rng(3); n_s = 40000
s_ = rng.uniform(0, 1, n_s); r_ = rng.gamma(2, 0.3, n_s).clip(max=2.5)
eta_s = -3.0 - 1.0 * s_ + 0.3 * r_ + 2.2 * ((s_ < 0.35) & (r_ > 0.7)); y_s = (rng.random(n_s) < sigm(eta_s)).astype(int)
S2 = np.column_stack([s_, r_]); tr_s, te_s = np.arange(n_s) < 30000, np.arange(n_s) >= 30000
lr_s = LogisticRegression(C=1e6).fit(S2[tr_s], y_s[tr_s])
tree_s = DecisionTreeClassifier(max_depth=4, min_samples_leaf=400, random_state=0).fit(S2[tr_s], y_s[tr_s])
gs, gr = np.meshgrid(np.linspace(0, 1, 200), np.linspace(0, 2, 200)); G = np.column_stack([gs.ravel(), gr.ravel()])
paneles = [("PD verdadera", sigm(-3.0 - gs + 0.3 * gr + 2.2 * ((gs < 0.35) & (gr > 0.7)))),
           (f"Logística aditiva (AUC {roc_auc_score(y_s[te_s], lr_s.predict_proba(S2[te_s])[:, 1]):.3f})", lr_s.predict_proba(G)[:, 1].reshape(gs.shape)),
           (f"Árbol de profundidad 4 (AUC {roc_auc_score(y_s[te_s], tree_s.predict_proba(S2[te_s])[:, 1]):.3f})", tree_s.predict_proba(G)[:, 1].reshape(gs.shape))]
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), sharey=True)
for a_, (t_, z_) in zip(ax, paneles):
    im = a_.contourf(gs, gr, z_ * 100, levels=np.linspace(0, 30, 31), cmap="RdYlGn_r", extend="max"); a_.set_title(t_); a_.set_xlabel("score")
ax[0].set_ylabel("RCI"); plt.colorbar(im, ax=ax, label="PD (%)", shrink=.9); plt.show()
print(f"AUC de la PD verdadera en prueba: {roc_auc_score(y_s[te_s], eta_s[te_s]):.3f}")
"""),
("md", """
**Lectura:** la logística aditiva solo puede inclinar un plano (las curvas de nivel son rectas paralelas); el árbol encuentra la región rectangular con dos preguntas encadenadas ("¿score ≤ 0,35?" y, dentro, "¿RCI > 0,7?"). Esa es una **interacción**, y el árbol la representa sin que haya que especificar un término producto.

### 1.4 Invariancia a transformaciones y robustez a extremos
"""),
("code", """
Xt = dev[FEATS].copy(); Xto = oot[FEATS].copy()
for d_ in (Xt, Xto):
    d_["EXT2"] = np.log(d_["EXT2"] + 0.01); d_["RCI"] = d_["RCI"] ** 3; d_["EDAD"] = np.exp(d_["EDAD"] / 10)
Xt.loc[Xt.sample(50, random_state=1).index, "RCI"] *= 1000                      # 50 valores extremos absurdos en desarrollo
cmp_ = {}
for nombre, (A, Ao) in {"variables originales": (dev[FEATS], oot[FEATS]), "log, cubo, exponencial + 50 extremos": (Xt, Xto)}.items():
    t_ = DecisionTreeClassifier(max_depth=4, min_samples_leaf=300, random_state=0).fit(A, y); l_ = LogisticRegression(C=1e6, max_iter=5000).fit((A - A.mean()) / A.std(), y)
    cmp_[nombre] = {"AUC árbol 2025": roc_auc_score(yo, t_.predict_proba(Ao)[:, 1]), "AUC logística 2025": roc_auc_score(yo, l_.predict_proba((Ao - A.mean()) / A.std())[:, 1])}
pd.DataFrame(cmp_).T.style.format("{:.4f}")
"""),
("md", """
**Lectura:** al transformar las variables con funciones monótonas y meter 50 valores absurdos en la RCI, el árbol da **exactamente el mismo AUC** (solo le importa el orden), mientras que la logística empeora. Por eso los árboles no necesitan WoE, escalado ni tratamiento de outliers.

### 1.5 En la cartera real: el árbol aproxima la forma de cada variable
"""),
("code", """
fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
for a_, v in zip(ax, ["EXT2", "RCI", "EDAD"]):
    xv = dev[v].clip(upper=dev[v].quantile(.995)).values
    b_ = pd.qcut(xv, 25, duplicates="drop"); e_ = pd.DataFrame({"x": xv, "y": y}).groupby(b_, observed=True).mean()
    lr_v = LogisticRegression(C=1e6).fit(xv[:, None], y); t_v = DecisionTreeClassifier(max_depth=3, min_samples_leaf=500).fit(xv[:, None], y)
    gv = np.linspace(xv.min(), xv.max(), 300)
    a_.plot(e_.x, e_.y * 100, "o", color=GRIS, label="tasa observada"); a_.plot(gv, lr_v.predict_proba(gv[:, None])[:, 1] * 100, color=AZUL, lw=2, label="logística (lineal)")
    a_.step(gv, t_v.predict_proba(gv[:, None])[:, 1] * 100, color=ROJO, lw=2, where="mid", label="árbol (8 hojas)")
    a_.set_title(f"{v}: logística AUC {roc_auc_score(y, lr_v.predict_proba(xv[:, None])[:, 1]):.3f} | árbol {roc_auc_score(y, t_v.predict_proba(xv[:, None])[:, 1]):.3f}", fontsize=10); a_.set_xlabel(v)
ax[0].set_ylabel("PD (%)"); ax[0].legend(); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** en la cartera real las tres variables tienen relaciones **casi monótonas** con la PD, y aquí la logística y el árbol de 8 hojas logran prácticamente el mismo AUC univariado (EXT2: 0,716 vs. 0,711; RCI: 0,569 vs. 0,570; edad: 0,614 en ambos). El árbol aproxima la curva con escalones sin necesitar que la forma sea lineal en el logit. Es una lección importante: **el árbol no es "mejor" por sí solo**; su ventaja aparece cuando hay formas no monótonas (sección 1.2), interacciones (sección 1.3) o variables mal escaladas y con extremos (sección 1.4).

### 1.6 Historia de los árboles de decisión

| Año | Algoritmo | Autores | Aporte |
|---|---|---|---|
| 1959 | Segmentación | Belson | Primeras particiones sucesivas de muestras para predecir una respuesta |
| 1963 | **AID** | Morgan y Sonquist (U. de Michigan) | Primer árbol de regresión automático; detecta interacciones en encuestas |
| 1972 | **THAID** | Messenger y Mandell | Extiende AID a respuestas categóricas (clasificación) |
| 1980 | **CHAID** | Kass | Particiones múltiples con pruebas χ² y corrección de Bonferroni; muy usado en marketing y segmentación de crédito |
| 1984 | **CART** | Breiman, Friedman, Olshen y Stone | Particiones binarias, Gini, priors y costos, **poda por costo-complejidad** con validación cruzada, surrogates |
| 1986-1993 | **ID3 → C4.5** | Quinlan | Ganancia de información (entropía), poda pesimista, reglas; base del aprendizaje automático |
| 1996-2001 | **Bagging, Random Forest** | Breiman | Promediar muchos árboles para reducir la varianza (sesión 2) |
| 1999-2001 | **Gradient boosting** | Friedman | Sumar árboles pequeños que corrigen errores (sesión 3) |
| 2006 | **Conditional inference trees** | Hothorn, Hornik y Zeileis | Particiones por pruebas de permutación, sin sesgo de selección de variables |
| 2014-2017 | **XGBoost, LightGBM, CatBoost** | Chen y Guestrin; Ke et al.; Prokhorenkova et al. | Boosting de árboles escalable: el estándar actual en datos tabulares (sesión 4 y Módulo 5) |
"""),

# ====================================================================== 2. IMPUREZA
("md", """
## 2. Impureza y partición óptima
### 2.1 La impureza de un nodo
Sea $p(j|t)$ la proporción de la clase $j$ en el nodo $t$. Una **función de impureza** $i(t) = \\phi(p(1|t), \\dots, p(J|t))$ es máxima cuando las clases están mezcladas por igual, cero en los nodos puros y simétrica (Breiman et al., definición 2.5).

| Impureza | Fórmula (J clases) | Dos clases, $p = p(\\text{malo}|t)$ |
|---|---|---|
| **Gini** | $1 - \\sum_j p(j|t)^2$ | $2p(1-p)$ |
| **Entropía** | $-\\sum_j p(j|t) \\log_2 p(j|t)$ | $-p\\log_2 p - (1-p)\\log_2(1-p)$ |
| Tasa de error | $1 - \\max_j p(j|t)$ | $\\min(p, 1-p)$ |

**Bondad de la partición** $s$ del nodo $t$ en $t_L$ y $t_R$:
$$\\Delta i(s, t) = i(t) - p_L\\, i(t_L) - p_R\\, i(t_R)$$
"""),
("code", """
def gini_p(p): return 2 * p * (1 - p)
def entr_p(p):
    p = np.clip(p, 1e-12, 1 - 1e-12); return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
def err_p(p): return np.minimum(p, 1 - p)
nodos = pd.DataFrame({"nodo": ["mezcla total", "cartera (8,7 % malos)", "segmento riesgoso", "segmento sano", "puro"], "malos": [500, 87, 300, 20, 0], "buenos": [500, 913, 700, 980, 1000]})
nodos["p(malo)"] = nodos.malos / (nodos.malos + nodos.buenos)
for nm, f in [("Gini", gini_p), ("Entropía", entr_p), ("Error", err_p)]: nodos[nm] = f(nodos["p(malo)"])
display(nodos.style.format({"p(malo)": "{:.1%}", "Gini": "{:.4f}", "Entropía": "{:.4f}", "Error": "{:.4f}"}).hide(axis="index"))
pgrid = np.linspace(0, 1, 201)
fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
ax[0].plot(pgrid, gini_p(pgrid), color=AZUL, lw=2.5, label="Gini: 2p(1−p)"); ax[0].plot(pgrid, entr_p(pgrid) / 2, color=ORO, lw=2.5, label="Entropía (×½)")
ax[0].plot(pgrid, err_p(pgrid), color=ROJO, lw=2.5, label="Tasa de error"); ax[0].legend(); ax[0].set_title("Funciones de impureza (dos clases)"); ax[0].set_xlabel("p(malo | t)")
# ΔI como distancia entre la curva y la cuerda (partición s2 de Breiman: padre 0,5 → hijos 2/3 (75 %) y 0 (25 %))
for a_, f, nm, c in [(ax[1], gini_p, "Gini", AZUL), (ax[2], err_p, "Tasa de error", ROJO)]:
    a_.plot(pgrid, f(pgrid), color=c, lw=2.5)
    pL, pR, wL = 2 / 3, 0.0, 0.75
    a_.plot([pR, pL], [f(pR), f(pL)], "k--", lw=1.2); a_.plot([pL, pR], [f(pL), f(pR)], "ko")
    media = wL * f(pL) + (1 - wL) * f(pR)
    a_.annotate("", xy=(0.5, media), xytext=(0.5, f(0.5)), arrowprops=dict(arrowstyle="<->", color=VERDE, lw=2.5))
    a_.text(0.52, (media + f(0.5)) / 2, f"ΔI = {f(0.5) - media:.3f}", color=VERDE, fontsize=12)
    a_.plot(0.5, f(0.5), "o", color=c, ms=9); a_.set_title(f"{nm}: ΔI = curva en el padre − cuerda de los hijos"); a_.set_xlabel("p(malo | t)")
plt.tight_layout(); plt.show()
"""),
("md", """
**Por qué importa la concavidad:** la impureza ponderada de los hijos es un punto de la **cuerda** que une $i(t_L)$ e $i(t_R)$, evaluada en la proporción del padre. Si $\\phi$ es **estrictamente cóncava** (Gini, entropía), la curva queda siempre por encima de la cuerda y $\\Delta i > 0$ para cualquier partición que cambie las proporciones. La tasa de error es **lineal por tramos**: si ambos hijos quedan del mismo lado de 0,5, la cuerda coincide con la curva y $\\Delta i = 0$, aunque la partición sea muy útil.

### 2.2 El ejemplo de Breiman et al. (sección 4.1)
"""),
("code", """
padre = np.array([400, 400]); filas = []
for nombre, (L, R) in {"s1: (300,100) | (100,300)": ([300, 100], [100, 300]), "s2: (200,400) | (200,0)": ([200, 400], [200, 0])}.items():
    L, R = np.array(L), np.array(R)
    fila = {"partición": nombre}
    for nm, f in [("Gini", gini_p), ("Entropía", entr_p), ("Error", err_p)]:
        fila[f"ΔI {nm}"] = f(0.5) - L.sum() / 800 * f(L[1] / L.sum()) - R.sum() / 800 * f(R[1] / R.sum())
    filas.append(fila)
pd.DataFrame(filas).set_index("partición").style.format("{:.4f}")
"""),
("md", """
**Lectura:** con la tasa de error, las dos particiones valen lo mismo (0,25). Gini y entropía prefieren $s_2$, que crea un nodo **puro** de 200 casos: un segmento que ya no necesita más particiones. En crédito, preferir nodos puros significa preferir segmentos con PD muy baja o muy alta.

### 2.3 Cómo se encuentra la partición óptima: un ejemplo con 12 clientes
Para una variable numérica, los cortes candidatos son los **puntos medios entre valores consecutivos ordenados**. Para cada corte se cuentan buenos y malos a cada lado y se calcula $\\Delta i$.
"""),
("code", """
toy = pd.DataFrame({"EXT2": [0.12, 0.18, 0.25, 0.31, 0.38, 0.44, 0.52, 0.58, 0.63, 0.71, 0.78, 0.85], "malo": [1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0]})
n_t, b_t = len(toy), toy.malo.sum(); i_padre = gini_p(b_t / n_t)
filas = []
for k_ in range(1, n_t):
    L_, R_ = toy.iloc[:k_], toy.iloc[k_:]; c_ = (toy.EXT2[k_ - 1] + toy.EXT2[k_]) / 2
    gL, gR = gini_p(L_.malo.mean()), gini_p(R_.malo.mean())
    filas.append({"corte": c_, "n izq.": len(L_), "malos izq.": L_.malo.sum(), "n der.": len(R_), "malos der.": R_.malo.sum(),
                  "Gini izq.": gL, "Gini der.": gR, "ΔI": i_padre - len(L_) / n_t * gL - len(R_) / n_t * gR})
tt = pd.DataFrame(filas); k_best = tt.ΔI.idxmax()
print(f"Nodo padre: {n_t} clientes, {b_t} malos → Gini = {i_padre:.4f}. Corte óptimo: EXT2 ≤ {tt.corte[k_best]:.3f} con ΔI = {tt.ΔI[k_best]:.4f}")
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.bar(tt.corte, tt.ΔI, width=0.04, color=[VERDE if i == k_best else AZUL for i in tt.index])
for _, r in toy.iterrows(): ax.plot(r.EXT2, -0.004, "o", color=ROJO if r.malo else VERDE, ms=10)
ax.set_xlabel("corte candidato en EXT2 (puntos: clientes, rojo = malo)"); ax.set_ylabel("ΔI Gini"); ax.set_title("ΔI de cada corte: se elige el máximo"); plt.show()
tt.style.format({"corte": "{:.3f}", "Gini izq.": "{:.3f}", "Gini der.": "{:.3f}", "ΔI": "{:.4f}"}).apply(lambda r: ["background-color: #d9f2e3" if r.name == k_best else "" for _ in r], axis=1).hide(axis="index")
"""),
("md", """
### 2.4 En la cartera: el perfil de $\\Delta i$ de cada variable en la raíz
El algoritmo repite este cálculo para **todas** las variables y **todos** los cortes, y elige el mejor par (variable, corte). Con los datos ordenados, los conteos a cada lado se obtienen con una suma acumulada: el costo es $O(p \\cdot n \\log n)$ por nodo.
"""),
("code", """
def perfil_dI(x, y_, f=gini_p):
    o = np.argsort(x, kind="mergesort"); xs, ys = x[o], y_[o]; n = len(y_); n1 = ys.sum()
    nL = np.arange(1, n); n1L = np.cumsum(ys)[:-1]; ok = xs[1:] != xs[:-1]
    dI = f(n1 / n) - nL / n * f(n1L / nL) - (n - nL) / n * f((n1 - n1L) / (n - nL))
    return ((xs[1:] + xs[:-1]) / 2)[ok], dI[ok]
fig, ax = plt.subplots(1, 4, figsize=(18, 3.9))
mejores = []
for a_, v in zip(ax, ["EXT2", "EXT3", "EDAD", "RCI"]):
    c_, d_ = perfil_dI(dev[v].values, y); k_ = np.argmax(d_); mejores.append((v, c_[k_], d_[k_]))
    a_.plot(c_, d_, color=AZUL, lw=1.5); a_.axvline(c_[k_], color=ROJO, ls="--"); a_.set_title(f"{v}: máx. ΔI = {d_[k_]:.5f} en {c_[k_]:.3f}", fontsize=10); a_.set_xlabel("corte")
    if v == "RCI": a_.set_xlim(0, 2)
ax[0].set_ylabel("ΔI Gini en la raíz"); plt.tight_layout(); plt.show()
pd.DataFrame(mejores, columns=["variable", "mejor corte", "ΔI"]).sort_values("ΔI", ascending=False).style.format({"mejor corte": "{:.3f}", "ΔI": "{:.5f}"}).hide(axis="index")
"""),
("md", """
**Lectura:** EXT2 gana la raíz por un amplio margen; su ΔI máximo es varias veces el de las demás. Los perfiles muestran que el ΔI es una función suave del corte: cerca del óptimo hay una meseta, por lo que pequeñas variaciones en los datos pueden mover el corte (una fuente de la inestabilidad de los árboles).

### 2.5 CART desde cero
Implementamos la búsqueda exhaustiva con cualquier función de impureza y la verificamos contra scikit-learn.
"""),
("code", """
def mejor_corte(X, y, min_hoja=1, f=gini_p):
    n, n1 = len(y), y.sum(); i_t = f(n1 / n)
    mejor = (0.0, None, None)                        # (ΔI, variable, umbral)
    for j in range(X.shape[1]):
        o = np.argsort(X[:, j], kind="mergesort"); xs, ys = X[o, j], y[o]
        nL = np.arange(1, n); n1L = np.cumsum(ys)[:-1]
        valido = (xs[1:] != xs[:-1]) & (nL >= min_hoja) & (n - nL >= min_hoja)
        if not valido.any(): continue
        dI = i_t - nL / n * f(n1L / nL) - (n - nL) / n * f((n1 - n1L) / (n - nL))
        dI = np.where(valido, dI, -1); k = int(np.argmax(dI))
        if dI[k] > mejor[0] + 1e-12: mejor = (dI[k], j, (xs[k] + xs[k + 1]) / 2)
    return mejor

def crecer(X, y, prof=0, max_prof=3, min_hoja=200, f=gini_p):
    nodo = {"n": len(y), "p": y.mean()}
    if prof < max_prof and len(y) >= 2 * min_hoja:
        dI, j, c = mejor_corte(X, y, min_hoja, f)
        if j is not None and dI > 0:
            izq = X[:, j] <= c
            nodo.update(var=j, corte=c, dI=dI, L=crecer(X[izq], y[izq], prof + 1, max_prof, min_hoja, f), R=crecer(X[~izq], y[~izq], prof + 1, max_prof, min_hoja, f))
    return nodo

def predecir(nodo, x):
    while "var" in nodo: nodo = nodo["L"] if x[nodo["var"]] <= nodo["corte"] else nodo["R"]
    return nodo["p"]

def imprimir(nodo, prof=0):
    pad = "|   " * prof
    if "var" in nodo:
        print(f"{pad}{FEATS[nodo['var']]} <= {nodo['corte']:.4f}   (n={nodo['n']}, p={nodo['p']:.3f}, ΔI={nodo['dI']:.5f})")
        imprimir(nodo["L"], prof + 1); imprimir(nodo["R"], prof + 1)
    else: print(f"{pad}hoja: n={nodo['n']}, PD={nodo['p']:.3%}")

def contar_hojas(nodo): return 1 if "var" not in nodo else contar_hojas(nodo["L"]) + contar_hojas(nodo["R"])

t0 = time.time(); arbol = crecer(X, y, max_prof=3, min_hoja=200)
print(f"Árbol propio (Gini) en {time.time() - t0:.1f} s\\n"); imprimir(arbol)
sk = DecisionTreeClassifier(criterion="gini", max_depth=3, min_samples_leaf=200, random_state=0).fit(X, y)
p_own = np.array([predecir(arbol, x) for x in Xo]); p_sk = sk.predict_proba(Xo)[:, 1]
print(f"\\nMáxima diferencia de PD entre nuestro CART y scikit-learn: {np.abs(p_own - p_sk).max():.2e}")
print(f"AUC fuera de tiempo: propio {roc_auc_score(yo, p_own):.4f} | scikit-learn {roc_auc_score(yo, p_sk):.4f}")
"""),
("code", """
# El mismo algoritmo con entropía y con tasa de error
filas = []
for nm, f in [("Gini", gini_p), ("Entropía", entr_p), ("Tasa de error", err_p)]:
    a_ = crecer(X, y, max_prof=3, min_hoja=200, f=f)
    raiz = f"{FEATS[a_['var']]} <= {a_['corte']:.3f}" if "var" in a_ else "no particiona"
    pp = np.array([predecir(a_, x) for x in Xo])
    filas.append({"criterio": nm, "partición de la raíz": raiz, "hojas": contar_hojas(a_), "AUC 2025": roc_auc_score(yo, pp) if contar_hojas(a_) > 1 else 0.5})
_, d_err = perfil_dI(dev.EXT2.values, y, err_p)
print(f"Con tasa de error, cortes de EXT2 con ΔI > 0 en la raíz: {(d_err > 1e-12).sum()} de {len(d_err)}")
pd.DataFrame(filas).set_index("criterio").style.format({"AUC 2025": "{:.4f}"})
"""),
("md", """
**Lectura:**
- Nuestro algoritmo reproduce exactamente a scikit-learn: mismas particiones y mismas PD.
- Gini y entropía eligen la misma raíz (EXT2) y difieren en particiones más profundas; aquí la entropía da un AUC algo mayor (0,722 vs. 0,707), pero no es una regla general: la elección importa menos que la poda.
- Con la **tasa de error el árbol casi no crece**: con 8,7 % de malos, solo 247 de los 43 491 cortes de EXT2 tienen ΔI > 0 (los que aíslan un grupo minúsculo con mayoría de malos). El árbol hace una partición y se detiene, con AUC 0,51. Es la demostración en datos reales de por qué CART usa una impureza estrictamente cóncava.

## 3. Priors, costos de mala clasificación y variables categóricas
### 3.1 La matriz de costos
En crédito los errores no cuestan lo mismo (supuestos del Módulo 1, por unidad de monto):

| | Se aprueba | Se rechaza |
|---|---|---|
| **Cliente bueno** | ganancia 8,25 % | costo de oportunidad $C(\\text{rechazo}|\\text{bueno})$ = 8,25 % |
| **Cliente malo** | pérdida $C(\\text{aprobar}|\\text{malo})$ = 60 % | 0 |

La regla de asignación de **mínimo costo esperado** clasifica una hoja como "rechazo" si $p(\\text{malo}|t) \\cdot 0{,}60 > (1-p) \\cdot 0{,}0825$, es decir, si $p > 0{,}0825/(0{,}0825+0{,}60) = 12{,}1\\%$, no si $p > 50\\%$.

### 3.2 Costos como priors alterados (sección 4.4)
Con dos clases, los costos equivalen a **alterar los priors**: $\\pi'(j) = C(j)\\,\\pi(j) / \\sum_k C(k)\\,\\pi(k)$. En scikit-learn se implementa con `class_weight`, que repondera los casos tanto en la impureza (y por lo tanto en las particiones) como en la asignación de las hojas.
"""),
("code", """
MARGEN, PERDIDA = 0.0825, 0.60
pi = np.array([1 - y.mean(), y.mean()])
monto_o = oot.AMT_CREDIT.values
def costo_politica(rech):
    return ((yo == 1) & ~rech) @ monto_o * PERDIDA / 1e6, ((yo == 0) & rech) @ monto_o * MARGEN / 1e6
filas, arboles_w = [], {}
for w in [1, 2, 4, PERDIDA / MARGEN, 12, 20]:
    m_ = DecisionTreeClassifier(max_depth=4, min_samples_leaf=200, class_weight={0: 1, 1: w}, random_state=0).fit(X, y); arboles_w[w] = m_
    rech = m_.predict(Xo) == 1; c_malo, c_bueno = costo_politica(rech)
    pi_alt = np.array([1, w]) * pi / (np.array([1, w]) * pi).sum()
    filas.append({"peso de un malo": w, "prior alterado de malos": pi_alt[1], "raíz": f"{FEATS[m_.tree_.feature[0]]} ≤ {m_.tree_.threshold[0]:.3f}", "hojas 'rechazo'": f"{len(np.unique(m_.apply(X)[m_.predict(X) == 1]))} de {m_.get_n_leaves()}",
                  "rechazo 2025": rech.mean(), "% malos capturados": yo[rech].sum() / yo.sum(), "tasa malos aprobados": yo[~rech].mean(),
                  "costo malos aprobados (S/ MM)": c_malo, "costo buenos rechazados (S/ MM)": c_bueno, "costo total (S/ MM)": c_malo + c_bueno, "AUC 2025": roc_auc_score(yo, m_.predict_proba(Xo)[:, 1])})
tw = pd.DataFrame(filas).set_index("peso de un malo")
display(tw.style.format({"prior alterado de malos": "{:.1%}", "rechazo 2025": "{:.1%}", "% malos capturados": "{:.1%}", "tasa malos aprobados": "{:.2%}", "costo malos aprobados (S/ MM)": "{:.2f}",
                         "costo buenos rechazados (S/ MM)": "{:.2f}", "costo total (S/ MM)": "{:.2f}", "AUC 2025": "{:.4f}"}))
# Equivalencia: árbol sin pesos + umbral de costo 12,1 % en la PD de la hoja
m1 = arboles_w[1]; rech_umbral = m1.predict_proba(Xo)[:, 1] > MARGEN / (MARGEN + PERDIDA); c1, c2 = costo_politica(rech_umbral)
print(f"Árbol sin pesos + umbral de costo 12,1 %: rechazo {rech_umbral.mean():.1%} | costo total S/ {c1 + c2:.2f} MM")
fig, ax = plt.subplots(1, 2, figsize=(15, 4.4)); ws = tw.index.values
ax[0].plot(ws, tw["costo malos aprobados (S/ MM)"], "o-", color=ROJO, lw=2, label="malos aprobados"); ax[0].plot(ws, tw["costo buenos rechazados (S/ MM)"], "s-", color=ORO, lw=2, label="buenos rechazados")
ax[0].plot(ws, tw["costo total (S/ MM)"], "D-", color=AZUL, lw=2.5, label="total"); ax[0].axvline(PERDIDA / MARGEN, color=GRIS, ls="--", label="peso = L/m = 7,3")
ax[0].set_xscale("log"); ax[0].set_xlabel("peso de un malo (class_weight)"); ax[0].set_ylabel("costo 2025 (S/ MM)"); ax[0].legend(); ax[0].set_title("Costo de mala clasificación según el peso")
ax[1].plot(ws, tw["rechazo 2025"] * 100, "o-", color=AZUL, lw=2, label="% rechazado"); ax[1].plot(ws, tw["% malos capturados"] * 100, "s-", color=ROJO, lw=2, label="% de malos capturados")
ax[1].set_xscale("log"); ax[1].set_xlabel("peso de un malo"); ax[1].legend(); ax[1].set_title("Rechazo y captura de malos según el peso"); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:**
- Sin pesos (regla de mayoría), el árbol casi no rechaza: ninguna hoja tiene más de 50 % de malos salvo la peor. El costo total es alto porque aprueba casi todos los malos.
- Con el peso **L/m = 7,3** (el cociente de costos del negocio) el prior de malos sube a ~41 % y el árbol rechaza a las hojas cuya PD supera ~12 %: el costo total cae de S/ 19,0 MM a S/ 16,7 MM. En 2025 el mínimo está en un peso algo menor (4), porque fue un año más benigno que el de desarrollo.
- Pesos mucho mayores rechazan demasiados buenos: el costo vuelve a subir. El peso correcto sale de la economía, no de "balancear" las clases.
- Aplicar el umbral 12,1 % a la PD de un árbol sin pesos da un resultado similar: los costos cambian sobre todo la **regla de asignación**; con pesos también pueden cambiar las **particiones** (la raíz y los cortes se adaptan a separar mejor la zona de alto riesgo).

### 3.3 El atajo para variables categóricas (teorema 4.5)
Con $L$ categorías hay $2^{L-1}-1$ particiones posibles. Con dos clases basta **ordenar las categorías por $p(\\text{malo}|x = b_\\ell)$** y evaluar los $L-1$ cortes en ese orden.
"""),
("code", """
from itertools import combinations
def gini_counts(n1, n): return gini_p(n1 / np.maximum(n, 1))
occ = dev.OCCUPATION_TYPE.fillna("Sin dato").values
cats = pd.Series(y).groupby(occ).mean().sort_values()
def dI_subset(S):
    izq = np.isin(occ, list(S)); n, nL = len(y), izq.sum()
    return gini_counts(y.sum(), n) - nL / n * gini_counts(y[izq].sum(), nL) - (n - nL) / n * gini_counts(y[~izq].sum(), n - nL)
t0 = time.time(); todas = list(cats.index[1:])
mejor_bruto = max((dI_subset((cats.index[0],) + S), (cats.index[0],) + S) for r in range(0, len(todas)) for S in combinations(todas, r))
t_bruto = time.time() - t0
t0 = time.time(); mejor_orden = max((dI_subset(tuple(cats.index[:k])), tuple(cats.index[:k])) for k in range(1, len(cats)))
print(f"{len(cats)} categorías: {2 ** (len(cats) - 1) - 1:,} particiones por fuerza bruta ({t_bruto:.1f} s) vs. {len(cats) - 1} por el orden ({time.time() - t0:.3f} s)")
print(f"ΔI fuerza bruta = {mejor_bruto[0]:.6f} | ΔI por el orden = {mejor_orden[0]:.6f}")
print("Mismo subconjunto:", set(mejor_bruto[1]) == set(mejor_orden[1]) or set(mejor_bruto[1]) == set(cats.index) - set(mejor_orden[1]))
"""),

# ====================================================================== 4. PODA
("md", """
## 4. Sobreajuste y poda por costo-complejidad
### 4.1 Un árbol sin límites memoriza los datos
"""),
("code", """
filas = []
for hojas_max in [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, None]:
    m_ = DecisionTreeClassifier(max_leaf_nodes=hojas_max, random_state=0).fit(X, y)
    pd_, po_ = m_.predict_proba(X)[:, 1], m_.predict_proba(Xo)[:, 1]
    filas.append({"hojas": m_.get_n_leaves(), "profundidad": m_.get_depth(), "AUC desarrollo": roc_auc_score(y, pd_), "AUC 2025": roc_auc_score(yo, po_),
                  "log-loss 2025": log_loss(yo, np.clip(po_, 1e-4, 1 - 1e-4)), "hojas con 1 cliente": int((np.bincount(m_.apply(X)) == 1).sum())})
ov = pd.DataFrame(filas)
display(ov.style.format({"AUC desarrollo": "{:.4f}", "AUC 2025": "{:.4f}", "log-loss 2025": "{:.4f}"}).hide(axis="index"))
fig, ax = plt.subplots(1, 2, figsize=(15, 4.4))
ax[0].plot(ov.hojas, ov["AUC desarrollo"], "o-", color=AZUL, lw=2.5, label="desarrollo"); ax[0].plot(ov.hojas, ov["AUC 2025"], "s-", color=ROJO, lw=2.5, label="fuera de tiempo 2025")
ax[0].set_xscale("log"); ax[0].set_xlabel("número de hojas (log)"); ax[0].set_ylabel("AUC"); ax[0].legend(); ax[0].set_title("Más hojas: mejor en desarrollo, peor fuera de tiempo")
ax[1].plot(ov.hojas, ov["log-loss 2025"], "s-", color=ROJO, lw=2.5); ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("número de hojas (log)"); ax[1].set_ylabel("log-loss 2025 (log)")
ax[1].set_title("Las hojas puras dan PD de 0 % o 100 %: el log-loss explota"); plt.tight_layout(); plt.show()
"""),
("code", """
fig, ax = plt.subplots(1, 2, figsize=(18, 6.5))
plot_tree(DecisionTreeClassifier(max_depth=7, random_state=0).fit(X, y), ax=ax[0], filled=True, impurity=False, label="none", node_ids=False, proportion=True, fontsize=1)
ax[0].set_title("Árbol de profundidad 7: 128 hojas posibles, reglas ilegibles")
plot_tree(DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, random_state=0).fit(X, y), feature_names=FEATS, ax=ax[1], filled=True, impurity=False, proportion=True, fontsize=7, precision=3)
ax[1].set_title("Árbol de 8 hojas: reglas legibles"); plt.tight_layout(); plt.show()
"""),
("md", """
### 4.2 Por qué no basta una regla de parada: el efecto horizonte
Una idea simple sería detener el crecimiento cuando ninguna partición reduzca "suficiente" la impureza. Breiman et al. muestran que eso falla: una partición poco útil puede habilitar particiones muy útiles debajo. El ejemplo clásico es una interacción tipo **XOR**.
"""),
("code", """
rng = np.random.default_rng(5); n_x = 20000
x1, x2 = rng.uniform(0, 1, n_x), rng.uniform(0, 1, n_x)
p_x = np.where((x1 > 0.5) ^ (x2 > 0.5), 0.20, 0.03); y_x = (rng.random(n_x) < p_x).astype(int); XX = np.column_stack([x1, x2])
d_raiz = mejor_corte(XX, y_x, min_hoja=200)
a_xor = crecer(XX, y_x, max_prof=4, min_hoja=200)
def dI_total(nodo, N):
    return 0 if "var" not in nodo else nodo["dI"] * nodo["n"] / N + dI_total(nodo["L"], N) + dI_total(nodo["R"], N)
d_hijos = [dI_total(a_xor["L"], n_x) + dI_total(a_xor["R"], n_x)]
p_xor = np.array([predecir(a_xor, x) for x in XX])
print(f"Mejor ΔI en la raíz: {d_raiz[0]:.6f} (x{d_raiz[1] + 1} ≤ {d_raiz[2]:.3f}, un corte inútil en el borde) | ΔI ponderado de los niveles 2 a 4: {sum(d_hijos):.6f} ({sum(d_hijos) / max(d_raiz[0], 1e-12):.0f} veces más)")
print(f"AUC: parar en la raíz (umbral mínimo de ΔI = 0,0005) → 0,500 | crecer 4 niveles ({contar_hojas(a_xor)} hojas) → {roc_auc_score(y_x, p_xor):.3f} | PD verdadera → {roc_auc_score(y_x, p_x):.3f}")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
mm = rng.choice(n_x, 3000, replace=False); ax[0].scatter(x1[mm], x2[mm], c=np.where(y_x[mm] == 1, ROJO, "#BBBBBB"), s=np.where(y_x[mm] == 1, 12, 3))
ax[0].axvline(0.5, color="k", lw=1); ax[0].axhline(0.5, color="k", lw=1); ax[0].set_title("XOR: 20 % de malos en los cuadrantes opuestos, 3 % en el resto"); ax[0].set_xlabel("x₁"); ax[0].set_ylabel("x₂")
ax[1].bar(["mejor partición\\nen la raíz", "particiones de los\\nniveles 2 a 4"], [d_raiz[0], sum(d_hijos)], color=[GRIS, VERDE]); ax[1].set_title("ΔI: la primera partición casi no ayuda; las siguientes sí"); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** en la raíz ninguna partición reduce la impureza (cada variable sola no informa): la "mejor" es un corte inútil cerca del borde, y una regla de parada habría detenido el árbol con AUC 0,5. Si se deja crecer, las particiones siguientes separan los cuadrantes y el árbol alcanza el AUC de la PD verdadera. Por eso CART **crece de más y poda hacia atrás**: la poda elimina lo que sobra, pero una parada prematura no se puede deshacer.

### 4.3 Costo-complejidad y el eslabón más débil (capítulo 3)
Para $\\alpha \\ge 0$: $R_\\alpha(T) = R(T) + \\alpha\\,|\\tilde{T}|$, con $R(T)$ el costo del árbol (en scikit-learn, la impureza ponderada de las hojas) y $|\\tilde{T}|$ el número de hojas. Para cada nodo interno $t$ con rama $T_t$:
$$g(t) = \\frac{R(t) - R(T_t)}{|\\tilde{T}_t| - 1}$$
es el $\\alpha$ a partir del cual conviene colapsar la rama. Se poda el nodo de menor $g(t)$ (**weakest link**) y se repite: se obtiene una secuencia anidada $T_1 \\supset T_2 \\supset \\dots \\supset \\{t_1\\}$.

**Ejemplo a mano con un árbol de 6 hojas:**
"""),
("code", """
chico = DecisionTreeClassifier(max_leaf_nodes=6, random_state=0).fit(X, y); trc = chico.tree_; Nc = trc.weighted_n_node_samples[0]
Rn = trc.impurity * trc.weighted_n_node_samples / Nc
def rama(t):
    if trc.children_left[t] == -1: return 1, Rn[t]
    a, b = rama(trc.children_left[t]), rama(trc.children_right[t]); return a[0] + b[0], a[1] + b[1]
filas = []
for t in range(trc.node_count):
    if trc.children_left[t] == -1: continue
    nh, RT = rama(t)
    filas.append({"nodo": t, "pregunta": f"{FEATS[trc.feature[t]]} ≤ {trc.threshold[t]:.3f}", "n": int(trc.n_node_samples[t]), "R(t) si fuera hoja": Rn[t], "R(T_t) de la rama": RT, "hojas de la rama": nh, "g(t)": (Rn[t] - RT) / (nh - 1)})
wl = pd.DataFrame(filas).sort_values("g(t)")
display(wl.style.format({"R(t) si fuera hoja": "{:.5f}", "R(T_t) de la rama": "{:.5f}", "g(t)": "{:.2e}"}).hide(axis="index"))
pth = chico.cost_complexity_pruning_path(X, y)
print("Secuencia de scikit-learn (α, impureza total):", [(f"{a:.2e}", f"{i:.5f}") for a, i in zip(pth.ccp_alphas, pth.impurities)])
print(f"El primer eslabón más débil es el nodo {wl.nodo.iloc[0]} con g = {wl['g(t)'].iloc[0]:.2e} = α₁ de scikit-learn")
"""),
("code", """
grande = DecisionTreeClassifier(min_samples_leaf=50, random_state=0).fit(X, y)
path = grande.cost_complexity_pruning_path(X, y); alphas, imps = path.ccp_alphas, path.impurities
tr = grande.tree_; n = tr.weighted_n_node_samples; N = n[0]; R_nodo = tr.impurity * n / N
def hojas_y_R(t):
    if tr.children_left[t] == -1: return 1, R_nodo[t]
    a, b = hojas_y_R(tr.children_left[t]), hojas_y_R(tr.children_right[t]); return a[0] + b[0], a[1] + b[1]
g = [(R_nodo[t] - hojas_y_R(t)[1]) / (hojas_y_R(t)[0] - 1) for t in range(tr.node_count) if tr.children_left[t] != -1]
print(f"Árbol grande: {grande.get_n_leaves()} hojas. Primer weakest link a mano: g = {min(g):.3e} | scikit-learn α₁ = {alphas[1]:.3e}")
hojas_alpha = [DecisionTreeClassifier(min_samples_leaf=50, ccp_alpha=a, random_state=0).fit(X, y).get_n_leaves() for a in alphas[::max(1, len(alphas) // 60)]]
fig, ax = plt.subplots(1, 2, figsize=(15, 4.2))
ax[0].plot(alphas[::max(1, len(alphas) // 60)], hojas_alpha, "o-", color=AZUL, ms=3); ax[0].set_xscale("symlog", linthresh=1e-6); ax[0].set_yscale("log")
ax[0].set_xlabel("α"); ax[0].set_ylabel("hojas del subárbol óptimo"); ax[0].set_title("Secuencia de poda: α ↑ → árbol más pequeño")
ax[1].plot(alphas, imps, color=ROJO, lw=2); ax[1].set_xscale("symlog", linthresh=1e-6); ax[1].set_xlabel("α"); ax[1].set_ylabel("impureza total de las hojas R(T)"); ax[1].set_title("R(T) sube a medida que se poda")
plt.tight_layout(); plt.show()
"""),
("md", """
### 4.4 Validación cruzada y regla de 1-SE
El $\\alpha$ final se elige por **validación cruzada** con la **regla de 1-SE** (Breiman et al., sección 3.4.3): el árbol más simple cuyo error está a menos de un error estándar del mínimo.
"""),
("code", """
cv = StratifiedKFold(5, shuffle=True, random_state=0)
sub_alphas = alphas[::max(1, len(alphas) // 40)]; res = []
for a in sub_alphas:
    s = cross_val_score(DecisionTreeClassifier(min_samples_leaf=50, ccp_alpha=a, random_state=0), X, y, cv=cv, scoring="neg_log_loss")
    res.append((a, -s.mean(), s.std() / np.sqrt(len(s)), DecisionTreeClassifier(min_samples_leaf=50, ccp_alpha=a, random_state=0).fit(X, y).get_n_leaves()))
r = pd.DataFrame(res, columns=["alpha", "logloss_cv", "se", "hojas"])
i_min = r.logloss_cv.idxmin(); umbral = r.logloss_cv[i_min] + r.se[i_min]; a_1se = r[r.logloss_cv <= umbral].alpha.max()
fig, ax = plt.subplots(figsize=(10, 4))
ax.errorbar(r.hojas, r.logloss_cv, yerr=r.se, fmt="o-", color=AZUL, capsize=3); ax.set_xscale("log")
ax.axhline(umbral, color=ORO, ls="--", label="mínimo + 1 SE"); ax.set_xlabel("número de hojas (escala log)"); ax.set_ylabel("log-loss CV"); ax.legend(); ax.set_title("Poda por costo-complejidad: error CV vs. tamaño del árbol"); plt.show()
podado = DecisionTreeClassifier(min_samples_leaf=50, ccp_alpha=a_1se, random_state=0).fit(X, y)
print(f"α mínimo CV → {r.hojas[i_min]} hojas | regla 1-SE → α = {a_1se:.2e}, {podado.get_n_leaves()} hojas | AUC dev = {roc_auc_score(y, podado.predict_proba(X)[:, 1]):.4f} | AUC 2025 = {roc_auc_score(yo, podado.predict_proba(Xo)[:, 1]):.4f}")
print(f"Árbol grande sin podar ({grande.get_n_leaves()} hojas): AUC dev = {roc_auc_score(y, grande.predict_proba(X)[:, 1]):.4f} | AUC 2025 = {roc_auc_score(yo, grande.predict_proba(Xo)[:, 1]):.4f}")
"""),
("code", """
# Las hojas del árbol podado son segmentos de riesgo: ¿son estables fuera de tiempo?
h_d, h_o = podado.apply(X), podado.apply(Xo)
seg = pd.DataFrame({"hoja": h_d, "y": y}).groupby("hoja").agg(n_dev=("y", "size"), PD_dev=("y", "mean")).join(pd.DataFrame({"hoja": h_o, "y": yo}).groupby("hoja").agg(n_2025=("y", "size"), tasa_2025=("y", "mean")))
seg = seg.sort_values("PD_dev")
print(f"Correlación de rangos entre la PD de desarrollo y la tasa 2025 por hoja: {seg.PD_dev.corr(seg.tasa_2025, method='spearman'):.3f}")
fig, ax = plt.subplots(figsize=(11, 4)); xx = np.arange(len(seg))
ax.bar(xx - .2, seg.PD_dev * 100, .4, color=AZUL, label="PD desarrollo"); ax.bar(xx + .2, seg.tasa_2025 * 100, .4, color=ORO, label="tasa observada 2025")
ax.set_xticks(xx); ax.set_xticklabels([f"H{i + 1}" for i in xx]); ax.set_ylabel("%"); ax.legend(); ax.set_title(f"Las {len(seg)} hojas del árbol podado, ordenadas por PD de desarrollo"); plt.show()
"""),
("md", """
**Lectura:** el árbol grande (597 hojas) tiene un AUC de desarrollo de 0,833 pero cae a 0,686 fuera de tiempo; el árbol podado con la regla 1-SE (21 hojas) tiene 0,732 en desarrollo y 0,732 en 2025: no pierde nada fuera de tiempo. Sus hojas conservan en general el **orden** de riesgo en 2025 (correlación de rangos 0,83), con un nivel más bajo, como todo modelo en un año benigno. Pero las hojas más pequeñas y riesgosas (H18-H21) son inestables: su tasa 2025 puede ser la mitad o un tercio de la de desarrollo. Es un recordatorio de que **las hojas pequeñas tienen PD poco confiables** (`min_samples_leaf` y la poda existen por eso).

## 5. Surrogate splits y valores faltantes
### 5.1 El problema
Al **aplicar** el árbol a un cliente nuevo, ¿qué pasa si le falta la variable de la pregunta? Opciones:

| Estrategia | Idea | Limitación |
|---|---|---|
| Descartar | No calificar al cliente | Inaceptable en originación |
| Imputar (mediana) | Reemplazar el faltante por un valor fijo | Ignora la información de las otras variables; sesga hacia un lado |
| Dirección mayoritaria | Mandar el caso al hijo con más clientes | Igual para todos los clientes |
| **Surrogates (CART)** | Usar otra variable que **imita** la partición | Ayuda solo si existe una variable parecida |
| Dirección aprendida | Aprender en el entrenamiento a qué lado van los faltantes (XGBoost, scikit-learn ≥ 1.3) | Requiere faltantes en el entrenamiento |

### 5.2 Definición (sección 5.3)
Para la partición principal $s^*$ del nodo $t$, un **surrogate** es la partición $\\tilde s_m$ de otra variable $x_m$ que maximiza la probabilidad de mandar los casos **al mismo lado** que $s^*$:
$$p(s^*, \\tilde s_m) = P(\\text{ambas mandan el caso a la izquierda}) + P(\\text{ambas a la derecha})$$
Solo sirve si supera a la **regla de mayoría** (mandar todo al hijo más grande). La **medida predictiva de asociación** lo normaliza:
$$\\lambda(s^* | \\tilde s_m) = \\frac{\\min(p_L, p_R) - (1 - p(s^*, \\tilde s_m))}{\\min(p_L, p_R)}$$
$\\lambda = 1$: el surrogate imita perfectamente; $\\lambda \\le 0$: no es mejor que la regla de mayoría y se descarta.
"""),
("code", """
POOL = FEATS + ["LTI", "AMT_ANNUITY", "AMT_INCOME_TOTAL", "AMT_CREDIT", "CNT_CHILDREN"]
def surrogates(D, izq, excluir, pool=POOL, nq=60):
    pL = izq.mean(); m_ = min(pL, 1 - pL); out = []
    for v in pool:
        if v == excluir: continue
        xv = D[v].values; mejor = (0, None, None)
        for c in np.unique(np.quantile(xv, np.linspace(0.01, 0.99, nq))):
            a1 = ((xv <= c) == izq).mean()
            for acuerdo, lado in [(a1, "≤"), (1 - a1, ">")]:
                if acuerdo > mejor[0]: mejor = (acuerdo, c, lado)
        lam = (m_ - (1 - mejor[0])) / m_
        out.append({"surrogate": v, "regla": f"{v} {mejor[2]} {mejor[1]:.4g} → izquierda", "corte": mejor[1], "lado": mejor[2], "% de acuerdo": mejor[0], "λ": lam})
    return pd.DataFrame(out).sort_values("% de acuerdo", ascending=False).reset_index(drop=True), max(pL, 1 - pL)
izq_ext2 = dev.EXT2.values <= podado.tree_.threshold[0]
sur_ext2, mayor_ext2 = surrogates(dev, izq_ext2, "EXT2")
print(f"Partición principal: EXT2 <= {podado.tree_.threshold[0]:.4f}. Regla de mayoría: {mayor_ext2:.1%} de acuerdo")
display(sur_ext2.head(6)[["regla", "% de acuerdo", "λ"]].style.format({"% de acuerdo": "{:.1%}", "λ": "{:+.3f}"}).hide(axis="index"))
corte_rci = 0.30
izq_rci = dev.RCI.values <= corte_rci
sur_rci, mayor_rci = surrogates(dev, izq_rci, "RCI")
print(f"Partición principal: RCI <= {corte_rci}. Regla de mayoría: {mayor_rci:.1%} de acuerdo")
sur_rci.head(6)[["regla", "% de acuerdo", "λ"]].style.format({"% de acuerdo": "{:.1%}", "λ": "{:+.3f}"}).hide(axis="index")
"""),
("code", """
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
mm = dev.sample(4000, random_state=2)
for a_, (xv, yv, cx, s_tab, titulo) in zip(ax, [("EXT2", "EXT3", podado.tree_.threshold[0], sur_ext2, "Surrogate débil: EXT3 para EXT2"), ("RCI", "AMT_ANNUITY", corte_rci, sur_rci, "Surrogate fuerte: cuota para la RCI")]):
    fila = s_tab[s_tab.surrogate == yv].iloc[0]
    prin = mm[xv].values <= cx; sust = (mm[yv].values <= fila.corte) if fila.lado == "≤" else (mm[yv].values > fila.corte)
    a_.scatter(mm[xv][prin == sust], mm[yv][prin == sust], s=4, color=VERDE, alpha=.5, label="ambas mandan al mismo lado")
    a_.scatter(mm[xv][prin != sust], mm[yv][prin != sust], s=6, color=ROJO, alpha=.7, label="desacuerdo")
    a_.axvline(cx, color=AZUL, lw=2, label=f"principal: {xv} ≤ {cx:.3g}"); a_.axhline(fila.corte, color=ORO, lw=2, ls="--", label=f"surrogate: {yv} {fila.lado} {fila.corte:.3g}")
    a_.set_xlabel(xv); a_.set_ylabel(yv); a_.set_title(f"{titulo}: acuerdo {fila['% de acuerdo']:.1%}, λ = {fila['λ']:+.2f}"); a_.legend(fontsize=8)
    if xv == "RCI": a_.set_xlim(0, 1.2); a_.set_ylim(0, 6000)
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** para la raíz (EXT2) ningún surrogate es bueno: el mejor apenas supera a la regla de mayoría (λ cercano a 0). EXT2 es un score externo **insustituible**. En cambio, la partición de la RCI tiene un surrogate fuerte (la cuota, que es el numerador de la RCI): cuando falta la RCI, la cuota manda a casi todos los clientes al lado correcto.

### 5.3 Surrogates en todo el árbol: experimento con faltantes
Calculamos surrogates para **cada nodo** del árbol podado (con los clientes que llegan a ese nodo) y comparamos cuatro estrategias cuando falta EXT2 o la RCI en una fracción de los clientes de 2025.
"""),
("code", """
tp = podado.tree_; nodo_dev = podado.decision_path(X)
SUR = {}
for t in range(tp.node_count):
    if tp.children_left[t] == -1: continue
    filas_t = nodo_dev[:, t].toarray().ravel().astype(bool); D_t = dev[filas_t]
    izq_t = X[filas_t, tp.feature[t]] <= tp.threshold[t]
    s_t, may_t = surrogates(D_t, izq_t, FEATS[tp.feature[t]], nq=40)
    s_ok = s_t[s_t["% de acuerdo"] > may_t].head(3)
    SUR[t] = ([(POOL.index(r.surrogate), r.corte, r.lado) for r in s_ok.itertuples()], izq_t.mean() >= 0.5, s_ok)
print(f"Surrogates calculados para {len(SUR)} nodos internos. Ejemplos:")
for t in list(SUR)[:4]: print(f"  nodo {t} ({FEATS[tp.feature[t]]} <= {tp.threshold[t]:.3f}):", [f"{r.regla} ({r._5:.1%})" for r in SUR[t][2].itertuples()] or "ninguno supera a la mayoría")
def pred_faltantes(D, estrategia):
    Xd = D[FEATS].values; Dpool = D[POOL].values; p = np.empty(len(D))
    for i in range(len(D)):
        t = 0
        while tp.children_left[t] != -1:
            v = Xd[i, tp.feature[t]]
            if not np.isnan(v): izq = v <= tp.threshold[t]
            else:
                izq = SUR[t][1]                                   # dirección mayoritaria por defecto
                if estrategia == "surrogate":
                    for jv, c_, lado in SUR[t][0]:
                        w = Dpool[i, jv]
                        if not np.isnan(w): izq = (w <= c_) if lado == "≤" else (w > c_); break
            t = tp.children_left[t] if izq else tp.children_right[t]
        p[i] = tp.value[t][0, 1] / tp.value[t][0].sum()
    return p
filas = []
med = dev[FEATS].median()
for var in ["EXT2", "RCI"]:
    for frac in [0.0, 0.2, 0.5, 1.0]:
        rng = np.random.default_rng(int(frac * 100)); O = oot.copy(); msk = rng.random(len(O)) < frac; O.loc[msk, var] = np.nan
        f_ = {"variable faltante": var, "% faltante en 2025": frac}
        f_["imputar mediana"] = roc_auc_score(yo, podado.predict_proba(O[FEATS].fillna(med).values)[:, 1])
        f_["dirección mayoritaria"] = roc_auc_score(yo, pred_faltantes(O, "mayoria"))
        f_["surrogates (CART)"] = roc_auc_score(yo, pred_faltantes(O, "surrogate"))
        # dirección aprendida: entrenar con faltantes en desarrollo (scikit-learn >= 1.3)
        Dm = dev[FEATS].copy(); Dm.loc[np.random.default_rng(7).random(len(Dm)) < max(frac, 0.2), var] = np.nan
        nat = DecisionTreeClassifier(min_samples_leaf=50, ccp_alpha=a_1se, random_state=0).fit(Dm.values, y)
        f_["dirección aprendida (sklearn)"] = roc_auc_score(yo, nat.predict_proba(O[FEATS].values)[:, 1])
        filas.append(f_)
mis = pd.DataFrame(filas)
display(mis.style.format({"% faltante en 2025": "{:.0%}", "imputar mediana": "{:.4f}", "dirección mayoritaria": "{:.4f}", "surrogates (CART)": "{:.4f}", "dirección aprendida (sklearn)": "{:.4f}"}).hide(axis="index"))
fig, ax = plt.subplots(1, 2, figsize=(15, 4.4), sharey=True)
for a_, var in zip(ax, ["EXT2", "RCI"]):
    d_ = mis[mis["variable faltante"] == var]
    for col, c in [("imputar mediana", GRIS), ("dirección mayoritaria", ORO), ("surrogates (CART)", VERDE), ("dirección aprendida (sklearn)", AZUL)]:
        a_.plot(d_["% faltante en 2025"] * 100, d_[col], "o-", color=c, lw=2, label=col)
    a_.set_xlabel(f"% de clientes 2025 sin {var}"); a_.set_title(f"Falta {var}"); a_.legend(fontsize=9)
ax[0].set_ylabel("AUC 2025 del árbol podado"); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:**
- Imputar la mediana y la dirección mayoritaria dan el mismo resultado aquí (la mediana de EXT2 cae del lado mayoritario de cada corte), por eso sus curvas se superponen.
- Cuando falta **EXT2**, todas las estrategias pierden AUC: no hay ninguna variable que la sustituya bien. Aun así, los surrogates de **todos los nodos** (no solo la raíz) ayudan: con EXT2 ausente en todos los clientes, el AUC cae a 0,631 imputando la mediana o con la dirección mayoritaria, y a 0,677 con surrogates.
- La **RCI** pesa poco en este árbol, así que su ausencia cuesta poco; los surrogates (la cuota, el LTI) recuperan casi todo (0,730 vs. 0,732 sin faltantes).
- La **dirección aprendida** (como en XGBoost) funciona bien si en el entrenamiento hay faltantes con el mismo mecanismo que en producción; si los faltantes de producción son nuevos, no tiene de dónde aprender.
- scikit-learn no implementa surrogates; `rpart` en R sí. XGBoost y LightGBM usan la dirección aprendida (sesión 4).

## 6. Importancia de variables y uso en crédito
"""),
("code", """
imp = pd.Series(podado.feature_importances_, index=FEATS).sort_values()
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
imp.plot(kind="barh", ax=ax[0], color=AZUL); ax[0].set_title("Importancia (suma de ΔI ponderada, árbol podado)")
plot_tree(DecisionTreeClassifier(max_depth=2, min_samples_leaf=500).fit(X, y), feature_names=FEATS, filled=True, proportion=True, ax=ax[1], fontsize=8, impurity=False)
ax[1].set_title("Árbol de profundidad 2: reglas de segmentación"); plt.tight_layout(); plt.show()
"""),
("md", """
**Árboles en riesgo de crédito:**
- **Ventajas:** reglas legibles (segmentación, políticas), capturan **interacciones** y no linealidades sin especificarlas, invariantes a transformaciones, costos asimétricos explícitos, faltantes con surrogates.
- **Desventajas:** **alta varianza** (pequeños cambios en los datos cambian la estructura), predicciones escalonadas (pocas PD distintas), menor discriminación que una logística bien construida.
- **Usos típicos:** segmentar antes de construir scorecards, detectar interacciones para la logística, reglas de política y, sobre todo, como **base de los ensembles** (sesiones 2-4).

## Ejercicios
1. Cambia el criterio a `entropy`. ¿Cambian las particiones del árbol de profundidad 3?
2. En el ejemplo de la utilización en U, ¿cuántas hojas necesita el árbol para alcanzar el 95 % del AUC de la PD verdadera? ¿Qué pasa con `min_samples_leaf=50`?
3. Agrega a `crecer` un parámetro de pesos por clase (repondera los conteos) y verifica que coincide con `class_weight={0: 1, 1: 7.27}`.
4. Entrena el árbol podado en 5 submuestras distintas. ¿Cuántas veces cambia la variable de la raíz? (Motivación de la sesión 2.)
5. Repite el experimento de faltantes con EXT3 (que tiene 20 % de faltantes reales). ¿Qué surrogates encuentra CART?
"""),
]

build(f"{M4}/notebooks/M04_S01_Arboles_de_Decision_CART.ipynb",
      "Módulo 4 · Sesión 1: Árboles de decisión y CART (Breiman, Friedman, Olshen y Stone, 1984)",
      "Laboratorio: por qué árboles, impureza y partición óptima, CART desde cero, priors y costos, sobreajuste y poda, surrogates y faltantes",
      cells)
