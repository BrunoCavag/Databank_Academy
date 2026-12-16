from nbhelper import build, SETUP
import sys
M5 = sys.argv[1]
EXEC = len(sys.argv) < 3 or sys.argv[2] != "noexec"

cells = [
("md", """
## Objetivos de la sesión (2 horas)

Entender **por qué y cómo** CatBoost trata las variables categóricas y corrige el *prediction shift* del boosting, a partir del paper original: Prokhorenkova, Gusev, Vorobev, Dorogush y Gulin, *"CatBoost: unbiased boosting with categorical features"*, NeurIPS 2018 (arXiv:1706.09516).

0. **De XGBoost a CatBoost**: qué debilidades de XGBoost ataca CatBoost y de dónde viene (Yandex).
1. El problema de las categóricas de **alta cardinalidad** y cómo lo resuelven (mal) los modelos anteriores: one-hot, WoE, CART y XGBoost nativo.
2. **Target statistics (TS)**: greedy, holdout, leave-one-out y **ordered TS**, con ejemplos numéricos, gráficos y código desde cero.
3. **Efecto en la PD**: XGBoost con TS greedy vs. K-fold vs. ordenada; calibración, segmentos pequeños y valor de negocio.
4. **Prediction shift y ordered boosting**: el sesgo en datos reales, el teorema 1 por simulación, el algoritmo 1 desde cero y los modos *Plain* y *Ordered*.
5. **CatBoost en la cartera**: CTR, combinaciones, comparación con XGBoost y el scorecard, niveles nuevos y fortalezas.

**Datos:** las mismas 31 variables y la misma partición que la sesión 4 del Módulo 4 (17 numéricas, 11 categóricas de baja cardinalidad y 3 de alta cardinalidad; entrenamiento 2022-2023, validación 2024, prueba 2025), para que las cifras de ambos módulos sean comparables.

| Bloque | Tiempo | Contenido |
|---|---|---|
| 0 | 10 min | De XGBoost a CatBoost |
| 1 | 15 min | Categóricas de alta cardinalidad en los modelos anteriores |
| 2 | 25 min | Target statistics |
| 3 | 15 min | Efecto en la PD |
| 4 | 30 min | Prediction shift y ordered boosting |
| 5 | 15 min | CatBoost en la cartera |
| 6 | 10 min | Ejercicios |
"""),
("code", SETUP + """
import time, xgboost as xgb, catboost
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import KFold
print("CatBoost", catboost.__version__, "| XGBoost", xgb.__version__)
app = pd.read_csv(DATA / "hc_application_sintetico.csv").drop_duplicates()
app["EDAD"] = -app.DAYS_BIRTH / 365.25
app["RCI"] = app.AMT_ANNUITY / (app.AMT_INCOME_TOTAL / 12)
app["ANTIG"] = np.where(app.DAYS_EMPLOYED == 365243, np.nan, -app.DAYS_EMPLOYED / 365.25)
app["PENSIONISTA"] = (app.DAYS_EMPLOYED == 365243).astype(int)
app["CREDITO_INGRESO"] = app.AMT_CREDIT / app.AMT_INCOME_TOTAL; app["PLAZO_APROX"] = app.AMT_CREDIT / app.AMT_ANNUITY; app["LTV"] = app.AMT_CREDIT / app.AMT_GOODS_PRICE
NUM = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EDAD", "RCI", "ANTIG", "PENSIONISTA", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
       "AMT_GOODS_PRICE", "CREDITO_INGRESO", "PLAZO_APROX", "LTV", "AMT_REQ_CREDIT_BUREAU_YEAR", "REGION_RATING_CLIENT", "CNT_CHILDREN"]      # las 17 numéricas de M4 S4
ALTA = ["AGENCIA_ID", "EMPLEADOR_ID", "COMERCIO_ALIADO"]                       # alta cardinalidad
BAJA = ["NAME_CONTRACT_TYPE", "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE", "CANAL"]   # las 11 categóricas de baja cardinalidad de M4 S4
CAT = BAJA + ALTA
for c in CAT: app[c] = app[c].fillna("Sin dato").astype(str)
F = NUM + CAT
tr = app[app.FECHA_SOLICITUD < "2024-01"].reset_index(drop=True)                 # entrenamiento 2022-2023
va = app[(app.FECHA_SOLICITUD >= "2024-01") & (app.FECHA_SOLICITUD < "2025-01")].reset_index(drop=True)   # validación 2024
te = app[app.FECHA_SOLICITUD >= "2025-01"].reset_index(drop=True)                # prueba fuera de tiempo 2025
print(f"entrenamiento: {len(tr):,} | validación: {len(va):,} | prueba: {len(te):,}")
"""),
("md", """
## 0. De XGBoost a CatBoost

En el Módulo 4, XGBoost fue el mejor modelo de PD (AUC 0,801 con las 31 variables), pero **solo después** de construir a mano las *target statistics* de las tres variables de alta cardinalidad, con K-fold para evitar la fuga. Sin ese trabajo, XGBoost con categóricas nativas queda en 0,776. Las debilidades de XGBoost que motivan esta sesión:

| Debilidad de XGBoost | Consecuencia en riesgo de crédito | Respuesta de CatBoost |
|---|---|---|
| Categóricas: one-hot o particiones por subconjuntos de niveles | Sobreajuste con miles de empleadores; información de niveles pequeños desperdiciada | **Ordered target statistics** y combinaciones automáticas de categóricas |
| La codificación por tasa de malos se programa a mano | Riesgo de **fuga** (greedy, leave-one-out) si se hace mal | TS ordenadas por defecto, sin código adicional |
| El gradiente de cada cliente se calcula con un modelo que ya lo vio | **Prediction shift**: sesgo de orden $1/n$, mayor en muestras pequeñas | **Ordered boosting** (algoritmo 1) |
| Muchos hiperparámetros sensibles | Costo de ajuste y de gobierno | Árboles simétricos, buen desempeño por defecto (sesión 2) |

**Historia breve.** CatBoost (*Categorical Boosting*) es la librería de gradient boosting de **Yandex**, el principal buscador de Rusia. Es la sucesora de **MatrixNet** (2009), el boosting propietario de Yandex para ordenar resultados de búsqueda, pronóstico del tiempo y recomendaciones. Yandex la liberó como código abierto (licencia Apache 2.0) el **18 de julio de 2017**; ese mismo año ya se usaba en el experimento LHCb del CERN para identificar partículas. Las ideas centrales se publicaron en Prokhorenkova et al. (NeurIPS 2018).

## 1. Categóricas de alta cardinalidad

En originación minorista abundan variables con cientos o miles de niveles: **agencia**, **empleador** (convenios de descuento por planilla), **comercio aliado** (crédito en punto de venta), distrito, actividad económica. Contienen información de riesgo real (un empleador con alta rotación, un comercio con fraude), pero la mitad de los niveles tiene pocos clientes: la tasa de malos observada en ellos es casi puro ruido.
"""),
("code", """
card = pd.DataFrame({c: {"niveles": tr[c].nunique(), "clientes por nivel (mediana)": tr[c].value_counts().median(),
                         "% niveles con < 10 clientes": (tr[c].value_counts() < 10).mean(),
                         "% clientes 2025 con nivel no visto": (~te[c].isin(set(tr[c]))).mean()} for c in CAT}).T
card["columnas one-hot"] = card["niveles"]
display(card.style.format({"niveles": "{:,.0f}", "clientes por nivel (mediana)": "{:,.0f}", "% niveles con < 10 clientes": "{:.0%}", "% clientes 2025 con nivel no visto": "{:.1%}", "columnas one-hot": "{:,.0f}"}))
vc = tr.EMPLEADOR_ID.value_counts()
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].hist(vc.clip(upper=60), bins=60, color=AZUL); ax[0].set_title("Clientes por empleador (entrenamiento)"); ax[0].set_xlabel("clientes (truncado en 60)")
t = tr.groupby("EMPLEADOR_ID").TARGET.agg(["mean", "size"])
ax[1].scatter(t["size"], t["mean"], s=6, alpha=.4, color=ROJO); ax[1].set_xscale("log")
ax[1].axhline(tr.TARGET.mean(), color=GRIS, ls="--"); ax[1].set_title("Tasa de malos por empleador vs. tamaño: el embudo del ruido")
ax[1].set_xlabel("clientes del empleador (log)"); ax[1].set_ylabel("tasa de malos"); plt.show()
"""),
("md", """
**Lectura:** el embudo muestra el problema: los empleadores pequeños tienen tasas de 0 % o 50 % por puro azar. Cualquier codificación basada en la tasa de malos debe **suavizar** hacia el promedio y, sobre todo, **no usar el propio target del cliente**. Además, una parte de los clientes de 2025 trabaja en empleadores que no existían en el entrenamiento: la codificación debe saber qué hacer con niveles nuevos.

### 1.1 Cómo lo resuelven hoy los modelos anteriores

Para comparar los enfoques de forma limpia usamos **un solo predictor**, EMPLEADOR_ID, y medimos el AUC en entrenamiento (2022-2023) y fuera de tiempo (2025). La **brecha** entre ambos mide cuánto del aparente poder predictivo es sobreajuste o fuga.

| Modelo | Tratamiento habitual | Debilidad |
|---|---|---|
| Logística | One-hot (una columna por nivel) | Miles de coeficientes; los niveles pequeños se estiman con ruido |
| Scorecard (logística + WoE) | Agrupar niveles con `optbinning` y reemplazar cada grupo por su WoE | Los niveles con poca frecuencia se agrupan en "otros": se pierde su información. El WoE por nivel sin agrupar es la TS greedy: **fuga** |
| CART | Ordenar los niveles por tasa de malos (Breiman) o codificar con enteros | El orden por tasa usa el target de todos los clientes (fuga); los enteros imponen un orden arbitrario |
| XGBoost nativo | Particiones por subconjuntos de niveles, ordenados por estadísticas del gradiente en cada nodo | Busca entre miles de niveles con pocos casos: sobreajuste |
"""),
("code", """
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from optbinning import OptimalBinning
y, yt = tr.TARGET.values, te.TARGET.values
col = "EMPLEADOR_ID"; res1 = {}
def registrar(nombre, p_tr, p_te, nota=""):
    res1[nombre] = {"AUC entrenamiento": roc_auc_score(y, p_tr), "AUC prueba 2025": roc_auc_score(yt, p_te), "nota": nota}

# (a) Logística con one-hot
oh = OneHotEncoder(handle_unknown="ignore", min_frequency=1).fit(tr[[col]])
lr_oh = LogisticRegression(C=1.0, max_iter=3000).fit(oh.transform(tr[[col]]), y)
registrar("Logística + one-hot", lr_oh.predict_proba(oh.transform(tr[[col]]))[:, 1], lr_oh.predict_proba(oh.transform(te[[col]]))[:, 1], f"{oh.transform(tr[[col]]).shape[1]:,} columnas")

# (b) Scorecard: WoE con optbinning (agrupa los niveles poco frecuentes en "otros")
ob = OptimalBinning(name=col, dtype="categorical", cat_cutoff=0.003, max_n_bins=6).fit(tr[col].values, y)
w_tr, w_te = ob.transform(tr[col].values, metric="woe"), ob.transform(te[col].values, metric="woe")
frec = tr[col].value_counts(normalize=True); otros = frec[frec < 0.003]
registrar("Scorecard: WoE con optbinning", -w_tr, -w_te, f"{len(otros):,} de {len(frec):,} niveles ({otros.sum():.0%} de los clientes) van a 'otros'")

# (c) WoE por nivel sin agrupar (= TS greedy): fuga
b_, g_ = tr.groupby(col).TARGET.sum(), tr.groupby(col).TARGET.count() - tr.groupby(col).TARGET.sum()
woe = np.log(((b_ + 0.5) / (y.sum() + 0.5)) / ((g_ + 0.5) / ((1 - y).sum() + 0.5)))
registrar("WoE por nivel, sin agrupar", tr[col].map(woe).values, te[col].map(woe).fillna(0).values, "cada nivel usa su propio target")

# (d) CART con códigos enteros (orden arbitrario)
codigos = {k: i for i, k in enumerate(sorted(tr[col].unique()))}
cart_int = DecisionTreeClassifier(min_samples_leaf=50, random_state=0).fit(tr[col].map(codigos).to_frame(), y)
c_te = te[col].map(codigos).fillna(-1).to_frame()
registrar("CART con códigos enteros", cart_int.predict_proba(tr[col].map(codigos).to_frame())[:, 1], cart_int.predict_proba(c_te)[:, 1], f"{cart_int.get_n_leaves()} hojas")

# (e) CART con niveles ordenados por su tasa de malos (truco de Breiman)
tasa = tr.groupby(col).TARGET.mean()
cart_ord = DecisionTreeClassifier(min_samples_leaf=50, random_state=0).fit(tr[col].map(tasa).to_frame(), y)
registrar("CART con niveles ordenados por tasa", cart_ord.predict_proba(tr[col].map(tasa).to_frame())[:, 1], cart_ord.predict_proba(te[col].map(tasa).fillna(y.mean()).to_frame())[:, 1], f"{cart_ord.get_n_leaves()} hojas")

# (f) XGBoost con categóricas nativas
cat_dtype = pd.CategoricalDtype(sorted(app[col].unique()))
Xc = lambda d: d[[col]].astype(cat_dtype)
xg1 = xgb.XGBClassifier(n_estimators=3000, learning_rate=0.03, max_depth=4, min_child_weight=5, early_stopping_rounds=100, eval_metric="logloss",
                        enable_categorical=True, max_cat_to_onehot=1).fit(Xc(tr), y, eval_set=[(Xc(va), va.TARGET)], verbose=False)
registrar("XGBoost con categóricas nativas", xg1.predict_proba(Xc(tr))[:, 1], xg1.predict_proba(Xc(te))[:, 1], f"{xg1.best_iteration + 1} árboles")

t1 = pd.DataFrame(res1).T; t1["brecha"] = t1["AUC entrenamiento"] - t1["AUC prueba 2025"]
t1.style.format({"AUC entrenamiento": "{:.3f}", "AUC prueba 2025": "{:.3f}", "brecha": "{:+.3f}"})
"""),
("md", """
**Lectura de los cuatro enfoques:**

- **One-hot en la logística:** miles de coeficientes; cada empleador pequeño recibe un coeficiente estimado con 2 o 3 clientes. La regularización L2 lo contiene, pero el modelo memoriza el entrenamiento (brecha grande) y los niveles nuevos de 2025 reciben el efecto base.
- **WoE con `optbinning` (scorecard):** es estable (brecha pequeña), pero **desperdicia información**: con un corte de 0,3 % de frecuencia, prácticamente todos los empleadores terminan en el grupo "otros". La variable solo distingue a unos pocos empleadores grandes.
- **WoE por nivel sin agrupar:** es exactamente la TS greedy en escala log-odds. Promete un AUC de entrenamiento altísimo que se desploma en 2025: **fuga de información**.
- **CART:** con códigos enteros, el árbol corta en un orden alfabético sin sentido de riesgo. Ordenar los niveles por su tasa de malos (el truco de Breiman, que también usa LightGBM) es una TS greedy: misma fuga.
- **XGBoost nativo:** en cada nodo ordena los niveles por su gradiente y busca la mejor partición entre miles de niveles con pocos casos: sobreajusta, y el early stopping lo detiene muy pronto.

Ninguno usa **toda** la información (todos los niveles, todos los clientes) **sin** fuga. Eso es lo que resuelven las *target statistics* ordenadas.
"""),
("md", """
## 2. Target statistics (Prokhorenkova et al., sección 3)

La idea: reemplazar la categoría $x^i_k$ del cliente $k$ por una estimación de $E[y \\mid x^i = x^i_k]$. Con un **prior** $p$ (la tasa global) y un peso $a > 0$:

$$\\hat x^i_k = \\frac{\\sum_{j \\in \\mathcal{D}_k} \\mathbb{1}\\{x^i_j = x^i_k\\}\\, y_j + a\\,p}{\\sum_{j \\in \\mathcal{D}_k} \\mathbb{1}\\{x^i_j = x^i_k\\} + a}$$

Todo depende de **qué clientes** $\\mathcal{D}_k$ se usan para calcular la estadística del cliente $k$:

| TS | $\\mathcal{D}_k$ | Problema |
|---|---|---|
| **Greedy** | Todos los clientes, incluido $k$ | Fuga: $\\hat x_k$ contiene $y_k$ |
| **Holdout** | Una parte de los datos reservada solo para calcular TS | Desperdicia datos |
| **Leave-one-out** | Todos menos $k$ | Fuga inversa: $\\hat x_k$ depende de $y_k$ por exclusión |
| **Ordered** | Los clientes **anteriores** a $k$ en una permutación aleatoria $\\sigma$ | Ninguno de los anteriores; varianza en los primeros casos |

El paper propone dos propiedades deseables: **P1** $E(\\hat x^i \\mid y = v) = E(\\hat x^i_k \\mid y_k = v)$ (la TS de entrenamiento se distribuye igual que la de prueba) y **P2** usar todos los datos. Solo la ordered TS cumple ambas.

### Un ejemplo a mano: 10 clientes de 3 empleadores

Antes de programarlo con 30 000 clientes, veamos las cuatro TS con 10 clientes, prior $p = 0{,}3$ (la tasa de malos del ejemplo) y $a = 1$. La permutación es el orden de las filas.
"""),
("code", """
toy = pd.DataFrame({"cliente": range(1, 11), "empleador": list("AABAACBBAC"), "malo": [1, 0, 0, 0, 1, 0, 1, 0, 0, 0]})
p_t, a_t = toy.malo.mean(), 1.0
s_t, n_t = toy.groupby("empleador").malo.sum(), toy.groupby("empleador").malo.count()
toy["greedy"] = (toy.empleador.map(s_t) + a_t * p_t) / (toy.empleador.map(n_t) + a_t)
toy["leave-one-out"] = (toy.empleador.map(s_t) - toy.malo + a_t * p_t) / (toy.empleador.map(n_t) - 1 + a_t)
previos_s = toy.groupby("empleador").malo.cumsum() - toy.malo; previos_n = toy.groupby("empleador").cumcount()
toy["ordenada (solo el pasado)"] = (previos_s + a_t * p_t) / (previos_n + a_t)
toy["clientes previos del mismo empleador"] = previos_n
display(toy.style.format({c: "{:.3f}" for c in ["greedy", "leave-one-out", "ordenada (solo el pasado)"]}).hide(axis="index"))
print(f"Prior p = {p_t:.1f}. Empleador A: {n_t['A']} clientes, {s_t['A']} malos → greedy = ({s_t['A']} + 0,3)/({n_t['A']} + 1) = {toy.greedy[0]:.3f} para todos sus clientes")
"""),
("md", """
**Lectura del ejemplo:**
- **Greedy:** los 5 clientes del empleador A reciben el mismo valor (0,383), calculado **con su propio target**. Un empleador con un solo cliente, y malo, tendría TS = (1 + 0,3)/2 = 0,65; uno con un solo cliente bueno, 0,15: el valor delata el desenlace.
- **Leave-one-out:** dentro de A, los malos (clientes 1 y 5) reciben 0,26 y los buenos 0,46: un árbol los separaría perfectamente **al revés**, sin ninguna información real.
- **Ordenada:** el primer cliente de cada empleador recibe el prior (0,3) porque no tiene "pasado"; el cliente 5 ve a los clientes 1, 2 y 4 (un malo de tres) y recibe (1 + 0,3)/(3 + 1) = 0,325. Ningún cliente usa su propio target.

### Implementación desde cero de las cuatro TS
"""),
("code", """
y, yt = tr.TARGET.values, te.TARGET.values
p0, A = y.mean(), 1.0

def _stats(df, col):
    g = df.groupby(col).TARGET.agg(["sum", "count"]); return g["sum"], g["count"]

def _aplicar(s, n, serie):
    return np.array((serie.map(s).fillna(0) + A * p0) / (serie.map(n).fillna(0) + A), dtype=float)

def ts_greedy(col):
    s, n = _stats(tr, col); return _aplicar(s, n, tr[col]), _aplicar(s, n, te[col])

def ts_holdout(col, frac=0.5, seed=0):
    m = np.random.default_rng(seed).random(len(tr)) < frac              # m: casos reservados para calcular TS
    s, n = _stats(tr[m], col); x = _aplicar(s, n, tr[col]); x[m] = np.nan  # esos casos no se usan para entrenar
    return x, _aplicar(s, n, te[col])

def ts_loo(col):
    s, n = _stats(tr, col)
    x = np.array((tr[col].map(s) - tr.TARGET + A * p0) / (tr[col].map(n) - 1 + A), dtype=float)
    return x, _aplicar(s, n, te[col])

def ts_ordenada(col, seed=0):
    perm = np.random.default_rng(seed).permutation(len(tr)); xs, ys = tr[col].values[perm], y[perm]
    suma, cuenta, out = {}, {}, np.empty(len(tr))
    for i, (k, t) in enumerate(zip(xs, ys)):                           # solo usa los clientes anteriores en la permutación
        s_, n_ = suma.get(k, 0.0), cuenta.get(k, 0)
        out[i] = (s_ + A * p0) / (n_ + A); suma[k], cuenta[k] = s_ + t, n_ + 1
    x = np.empty(len(tr)); x[perm] = out
    s, n = _stats(tr, col); return x, _aplicar(s, n, te[col])            # en prueba: todos los datos de entrenamiento

def auc_seguro(yv, x):
    return roc_auc_score(yv, x) if np.nanstd(x) > 0 else 0.5

tr["ID_FALSO"], te["ID_FALSO"] = tr.SK_ID_CURR.astype(str), te.SK_ID_CURR.astype(str)   # un nivel por cliente (ejemplo del paper)
tr["CONSTANTE"], te["CONSTANTE"] = "A", "A"                                               # un solo nivel (ejemplo del paper)
filas = []
for col in ["ID_FALSO", "CONSTANTE", "EMPLEADOR_ID", "AGENCIA_ID", "COMERCIO_ALIADO"]:
    for nombre, f in [("greedy", ts_greedy), ("holdout", ts_holdout), ("leave-one-out", ts_loo), ("ordenada", ts_ordenada)]:
        x_tr, x_te = f(col); m = ~np.isnan(x_tr)
        filas.append({"variable": col, "TS": nombre, "AUC entrenamiento": auc_seguro(y[m], x_tr[m]), "AUC prueba 2025": auc_seguro(yt, x_te)})
res_ts = pd.DataFrame(filas).set_index(["variable", "TS"])
res_ts["brecha"] = res_ts["AUC entrenamiento"] - res_ts["AUC prueba 2025"]
display(res_ts.style.format("{:.3f}").background_gradient(subset=["brecha"], cmap="Reds", vmin=0, vmax=0.3))
"""),
("md", """
**Lectura (los dos ejemplos del paper):**

- **ID_FALSO** (un nivel por cliente, sin información): con TS greedy, $\\hat x_k = (y_k + ap)/(1 + a)$ separa perfectamente a buenos y malos en entrenamiento (**AUC = 1,000**); en prueba todos reciben el prior y el AUC es 0,5. Un árbol encontraría una partición "perfecta" que no generaliza.
- **CONSTANTE** (un solo nivel, sin información): con **leave-one-out**, $\\hat x_k = (n^+ - y_k + ap)/(n - 1 + a)$ es *menor* para los malos que para los buenos: el AUC de entrenamiento es **0,000**, es decir, separación perfecta invertida. Es la fuga que el paper describe en la sección 3.2.
- **EMPLEADOR_ID**: la TS greedy promete AUC 0,80 en entrenamiento y entrega 0,59 en prueba. Holdout, LOO y ordenada tienen brechas pequeñas porque no usan el propio target. El AUC de prueba es el mismo para las cuatro (en prueba todas usan todo el entrenamiento): **la diferencia está en lo que el modelo aprende durante el entrenamiento**.
- **COMERCIO_ALIADO**: el nivel "Sin dato" agrupa a la mayoría de los clientes y se comporta como la variable constante del paper: la TS leave-one-out da un AUC de entrenamiento de 0,16 (separación invertida) sin ninguna información real.

### El prior: cuánto se encoge cada nivel

La TS es un promedio ponderado entre la tasa del nivel y el prior: $\\hat x = \\frac{n}{n+a}\\,\\bar y_{nivel} + \\frac{a}{n+a}\\,p$. Con pocos clientes manda el prior; con muchos, la tasa propia. Es el mismo *shrinkage* del Módulo 2.
"""),
("code", """
t = tr.groupby("EMPLEADOR_ID").TARGET.agg(["mean", "size"])
fig, ax = plt.subplots(1, 3, figsize=(17, 4.4), sharey=True)
for a_, a in zip(ax, [1, 10, 50]):
    ts_ = (t["mean"] * t["size"] + a * p0) / (t["size"] + a)
    sc = a_.scatter(t["mean"], ts_, c=np.log10(t["size"]), cmap="viridis", s=8, alpha=.7)
    a_.plot([0, 1], [0, 1], "k--", lw=.8); a_.axhline(p0, color=ROJO, lw=1, ls=":")
    a_.set_title(f"a = {a}: rango de la TS [{ts_.min():.2f}; {ts_.max():.2f}]"); a_.set_xlabel("tasa de malos cruda del empleador")
ax[0].set_ylabel("target statistic"); fig.colorbar(sc, ax=ax, label="log10(clientes del empleador)", shrink=.85); plt.show()
"""),
("md", """
**Lectura:** sin prior ($a \\to 0$) la TS sería la tasa cruda, con muchos 0 % y 100 %. Con $a = 10$, un empleador de 3 clientes y 2 malos (tasa cruda 67 %) recibe una TS de 23 %; uno de 300 clientes conserva casi su tasa propia. El prior es la forma de decirle al modelo **cuánta evidencia** respalda cada nivel.

### La TS ordenada de un empleador, cliente por cliente
"""),
("code", """
x_ord, _ = ts_ordenada("EMPLEADOR_ID"); x_gr, _ = ts_greedy("EMPLEADOR_ID")
perm = np.random.default_rng(0).permutation(len(tr)); pos = np.empty(len(tr), int); pos[perm] = np.arange(len(tr))
emp = t[(t["size"] >= 40) & (t["size"] <= 60)].sort_values("mean").index[-1]          # un empleador mediano y riesgoso
idx = np.where(tr.EMPLEADOR_ID.values == emp)[0]; idx = idx[np.argsort(pos[idx])]
fig, ax = plt.subplots(figsize=(12, 4.2))
ax.step(np.arange(1, len(idx) + 1), x_ord[idx], where="post", color=AZUL, lw=2.5, label="TS ordenada (solo los clientes previos)")
ax.axhline(x_gr[idx][0], color=ROJO, ls="--", lw=2, label=f"TS greedy (todos, incluido el propio): {x_gr[idx][0]:.3f}")
ax.axhline(p0, color=GRIS, ls=":", label=f"prior p = {p0:.3f}")
ax.scatter(np.arange(1, len(idx) + 1)[y[idx] == 1], x_ord[idx][y[idx] == 1], color=ROJO, zorder=3, s=40, label="clientes malos")
ax.set_xlabel(f"orden del cliente dentro del empleador {emp} en la permutación"); ax.set_ylabel("TS"); ax.legend(fontsize=9)
ax.set_title(f"Empleador {emp}: {len(idx)} clientes, tasa {y[idx].mean():.1%}"); plt.show()
"""),
("md", """
**Lectura:** la TS ordenada arranca en el prior y va incorporando la evidencia a medida que aparecen los clientes del empleador en la permutación; sube **después** de cada malo, nunca en el propio malo. La TS greedy asigna a todos el valor final, que incluye su propio desenlace.

### La propiedad P1: la TS de entrenamiento debe parecerse a la de prueba
"""),
("code", """
_, x_te_emp = ts_greedy("EMPLEADOR_ID")
fig, ax = plt.subplots(1, 3, figsize=(17, 4.2), sharey=True)
bins = np.linspace(0, 0.35, 50)
for a_, (tit, x_, yy) in zip(ax, [("Greedy en entrenamiento", x_gr, y), ("Ordenada en entrenamiento", x_ord, y), ("Prueba 2025 (ambas iguales)", x_te_emp, yt)]):
    a_.hist(x_[yy == 0], bins=bins, density=True, alpha=.55, color=AZUL, label="buenos"); a_.hist(x_[yy == 1], bins=bins, density=True, alpha=.55, color=ROJO, label="malos")
    a_.set_title(f"{tit}\\nAUC de la TS = {roc_auc_score(yy, x_):.3f}"); a_.set_xlabel("TS de EMPLEADOR_ID")
ax[0].legend(); plt.show()
"""),
("md", """
**Lectura:** con la TS greedy, en entrenamiento los malos tienen valores claramente más altos (su propio target empuja la TS hacia arriba), pero en prueba esa separación desaparece: la distribución que ve el modelo al entrenar **no es** la que verá en producción. Con la TS ordenada, la separación en entrenamiento es parecida a la de prueba: se cumple la propiedad P1 del paper.

### Comparación con los enfoques de los modelos anteriores (un solo predictor: EMPLEADOR_ID)
"""),
("code", """
A_ = A; A = 10.0                                                   # mismo prior que usará el modelo de la sección 3
x_tr_o, x_te_o = ts_ordenada("EMPLEADOR_ID"); A = A_
registrar("TS ordenada, a = 10 (CatBoost)", x_tr_o, x_te_o, "1 columna, todos los niveles, sin fuga")
t1 = pd.DataFrame(res1).T; t1["brecha"] = t1["AUC entrenamiento"] - t1["AUC prueba 2025"]
display(t1.style.format({"AUC entrenamiento": "{:.3f}", "AUC prueba 2025": "{:.3f}", "brecha": "{:+.3f}"}))
fig, ax = plt.subplots(figsize=(12, 4.6)); xx = np.arange(len(t1))
ax.bar(xx - .2, t1["AUC entrenamiento"], .4, color=GRIS, label="entrenamiento 2022-2023"); ax.bar(xx + .2, t1["AUC prueba 2025"], .4, color=[VERDE if "ordenada" in k else AZUL for k in t1.index], label="prueba 2025")
for i, (a1, a2) in enumerate(zip(t1["AUC entrenamiento"], t1["AUC prueba 2025"])): ax.text(i - .2, a1 + .005, f"{a1:.3f}", ha="center", fontsize=8); ax.text(i + .2, a2 + .005, f"{a2:.3f}", ha="center", fontsize=8)
ax.set_xticks(xx); ax.set_xticklabels([k.replace(" ", "\\n", 2) for k in t1.index], fontsize=8); ax.set_ylim(0.45, 1.0); ax.axhline(0.5, color="k", lw=.6)
ax.set_ylabel("AUC"); ax.legend(); ax.set_title("EMPLEADOR_ID como único predictor: AUC aparente vs. real"); plt.show()
"""),
("md", """
**Lectura:** la TS ordenada (con el prior $a = 10$ que usará el modelo) iguala el **mejor AUC fuera de tiempo** de la tabla y es la **única sin brecha**: lo que promete en entrenamiento es lo que entrega en 2025. La logística con one-hot llega al mismo AUC de prueba, pero con 2 881 coeficientes y 17 puntos de brecha: en un modelo con muchas variables, esa memorización contamina al resto. La TS ordenada usa todos los niveles (no los agrupa en "otros" como el scorecard), no imita el target (como el WoE por nivel o el orden de Breiman) y no busca particiones entre miles de niveles (como XGBoost nativo), todo en **una sola columna**. Los enfoques con fuga muestran AUC de entrenamiento altos que no se sostienen.

## 3. Efecto en un modelo de PD: XGBoost con distintas TS

La prueba relevante no es el AUC de la variable sola, sino lo que pasa cuando un modelo de boosting la usa junto con las demás. Codificamos las tres variables de alta cardinalidad con TS greedy, con TS por **K-fold** (la práctica habitual, equivalente a varios holdouts) y con TS **ordenada**, y entrenamos el mismo XGBoost.
"""),
("code", """
A = 10.0                                         # suavizado más fuerte para el modelo
def ts_kfold(col, k=5):
    x = np.zeros(len(tr))
    for f_, h_ in KFold(k, shuffle=True, random_state=0).split(tr):
        s, n = _stats(tr.iloc[f_], col); x[h_] = _aplicar(s, n, tr[col].iloc[h_])
    s, n = _stats(tr, col); return x, _aplicar(s, n, va[col]), _aplicar(s, n, te[col])

def con_valid(f):
    def g(col):
        x_tr, _ = f(col); s, n = _stats(tr, col); return x_tr, _aplicar(s, n, va[col]), _aplicar(s, n, te[col])
    return g

def matriz(d, enc, k):
    X = d[NUM].copy()
    for c in BAJA: X[c] = pd.Categorical(d[c], categories=sorted(app[c].unique()))
    for j, c in enumerate(ALTA): X[c + "_TS"] = enc[j][k]
    return X

filas, mods_ts = [], {}
for nombre, f in [("greedy", con_valid(ts_greedy)), ("K-fold (5)", ts_kfold), ("ordenada", con_valid(ts_ordenada))]:
    enc = [f(c) for c in ALTA]; Xs = [matriz(d, enc, k) for k, d in enumerate([tr, va, te])]
    m = xgb.XGBClassifier(n_estimators=3000, learning_rate=0.03, max_depth=4, min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                          early_stopping_rounds=100, eval_metric="logloss", enable_categorical=True).fit(Xs[0], tr.TARGET, eval_set=[(Xs[1], va.TARGET)], verbose=False)
    a_ = [roc_auc_score(d.TARGET, m.predict_proba(X)[:, 1]) for d, X in zip([tr, va, te], Xs)]; mods_ts[nombre] = (m, Xs)
    filas.append({"TS": nombre, "árboles": m.best_iteration, "AUC entrenamiento": a_[0], "AUC validación 2024": a_[1], "AUC prueba 2025": a_[2]})
res_xgb_ts = pd.DataFrame(filas).set_index("TS")
display(res_xgb_ts.style.format({"árboles": "{:.0f}", "AUC entrenamiento": "{:.4f}", "AUC validación 2024": "{:.4f}", "AUC prueba 2025": "{:.4f}"}))
"""),
("md", """
**Lectura:** con TS greedy el modelo se apoya en una variable que "conoce" el target en entrenamiento: AUC de entrenamiento altísimo, early stopping temprano y **2,8 puntos menos** de AUC fuera de tiempo (0,770 frente a 0,797-0,798). Con K-fold u ordenada el resultado es prácticamente el mismo y muy superior. Es la versión en crédito de la tabla 4 del paper:

| Dataset (paper) | Greedy | Holdout | Leave-one-out |
|---|---|---|---|
| Adult | +1,1 % | +2,1 % | +5,5 % |
| Amazon | **+40 %** | +8,3 % | +4,5 % |
| Internet | +33 % | +2,6 % | **+27 %** |
| Upselling | **+57 %** | +1,6 % | +3,9 % |
| Kick | +22 % | +1,3 % | +3,7 % |

*Aumento relativo del log-loss frente a la ordered TS (Prokhorenkova et al., tabla 4, extracto).* La ordered TS gana en todos los datasets; greedy es la peor opción casi siempre.

### 3.1 Dónde se ve la diferencia: AUC por muestra e importancia de las TS
"""),
("code", """
fig, ax = plt.subplots(1, 2, figsize=(16, 4.4))
xx = np.arange(3); w_ = .26
for k, (c, col_) in enumerate([("AUC entrenamiento", GRIS), ("AUC validación 2024", ORO), ("AUC prueba 2025", AZUL)]):
    ax[0].bar(xx + (k - 1) * w_, res_xgb_ts[c], w_, color=col_, label=c)
    for i, v in enumerate(res_xgb_ts[c]): ax[0].text(i + (k - 1) * w_, v + .003, f"{v:.3f}", ha="center", fontsize=8)
ax[0].set_xticks(xx); ax[0].set_xticklabels(res_xgb_ts.index); ax[0].set_ylim(0.7, 0.93); ax[0].legend(fontsize=9); ax[0].set_title("Mismo XGBoost, tres codificaciones")
gain = pd.DataFrame({k: pd.Series(m_.get_booster().get_score(importance_type="total_gain")) for k, (m_, _) in mods_ts.items()}).fillna(0)
gain = gain / gain.sum()
gain.loc[[c + "_TS" for c in ALTA]].T.plot(kind="bar", stacked=True, ax=ax[1], color=[ROJO, ORO, VERDE], rot=0)
ax[1].set_ylabel("participación en la ganancia total"); ax[1].set_title("Peso de las TS de alta cardinalidad en el modelo"); ax[1].legend(fontsize=9)
plt.tight_layout(); plt.show()
print((gain.loc[[c + "_TS" for c in ALTA]].sum()).rename("participación total de las 3 TS").map("{:.1%}".format).to_string())
"""),
("md", """
**Lectura:** con la TS greedy, XGBoost se apoya mucho más en la TS de EMPLEADOR_ID (que en entrenamiento "conoce" el target) y le quita peso a las variables genuinas. En prueba, esa variable vale mucho menos de lo que el modelo creyó: de ahí la caída de AUC.

### 3.2 Efecto en la PD: calibración y segmentos pequeños
"""),
("code", """
P_ts = {k: m_.predict_proba(Xs_[2])[:, 1] for k, (m_, Xs_) in mods_ts.items()}
n_emp = te.EMPLEADOR_ID.map(tr.EMPLEADOR_ID.value_counts()).fillna(0)
tam = pd.cut(n_emp, [-1, 0, 3, 9, 29, np.inf], labels=["nuevo (0)", "1-3", "4-9", "10-29", "30+"])
filas = []
for k, p_ in P_ts.items():
    for g_, msk in te.groupby(tam, observed=True).groups.items():
        ii = te.index.get_indexer(msk); filas.append({"TS": k, "clientes del empleador en entrenamiento": g_, "clientes 2025": len(ii), "PD media": p_[ii].mean(), "tasa observada": yt[ii].mean(), "AUC": roc_auc_score(yt[ii], p_[ii])})
seg = pd.DataFrame(filas); seg["clientes del empleador en entrenamiento"] = pd.Categorical(seg["clientes del empleador en entrenamiento"], categories=tam.cat.categories, ordered=True)
display(seg.pivot(index="clientes del empleador en entrenamiento", columns="TS", values=["PD media", "AUC"]).style.format("{:.3f}"))
fig, ax = plt.subplots(1, 2, figsize=(16, 4.6))
for (k, p_), c in zip(P_ts.items(), [ROJO, ORO, VERDE]):
    d_ = pd.DataFrame({"p": p_, "y": yt}).assign(dec=lambda q: pd.qcut(q.p.rank(method="first"), 10, labels=False)).groupby("dec").mean()
    ax[0].plot(d_.p * 100, d_.y * 100, "o-", color=c, lw=2, label=k)
ax[0].plot([0, 35], [0, 35], "k--", lw=1); ax[0].set_xlabel("PD media predicha por decil (%)"); ax[0].set_ylabel("tasa observada 2025 (%)"); ax[0].legend(); ax[0].set_title("Calibración por deciles en 2025")
ax[1].scatter(P_ts["ordenada"] * 100, P_ts["greedy"] * 100, s=3, alpha=.25, color=AZUL); ax[1].plot([0, 80], [0, 80], "k--", lw=1)
ax[1].set_xlabel("PD con TS ordenada (%)"); ax[1].set_ylabel("PD con TS greedy (%)"); ax[1].set_title("La misma solicitud, dos PD distintas"); plt.tight_layout(); plt.show()
dif = np.abs(P_ts["greedy"] - P_ts["ordenada"]); print(f"Diferencia absoluta de PD greedy vs. ordenada: mediana {np.median(dif) * 100:.2f} pp | percentil 95 {np.percentile(dif, 95) * 100:.2f} pp")
"""),
("md", """
**Lectura:** el modelo con TS greedy discrimina peor en **todos** los tamaños de empleador, y la pérdida es mayor en los empleadores de 4 a 29 clientes, justamente donde la TS greedy de entrenamiento tenía suficientes casos para parecer informativa pero todavía estaba dominada por el propio desenlace. Para la misma solicitud, la PD cambia en promedio unos 2 puntos y, en el 5 % de los casos, más de 15 puntos según cómo se codificó el empleador: una decisión de crédito distinta.

### 3.3 Efecto en la decisión de crédito
"""),
("code", """
MARGEN, PERDIDA = 0.0825, 0.60; monto = te.AMT_CREDIT.values
filas = []
for k, p_ in P_ts.items():
    ap = p_ <= np.quantile(p_, 0.8)
    util = np.where(yt == 0, MARGEN * monto, -PERDIDA * monto)
    filas.append({"TS": k, "tasa de malos de los aprobados (80 %)": yt[ap].mean(), "utilidad 2025 (S/ MM)": util[ap].sum() / 1e6})
neg_ts = pd.DataFrame(filas).set_index("TS")
display(neg_ts.style.format({"tasa de malos de los aprobados (80 %)": "{:.2%}", "utilidad 2025 (S/ MM)": "{:.2f}"}))
sw = pd.DataFrame({"greedy": np.where(P_ts["greedy"] <= np.quantile(P_ts["greedy"], .8), "aprueba", "rechaza"),
                   "ordenada": np.where(P_ts["ordenada"] <= np.quantile(P_ts["ordenada"], .8), "aprueba", "rechaza"), "y": yt})
sw.groupby(["greedy", "ordenada"]).y.agg(clientes="size", tasa_malos="mean").style.format({"clientes": "{:,}", "tasa_malos": "{:.2%}"}).set_caption("Swap set al 80 % de aprobación")
"""),
("md", """
**Lectura:** con la misma tasa de aprobación (80 %), el modelo con TS ordenada aprueba una cartera con menos malos y más utilidad. El *swap set* lo hace concreto: los clientes que solo aprueba el modelo greedy tienen una tasa de malos mucho mayor que los que entran con el modelo ordenado. La fuga de información no es un detalle técnico: **cuesta dinero**.

## 4. Prediction shift y ordered boosting (sección 4)

El mismo problema de las TS aparece **dentro del boosting**, aunque no haya categóricas. En la iteración $t$, el residuo (gradiente) del cliente $k$ se calcula con $F^{t-1}$, un modelo que fue entrenado **usando a $k$**. Para ese cliente, el modelo ya "sabe" parte de la respuesta: el residuo es más pequeño de lo que sería en un cliente nuevo. La distribución de $F^{t-1}(x_k) \\mid x_k$ en entrenamiento difiere de la de un cliente nuevo; el paper lo llama **prediction shift**. Los árboles siguientes se ajustan a gradientes sesgados.

### 4.1 El prediction shift en la cartera
Entrenamos un XGBoost (profundidad 6, sin early stopping) con las 31 variables y comparamos, iteración a iteración, los residuos $y - p$ de los clientes de entrenamiento con los de clientes que el modelo nunca vio (2024).
"""),
("code", """
X_tr_o, X_va_o = mods_ts["ordenada"][1][0], mods_ts["ordenada"][1][1]
gb = xgb.XGBClassifier(n_estimators=400, learning_rate=0.1, max_depth=6, subsample=1.0, enable_categorical=True).fit(X_tr_o, y)
filas = []
for t_ in [1, 5, 10, 25, 50, 100, 200, 400]:
    for nombre, X_, y_ in [("entrenamiento (vistos)", X_tr_o, y), ("2024 (nuevos)", X_va_o, va.TARGET.values)]:
        p_ = gb.predict_proba(X_, iteration_range=(0, t_))[:, 1]; r_ = y_ - p_
        filas.append({"árboles": t_, "muestra": nombre, "PD media de los malos": p_[y_ == 1].mean(), "PD media de los buenos": p_[y_ == 0].mean(), "residuo medio de los malos": r_[y_ == 1].mean(), "|residuo| medio": np.abs(r_).mean()})
shift = pd.DataFrame(filas)
fig, ax = plt.subplots(1, 2, figsize=(16, 4.4))
for nombre, c in [("entrenamiento (vistos)", ROJO), ("2024 (nuevos)", AZUL)]:
    d_ = shift[shift.muestra == nombre]
    ax[0].plot(d_["árboles"], d_["residuo medio de los malos"], "o-", color=c, lw=2, label=nombre); ax[1].plot(d_["árboles"], d_["PD media de los malos"] * 100, "o-", color=c, lw=2, label=nombre)
for a_ in ax: a_.set_xscale("log"); a_.set_xlabel("árboles"); a_.legend()
ax[0].set_ylabel("residuo medio de los malos (y − p)"); ax[0].set_title("El gradiente de un cliente visto es más chico")
ax[1].set_ylabel("PD media de los malos (%)"); ax[1].set_title("F(x) | x en entrenamiento ≠ F(x) | x en clientes nuevos"); plt.tight_layout(); plt.show()
shift.pivot(index="árboles", columns="muestra", values=["residuo medio de los malos", "PD media de los malos"]).style.format("{:.3f}")
"""),
("md", """
**Lectura:** en las primeras iteraciones los residuos de los malos son iguales en ambas muestras. A medida que se agregan árboles, el modelo "reconoce" a los malos que ya vio: su PD sube mucho más que la de malos nuevos con características similares, y su residuo se achica. Los árboles siguientes se entrenan con estos residuos encogidos, que **no representan** lo que el modelo enfrentará en producción. Eso es el prediction shift: no es solo sobreajuste al final, es un sesgo en el **gradiente** durante todo el entrenamiento.

### 4.2 Teorema 1: el sesgo es de orden $1/n$
**Teorema 1** (versión simplificada): con $y = c_1 x^1 + c_2 x^2$, $x^1, x^2 \\sim$ Bernoulli(½) independientes, pérdida cuadrática y dos *stumps*:
1. Si cada stump se entrena con una muestra **independiente** de tamaño $n$, el modelo es insesgado (salvo un término exponencialmente pequeño).
2. Si ambos usan la **misma** muestra, $E[F(x)] = f^*(x) - \\frac{c_2}{n-1}\\left(x^2 - \\tfrac{1}{2}\\right) + O(2^{-n})$.

Lo verificamos por simulación.
"""),
("code", """
rng = np.random.default_rng(0); c1, c2, n, R = 2.0, 1.0, 15, 40000

def stump(X, r):                                   # mejor partición sobre una de las dos variables binarias
    mejor = None
    for j in range(2):
        m = X[:, j] == 1
        if m.all() or (~m).all(): continue
        v1, v0 = r[m].mean(), r[~m].mean(); sse = ((r - np.where(m, v1, v0)) ** 2).sum()
        if mejor is None or sse < mejor[0]: mejor = (sse, j, v0, v1)
    return mejor

pred = lambda Z, s: np.where(Z[:, s[1]] == 1, s[3], s[2])
grid = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]); verdad = c1 * grid[:, 0] + c2 * grid[:, 1]

def sesgo_sim(n, R, seed=0, c2=c2):
    r_ = np.random.default_rng(seed); ac = {"misma muestra": np.zeros(4), "muestras independientes": np.zeros(4)}; cnt = 0
    for _ in range(R):
        X = r_.integers(0, 2, (n, 2)); yv = c1 * X[:, 0] + c2 * X[:, 1]
        X2 = r_.integers(0, 2, (n, 2)); y2 = c1 * X2[:, 0] + c2 * X2[:, 1]
        s1 = stump(X, yv)
        if s1 is None: continue
        s2, s2b = stump(X, yv - pred(X, s1)), stump(X2, y2 - pred(X2, s1))
        if s2 is None or s2b is None: continue
        ac["misma muestra"] += pred(grid, s1) + pred(grid, s2); ac["muestras independientes"] += pred(grid, s1) + pred(grid, s2b); cnt += 1
    v_ = c1 * grid[:, 0] + c2 * grid[:, 1]
    return pd.DataFrame({k: v / cnt - v_ for k, v in ac.items()}, index=["x=(0,0)", "x=(0,1)", "x=(1,0)", "x=(1,1)"]), cnt

sesgo, cuenta = sesgo_sim(n, R)
sesgo["teorema 1: −c₂(x²−½)/(n−1)"] = -c2 * (grid[:, 1] - 0.5) / (n - 1)
print(f"Sesgo del modelo E[F(x)] − f*(x), n = {n}, {cuenta:,} réplicas")
display(sesgo.style.format("{:+.4f}"))
filas = []
for n_ in [5, 15, 50, 200]:
    b_, _ = sesgo_sim(n_, 20000, seed=n_)
    filas.append({"n": n_, "1/(n−1)": 1 / (n_ - 1), "sesgo |·| misma muestra": b_["misma muestra"].abs().mean(), "sesgo |·| independientes": b_["muestras independientes"].abs().mean(), "teorema 1": c2 * 0.5 / (n_ - 1)})
sweep_n = pd.DataFrame(filas).set_index("n")
fig, ax = plt.subplots(figsize=(8.5, 4.4))
ax.plot(sweep_n["1/(n−1)"], sweep_n["sesgo |·| misma muestra"], "o-", color=ROJO, lw=2, label="misma muestra (simulación)")
ax.plot(sweep_n["1/(n−1)"], sweep_n["teorema 1"], "k--", lw=1.5, label="teorema 1: c₂/(2(n−1))")
ax.plot(sweep_n["1/(n−1)"], sweep_n["sesgo |·| independientes"], "s-", color=VERDE, lw=2, label="muestras independientes")
for n_, r_ in sweep_n.iterrows(): ax.annotate(f"n = {n_}", (r_["1/(n−1)"], r_["sesgo |·| misma muestra"]), textcoords="offset points", xytext=(6, -12))
ax.set_xlabel("1/(n − 1)"); ax.set_ylabel("sesgo medio absoluto"); ax.legend(); ax.set_title("El prediction shift crece linealmente con 1/(n−1)"); plt.show()
sweep_n.style.format("{:.4f}")
"""),
("md", """
**Lectura:** reutilizar los mismos datos para calcular los residuos y ajustar el siguiente árbol produce exactamente el sesgo que predice el teorema (±0,036 con $n = 15$); con muestras independientes el sesgo desaparece. El sesgo cae como $1/(n-1)$: con 5 casos es de 0,14 y con 200 casos de 0,0025. Por eso importa más en **muestras pequeñas** (segmentos nuevos, productos recién lanzados, carteras de nicho) y en las **hojas pequeñas** de cualquier árbol.

### 4.3 Algoritmo 1: ordered boosting
La solución es la misma idea de la ordered TS: el residuo del cliente $\\sigma(j)$ se calcula con un modelo $M_{j-1}$ entrenado **solo con los clientes anteriores** en la permutación.

1. Generar una permutación aleatoria $\\sigma$ de los $n$ clientes.
2. Mantener $n$ modelos de soporte $M_1, \\dots, M_n$; $M_i$ se entrena con los primeros $i$ clientes.
3. En cada iteración, el residuo de $\\sigma(j)$ es $r_j = y_j - M_{j-1}(x_j)$: un modelo que **nunca vio** a ese cliente.
4. Ajustar el árbol con esos residuos insesgados y actualizar los modelos de soporte: el valor de cada hoja para $M_i$ es el promedio de los residuos de los primeros $i$ clientes que caen en ella.

Mantener $n$ modelos es inviable con datos grandes; CatBoost usa una aproximación: modelos de soporte solo en prefijos de tamaño $2^j$ ($O(\\log n)$ modelos), **varias permutaciones** y la **misma** permutación para las TS y para el boosting, de modo que ambos usan solo "el pasado". En la librería es `boosting_type="Ordered"`; el modo `"Plain"` es el boosting estándar (con ordered TS para las categóricas).

### 4.4 Ordered boosting desde cero (versión exacta, con $n$ modelos de soporte)
Con pocos datos sí podemos programar la versión exacta. Simulamos una regresión $y = \\sin(2\\pi x) + \\varepsilon$ con $n = 60$ y comparamos el boosting clásico con el ordenado (100 árboles de profundidad 2, $\\eta = 0{,}1$).
"""),
("code", """
from sklearn.tree import DecisionTreeRegressor
def boosting_plain(X, y_, Xt, M=100, lr=0.1):
    F, Ft = np.zeros(len(y_)), np.zeros(len(Xt))
    for _ in range(M):
        h = DecisionTreeRegressor(max_depth=2, random_state=0).fit(X, y_ - F); F += lr * h.predict(X); Ft += lr * h.predict(Xt)
    return F, Ft
def boosting_ordenado(X, y_, Xt, M=100, lr=0.1):
    n_ = len(y_); S = np.zeros((n_ + 1, n_)); Ft = np.zeros(len(Xt))           # S[i, k]: modelo M_i (primeros i clientes) evaluado en el cliente k
    previo = np.tril(np.ones((n_ + 1, n_)), -1).astype(bool)                     # previo[i, j] = True si el cliente j está entre los primeros i
    for _ in range(M):
        r = y_ - S[np.arange(n_), np.arange(n_)]                                 # residuo del cliente k con M_k: un modelo que nunca lo vio
        h = DecisionTreeRegressor(max_depth=2, random_state=0).fit(X, r)         # la estructura del árbol se elige con residuos honestos
        hoja, hoja_t = h.apply(X), h.apply(Xt); val = np.zeros((n_ + 1, h.tree_.node_count)); R_ = y_[None, :] - S
        for l in np.unique(hoja):
            w_ = previo & (hoja == l)[None, :]                                    # clientes previos que caen en la hoja l
            val[:, l] = np.where(w_.sum(1) > 0, (R_ * w_).sum(1) / np.maximum(w_.sum(1), 1), 0.0)   # cada M_i solo usa sus primeros i clientes
        S += lr * val[:, hoja]; Ft += lr * val[n_, hoja_t]
    return S[np.arange(n_), np.arange(n_)], S[n_], Ft                          # residuo "honesto", ajuste final en entrenamiento, prueba
f_true = lambda x: np.sin(2 * np.pi * x)
filas = []
for rep in range(100):
    r_ = np.random.default_rng(rep); x_ = r_.uniform(0, 1, 60); y_ = f_true(x_) + r_.normal(0, 0.5, 60)
    xt_ = r_.uniform(0, 1, 2000); yt_ = f_true(xt_) + r_.normal(0, 0.5, 2000)
    Fp, Ftp = boosting_plain(x_[:, None], y_, xt_[:, None]); Fh, Fo, Fto = boosting_ordenado(x_[:, None], y_, xt_[:, None])
    filas.append({"ECM prueba vs. f*: plain": np.mean((Ftp - f_true(xt_)) ** 2), "ECM prueba vs. f*: ordered": np.mean((Fto - f_true(xt_)) ** 2),
                  "residuo² entrenamiento: plain": np.mean((y_ - Fp) ** 2), "residuo² usado por ordered": np.mean((y_ - Fh) ** 2), "residuo² en clientes nuevos (plain)": np.mean((yt_ - Ftp) ** 2)})
ob = pd.DataFrame(filas)
display(ob.mean().to_frame("promedio de 100 réplicas (n = 60)").style.format("{:.4f}"))
print(f"Ordered tiene menor error de prueba en {(ob['ECM prueba vs. f*: ordered'] < ob['ECM prueba vs. f*: plain']).mean():.0%} de las réplicas")
fig, ax = plt.subplots(1, 2, figsize=(16, 4.4))
r_ = np.random.default_rng(0); x_ = np.sort(r_.uniform(0, 1, 60)); y_ = f_true(x_) + r_.normal(0, 0.5, 60); xg_ = np.linspace(0, 1, 300)
_, Ftp = boosting_plain(x_[:, None], y_, xg_[:, None]); _, _, Fto = boosting_ordenado(x_[:, None], y_, xg_[:, None])
ax[0].scatter(x_, y_, color=GRIS, s=15); ax[0].plot(xg_, f_true(xg_), "k--", label="f* verdadera"); ax[0].plot(xg_, Ftp, color=ROJO, lw=2, label="plain"); ax[0].plot(xg_, Fto, color=VERDE, lw=2, label="ordered")
ax[0].legend(); ax[0].set_title("Una réplica: n = 60")
ax[1].boxplot([ob["residuo² entrenamiento: plain"], ob["residuo² usado por ordered"], ob["residuo² en clientes nuevos (plain)"]], tick_labels=["plain:\\nresiduos de entrenamiento", "ordered:\\nresiduos usados", "clientes nuevos"])
ax[1].axhline(0.25, color="k", ls=":", label="varianza del ruido (0,25)"); ax[1].legend(); ax[1].set_title("¿Qué tamaño de residuo ve el algoritmo?"); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** el panel derecho muestra el corazón del algoritmo. El boosting clásico calcula sus gradientes con residuos de entrenamiento **encogidos** (el modelo ya vio esos puntos): su residuo cuadrático medio queda muy por debajo de la varianza del ruido (0,25), mientras que en puntos nuevos es mucho mayor. Los residuos que usa el ordered boosting tienen el tamaño de la varianza del ruido: son **gradientes honestos**, porque cada uno viene de un modelo que no vio ese punto. Con 60 observaciones, eso se traduce en un menor error de prueba frente a la función verdadera en la gran mayoría de las réplicas. El costo: $n$ modelos de soporte, lo que obliga a la aproximación práctica de CatBoost.

### 4.5 Plain vs. Ordered en la cartera, según el tamaño de la muestra
El paper (tabla 3) muestra que el modo Ordered ayuda sobre todo en datasets pequeños. Lo comprobamos con submuestras de distinto tamaño (3 repeticiones por tamaño).
"""),
("code", """
filas = []
for n_ in [1000, 2000, 5000, 15000]:
    for s in range(3):
        sub = tr.sample(n_, random_state=s)
        for bt in ["Plain", "Ordered"]:
            t0 = time.time()
            m = CatBoostClassifier(iterations=2000, learning_rate=0.05, depth=6, od_type="Iter", od_wait=100, boosting_type=bt, verbose=0, random_seed=s, allow_writing_files=False)
            m.fit(Pool(sub[F], sub.TARGET, cat_features=CAT), eval_set=Pool(va[F], va.TARGET, cat_features=CAT), use_best_model=True)
            p = m.predict_proba(te[F])[:, 1]
            filas.append({"tamaño": n_, "repetición": s, "modo": bt, "AUC 2025": roc_auc_score(yt, p), "log-loss 2025": log_loss(yt, p), "segundos": time.time() - t0})
tam_bt = pd.DataFrame(filas)
peq = tam_bt.pivot_table(index="tamaño", columns="modo", values=["AUC 2025", "log-loss 2025", "segundos"], aggfunc="mean")
peq[("Δ AUC", "Ordered − Plain")] = peq[("AUC 2025", "Ordered")] - peq[("AUC 2025", "Plain")]
peq[("Ordered gana (de 3)", "")] = tam_bt.pivot_table(index=["tamaño", "repetición"], columns="modo", values="AUC 2025").pipe(lambda d: (d.Ordered > d.Plain).groupby(level=0).sum())
display(peq.style.format("{:.4f}").format({("segundos", "Plain"): "{:.1f}", ("segundos", "Ordered"): "{:.1f}", ("Ordered gana (de 3)", ""): "{:.0f}"}))
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.plot(peq.index, peq[("Δ AUC", "Ordered − Plain")] * 100, "o-", color=VERDE, lw=2.5); ax.axhline(0, color="k", lw=.8)
ax.set_xscale("log"); ax.set_xlabel("clientes de entrenamiento (escala log)"); ax.set_ylabel("Δ AUC 2025, Ordered − Plain (puntos)"); ax.set_title("La ganancia del ordered boosting según el tamaño de la muestra"); plt.show()
"""),
("md", """
**Lectura:** la ventaja del modo Ordered es pequeña y se concentra en las muestras chicas, en línea con la tabla 3 del paper (entre −0,6 % y +3,9 % de log-loss según el dataset). Con muestras grandes ambos modos convergen y Ordered solo agrega tiempo de entrenamiento. Regla práctica: **Ordered** para segmentos o productos con pocos miles de casos; **Plain** para carteras grandes.

## 5. CatBoost en la cartera completa

Además de las ordered TS, CatBoost:
- calcula varias **CTR** (*counter / target statistics*) por categórica: `Borders` (tasa de malos con prior), `Counter` (frecuencia del nivel), entre otras (`simple_ctr`);
- construye **combinaciones de categóricas** de forma codiciosa: al crecer el árbol combina las categóricas ya usadas con las nuevas (p. ej. agencia × canal), con sus propias TS (`max_ctr_complexity`);
- usa **varias permutaciones** para que las TS de los primeros clientes no tengan demasiada varianza;
- aplica **one-hot** solo a las categóricas con pocos niveles (`one_hot_max_size`).
"""),
("code", """
modelos, filas, P5 = {}, [], {}
for bt in ["Plain", "Ordered"]:
    t0 = time.time()
    m = CatBoostClassifier(iterations=3000, learning_rate=0.05, depth=6, eval_metric="Logloss", od_type="Iter", od_wait=150,
                           boosting_type=bt, verbose=0, random_seed=0, allow_writing_files=False)
    m.fit(Pool(tr[F], tr.TARGET, cat_features=CAT), eval_set=Pool(va[F], va.TARGET, cat_features=CAT), use_best_model=True)
    p = m.predict_proba(te[F])[:, 1]; modelos[bt] = m; P5[f"CatBoost ({bt})"] = p
    filas.append({"modelo": f"CatBoost ({bt})", "árboles": m.get_best_iteration(), "AUC 2025": roc_auc_score(yt, p), "log-loss 2025": log_loss(yt, p), "segundos": time.time() - t0})

def xcat(d, cols):
    return d[NUM + cols].assign(**{c: pd.Categorical(d[c], categories=sorted(app[c].unique())) for c in cols})
for nombre, cols in [("XGBoost categóricas nativas (todas)", CAT), ("XGBoost sin EMPLEADOR_ID", [c for c in CAT if c != "EMPLEADOR_ID"])]:
    t0 = time.time()
    mx = xgb.XGBClassifier(n_estimators=3000, learning_rate=0.03, max_depth=4, min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                           early_stopping_rounds=100, eval_metric="logloss", enable_categorical=True).fit(xcat(tr, cols), tr.TARGET, eval_set=[(xcat(va, cols), va.TARGET)], verbose=False)
    p = mx.predict_proba(xcat(te, cols))[:, 1]; P5[nombre] = p
    filas.append({"modelo": nombre, "árboles": mx.best_iteration, "AUC 2025": roc_auc_score(yt, p), "log-loss 2025": log_loss(yt, p), "segundos": time.time() - t0})
r = res_xgb_ts.loc["ordenada"]; P5["XGBoost + TS ordenada (sección 3)"] = P_ts["ordenada"]
filas.append({"modelo": "XGBoost + TS ordenada (sección 3)", "árboles": r["árboles"], "AUC 2025": r["AUC prueba 2025"], "log-loss 2025": log_loss(yt, P_ts["ordenada"]), "segundos": np.nan})
for nombre, (a_, ll_) in {"Scorecard WoE estándar (M4 S4)": (0.7776, 0.1959), "XGBoost + TS K-fold, ajustado y monotónico (M4 S4)": (0.8011, 0.1896)}.items():
    filas.append({"modelo": nombre, "árboles": np.nan, "AUC 2025": a_, "log-loss 2025": ll_, "segundos": np.nan})
comp = pd.DataFrame(filas).set_index("modelo")
display(comp.style.format({"árboles": "{:.0f}", "AUC 2025": "{:.4f}", "log-loss 2025": "{:.4f}", "segundos": "{:.1f}"}, na_rep="—"))
"""),
("md", """
**Lectura:**
- CatBoost con las categóricas en bruto supera a XGBoost con categóricas nativas por casi 2 puntos de AUC, sin preprocesamiento. El tratamiento nativo de XGBoost particiona por subconjuntos de categorías y sobreajusta con 3 000 empleadores; quitar EMPLEADOR_ID solo le resta 0,3 puntos: **no logra extraer su información**.
- Pero **XGBoost con TS ordenada** alcanza a CatBoost (incluso lo supera ligeramente, 0,798 vs. 0,795), igual que en la sesión 4 del Módulo 4, donde XGBoost con TS por K-fold, ajustado y monotónico, llegó a 0,801 con estas mismas 31 variables: la ventaja no es "magia" del algoritmo, sino un **tratamiento correcto de las categóricas**. CatBoost la ofrece por defecto, sin riesgo de fuga y sin código adicional; con otras librerías hay que implementarla (y es fácil hacerlo mal, como mostró la TS greedy).
- Los modos Plain y Ordered dan resultados equivalentes con 30 000 clientes (0,795 en ambos); Ordered tarda más del doble.
"""),
("code", """
m = modelos["Plain"]
imp = m.get_feature_importance(prettified=True).set_index("Feature Id")["Importances"].head(12)
inter = m.get_feature_importance(type="Interaction", prettified=True).head(8)
inter["par"] = [f"{F[int(a)]} × {F[int(b)]}" for a, b in zip(inter["First Feature Index"], inter["Second Feature Index"])]
fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
imp[::-1].plot.barh(ax=ax[0], color=AZUL); ax[0].set_title("Importancia (PredictionValuesChange)")
inter.set_index("par")["Interaction"][::-1].plot.barh(ax=ax[1], color=ORO); ax[1].set_title("Interacciones más fuertes")
plt.tight_layout(); plt.show()
pr = m.get_all_params()
print("simple_ctr:", pr.get("simple_ctr")); print("combinations_ctr:", pr.get("combinations_ctr"))
print("max_ctr_complexity:", pr.get("max_ctr_complexity"), "| one_hot_max_size:", pr.get("one_hot_max_size"), "| permutation_count:", pr.get("permutation_count"))
"""),
("md", """
**Lectura:** EMPLEADOR_ID pasa a ser una de las variables más importantes, algo que ningún otro tratamiento logró sin trabajo adicional. Los parámetros muestran las CTR usadas por defecto (`Borders` y `Counter`) y la complejidad máxima de las combinaciones.

**Cuidado en riesgo de crédito:** una TS de empleador o de agencia es una variable que **cambia con el tiempo** (un empleador puede deteriorarse). En producción, la tabla de TS se recalcula con cada reentrenamiento y su estabilidad (PSI) se monitorea como la de cualquier variable (Módulo 12). También conviene revisar la equidad: una agencia puede actuar como proxy de una zona geográfica.

### 5.1 Curvas ROC, valor de negocio y segmentos pequeños
"""),
("code", """
from sklearn.metrics import roc_curve
sel = {"CatBoost (Plain)": VERDE, "XGBoost categóricas nativas (todas)": ROJO, "XGBoost + TS ordenada (sección 3)": AZUL}
fig, ax = plt.subplots(1, 2, figsize=(16, 4.8))
for k, c in sel.items():
    f_, t_, _ = roc_curve(yt, P5[k]); ax[0].plot(f_, t_, color=c, lw=2, label=f"{k} (AUC {roc_auc_score(yt, P5[k]):.3f})")
ax[0].plot([0, 1], [0, 1], "k:", lw=.8); ax[0].set_xlabel("tasa de falsos positivos"); ax[0].set_ylabel("tasa de verdaderos positivos"); ax[0].legend(fontsize=9); ax[0].set_title("Curva ROC 2025")
util = np.where(yt == 0, MARGEN * monto, -PERDIDA * monto); filas = []
for k, c in sel.items():
    o = np.argsort(P5[k]); ap_ = np.arange(1, len(o) + 1) / len(o); ax[1].plot(ap_ * 100, np.cumsum(yt[o]) / np.arange(1, len(o) + 1) * 100, color=c, lw=2, label=k)
    a80 = P5[k] <= np.quantile(P5[k], .8); filas.append({"modelo": k, "tasa de malos (aprob. 80 %)": yt[a80].mean(), "utilidad 2025 aprob. 80 % (S/ MM)": util[a80].sum() / 1e6, "utilidad máxima (S/ MM)": np.cumsum(util[o]).max() / 1e6})
ax[1].set_xlim(20, 100); ax[1].set_ylim(0, 7); ax[1].set_xlabel("tasa de aprobación (%)"); ax[1].set_ylabel("tasa de malos de los aprobados (%)"); ax[1].legend(fontsize=9); ax[1].set_title("Misma aprobación, menos malos")
plt.tight_layout(); plt.show()
neg5 = pd.DataFrame(filas).set_index("modelo"); display(neg5.style.format({"tasa de malos (aprob. 80 %)": "{:.2%}", "utilidad 2025 aprob. 80 % (S/ MM)": "{:.2f}", "utilidad máxima (S/ MM)": "{:.2f}"}))
filas = []
for k in sel:
    for g_, msk in te.groupby(tam, observed=True).groups.items():
        ii = te.index.get_indexer(msk); filas.append({"modelo": k, "clientes del empleador en entrenamiento": g_, "clientes 2025": len(ii), "AUC": roc_auc_score(yt[ii], P5[k][ii]), "PD media": P5[k][ii].mean(), "tasa observada": yt[ii].mean()})
seg5 = pd.DataFrame(filas); seg5["clientes del empleador en entrenamiento"] = pd.Categorical(seg5["clientes del empleador en entrenamiento"], categories=tam.cat.categories, ordered=True)
seg5.pivot(index="clientes del empleador en entrenamiento", columns="modelo", values="AUC").style.format("{:.3f}").set_caption("AUC 2025 según el tamaño del empleador en el entrenamiento")
"""),
("md", """
**Lectura:** CatBoost y XGBoost con TS ordenada superan a XGBoost con categóricas nativas en toda la curva ROC y en la curva de aprobación: con 80 % de aprobación, menos malos y más utilidad. La tabla por tamaño de empleador muestra que la ventaja aparece en **todos** los segmentos, con las mayores diferencias en los empleadores nuevos y en los de 4 a 9 clientes, los que XGBoost nativo no sabe tratar (niveles que nunca vio o que sobreajustó con pocos clientes). CatBoost logra lo mismo que XGBoost con una TS ordenada programada a mano, sin escribir esa codificación.

### 5.2 Niveles nuevos: qué hace CatBoost con un empleador que no existía
"""),
("code", """
nuevos = te[~te.EMPLEADOR_ID.isin(set(tr.EMPLEADOR_ID))]
print(f"Clientes 2025 con empleador no visto en el entrenamiento: {len(nuevos):,} ({len(nuevos) / len(te):.1%}); tasa de malos {nuevos.TARGET.mean():.2%} vs. {yt.mean():.2%} del total")
cli = nuevos.iloc[[0]].copy(); filas = []
for emp_ in [cli.EMPLEADOR_ID.iloc[0], "EMPLEADOR_INEXISTENTE_123", tr.EMPLEADOR_ID.value_counts().index[0]]:
    c_ = cli.copy(); c_["EMPLEADOR_ID"] = emp_
    filas.append({"EMPLEADOR_ID asignado": emp_, "visto en entrenamiento": emp_ in set(tr.EMPLEADOR_ID), "PD CatBoost": modelos["Plain"].predict_proba(c_[F])[:, 1][0]})
display(pd.DataFrame(filas).style.format({"PD CatBoost": "{:.2%}"}).hide(axis="index"))
"""),
("md", """
**Lectura:** CatBoost no falla ni necesita un tratamiento especial: un nivel que no vio recibe las CTR del **prior** (como un empleador sin historia), y dos niveles nuevos distintos dan exactamente la misma PD. El scorecard necesita una regla explícita para "no visto" (normalmente el WoE del grupo "otros"), y un pipeline de XGBoost con codificación propia debe mantener la tabla de TS y su valor por defecto.

### 5.3 Fortalezas de CatBoost frente a los modelos anteriores (resumen de la sesión)

| Debilidad de los modelos anteriores | Qué hace CatBoost | Evidencia en esta cartera |
|---|---|---|
| One-hot y particiones nativas sobreajustan con miles de niveles | TS ordenadas (CTR) por categórica | XGBoost nativo 0,776 vs. CatBoost 0,795 (sección 5) |
| El scorecard agrupa los niveles pequeños en "otros" | Usa todos los niveles, encogidos hacia el prior | Mejor AUC fuera de tiempo con EMPLEADOR_ID solo (sección 2) |
| WoE por nivel, orden de Breiman y TS greedy filtran el target | TS ordenada: solo el pasado de una permutación | Greedy pierde 2,8 puntos de AUC en XGBoost (sección 3) |
| Gradientes sesgados (prediction shift) | Ordered boosting | Residuos honestos (sección 4.4); ventaja en muestras chicas (4.5) |
| Hay que programar y mantener la codificación | Categóricas en bruto, niveles nuevos al prior | Mismo resultado que XGBoost + TS bien hecha, sin código (5.2) |

## 6. Ejercicios
1. Repite la tabla de la sección 2 con $a = 0$ (sin prior). ¿Qué TS empeora más? ¿Por qué el prior es imprescindible en niveles pequeños?
2. Implementa una TS ordenada con **varias permutaciones** (promediando 4) y compara su varianza en los primeros 1 000 clientes de la permutación.
3. Repite la simulación del teorema 1 con $n = 15$ y $c_2 \\in \\{0{,}5;\\ 1;\\ 2;\\ 4\\}$ (usa `sesgo_sim(..., c2=...)`). ¿El sesgo es proporcional a $c_2$, como dice el teorema?
4. Entrena CatBoost con `one_hot_max_size=255`. ¿Qué pasa con AGENCIA_ID (180 niveles) y con el AUC?
5. Agrega `COMERCIO_ALIADO × CANAL` como variable explícita en XGBoost con TS ordenada. ¿Recupera la ventaja de las combinaciones de CatBoost?
6. En la sección 1.1, regulariza XGBoost con categóricas nativas (`max_cat_threshold`, `min_child_weight` y `reg_lambda`). ¿Se reduce la brecha entre entrenamiento y 2025? ¿Alcanza a la TS ordenada?
"""),
]

build(f"{M5}/notebooks/M05_S01_CatBoost_Target_Statistics_y_Ordered_Boosting.ipynb",
      "Módulo 5 · Sesión 1: CatBoost: variables categóricas, target statistics y ordered boosting",
      "Laboratorio: TS greedy, holdout, leave-one-out y ordenada desde cero; teorema 1 por simulación; Plain vs. Ordered; CatBoost vs. XGBoost",
      cells, execute=EXEC)
