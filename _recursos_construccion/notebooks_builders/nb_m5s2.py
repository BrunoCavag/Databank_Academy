from nbhelper import build, SETUP
import sys
M5 = sys.argv[1]
EXEC = len(sys.argv) < 3 or sys.argv[2] != "noexec"

cells = [
("md", """
## Objetivos de la sesión (2 horas)

1. **Árboles simétricos (oblivious)**: qué son, cómo se elige cada partición, en qué se diferencian de CART, de los árboles por niveles de XGBoost y de los árboles hoja a hoja de LightGBM, y por qué regularizan y aceleran la predicción.
2. **Hiperparámetros, funciones objetivo y métricas** de CatBoost: qué controla cada uno, cuándo usarlo, cómo se ajusta y cuánto se gana optimizándolos (antesala del Módulo 6, Optuna).
3. **CatBoost para PD**: restricciones monotónicas, dependencia parcial, calibración, SHAP, razones de rechazo, estabilidad y valor de negocio.
4. **Benchmarks independientes** XGBoost vs. CatBoost vs. LightGBM, con **réplicas** en German Credit, Taiwán y nuestra cartera.
5. **Innovaciones 2022-2026**: embeddings, texto, graph aggregated features y un **caso de uso**: estimar el rango de ingresos del cliente con MultiQuantile (capacidad de pago).

| Bloque | Tiempo | Contenido |
|---|---|---|
| 1 | 25 min | Árboles simétricos |
| 2 | 30 min | Hiperparámetros, funciones objetivo, métricas y optimización |
| 3 | 20 min | CatBoost para PD |
| 4 | 15 min | Benchmarks y réplicas |
| 5 | 20 min | Innovaciones y caso de uso |
| 6 | 10 min | Ejercicios |

**Datos:** las mismas 31 variables (17 numéricas, 11 categóricas y 3 de alta cardinalidad) y la misma partición temporal que la sesión 4 del Módulo 4 (entrenamiento 2022-2023, validación 2024, prueba 2025). Para las réplicas de benchmarks se usan además German Credit y Taiwan Default (UCI).
"""),
("code", SETUP + """
import time, json, xgboost as xgb, catboost, lightgbm as lgb
import warnings; warnings.filterwarnings("ignore")
from catboost import CatBoostClassifier, Pool
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
print("CatBoost", catboost.__version__, "| XGBoost", xgb.__version__, "| LightGBM", lgb.__version__)
app = pd.read_csv(DATA / "hc_application_sintetico.csv").drop_duplicates()
app["EDAD"] = -app.DAYS_BIRTH / 365.25
app["RCI"] = app.AMT_ANNUITY / (app.AMT_INCOME_TOTAL / 12)
app["ANTIG"] = np.where(app.DAYS_EMPLOYED == 365243, np.nan, -app.DAYS_EMPLOYED / 365.25)
app["PENSIONISTA"] = (app.DAYS_EMPLOYED == 365243).astype(int)
app["CREDITO_INGRESO"] = app.AMT_CREDIT / app.AMT_INCOME_TOTAL; app["PLAZO_APROX"] = app.AMT_CREDIT / app.AMT_ANNUITY; app["LTV"] = app.AMT_CREDIT / app.AMT_GOODS_PRICE
NUM = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EDAD", "RCI", "ANTIG", "PENSIONISTA", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
       "AMT_GOODS_PRICE", "CREDITO_INGRESO", "PLAZO_APROX", "LTV", "AMT_REQ_CREDIT_BUREAU_YEAR", "REGION_RATING_CLIENT", "CNT_CHILDREN"]      # las 17 numéricas de M4 S4
CAT = ["NAME_CONTRACT_TYPE", "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE", "CANAL", "AGENCIA_ID", "EMPLEADOR_ID", "COMERCIO_ALIADO"]   # las mismas 31 variables de M4 S4
for c in CAT: app[c] = app[c].fillna("Sin dato").astype(str)
F = NUM + CAT
tr = app[app.FECHA_SOLICITUD < "2024-01"].reset_index(drop=True)
va = app[(app.FECHA_SOLICITUD >= "2024-01") & (app.FECHA_SOLICITUD < "2025-01")].reset_index(drop=True)
te = app[app.FECHA_SOLICITUD >= "2025-01"].reset_index(drop=True)
yt = te.TARGET.values
pool = lambda d, cols=F: Pool(d[cols], d.TARGET, cat_features=[c for c in cols if c in CAT])
BASE = dict(iterations=3000, learning_rate=0.08, depth=6, od_type="Iter", od_wait=100, verbose=0, random_seed=0, allow_writing_files=False)
print(f"entrenamiento: {len(tr):,} | validación: {len(va):,} | prueba: {len(te):,}")
"""),
("md", """
## 1. Árboles simétricos (oblivious trees)

> *"CatBoost uses oblivious decision trees, where the same splitting criterion is used across an entire level of the tree. Such trees are balanced, less prone to overfitting, and allow speeding up prediction significantly at testing time."* — Prokhorenkova et al. (2018), sección 5, citando a Ferov y Modrý (2016) y a Gulin, Kuralenok y Pavlov (2011).

En un árbol simétrico, **todas** las ramas de un nivel usan la **misma** pregunta (variable y umbral). Un árbol de profundidad $d$ queda definido por $d$ condiciones y $2^d$ hojas, y la hoja de un cliente es un **número binario**:

$$\\text{hoja}(x) = \\sum_{l=0}^{d-1} 2^{l}\\, \\mathbb{1}\\{x_{j_l} > b_l\\}$$

Es una **tabla de decisión**: $d$ preguntas sí/no y una tabla de $2^d$ valores.

| | CART (Breiman, 1984) | XGBoost (por niveles, *depthwise*) | LightGBM (hoja a hoja, *leaf-wise*) | CatBoost (simétrico) |
|---|---|---|---|---|
| Pregunta en cada nodo | La mejor para ese nodo | La mejor para ese nodo | La mejor para ese nodo | **La misma para todo el nivel** |
| Cómo crece | Nodo a nodo, luego poda | Nivel a nivel hasta `max_depth` | Siempre la hoja de mayor ganancia, hasta `num_leaves` | Nivel a nivel, $d$ preguntas |
| Forma | Asimétrica | Asimétrica, balanceada en profundidad | Muy asimétrica (ramas profundas) | Perfectamente balanceada |
| Condiciones por árbol | Hasta $2^d - 1$ | Hasta $2^d - 1$ | `num_leaves` − 1 | **$d$** |
| Riesgo de sobreajuste | Alto | Medio | Alto con pocos datos | **Bajo** (regularización estructural) |
| Predicción | Recorrer el árbol (saltos) | Recorrer el árbol | Recorrer el árbol | $d$ comparaciones vectorizadas, sin saltos |

### 1.1 Un árbol de CatBoost por dentro
Entrenamos un modelo pequeño con 3 variables y leemos su primer árbol del modelo exportado en JSON.
"""),
("code", """
N3 = ["EXT_SOURCE_2", "EDAD", "RCI"]
m3 = CatBoostClassifier(iterations=50, depth=3, learning_rate=0.3, verbose=0, random_seed=0, allow_writing_files=False).fit(tr[N3], tr.TARGET)
import tempfile, os
ruta = os.path.join(tempfile.gettempdir(), "arbol_catboost.json"); m3.save_model(ruta, format="json"); J = json.load(open(ruta))
t0 = J["oblivious_trees"][0]
for l, s in enumerate(t0["splits"]):
    print(f"nivel {l}: {N3[s['float_feature_index']]} > {s['border']:.4f}   (peso 2^{l} = {2 ** l})")
hojas = pd.DataFrame({"hoja": range(8), "valor": t0["leaf_values"], "peso (casos)": t0["leaf_weights"]})
display(hojas.style.format({"valor": "{:+.4f}", "peso (casos)": "{:,.0f}"}))
X = te[N3].values; idx = np.zeros(len(X), int)
for l, s in enumerate(t0["splits"]): idx += (X[:, s["float_feature_index"]] > s["border"]).astype(int) << l
propio = np.array(t0["leaf_values"])[idx]
cb = m3.predict(te[N3], prediction_type="RawFormulaVal", ntree_end=1) - J["scale_and_bias"][1][0]
print("Predicción del primer árbol por índice binario = CatBoost:", np.allclose(propio, cb))
"""),
("md", """
**Lectura:** tres condiciones definen las 8 hojas; la predicción del árbol se reproduce exactamente con el índice binario. Algunas combinaciones pueden quedar vacías o con muy pocos casos (por ejemplo, dos condiciones sobre la misma variable): es el precio de la simetría.

### 1.2 Cómo se elige la pregunta de un nivel
En cada nivel, CatBoost evalúa cada candidato (variable, umbral) **en todas las hojas a la vez** y elige el que más mejora el ajuste del gradiente sumado sobre todas ellas. El paper (algoritmo 2, `BuildTree`) elige el árbol candidato $T_c$ que minimiza la distancia entre los valores de las hojas y el gradiente:

$$T = \\arg\\min_{T_c} \\sum_i \\big(\\Delta_{T_c}(x_i) - g_i\\big)^2$$

En la librería, la medida por defecto es `score_function="Cosine"` (similitud coseno entre el vector de gradientes y el de valores de las hojas); `"L2"` es la versión de la fórmula anterior. En XGBoost y LightGBM, en cambio, cada nodo maximiza **su propia** ganancia $\\frac{G_L^2}{H_L+\\lambda} + \\frac{G_R^2}{H_R+\\lambda} - \\frac{G^2}{H+\\lambda}$.

Programamos las tres políticas de crecimiento sobre el mismo gradiente (el de la primera iteración, $g_i = y_i - \\bar y$) con dos variables, EXT_SOURCE_2 y EDAD, y 8 hojas.
"""),
("code", """
X2 = tr[["EXT_SOURCE_2", "EDAD"]].fillna(tr[["EXT_SOURCE_2", "EDAD"]].median()).values; y2 = tr.TARGET.values
X2t = te[["EXT_SOURCE_2", "EDAD"]].fillna(tr[["EXT_SOURCE_2", "EDAD"]].median()).values
p_ini = y2.mean(); g2, h2, LAM = y2 - p_ini, p_ini * (1 - p_ini), 1.0          # -gradiente y Hessiano de la log-loss en el punto inicial
BORDES = [np.unique(np.quantile(X2[:, j], np.linspace(0.03, 0.97, 31))) for j in range(2)]
VAR = ["EXT2", "EDAD"]
def gan(G, n, GL, nL):
    return GL ** 2 / (nL * h2 + LAM) + (G - GL) ** 2 / ((n - nL) * h2 + LAM) - G ** 2 / (n * h2 + LAM)
def mejor_en(idx):
    best = (-np.inf, None, None)
    for j in range(2):
        for b in BORDES[j]:
            izq = X2[idx, j] <= b; nL = izq.sum()
            if 0 < nL < len(idx):
                v = gan(g2[idx].sum(), len(idx), g2[idx][izq].sum(), nL)
                if v > best[0]: best = (v, j, b)
    return best
def hoja_valor(idx): return g2[idx].sum() / (len(idx) * h2 + LAM)

def depthwise(prof=3):                                     # XGBoost / CART: cada nodo elige su propia pregunta
    hojas, conds = [np.arange(len(y2))], []
    for _ in range(prof):
        nuevas = []
        for idx in hojas:
            _, j, b = mejor_en(idx); conds.append((j, b)); izq = X2[idx, j] <= b; nuevas += [idx[izq], idx[~izq]]
        hojas = nuevas
    return hojas, conds
def lossguide(n_hojas=8):                                  # LightGBM: siempre parte la hoja de mayor ganancia
    hojas, conds = [np.arange(len(y2))], []
    while len(hojas) < n_hojas:
        cand = [mejor_en(idx) for idx in hojas]; k = int(np.argmax([c[0] for c in cand])); _, j, b = cand[k]
        idx = hojas.pop(k); izq = X2[idx, j] <= b; hojas += [idx[izq], idx[~izq]]; conds.append((j, b))
    return hojas, conds
def simetrico(prof=3):                                     # CatBoost: una pregunta para todo el nivel
    hojas, conds = [np.arange(len(y2))], []
    for _ in range(prof):
        best = (-np.inf, None, None)
        for j in range(2):
            for b in BORDES[j]:
                v = sum(gan(g2[idx].sum(), len(idx), g2[idx][X2[idx, j] <= b].sum(), (X2[idx, j] <= b).sum()) for idx in hojas if 0 < (X2[idx, j] <= b).sum() < len(idx))
                if v > best[0]: best = (v, j, b)
        _, j, b = best; conds.append((j, b)); hojas = [s for idx in hojas for s in (idx[X2[idx, j] <= b], idx[X2[idx, j] > b])]
    return hojas, conds
def a_regla(hojas):                                        # convierte las hojas en un predictor (por vecindad en las celdas)
    lab = np.empty(len(y2), int)
    for k, idx in enumerate(hojas): lab[idx] = k
    vals = np.array([hoja_valor(idx) for idx in hojas])
    from sklearn.tree import DecisionTreeClassifier
    t_ = DecisionTreeClassifier(random_state=0).fit(X2, lab)              # reproduce exactamente la partición
    return lambda Z: vals[t_.predict(Z)], vals
arboles, filas = {}, []
for nombre, f in [("Depthwise (XGBoost / CART)", depthwise), ("Lossguide (LightGBM)", lossguide), ("Simétrico (CatBoost)", simetrico)]:
    t0_ = time.time(); hojas, conds = f(); pred, vals = a_regla(hojas); arboles[nombre] = (pred, conds)
    filas.append({"política": nombre, "hojas": len(hojas), "hojas con < 1 % de los clientes": sum(len(i) < 0.01 * len(y2) for i in hojas), "condiciones distintas": len(set(conds)),
                  "AUC entrenamiento (1 árbol)": roc_auc_score(y2, pred(X2)), "AUC 2025 (1 árbol)": roc_auc_score(yt, pred(X2t)), "segundos": time.time() - t0_})
display(pd.DataFrame(filas).set_index("política").style.format({"AUC entrenamiento (1 árbol)": "{:.4f}", "AUC 2025 (1 árbol)": "{:.4f}", "segundos": "{:.1f}"}))
ge, ga = np.meshgrid(np.linspace(0.02, 0.85, 300), np.linspace(21, 69, 300)); G2 = np.c_[ge.ravel(), ga.ravel()]
fig, ax = plt.subplots(1, 3, figsize=(18, 4.8), sharey=True)
for a_, (nombre, (pred, conds)) in zip(ax, arboles.items()):
    z = pred(G2).reshape(ge.shape); im = a_.contourf(ge, ga, z, levels=20, cmap="RdYlGn_r")
    for j, b in set(conds):
        (a_.axvline if j == 0 else a_.axhline)(b, color="k", lw=.8, ls="--")
    a_.set_title(f"{nombre}\\n{len(set(conds))} condiciones distintas", fontsize=11); a_.set_xlabel("EXT_SOURCE_2")
ax[0].set_ylabel("EDAD"); fig.colorbar(im, ax=ax, label="valor de la hoja (−gradiente)", shrink=.85); plt.show()
"""),
("md", """
**Lectura:** con el mismo gradiente y 8 hojas, el árbol por niveles (XGBoost, CART) y el hoja a hoja (LightGBM) usan **7 condiciones distintas**, cada una elegida para su propio rectángulo (en este caso, con solo 8 hojas, LightGBM terminó partiendo las mismas hojas que el árbol por niveles; con más hojas sus ramas se vuelven más profundas y desiguales). El árbol simétrico usa solo **3 condiciones**, que atraviesan todo el plano: es una **cuadrícula**. Como árbol individual es **menos flexible**: su AUC es menor (0,696 frente a 0,716) y deja celdas con muy pocos clientes. Ese es el precio de la simetría; en el boosting, cientos de cuadrículas sumadas recuperan la flexibilidad, como muestra la sección 1.3.

### 1.3 Profundidad y sobreajuste según la política de crecimiento
Entrenamos CatBoost con las tres políticas (`SymmetricTree`, `Depthwise`, `Lossguide`) y profundidades de 2 a 10, con early stopping en 2024.
"""),
("code", """
filas = []
for gp in ["SymmetricTree", "Depthwise", "Lossguide"]:
    for d in [2, 4, 6, 8, 10]:
        kw = dict(iterations=2000, learning_rate=0.1, od_type="Iter", od_wait=80, verbose=0, random_seed=0, allow_writing_files=False, grow_policy=gp, depth=d)
        if gp == "Lossguide": kw["max_leaves"] = min(2 ** d, 64)
        t0_ = time.time(); m = CatBoostClassifier(**kw).fit(pool(tr), eval_set=pool(va), use_best_model=True)
        filas.append({"política": gp, "profundidad": d, "árboles": m.get_best_iteration(), "AUC entrenamiento": roc_auc_score(tr.TARGET, m.predict_proba(tr[F])[:, 1]),
                      "AUC 2025": roc_auc_score(yt, m.predict_proba(te[F])[:, 1]), "segundos": time.time() - t0_})
prof = pd.DataFrame(filas); prof["brecha"] = prof["AUC entrenamiento"] - prof["AUC 2025"]
fig, ax = plt.subplots(1, 2, figsize=(16, 4.4))
for gp, c in [("SymmetricTree", VERDE), ("Depthwise", ROJO), ("Lossguide", ORO)]:
    d_ = prof[prof["política"] == gp]
    ax[0].plot(d_.profundidad, d_["AUC 2025"], "o-", color=c, lw=2, label=gp); ax[1].plot(d_.profundidad, d_["brecha"], "o-", color=c, lw=2, label=gp)
ax[0].set_title("AUC 2025 según la profundidad"); ax[1].set_title("Brecha entrenamiento − 2025 (sobreajuste)")
for a_ in ax: a_.set_xlabel("profundidad"); a_.legend()
plt.tight_layout(); plt.show()
prof.pivot(index="profundidad", columns="política", values=["AUC 2025", "brecha", "árboles"]).style.format("{:.3f}").format({(("árboles", g)): "{:.0f}" for g in ["SymmetricTree", "Depthwise", "Lossguide"]})
"""),
("md", """
**Lectura:** en el boosting completo, los árboles simétricos logran el **mejor AUC 2025 en las profundidades 2 a 8**, y su AUC cae poco al aumentar la profundidad (0,795 con profundidad 2-4; 0,790 con 8). La brecha entre entrenamiento y 2025 crece con la profundidad en las tres políticas por igual: el árbol simétrico no memoriza menos, pero lo que aprende **generaliza mejor**. `Depthwise` es el que más se degrada con árboles profundos (0,779 con profundidad 10 y la mayor brecha). Regla práctica: con árboles simétricos, `depth` entre 4 y 6 es seguro; con árboles libres, la profundidad debe ajustarse con cuidado.

### 1.4 Velocidad de predicción
El segundo beneficio del paper: con $d$ comparaciones por árbol y sin saltos condicionales, la predicción se vectoriza. Dorogush, Ershov y Gulin (2018) reportan un *scorer* unas 25 veces más rápido que XGBoost y 60 veces más rápido que LightGBM.
"""),
("code", """
big = pd.concat([te] * 20, ignore_index=True)             # ~300 000 solicitudes
kw = dict(iterations=500, depth=6, learning_rate=0.08, verbose=0, random_seed=0, allow_writing_files=False)
modelos_v = {"CatBoost simétrico (prof. 6)": CatBoostClassifier(**kw).fit(pool(tr, NUM)),
             "CatBoost Depthwise (prof. 6)": CatBoostClassifier(**kw, grow_policy="Depthwise").fit(pool(tr, NUM)),
             "XGBoost (prof. 6)": xgb.XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.08, tree_method="hist").fit(tr[NUM], tr.TARGET),
             "LightGBM (63 hojas, prof. 6)": lgb.LGBMClassifier(n_estimators=500, num_leaves=63, max_depth=6, learning_rate=0.08, verbose=-1).fit(tr[NUM], tr.TARGET)}
tiempos = {}
for nombre, m in modelos_v.items():
    m.predict_proba(big[NUM].iloc[:1000]); t0_ = time.time(); [m.predict_proba(big[NUM]) for _ in range(3)]; tiempos[nombre] = (time.time() - t0_) / 3
vel = pd.Series(tiempos, name="segundos").to_frame(); vel["veces más lento que CatBoost simétrico"] = vel.segundos / vel.segundos.iloc[0]
vel["µs por solicitud"] = vel.segundos / len(big) * 1e6
display(vel.style.format({"segundos": "{:.3f}", "veces más lento que CatBoost simétrico": "{:.1f}", "µs por solicitud": "{:.2f}"}).set_caption(f"Predicción de {len(big):,} solicitudes con 500 árboles (2 núcleos)"))
fig, ax = plt.subplots(figsize=(10, 3.4)); ax.barh(vel.index[::-1], vel.segundos[::-1], color=[ORO, ROJO, GRIS, VERDE]); ax.set_xlabel("segundos para 300 000 solicitudes"); plt.show()
"""),
("md", """
**Lectura:** el árbol simétrico predice 300 000 solicitudes en menos de una décima de segundo: unas 18 veces más rápido que XGBoost y unas 60 veces más rápido que LightGBM, en línea con lo que reportan Dorogush, Ershov y Gulin (2018). El mismo CatBoost con `Depthwise` es 13 veces más lento: la velocidad viene de la **forma** del árbol, no de la librería. En originación digital (respuestas en milisegundos), en el recálculo masivo de la cartera para provisiones (Módulo 9) y en simulaciones de estrés, esta velocidad importa.

### 1.5 Fortalezas y costos del árbol simétrico

| Fortaleza | Por qué | Costo |
|---|---|---|
| Regularización estructural | Solo $d$ condiciones: el árbol no puede aislar un grupo pequeño en una rama | Cada árbol es menos flexible: se necesitan más árboles |
| Robustez a hiperparámetros | La profundidad casi no cambia el resultado (sección 1.3) | — |
| Predicción muy rápida | Índice binario con $d$ comparaciones, vectorizable en CPU y GPU | — |
| Interpretabilidad por árbol | Cada árbol es una tabla de decisión de $d$ preguntas | Hojas vacías o con pocos casos cuando dos niveles usan la misma variable |
| Buen ajuste con categóricas | Las combinaciones de CTR se construyen nivel a nivel sobre la misma estructura | Interacciones muy localizadas cuestan más niveles |
"""),
("md", """
## 2. Hiperparámetros, funciones objetivo y métricas

### 2.1 Mapa de los hiperparámetros principales

| Grupo | Hiperparámetro | Qué controla | Por defecto | Cuándo moverlo |
|---|---|---|---|---|
| Boosting | `iterations` | Número máximo de árboles | 1000 | Siempre con early stopping (`od_type`, `od_wait` o `early_stopping_rounds`) |
| Boosting | `learning_rate` | Tamaño de cada paso | automático según el tamaño de los datos | Menor η: más árboles y algo mejor; mayor η: más rápido |
| Boosting | `boosting_type` | `Plain` u `Ordered` (sesión 1) | depende de los datos | `Ordered` en muestras chicas |
| Árbol | `depth` | Profundidad del árbol simétrico ($2^d$ hojas) | 6 | 4-8; rara vez más de 10 |
| Árbol | `grow_policy` | `SymmetricTree`, `Depthwise`, `Lossguide` | SymmetricTree | Interacciones muy localizadas y datos grandes |
| Árbol | `max_leaves`, `min_data_in_leaf` | Tamaño de las hojas (solo Lossguide / Depthwise) | 31 / 1 | Con árboles no simétricos |
| Regularización | `l2_leaf_reg` | Penalización L2 de los valores de las hojas (λ) | 3 | Datos ruidosos, segmentos pequeños |
| Regularización | `random_strength` | Ruido en el puntaje de las particiones candidatas | 1 | Más ruido = árboles más diversos |
| Regularización | `model_size_reg` | Penaliza combinaciones de CTR que agrandan el modelo | 0,5 | Modelos muy grandes por categóricas |
| Muestreo | `bootstrap_type` | `MVS` (por gradiente), `Bayesian`, `Bernoulli`, `No` | MVS en CPU | Diversidad y velocidad |
| Muestreo | `subsample`, `bagging_temperature` | Fracción de filas (MVS, Bernoulli) o intensidad de los pesos bayesianos $w_i = (-\\log U_i)^t$ | 0,8 / 1 | Regularización por muestreo |
| Muestreo | `rsm` | Fracción de variables por partición (en CPU) | 1 | Muchas variables correlacionadas |
| Cuantización | `border_count` | Umbrales candidatos por variable numérica | 254 en CPU | Menos umbrales = más rápido |
| Categóricas | `one_hot_max_size` | Hasta cuántos niveles se usa one-hot | 2 | Categóricas con pocos niveles |
| Categóricas | `max_ctr_complexity` | Máximo de categóricas en una combinación | 4 | 1 desactiva las combinaciones |
| Categóricas | `simple_ctr`, `combinations_ctr` | Tipos de CTR (`Borders`, `Counter`…) y priors | Borders + Counter | Casos especiales |
| Hojas | `leaf_estimation_method`, `leaf_estimation_iterations` | Paso de Newton o de gradiente, y cuántos pasos por hoja | Newton; 10 pasos con Logloss | Rara vez |
| Puntaje | `score_function` | Criterio para elegir la partición: `Cosine` o `L2` | Cosine | Rara vez |
| Desbalance | `auto_class_weights`, `scale_pos_weight` | Pesos por clase (`Balanced`, `SqrtBalanced`) | ninguno | Clasificación pura; **no** si se necesita PD calibrada |
| Gobierno | `monotone_constraints`, `nan_mode` | Forma de la relación; dirección de los faltantes | — / Min | Modelos regulatorios |

### 2.2 Funciones objetivo (`loss_function`) y métricas (`eval_metric`, `custom_metric`)

| Tipo | Función objetivo | Caso en riesgo de crédito |
|---|---|---|
| Clasificación binaria | **`Logloss`** (por defecto), `CrossEntropy` (target entre 0 y 1), `Focal` (eventos raros) | PD; fraude |
| Multiclase | `MultiClass`, `MultiClassOneVsAll` | Estados de mora (al día, 30, 60, 90+) |
| Multietiqueta | `MultiLogloss`, `MultiCrossEntropy` | Varios eventos a la vez |
| Regresión | `RMSE`, `MAE`, `Huber`, `Quantile`, **`MultiQuantile`**, `Expectile`, `RMSEWithUncertainty`, `Poisson`, `Tweedie` | LGD, EAD, ingresos, número de atrasos |
| Supervivencia | `Cox`, `SurvivalAft` | Tiempo hasta el incumplimiento (vida de la PD, NIIF 9) |
| Ranking | `YetiRank`, `PairLogit`, `QueryRMSE` | Priorizar la cobranza o las ofertas |

Las **métricas** no se optimizan directamente, pero se usan para el early stopping (`eval_metric`) y para reportar (`custom_metric`): `AUC`, `PRAUC`, `NormalizedGini`, `BrierScore`, `Logloss`, `F1`, `Precision`, `Recall`, `MCC`, `Kappa`, `BalancedAccuracy`, entre otras.

Los valores por defecto reales dependen de la versión, de los datos y del número de iteraciones; los leemos del propio modelo (aquí, un modelo de referencia de solo 10 iteraciones: por eso elige un `learning_rate` de 0,5 y no usa combinaciones de categóricas; con 1 000 iteraciones, como en la sesión 1, elige un η cercano a 0,05 y `max_ctr_complexity = 4`):
"""),
("code", """
m_ref = CatBoostClassifier(iterations=10, verbose=0, random_seed=0, allow_writing_files=False).fit(pool(tr))
pr_ = m_ref.get_all_params()
claves = ["learning_rate", "depth", "grow_policy", "l2_leaf_reg", "random_strength", "model_size_reg", "bootstrap_type", "subsample", "rsm", "border_count", "one_hot_max_size",
          "max_ctr_complexity", "leaf_estimation_method", "leaf_estimation_iterations", "score_function", "boosting_type", "nan_mode", "loss_function", "eval_metric"]
pd.Series({k: pr_.get(k, "—") for k in claves}, name="valor por defecto (en estos datos)").to_frame()
"""),
("md", """
### 2.3 Tasa de aprendizaje y número de árboles
"""),
("code", """
curvas, filas = {}, []
for nombre, lr in [("η = 0,02", 0.02), ("η = 0,08 (base)", 0.08), ("η = 0,3", 0.3), ("automática", None)]:
    kw = {k: v for k, v in BASE.items() if k != "learning_rate"} | ({} if lr is None else {"learning_rate": lr})
    t0_ = time.time(); m = CatBoostClassifier(**kw).fit(pool(tr), eval_set=pool(va), use_best_model=True); seg = time.time() - t0_
    curvas[nombre] = m.get_evals_result()["validation"]["Logloss"]
    filas.append({"configuración": nombre, "η usado": m.get_all_params()["learning_rate"], "árboles": m.get_best_iteration(), "log-loss valid.": min(curvas[nombre]),
                  "AUC 2025": roc_auc_score(yt, m.predict_proba(te[F])[:, 1]), "segundos": seg})
display(pd.DataFrame(filas).set_index("configuración").style.format({"η usado": "{:.4f}", "árboles": "{:.0f}", "log-loss valid.": "{:.4f}", "AUC 2025": "{:.4f}", "segundos": "{:.0f}"}))
fig, ax = plt.subplots(figsize=(11, 4.2))
for (k, c_), col in zip(curvas.items(), [AZUL, VERDE, ROJO, ORO]): ax.plot(np.arange(1, len(c_) + 1), c_, color=col, lw=2, label=k)
ax.set_xscale("log"); ax.set_ylim(0.22, 0.245); ax.set_xlabel("árboles"); ax.set_ylabel("log-loss validación 2024"); ax.legend(); ax.set_title("Más pequeño el paso, más árboles y (algo) mejor mínimo"); plt.show()
"""),
("md", """
**Lectura:** el producto η × árboles es casi constante: con η = 0,02 se necesitan muchos más árboles para llegar a un mínimo parecido. Con η = 0,3 el mínimo llega en pocas iteraciones y es algo peor. Sin fijar η, CatBoost elige uno según el tamaño de los datos y el número de iteraciones. Regla práctica: fijar un η moderado (0,03-0,1) y dejar que el early stopping decida el número de árboles.

### 2.4 Cada hiperparámetro, uno a la vez
Partimos de la configuración base (profundidad 6, l2 = 3, η = 0,08) y movemos un parámetro por vez. Medimos la log-loss de validación 2024 (el criterio de optimización), el AUC y la PD media en 2025.
"""),
("code", """
grid = {"base (prof. 6, l2 = 3)": {}, "profundidad 4": {"depth": 4}, "profundidad 8": {"depth": 8},
        "l2_leaf_reg = 1": {"l2_leaf_reg": 1}, "l2_leaf_reg = 10": {"l2_leaf_reg": 10}, "l2_leaf_reg = 30": {"l2_leaf_reg": 30}, "l2_leaf_reg = 100": {"l2_leaf_reg": 100},
        "random_strength = 0": {"random_strength": 0}, "random_strength = 5": {"random_strength": 5},
        "Bayesian, temperatura 0": {"bootstrap_type": "Bayesian", "bagging_temperature": 0}, "Bayesian, temperatura 5": {"bootstrap_type": "Bayesian", "bagging_temperature": 5},
        "Bernoulli, subsample 0,5": {"bootstrap_type": "Bernoulli", "subsample": 0.5}, "sin remuestreo (No)": {"bootstrap_type": "No"}, "rsm = 0,5": {"rsm": 0.5},
        "border_count = 32": {"border_count": 32}, "one_hot_max_size = 255": {"one_hot_max_size": 255}, "max_ctr_complexity = 1": {"max_ctr_complexity": 1},
        "score_function = L2": {"score_function": "L2"}, "grow_policy = Depthwise": {"grow_policy": "Depthwise"}, "grow_policy = Lossguide": {"grow_policy": "Lossguide"},
        "auto_class_weights = Balanced": {"auto_class_weights": "Balanced"}}
filas = []
for nombre, extra in grid.items():
    t0_ = time.time(); m = CatBoostClassifier(**{**BASE, **extra}).fit(pool(tr), eval_set=pool(va), use_best_model=True)
    p = m.predict_proba(te[F])[:, 1]
    filas.append({"configuración": nombre, "árboles": m.get_best_iteration(), "log-loss valid.": m.get_best_score()["validation"]["Logloss"],
                  "AUC 2025": roc_auc_score(yt, p), "PD media 2025": p.mean(), "segundos": time.time() - t0_})
res_grid = pd.DataFrame(filas).set_index("configuración")
display(res_grid.style.format({"árboles": "{:.0f}", "log-loss valid.": "{:.4f}", "AUC 2025": "{:.4f}", "PD media 2025": "{:.2%}", "segundos": "{:.1f}"}).background_gradient(subset=["AUC 2025"], cmap="Greens"))
d_ = res_grid.drop(index="base (prof. 6, l2 = 3)").assign(dAUC=lambda q: (q["AUC 2025"] - res_grid.loc["base (prof. 6, l2 = 3)", "AUC 2025"]) * 100,
                                                       dLL=lambda q: (q["log-loss valid."] - res_grid.loc["base (prof. 6, l2 = 3)", "log-loss valid."]) * 1000)
fig, ax = plt.subplots(1, 2, figsize=(17, 6.2), sharey=True)
ax[0].barh(d_.index[::-1], d_.dAUC[::-1], color=[VERDE if v > 0 else ROJO for v in d_.dAUC[::-1]]); ax[0].axvline(0, color="k", lw=.8); ax[0].set_xlabel("Δ AUC 2025 vs. base (puntos)")
ax[1].barh(d_.index[::-1], d_.dLL[::-1], color=[VERDE if v < 0 else ROJO for v in d_.dLL[::-1]]); ax[1].axvline(0, color="k", lw=.8); ax[1].set_xlabel("Δ log-loss validación vs. base (× 1 000; negativo = mejor)")
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** CatBoost es poco sensible a la mayoría de sus hiperparámetros: casi todas las variaciones quedan dentro de unos ±0,2 puntos de AUC. Más regularización (`l2_leaf_reg` de 30 a 100, profundidad 4) mejora un poco la log-loss y el AUC. Empeoran: una temperatura bayesiana alta (−0,9 puntos), los árboles no simétricos (−0,5 a −0,7), el one-hot de las categóricas de muchos niveles (−0,4) y desactivar las combinaciones de categóricas (`max_ctr_complexity = 1`, −0,5): las CTR de combinaciones sí aportan en esta cartera. `auto_class_weights = "Balanced"` cuesta medio punto de AUC y, sobre todo, **infla la PD media** de 8 % a 36 % (la log-loss se dispara): sirve para clasificar, no para estimar una PD; si se usa, hay que recalibrar.

### 2.5 Función objetivo y métrica de early stopping
"""),
("code", """
filas, P_loss = [], {}
for nombre, extra in [("Logloss (base)", {}), ("Focal (α = 0,25; γ = 2)", {"loss_function": "Focal:focal_alpha=0.25;focal_gamma=2.0"}),
                      ("Logloss con early stopping por AUC", {"eval_metric": "AUC"}), ("Logloss + auto_class_weights = SqrtBalanced", {"auto_class_weights": "SqrtBalanced"})]:
    m = CatBoostClassifier(**{**BASE, **extra}).fit(pool(tr), eval_set=pool(va), use_best_model=True); p = m.predict_proba(te[F])[:, 1]; P_loss[nombre] = p
    filas.append({"configuración": nombre, "árboles": m.get_best_iteration(), "AUC 2025": roc_auc_score(yt, p), "log-loss 2025": log_loss(yt, p), "PD media 2025": p.mean(), "tasa observada": yt.mean()})
display(pd.DataFrame(filas).set_index("configuración").style.format({"árboles": "{:.0f}", "AUC 2025": "{:.4f}", "log-loss 2025": "{:.4f}", "PD media 2025": "{:.2%}", "tasa observada": "{:.2%}"}))
fig, ax = plt.subplots(figsize=(8, 5))
for (k, p_), c in zip(P_loss.items(), [AZUL, ROJO, VERDE, ORO]):
    d_ = pd.DataFrame({"p": p_, "y": yt}).assign(dec=lambda q: pd.qcut(q.p.rank(method="first"), 10, labels=False)).groupby("dec").mean()
    ax.plot(d_.p * 100, d_.y * 100, "o-", color=c, lw=2, label=k)
ax.plot([0, 40], [0, 40], "k--", lw=1); ax.set_xlabel("PD media predicha por decil (%)"); ax.set_ylabel("tasa observada 2025 (%)"); ax.legend(fontsize=9); ax.set_title("La función objetivo cambia la escala de la PD"); plt.show()
"""),
("md", """
**Lectura:** la `Focal` loss (pensada para eventos muy raros, como el fraude) ordena incluso un poco mejor (AUC 0,797), y los pesos por clase ordenan igual, pero sus "probabilidades" no son PD: la PD media sube a 19 % frente a 5,9 % observado y la log-loss empeora mucho. Para PD, la función objetivo correcta es `Logloss` (la verosimilitud Bernoulli del Módulo 2). Usar el AUC como métrica de early stopping aquí da prácticamente el mismo modelo; la log-loss es preferible porque vigila también la calibración.

### 2.6 Todas las métricas de un modelo
"""),
("code", """
m_base = CatBoostClassifier(**BASE, custom_metric=["AUC", "PRAUC", "BrierScore"]).fit(pool(tr), eval_set=pool(va), use_best_model=True)
METRICAS = ["Logloss", "AUC", "NormalizedGini", "PRAUC", "BrierScore", "F1", "Precision", "Recall", "MCC", "BalancedAccuracy"]
val = {mt: m_base.eval_metrics(pool(te), metrics=[mt], ntree_start=m_base.get_best_iteration())[mt][-1] for mt in METRICAS}
tipo = {"Logloss": "probabilidad (calibración + orden)", "AUC": "orden", "NormalizedGini": "orden (= 2·AUC − 1)", "PRAUC": "orden, foco en malos", "BrierScore": "probabilidad (calibración + orden)",
        "F1": "clasificación con umbral 0,5", "Precision": "clasificación con umbral 0,5", "Recall": "clasificación con umbral 0,5", "MCC": "clasificación con umbral 0,5", "BalancedAccuracy": "clasificación con umbral 0,5"}
pd.DataFrame({"valor 2025": val, "qué mide": tipo}).style.format({"valor 2025": "{:.4f}"})
"""),
("md", """
**Lectura:** en riesgo de crédito importan las métricas de **probabilidad** (log-loss, Brier) y de **orden** (AUC, Gini, PR-AUC). Las de clasificación (F1, precisión, recall, MCC) dependen de un umbral de 0,5 que no tiene sentido con una PD de 6 %: con ese umbral casi nadie es "malo". El umbral de decisión se fija con la economía del negocio (PD de equilibrio 12,1 %, Módulo 3), no con la métrica.

### 2.7 ¿Vale la pena optimizar? Una búsqueda aleatoria de 20 configuraciones
En el **Módulo 6** optimizaremos estos hiperparámetros con **optimización bayesiana (Optuna)**, que propone cada nueva configuración aprendiendo de las anteriores. Aquí usamos la versión más simple, una **búsqueda aleatoria**, para medir el beneficio de optimizar frente a los valores por defecto. El criterio es la log-loss de validación 2024; la prueba 2025 queda intacta.
"""),
("code", """
rs = np.random.default_rng(2027); filas, mejor_hasta = [], []
ESPACIO = lambda: {"depth": int(rs.integers(4, 11)), "learning_rate": float(np.exp(rs.uniform(np.log(0.02), np.log(0.2)))), "l2_leaf_reg": float(np.exp(rs.uniform(0, np.log(100)))),
                   "random_strength": float(rs.uniform(0, 5)), "bootstrap_type": "Bayesian", "bagging_temperature": float(rs.uniform(0, 3)),
                   "border_count": int(rs.choice([64, 128, 254])), "one_hot_max_size": int(rs.choice([2, 4, 10]))}
t0_ = time.time()
for k in range(20):
    cfg = ESPACIO(); m = CatBoostClassifier(**{**BASE, **cfg}).fit(pool(tr), eval_set=pool(va), use_best_model=True)
    ll = m.get_best_score()["validation"]["Logloss"]; filas.append(cfg | {"log-loss valid.": ll, "árboles": m.get_best_iteration(), "modelo": m})
    mejor_hasta.append(min(f["log-loss valid."] for f in filas))
print(f"20 configuraciones en {time.time() - t0_:.0f} s")
bus = pd.DataFrame(filas).sort_values("log-loss valid."); mejor = bus.iloc[0]
m_def = CatBoostClassifier(iterations=3000, od_type="Iter", od_wait=100, verbose=0, random_seed=0, allow_writing_files=False).fit(pool(tr), eval_set=pool(va), use_best_model=True)
comp_opt = {}
for nombre, m in [("valores por defecto de CatBoost", m_def), ("configuración base de la sesión", CatBoostClassifier(**BASE).fit(pool(tr), eval_set=pool(va), use_best_model=True)),
                  ("mejor de la búsqueda aleatoria", mejor["modelo"]), ("peor de la búsqueda aleatoria", bus.iloc[-1]["modelo"])]:
    p = m.predict_proba(te[F])[:, 1]
    comp_opt[nombre] = {"log-loss valid. 2024": m.get_best_score()["validation"]["Logloss"], "AUC 2025": roc_auc_score(yt, p), "log-loss 2025": log_loss(yt, p), "árboles": m.get_best_iteration()}
display(pd.DataFrame(comp_opt).T.style.format({"log-loss valid. 2024": "{:.4f}", "AUC 2025": "{:.4f}", "log-loss 2025": "{:.4f}", "árboles": "{:.0f}"}))
display(bus.drop(columns="modelo").head(5).style.format({"learning_rate": "{:.3f}", "l2_leaf_reg": "{:.1f}", "random_strength": "{:.2f}", "bagging_temperature": "{:.2f}", "log-loss valid.": "{:.4f}"}).hide(axis="index").set_caption("Las 5 mejores configuraciones"))
fig, ax = plt.subplots(1, 2, figsize=(16, 4.3))
ax[0].plot(np.arange(1, 21), [f["log-loss valid."] for f in filas], "o", color=GRIS, label="cada configuración"); ax[0].plot(np.arange(1, 21), mejor_hasta, "-", color=VERDE, lw=2.5, label="mejor hasta el momento")
ax[0].axhline(comp_opt["valores por defecto de CatBoost"]["log-loss valid. 2024"], color=ROJO, ls="--", label="valores por defecto")
ax[0].set_xlabel("configuración probada"); ax[0].set_ylabel("log-loss validación 2024"); ax[0].legend(fontsize=9); ax[0].set_title("Búsqueda aleatoria (en el Módulo 6: Optuna, bayesiana)")
ax[1].scatter(bus["depth"], bus["log-loss valid."], c=np.log10(bus["l2_leaf_reg"]), cmap="viridis", s=60); ax[1].set_xlabel("depth"); ax[1].set_ylabel("log-loss validación 2024"); ax[1].set_title("Cada punto, una configuración (color: log10 de l2_leaf_reg)")
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** la mejor configuración (árboles de profundidad 4, η = 0,028 y más de 1 200 árboles) mejora la log-loss de validación y sube el AUC 2025 de 0,796 a 0,798 frente a los valores por defecto. El beneficio existe pero es moderado: CatBoost ya es bueno por defecto. El mayor valor de optimizar es **evitar las malas configuraciones**: la peor de las 20 pierde más de 1 punto de AUC (0,785). La búsqueda también muestra que las cinco mejores usan árboles poco profundos o mucha regularización. En el Módulo 6, Optuna hará esta búsqueda de forma **bayesiana**: concentra las pruebas en las zonas prometedoras del espacio y suele encontrar una configuración igual o mejor con menos entrenamientos.
"""),
("md", """
## 3. CatBoost para PD

Un modelo de PD no solo debe discriminar: debe tener un comportamiento **defendible** (monotonicidad), una PD **calibrada**, explicaciones por cliente (**razones de rechazo**), estabilidad en el tiempo y valor de negocio medible. CatBoost trae todas esas herramientas.

### 3.1 Restricciones monotónicas
`monotone_constraints` obliga a que la PD sea no creciente en los scores externos y no decreciente en la RCI, como exige un comité de riesgos.
"""),
("code", """
mono = {"EXT_SOURCE_1": -1, "EXT_SOURCE_2": -1, "EXT_SOURCE_3": -1, "RCI": 1}
m_mono = CatBoostClassifier(**BASE, monotone_constraints=mono).fit(pool(tr), eval_set=pool(va), use_best_model=True)
m_libre = CatBoostClassifier(**BASE).fit(pool(tr), eval_set=pool(va), use_best_model=True)
for nombre, m in [("sin restricciones", m_libre), ("monotónico", m_mono)]:
    print(f"CatBoost {nombre:18s} AUC 2025 = {roc_auc_score(yt, m.predict_proba(te[F])[:, 1]):.4f}")
# curva ICE de un cliente al variar la RCI
cli = te.iloc[[7]].copy(); rci = np.linspace(0, 2, 60); rep = pd.concat([cli] * 60, ignore_index=True); rep["RCI"] = rci
plt.figure(figsize=(9, 3.8))
plt.plot(rci, m_libre.predict_proba(rep[F])[:, 1], color=GRIS, label="sin restricción"); plt.plot(rci, m_mono.predict_proba(rep[F])[:, 1], color=ROJO, lw=2, label="monotónica (RCI ↑)")
plt.xlabel("RCI"); plt.ylabel("PD del cliente"); plt.legend(); plt.title("Curva ICE: PD de un cliente al variar la RCI"); plt.show()
"""),
("code", """
# Dependencia parcial (promedio sobre 400 clientes de 2025) con y sin restricciones
mu = te.sample(400, random_state=1)
fig, ax = plt.subplots(1, 3, figsize=(17, 4))
for a_, (v, rango) in zip(ax, [("EXT_SOURCE_2", (0.05, 0.8)), ("RCI", (0.05, 1.5)), ("EDAD", (22, 65))]):
    gx = np.linspace(*rango, 25)
    for m, c, lab in [(m_libre, GRIS, "sin restricción"), (m_mono, ROJO, "monotónico")]:
        pdp = [m.predict_proba(mu.assign(**{v: x})[F])[:, 1].mean() for x in gx]; a_.plot(gx, np.array(pdp) * 100, color=c, lw=2, label=lab)
    a_.set_xlabel(v); a_.set_title(f"Dependencia parcial: {v}")
ax[0].set_ylabel("PD media (%)"); ax[0].legend(); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** sin restricciones, la PD puede bajar en algunos tramos donde sube la RCI (ruido de los datos); con la restricción, la relación es siempre coherente. En promedio (dependencia parcial) ambos modelos coinciden en la forma, y el costo en AUC es pequeño. La edad, sin restricción, conserva su forma no lineal.

### 3.2 Calibración
Como en los Módulos 3 y 4, 2025 es un año más benigno: la PD del modelo sobreestima el riesgo. Recalibramos con Platt en el 1S-2025 y evaluamos en el 2S-2025.
"""),
("code", """
s1, s2 = (te.FECHA_SOLICITUD < "2025-07").values, (te.FECHA_SOLICITUD >= "2025-07").values
raw = m_mono.predict(te[F], prediction_type="RawFormulaVal")
platt = LogisticRegression(C=1e6).fit(raw[s1].reshape(-1, 1), yt[s1])
p_orig, p_cal = m_mono.predict_proba(te[F])[:, 1], platt.predict_proba(raw.reshape(-1, 1))[:, 1]
display(pd.DataFrame({"PD media": [p_orig[s2].mean(), p_cal[s2].mean()], "tasa observada": [yt[s2].mean()] * 2,
              "log-loss": [log_loss(yt[s2], p_orig[s2]), log_loss(yt[s2], p_cal[s2])], "AUC": [roc_auc_score(yt[s2], p_orig[s2]), roc_auc_score(yt[s2], p_cal[s2])]},
             index=["CatBoost monotónico", "+ Platt"]).style.format({"PD media": "{:.2%}", "tasa observada": "{:.2%}", "log-loss": "{:.4f}", "AUC": "{:.4f}"}))
fig, ax = plt.subplots(figsize=(7.5, 5))
for p_, c, lab in [(p_orig, GRIS, "CatBoost monotónico"), (p_cal, VERDE, "+ Platt (1S-2025)")]:
    d_ = pd.DataFrame({"p": p_[s2], "y": yt[s2]}).assign(dec=lambda q: pd.qcut(q.p.rank(method="first"), 10, labels=False)).groupby("dec").mean()
    ax.plot(d_.p * 100, d_.y * 100, "o-", color=c, lw=2, label=lab)
ax.plot([0, 35], [0, 35], "k--", lw=1); ax.set_xlabel("PD media predicha por decil (%)"); ax.set_ylabel("tasa observada 2S-2025 (%)"); ax.legend(); ax.set_title("Calibración por deciles (2S-2025)"); plt.show()
"""),
("md", """
**Lectura:** Platt corrige el nivel de la PD sin cambiar el orden (el AUC no cambia) y mejora la log-loss; la curva por deciles se acerca a la diagonal en todo el rango.

### 3.3 Explicaciones: SHAP y razones de rechazo
`get_feature_importance(type="ShapValues")` calcula valores SHAP exactos para árboles: la suma de las contribuciones más el valor base es el log-odds predicho.
"""),
("code", """
shap = m_mono.get_feature_importance(pool(te.iloc[:3]), type="ShapValues")      # última columna = valor esperado
contrib = pd.DataFrame(shap[:, :-1].T, index=F, columns=["cliente 1", "cliente 2", "cliente 3"])
print("Suma de SHAP + base = log-odds predicho:", np.allclose(shap.sum(1), m_mono.predict(te[F].iloc[:3], prediction_type="RawFormulaVal")))
contrib.loc[contrib.abs().max(axis=1).sort_values(ascending=False).index[:8]].style.format("{:+.3f}")
"""),
("code", """
mu2 = te.sample(2000, random_state=3).reset_index(drop=True)
sh = m_mono.get_feature_importance(pool(mu2), type="ShapValues")
glob = pd.Series(np.abs(sh[:, :-1]).mean(0), index=F).sort_values(ascending=True).tail(12)
p_mu2 = m_mono.predict_proba(mu2[F])[:, 1]; k = int(np.argsort(p_mu2)[-25])                       # un cliente de PD alta (rechazado)
razones = pd.Series(sh[k, :-1], index=F).sort_values(ascending=False)
fig, ax = plt.subplots(1, 2, figsize=(17, 4.8))
ax[0].barh(glob.index, glob.values, color=AZUL); ax[0].set_title("Importancia global: media de |SHAP| (2 000 clientes de 2025)"); ax[0].set_xlabel("log-odds")
top = pd.concat([razones.head(5), razones.tail(3)])
ax[1].barh(top.index[::-1], top.values[::-1], color=[ROJO if v > 0 else VERDE for v in top.values[::-1]]); ax[1].axvline(0, color="k", lw=.8)
ax[1].set_title(f"Cliente rechazado: PD {p_mu2[k]:.1%} (base {1 / (1 + np.exp(-sh[k, -1])):.1%})"); ax[1].set_xlabel("contribución al log-odds")
plt.tight_layout(); plt.show()
print("Razones de rechazo (las 4 que más suben la PD):")
for v_, c_ in razones.head(4).items(): print(f"  {v_:22s} = {mu2.loc[k, v_]!s:>14}   contribución {c_:+.3f}")
"""),
("md", """
**Lectura:** globalmente, los scores externos y EMPLEADOR_ID son las variables que más mueven la PD. Para el cliente rechazado, SHAP entrega las **razones de rechazo** en el orden de su contribución, incluidas las categóricas de alta cardinalidad (empleador, agencia), lo que facilita explicar la decisión al cliente y al regulador. En el Módulo 7 profundizaremos en SHAP, PDP e ICE.

### 3.4 Comparación final, valor de negocio y estabilidad
"""),
("code", """
filas, Pc = [], {}
def reg(nombre, p, seg):
    Pc[nombre] = p; filas.append({"modelo": nombre, "AUC 2025": roc_auc_score(yt, p), "Gini": 2 * roc_auc_score(yt, p) - 1, "log-loss": log_loss(yt, p), "segundos": seg})
t0_ = time.time(); m = CatBoostClassifier(**BASE).fit(pool(tr), eval_set=pool(va), use_best_model=True); reg("CatBoost (categóricas en bruto)", m.predict_proba(te[F])[:, 1], time.time() - t0_)
reg("CatBoost monotónico", m_mono.predict_proba(te[F])[:, 1], np.nan)
t0_ = time.time(); m = CatBoostClassifier(**BASE).fit(pool(tr, NUM), eval_set=pool(va, NUM), use_best_model=True); reg("CatBoost solo numéricas", m.predict_proba(te[NUM])[:, 1], time.time() - t0_)
xc = lambda d: d[F].assign(**{c: pd.Categorical(d[c], categories=sorted(app[c].unique())) for c in CAT})
t0_ = time.time()
mx = xgb.XGBClassifier(n_estimators=3000, learning_rate=0.03, max_depth=4, min_child_weight=5, subsample=0.8, colsample_bytree=0.8, early_stopping_rounds=100,
                       eval_metric="logloss", enable_categorical=True).fit(xc(tr), tr.TARGET, eval_set=[(xc(va), va.TARGET)], verbose=False)
reg("XGBoost (categóricas nativas)", mx.predict_proba(xc(te))[:, 1], time.time() - t0_)
comp = pd.DataFrame(filas).set_index("modelo")
# Referencias de M4 S4: mismas 31 variables y misma prueba 2025
comp.loc["Scorecard WoE estándar (M4 S4)"] = [0.7776, 0.5552, 0.1959, np.nan]
comp.loc["Scorecard WoE + target statistics (M4 S4)"] = [0.7990, 0.5981, 0.1889, np.nan]
comp.loc["XGBoost + TS K-fold, ajustado y monotónico (M4 S4)"] = [0.8011, 0.6021, 0.1896, np.nan]
display(comp.style.format({"AUC 2025": "{:.4f}", "Gini": "{:.4f}", "log-loss": "{:.4f}", "segundos": "{:.1f}"}, na_rep="—"))
MARGEN, PERDIDA = 0.0825, 0.60; monto = te.AMT_CREDIT.values; util = np.where(yt == 0, MARGEN * monto, -PERDIDA * monto); filas = []
for k_ in ["CatBoost (categóricas en bruto)", "CatBoost monotónico", "XGBoost (categóricas nativas)", "CatBoost solo numéricas"]:
    p_ = Pc[k_]; ap = p_ <= np.quantile(p_, 0.8)
    filas.append({"modelo": k_, "tasa de malos (aprob. 80 %)": yt[ap].mean(), "utilidad 2025 (S/ MM)": util[ap].sum() / 1e6})
display(pd.DataFrame(filas).set_index("modelo").style.format({"tasa de malos (aprob. 80 %)": "{:.2%}", "utilidad 2025 (S/ MM)": "{:.2f}"}).set_caption("Valor de negocio al 80 % de aprobación"))
"""),
("code", """
# Estabilidad (PSI) del score entre validación 2024 y prueba 2025, por deciles de 2024
def psi(a, b, k=10):
    cortes = np.quantile(a, np.linspace(0, 1, k + 1)); cortes[0], cortes[-1] = -np.inf, np.inf
    pa, pb = np.histogram(a, cortes)[0] / len(a), np.histogram(b, cortes)[0] / len(b)
    return np.sum((pb - pa) * np.log(pb / pa)), pa, pb
p_va = m_mono.predict_proba(va[F])[:, 1]; valor_psi, pa, pb = psi(p_va, Pc["CatBoost monotónico"])
fig, ax = plt.subplots(figsize=(10, 3.8)); xx = np.arange(10)
ax.bar(xx - .2, pa * 100, .4, color=GRIS, label="2024 (validación)"); ax.bar(xx + .2, pb * 100, .4, color=AZUL, label="2025 (prueba)")
ax.set_xticks(xx); ax.set_xticklabels([f"D{i + 1}" for i in xx]); ax.set_ylabel("% de clientes"); ax.legend(); ax.set_title(f"Distribución del score por deciles de 2024: PSI = {valor_psi:.3f}"); plt.show()
print(f"PSI = {valor_psi:.3f}  (< 0,10 estable; 0,10-0,25 monitorear; > 0,25 inestable)")
"""),
("md", """
**Lectura:** con las mismas 31 variables y la misma prueba 2025 que el Módulo 4, CatBoost con las categóricas en bruto llega a **0,796**, 2 puntos por encima de XGBoost con categóricas nativas (0,776) y del scorecard WoE estándar (0,778). Sin ninguna categórica cae a 0,750: la ventaja viene casi entera de extraer información de empleador, agencia y comercio con target statistics ordenadas. Cuando a XGBoost o al scorecard se les **entregan** target statistics bien construidas (K-fold, M4 S4), llegan a 0,801 y 0,799, a la par de CatBoost: hace por defecto, y sin fuga, lo que con los otros modelos hay que construir a mano. En negocio, la diferencia de AUC se traduce en menos malos y más utilidad con la misma aprobación. Al 80 % de aprobación, CatBoost aprueba una cartera con 2,99 % de malos y S/ 22,1 MM de utilidad, frente a 3,18 % y S/ 21,0 MM de XGBoost nativo. El PSI del score entre 2024 y 2025 es prácticamente cero (0,002): la **población** que recibe el modelo no cambió; lo que cambió fue la **tasa de incumplimiento** (el ciclo), y por eso se recalibra la PD sin necesidad de reentrenar. La estabilidad se monitorea en el Módulo 12.

"""),
("md", """
## 4. Benchmarks independientes: XGBoost vs. CatBoost vs. LightGBM

| Estudio | Alcance | Resultado principal |
|---|---|---|
| **Prokhorenkova et al. (NeurIPS 2018)**, tabla 2 | 9 datasets, muchos con categóricas | CatBoost gana en todos: XGBoost tiene +17 % de log-loss en Amazon, +11 % en Epsilon, +7,9 % en KDD Internet, +3,2 % en Kick |
| **McElfresh et al. (NeurIPS 2023), "When Do Neural Nets Outperform Boosted Trees on Tabular Data?"** (TabZilla) | 19 algoritmos, 176 datasets (tabla 1: 98 datasets) | Rango medio: **CatBoost 5,50**, TabPFN 5,89, XGBoost 6,87, ResNet 7,65, RandomForest 8,26, LightGBM 8,46. Un ligero tuning del GBDT importa más que elegir entre GBDT y redes |
| **Florek y Zagdański (2023), arXiv 2305.17094** | 12 datasets; GBM, XGBoost, LightGBM, CatBoost con y sin tuning | Sin tuning, **XGBoost y CatBoost** son los mejores en AUC; con tuning, LightGBM es el más consistente y rápido. El tuning no mejora significativamente a CatBoost ni a XGBoost |
| **Erickson et al., TabArena (NeurIPS 2025)** | 51 datasets curados, 16 modelos | **CatBoost primero con tuning estándar** (sin ensembles); con ensembles *post-hoc*: TabM 1.º, LightGBM 2.º, RealMLP 3.º, CatBoost 4.º, XGBoost 5.º |
| Paper original (Prokhorenkova et al., 2018) | Tiempo por árbol en Epsilon | CatBoost Plain 1,1 s, Ordered 1,9 s, XGBoost 3,9 s, LightGBM 1,1 s |

### 4.1 Réplica: tres datasets, tres librerías, valores por defecto
Replicamos la idea de los benchmarks con tres datasets de crédito: **German Credit** (1 000 clientes, 13 de 20 variables categóricas; validación cruzada 5 × 3), **Taiwan Default** (30 000 tarjetas, solo numéricas; 70/30) y **nuestra cartera** (31 variables con 3 categóricas de alta cardinalidad; 2022-2023 → 2025). Todas las librerías con sus **valores por defecto** (sin early stopping ni ajuste), como en la columna "sin tuning" de Florek y Zagdański.
"""),
("code", """
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
def a_cat(d, cols, ref):
    return d.assign(**{c: pd.Categorical(d[c], categories=sorted(ref[c].astype(str).unique())) for c in cols})
def correr(nombre_ds, Xa, ya, Xb, yb, cats):
    num = [c for c in Xa.columns if c not in cats]; ref = pd.concat([Xa, Xb]); out = {}
    Xa_c, Xb_c = a_cat(Xa.astype({c: str for c in cats}), cats, ref), a_cat(Xb.astype({c: str for c in cats}), cats, ref)
    mods = {"CatBoost": lambda: CatBoostClassifier(verbose=0, random_seed=0, allow_writing_files=False, cat_features=cats),
            "XGBoost": lambda: xgb.XGBClassifier(enable_categorical=True, tree_method="hist"),
            "LightGBM": lambda: lgb.LGBMClassifier(verbose=-1),
            "Logística + one-hot": lambda: make_pipeline(ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cats), ("n", StandardScaler(), num)]), LogisticRegression(max_iter=3000))}
    for k, f in mods.items():
        t0_ = time.time()
        if k == "CatBoost": m = f().fit(Xa.astype({c: str for c in cats}).fillna({c: "nan" for c in cats}), ya); p = m.predict_proba(Xb.astype({c: str for c in cats}))[:, 1]
        elif k == "Logística + one-hot": m = f().fit(Xa.astype({c: str for c in cats}).fillna(0), ya); p = m.predict_proba(Xb.astype({c: str for c in cats}).fillna(0))[:, 1]
        else: m = f().fit(Xa_c, ya); p = m.predict_proba(Xb_c)[:, 1]
        out[k] = (roc_auc_score(yb, p), log_loss(yb, np.clip(p, 1e-6, 1 - 1e-6)), time.time() - t0_)
    return out
res_b = []
german = pd.read_csv(DATA / "german_credit.csv"); Xg, yg = german.drop(columns="default"), german["default"].values
cats_g = [c for c in Xg.columns if Xg[c].dtype == object or str(Xg[c].dtype) in ("str", "string")]
for r_, (ia, ib) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0).split(Xg, yg)):
    for k, v in correr("German", Xg.iloc[ia], yg[ia], Xg.iloc[ib], yg[ib], cats_g).items(): res_b.append({"dataset": "German Credit (1 000; 13 categóricas)", "modelo": k, "AUC": v[0], "log-loss": v[1], "segundos": v[2]})
tw = pd.read_csv(DATA / "taiwan_default.csv").drop(columns="ID"); Xw, yw = tw.drop(columns="default"), tw["default"].values
Xa, Xb, ya, yb = train_test_split(Xw, yw, test_size=0.3, stratify=yw, random_state=0)
for k, v in correr("Taiwan", Xa, ya, Xb, yb, []).items(): res_b.append({"dataset": "Taiwan (30 000; solo numéricas)", "modelo": k, "AUC": v[0], "log-loss": v[1], "segundos": v[2]})
for k, v in correr("Cartera", tr[F], tr.TARGET.values, te[F], yt, CAT).items(): res_b.append({"dataset": "Cartera (31 var.; alta cardinalidad)", "modelo": k, "AUC": v[0], "log-loss": v[1], "segundos": v[2]})
rb = pd.DataFrame(res_b).groupby(["dataset", "modelo"], sort=False).mean()
display(rb.unstack("modelo").style.format("{:.4f}").format({("segundos", m_): "{:.1f}" for m_ in ["CatBoost", "XGBoost", "LightGBM", "Logística + one-hot"]}))
rango = rb["log-loss"].unstack("modelo").rank(axis=1).mean().sort_values()
print("Rango medio por log-loss (1 = mejor):", rango.round(2).to_dict())
fig, ax = plt.subplots(1, 2, figsize=(17, 4.6))
au = rb["AUC"].unstack("modelo"); au.plot(kind="bar", ax=ax[0], color=[VERDE, ROJO, ORO, GRIS], rot=0); ax[0].set_ylim(0.7, 0.82); ax[0].set_title("AUC por dataset (valores por defecto)"); ax[0].set_xlabel("")
ax[0].set_xticklabels([t.get_text().split(" (")[0] for t in ax[0].get_xticklabels()])
(rb["log-loss"].unstack("modelo")).plot(kind="bar", ax=ax[1], color=[VERDE, ROJO, ORO, GRIS], rot=0); ax[1].set_title("Log-loss por dataset (menor es mejor)"); ax[1].set_xlabel("")
ax[1].set_xticklabels([t.get_text().split(" (")[0] for t in ax[1].get_xticklabels()]); ax[1].set_ylim(0.15, 0.6); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura de la réplica:** con valores por defecto, CatBoost tiene el mejor AUC en German Credit (0,791) y en Taiwán (0,775, empatado con LightGBM), y el mejor log-loss en los tres datasets (rango medio 1,3). XGBoost por defecto es el más débil, sobre todo con las categóricas de alta cardinalidad de la cartera (0,730): sin ajuste, su tratamiento nativo de miles de niveles sobreajusta. La **logística con one-hot** es sorprendentemente fuerte: segunda en German Credit y apenas por encima de CatBoost en AUC en nuestra cartera (0,796 vs. 0,794), porque el riesgo de la cartera sintética es casi aditivo y el one-hot regularizado capta bien a los empleadores. En Taiwán, con relaciones no lineales en los atrasos, queda muy atrás (0,715). El costo de CatBoost es el tiempo (1 000 árboles por defecto). Es el patrón de los benchmarks publicados: CatBoost es el más robusto **sin ajuste**, pero no hay un ganador universal.
"""),
("md", """
**Lectura de conjunto:**
1. CatBoost es consistentemente uno de los mejores modelos **con configuración por defecto o tuning ligero**: es robusto.
2. Su ventaja es mayor cuando hay **categóricas** (Amazon, Kick, KDD); en datos puramente numéricos las diferencias con XGBoost y LightGBM son pequeñas.
3. No hay un ganador universal: con tuning intensivo y ensembles, otros modelos lo alcanzan. El costo de tuning y el gobierno del modelo cuentan tanto como un punto de AUC.


"""),
("md", """
## 5. Innovaciones recientes de la librería (2022-2026)

| Versión (fecha) | Innovación | Uso en riesgo de crédito |
|---|---|---|
| **1.1** (sep. 2022) | Regresión **multiquantile**; variables de **texto y embeddings** para regresión y ranking | Cuantiles de LGD o ingreso en un solo modelo |
| **1.1.1** (nov. 2022) | Embeddings en el aplicador C/C++; API tipo DataFrame de Spark para `Pool` | Despliegue de modelos con embeddings |
| **1.2** (may. 2023) | **Focal loss**; `RMSEWithUncertainty` en GPU; MultiLogloss con texto; build con CMake | Eventos raros (fraude); incertidumbre de la predicción |
| **1.2.1** (ago. 2023) | **Kernel gradient boosting** (`sample_gaussian_process`); MultiRMSE en GPU | Muestreo de modelos para incertidumbre |
| **1.2.3** (feb. 2024) | Python 3.12, Spark 3.5, **target booleano** | — |
| **1.2.5** (abr. 2024) | Métricas personalizadas en GPU; correcciones de texto y embeddings en GPU | — |
| **1.2.6** (sep. 2024) | **Graph aggregated features**; objetivos y métricas personalizadas en GPU; métrica `GroupQuantile` | Información de redes de clientes |
| **1.2.8** (abr. 2025) | Python 3.13 y **NumPy 2** | Compatibilidad del stack |
| **1.2.9** (feb. 2026) | Entrada nativa **Polars**; Python 3.14; carga del modelo *zero-copy* (mmap); Lossguide más rápido | Pipelines modernos; servicio de baja latencia |
| **1.2.10** (feb. 2026) | **Spark 4.0 y 4.1**; `predictTransposed` en JVM | Scoring masivo distribuido |

*Fuente: notas de versión de CatBoost en GitHub y documentación en catboost.ai.*

### 5.1 Variables de embeddings

Un **embedding** es un vector denso que resume información compleja: el historial de transacciones de un cliente, la descripción de su negocio, la imagen de un documento. CatBoost acepta columnas cuyo valor es un vector (`embedding_features`) y calcula sobre ellas, con el mismo esquema ordenado:
- **LDA**: proyección discriminante lineal del vector sobre las direcciones que mejor separan las clases;
- **KNN**: número de vecinos de cada clase entre los $k$ más cercanos (entre los casos anteriores en la permutación).

Simulamos un **embedding de 8 dimensiones del comportamiento transaccional** (por ejemplo, salido de un autoencoder sobre los movimientos de la cuenta). La simulación incluye una señal de riesgo débil que no está en las demás variables.
"""),
("code", """
rng = np.random.default_rng(11); Amix = np.random.default_rng(3).normal(0, 1, (4, 8))
def embedding(d):
    u = 0.5 * (d.TARGET.values - 0.08) / 0.27 + rng.normal(0, 1, len(d))       # señal débil + ruido (simulación)
    return list(np.c_[u, rng.normal(0, 1, (len(d), 3))] @ Amix + rng.normal(0, 0.5, (len(d), 8)))
for d in (tr, va, te): d["EMB_TRANSACC"] = embedding(d)
print("Ejemplo de embedding:", np.round(tr.EMB_TRANSACC[0], 2))
pe = lambda d: Pool(d[F + ["EMB_TRANSACC"]], d.TARGET, cat_features=CAT, embedding_features=["EMB_TRANSACC"])
t0_ = time.time(); m_emb = CatBoostClassifier(**BASE).fit(pe(tr), eval_set=pe(va), use_best_model=True)
auc_emb = roc_auc_score(yt, m_emb.predict_proba(pe(te))[:, 1]); auc_base = comp.loc["CatBoost (categóricas en bruto)", "AUC 2025"]
print(f"AUC 2025 sin embedding: {auc_base:.4f} | con embedding: {auc_emb:.4f} ({time.time() - t0_:.0f} s)")
print("embedding_processing:", m_emb.get_all_params().get("embedding_processing"))
imp_e = m_emb.get_feature_importance(prettified=True).reset_index(drop=True)
print("Posición de EMB_TRANSACC en la importancia:", int(imp_e.index[imp_e["Feature Id"] == "EMB_TRANSACC"][0]) + 1, "de", len(imp_e))
display(imp_e.head(8))
"""),
("md", """
**Lectura:** CatBoost aplicó por defecto los calcers LDA y KNN sin ningún preprocesamiento, y el embedding queda como la **4.ª** variable más importante. Pero el AUC 2025 **baja** de 0,796 a 0,791: con una señal débil y 31 variables ya informativas, las variables derivadas del embedding se ajustan al ruido del entrenamiento. Es un buen recordatorio: la importancia mide cuánto **usa** el modelo una variable, no cuánto **aporta** fuera de muestra. Toda variable nueva se valida fuera de tiempo.

### 5.2 Variables de texto

CatBoost también procesa texto (`text_features`): **tokeniza**, construye **diccionarios** de unigramas o bigramas y calcula variables con *feature calcers* como **BoW** (bolsa de palabras binaria), **NaiveBayes** (probabilidad por clase con el esquema ordenado) y **BM25**. Simulamos el campo libre "destino del crédito" que el asesor registra en la solicitud.
"""),
("code", """
VOC_RIESGO = ["deuda", "consolidar", "urgente", "atraso", "tarjeta", "pagar"]; VOC_OTRO = ["vivienda", "negocio", "estudios", "auto", "remodelacion", "viaje"]
def destino(d):
    out = []
    for t in d.TARGET.values:
        pr = 0.47 if t == 1 else 0.40                                           # señal débil (simulación)
        out.append(" ".join(rng.choice(VOC_RIESGO) if rng.random() < pr else rng.choice(VOC_OTRO) for _ in range(rng.integers(2, 5))))
    return out
for d in (tr, va, te): d["DESTINO"] = destino(d)
print(tr[["DESTINO", "TARGET"]].head(4).to_string())
pt = lambda d: Pool(d[F + ["DESTINO"]], d.TARGET, cat_features=CAT, text_features=["DESTINO"])
m_txt = CatBoostClassifier(**BASE).fit(pt(tr), eval_set=pt(va), use_best_model=True)
print(f"AUC 2025 con texto: {roc_auc_score(yt, m_txt.predict_proba(pt(te))[:, 1]):.4f}")
tp = m_txt.get_all_params().get("text_processing", {})
print("Tokenizadores:", tp.get("tokenizers")); print("Diccionarios:", tp.get("dictionaries")); print("Calcers:", tp.get("feature_processing", {}).get("default"))
"""),
("md", """
### 5.3 Graph aggregated features (versión 1.2.6)

Muchas señales de riesgo viven en **redes**: compañeros de trabajo del mismo empleador, referidos, avales, transferencias frecuentes, teléfonos o direcciones compartidas (fraude). Desde la versión 1.2.6, CatBoost acepta un **grafo entre las observaciones** (`graph`: lista de aristas $[u, v]$ con índices de fila) y agrega, para cada variable numérica $F_i$ y cada cliente $v$, las estadísticas de sus vecinos:

$$\\text{mean}\\{F_i(u) : (v, u) \\in G\\}, \\quad \\max\\{F_i(u)\\}, \\quad \\min\\{F_i(u)\\}$$

Se basa en el benchmark **TabGraphs** (arXiv:2409.14500), que estudia modelos tabulares sobre grafos cuyos nodos tienen variables tabulares.

**Caso:** una **red de referidos** dentro de cada agencia (cada cliente tiene 4 contactos). Simulamos dos redes: una **aleatoria** y otra con **homofilia** (con probabilidad 0,3 cada contacto se elige entre clientes con el mismo desenlace, como ocurre en anillos de fraude o en contagio de mora en comunidades). El modelo **no ve** el desenlace de los vecinos: solo sus variables (score externo, edad, RCI…), agregadas por CatBoost.
"""),
("code", """
rng_g = np.random.default_rng(5)
def red(d, h, k=4):
    d = d.sort_values("AGENCIA_ID", kind="stable").reset_index(drop=True); aristas = []
    for _, idx in d.groupby("AGENCIA_ID", sort=False).indices.items():
        yv = d.TARGET.values[idx]
        for pos, i in enumerate(idx):
            igual, todos = idx[(yv == yv[pos]) & (idx != i)], idx[idx != i]
            for _ in range(k):
                aristas.append([i, rng_g.choice(igual if (rng_g.random() < h and len(igual)) else todos)])
    return d, np.array(aristas), d.AGENCIA_ID.astype("category").cat.codes.values      # group_id = agencia (contiguo)

cat_idx = list(range(len(NUM), len(NUM) + len(CAT)))
def pool_g(o, usar):
    return Pool(np.c_[o[0][NUM].values.astype(object), o[0][CAT].values], o[0].TARGET.values, cat_features=cat_idx, feature_names=NUM + CAT,
                graph=o[1] if usar else None, group_id=o[2] if usar else None)
res_g, modelos_g = {}, {}
for nombre, h in [("red aleatoria", 0.0), ("red con homofilia", 0.3)]:
    G = {k: red(d, h) for k, d in [("tr", tr), ("va", va), ("te", te)]}
    for usar in [False, True]:
        if not usar and nombre == "red con homofilia": continue                 # sin grafo, ambas redes son el mismo modelo
        m_g = CatBoostClassifier(**BASE).fit(pool_g(G["tr"], usar), eval_set=pool_g(G["va"], usar), use_best_model=True)
        etiqueta = "sin grafo" if not usar else f"con grafo ({nombre})"
        res_g[etiqueta] = roc_auc_score(G["te"][0].TARGET, m_g.predict_proba(pool_g(G["te"], usar))[:, 1]); modelos_g[etiqueta] = m_g
print("Aristas en entrenamiento:", len(G["tr"][1]))
display(pd.Series(res_g, name="AUC 2025").to_frame().style.format("{:.4f}"))
m_g = modelos_g["con grafo (red con homofilia)"]
print("Variables agregadas creadas:", sum("Aggregated" in f for f in m_g.feature_names_), "| ejemplo:", [f for f in m_g.feature_names_ if "Aggregated" in f][:3])
m_g.get_feature_importance(prettified=True).head(8)
"""),
("md", """
**Lectura:** el grafo crea 3 variables (media, mínimo y máximo de los vecinos) por cada variable numérica. Con una red **aleatoria** no aporta nada (incluso agrega ruido: 0,794 → 0,790); con **homofilia**, el mínimo y la media del score externo de los contactos (`MinAggregated` y `MeanAggregated for float EXT_SOURCE_2`) aparecen entre las variables más importantes y el AUC sube 1 punto (0,794 → 0,804): el riesgo de los contactos informa sobre el riesgo propio. El valor del grafo depende enteramente de que la red tenga homofilia; hay que verificarlo antes de usarlo.

**Cuidados en crédito:** (1) la red debe construirse solo con información disponible **antes** de la decisión; (2) cuidado con la fuga: las variables de los vecinos no deben incorporar sus desenlaces futuros; (3) el uso de redes de relaciones exige revisar la **equidad**, la explicabilidad ante el cliente y la normativa de protección de datos personales. Requisitos técnicos verificados en esta versión: `group_id` con grupos contiguos y datos como arreglo de NumPy (con DataFrames de pandas falla), y el grafo es necesario también para predecir.

### 5.4 Caso de uso: rango de ingresos del cliente con `MultiQuantile` (capacidad de pago)
El ingreso declarado es la base de la RCI y de la capacidad de pago, pero muchas veces no se puede verificar. Con `loss_function="MultiQuantile:alpha=0.1,0.5,0.9"` (versión 1.1), **un solo modelo** estima los percentiles 10, 50 y 90 del ingreso esperado para el perfil del cliente (edad, antigüedad, monto, categorías de empleo, empleador, agencia…), sin usar el ingreso declarado. Así se obtiene un **rango plausible** y se pueden marcar ingresos declarados atípicos para verificación.
"""),
("code", """
from catboost import CatBoostRegressor
VQ = [c for c in NUM if c not in ("AMT_INCOME_TOTAL", "RCI", "CREDITO_INGRESO")]                  # sin variables construidas con el ingreso
yq_tr, yq_va, yq_te = (np.log(d.AMT_INCOME_TOTAL.values) for d in (tr, va, te))
t0_ = time.time()
mq = CatBoostRegressor(loss_function="MultiQuantile:alpha=0.1,0.5,0.9", iterations=3000, learning_rate=0.08, depth=6, od_type="Iter", od_wait=100,
                       verbose=0, random_seed=0, allow_writing_files=False).fit(Pool(tr[VQ + CAT], yq_tr, cat_features=CAT), eval_set=Pool(va[VQ + CAT], yq_va, cat_features=CAT), use_best_model=True)
Q = mq.predict(te[VQ + CAT]); print(f"Modelo MultiQuantile: {mq.get_best_iteration()} árboles en {time.time() - t0_:.0f} s; predicción de 3 cuantiles por cliente: {Q.shape}")
cob = np.mean((yq_te >= Q[:, 0]) & (yq_te <= Q[:, 2])); cruz = np.mean((Q[:, 0] > Q[:, 1]) | (Q[:, 1] > Q[:, 2]))
pin = {a: np.mean(np.maximum(a * (yq_te - Q[:, i]), (a - 1) * (yq_te - Q[:, i]))) for i, a in enumerate([0.1, 0.5, 0.9])}
print(f"Cobertura del intervalo 10-90 % en 2025: {cob:.1%} (nominal 80 %) | cuantiles cruzados: {cruz:.2%} | pérdida pinball: " + ", ".join(f"q{int(a * 100)} = {v:.4f}" for a, v in pin.items()))
te_q = te.assign(q10=np.exp(Q[:, 0]), q50=np.exp(Q[:, 1]), q90=np.exp(Q[:, 2]))
te_q["ingreso vs. rango"] = np.select([te_q.AMT_INCOME_TOTAL > te_q.q90, te_q.AMT_INCOME_TOTAL < te_q.q10], ["por encima del p90", "por debajo del p10"], "dentro del rango")
display(te_q.groupby("ingreso vs. rango").agg(clientes=("TARGET", "size"), tasa_malos=("TARGET", "mean"), ingreso_mediano=("AMT_INCOME_TOTAL", "median"), p50_estimado=("q50", "median"))
        .style.format({"clientes": "{:,}", "tasa_malos": "{:.2%}", "ingreso_mediano": "{:,.0f}", "p50_estimado": "{:,.0f}"}))
fig, ax = plt.subplots(1, 2, figsize=(16, 4.6))
mu = te_q.sample(60, random_state=4).sort_values("q50").reset_index(drop=True); xx = np.arange(len(mu))
ax[0].vlines(xx, mu.q10 / 1e3, mu.q90 / 1e3, color=AZUL, lw=3, alpha=.6, label="rango 10-90 % estimado")
ax[0].scatter(xx, mu.q50 / 1e3, color=AZUL, s=15, label="mediana estimada")
ax[0].scatter(xx, mu.AMT_INCOME_TOTAL / 1e3, color=np.where(mu["ingreso vs. rango"] == "dentro del rango", GRIS, ROJO), marker="x", s=40, label="ingreso declarado (rojo: fuera del rango)")
ax[0].set_yscale("log"); ax[0].set_xlabel("60 clientes de 2025, ordenados por la mediana estimada"); ax[0].set_ylabel("ingreso (miles, escala log)"); ax[0].legend(fontsize=8); ax[0].set_title("Un solo modelo, tres cuantiles por cliente")
g_ = te_q.assign(edad_g=pd.cut(te_q.EDAD, [20, 30, 40, 50, 60, 70])).groupby("edad_g", observed=True)[["q10", "q50", "q90", "AMT_INCOME_TOTAL"]].median() / 1e3
ax[1].fill_between(range(len(g_)), g_.q10, g_.q90, color=AZUL, alpha=.2, label="rango 10-90 % (mediana por grupo)"); ax[1].plot(range(len(g_)), g_.q50, "o-", color=AZUL, label="mediana estimada")
ax[1].plot(range(len(g_)), g_.AMT_INCOME_TOTAL, "s--", color=ROJO, label="ingreso declarado (mediana)"); ax[1].set_xticks(range(len(g_))); ax[1].set_xticklabels([str(i) for i in g_.index])
ax[1].set_xlabel("edad"); ax[1].set_ylabel("ingreso (miles)"); ax[1].legend(fontsize=9); ax[1].set_title("Rango de ingreso esperado por edad"); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** un solo modelo entrega los tres cuantiles, con una cobertura del intervalo 10-90 % de 79,4 % (nominal 80 %) y sin cuantiles cruzados. En originación, el rango estimado permite **marcar para verificación** a los clientes cuyo ingreso declarado está fuera del rango esperado para su perfil, y calcular una RCI "conservadora" con el percentil 10 del ingreso estimado. En esta cartera, los clientes que declaran **menos** de lo esperado (por debajo del p10) tienen más incumplimiento (7,4 % frente a 5,6 %): su capacidad de pago real es menor que la de su perfil. En datos reales, los ingresos declarados muy por encima de lo esperado suelen asociarse a fraude. El mismo esquema sirve para la LGD o la EAD (Módulo 9).

### 5.5 Entrada nativa de Polars (versión 1.2.9)
Muchos *pipelines* modernos usan **Polars** en lugar de pandas por su velocidad. Desde la versión 1.2.9, CatBoost acepta un `polars.DataFrame` directamente.
"""),
("code", """
import polars as pl
te_pl = pl.DataFrame({c: te[c].to_numpy() for c in F})                       # DataFrame de Polars construido columna a columna
p_pd, p_pl = m_mono.predict_proba(te[F])[:, 1], m_mono.predict_proba(te_pl)[:, 1]
print(type(te_pl).__module__, te_pl.shape, "| máxima diferencia entre la PD con pandas y con Polars:", np.abs(p_pd - p_pl).max())
"""),
("md", """
**Lectura:** la PD es idéntica con pandas o con Polars: el modelo se integra a un pipeline Polars sin conversión intermedia.

## 6. Ejercicios
1. Repite la grilla de la sección 2.4 con `grow_policy="Lossguide"` y `max_leaves=31`. ¿Se acerca al comportamiento de LightGBM?
2. Aumenta la señal del embedding (factor 0,5 → 1,0) y observa cómo cambia la importancia de las variables LDA y KNN. ¿Qué pasa si el embedding no tiene señal?
3. Cambia el calcer de texto a solo `BoW` con `text_processing`. ¿Cuánto AUC se pierde frente a `NaiveBayes`?
4. Construye grafos con distintos niveles de homofilia (por ejemplo, 0,1 y 0,5) y compara el AUC con la red aleatoria y la red de la sección 5.3.
5. Compara el modelo `MultiQuantile` de la sección 5.4 con el árbol vector-leaf de XGBoost (`reg:quantileerror` con `multi_strategy="multi_output_tree"`, Módulo 4), usando las mismas variables.
6. Repite la búsqueda aleatoria de la sección 2.7 optimizando el **AUC** de validación (`eval_metric="AUC"`) en lugar de la log-loss. ¿Cambia la configuración ganadora? ¿Qué pasa con la calibración de la PD en 2025?
"""),
]

build(f"{M5}/notebooks/M05_S02_CatBoost_Arboles_Simetricos_Benchmarks_e_Innovaciones.ipynb",
      "Módulo 5 · Sesión 2: CatBoost: árboles simétricos, hiperparámetros, benchmarks e innovaciones",
      "Laboratorio: árbol simétrico desde el JSON y desde cero, políticas de crecimiento, hiperparámetros y búsqueda aleatoria, monotonicidad, calibración, SHAP, réplicas de benchmarks, embeddings, texto, grafos y MultiQuantile",
      cells, execute=EXEC)
