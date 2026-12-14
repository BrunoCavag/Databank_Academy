from nbhelper import build, SETUP
import sys
M4 = sys.argv[1]
EXEC = len(sys.argv) < 3 or sys.argv[2] != "noexec"

cells = [
("md", """
## Objetivos de la sesión (2 horas)

Entender, reproducir, configurar y aplicar **XGBoost** (Chen y Guestrin, *"XGBoost: A Scalable Tree Boosting System"*, KDD 2016, [arXiv:1603.02754](https://arxiv.org/pdf/1603.02754)) para construir mejores modelos de PD:

1. **¿Qué es XGBoost?** Objetivo regularizado, aproximación de segundo orden, diferencias con el gradient boosting clásico, fortalezas y comparación con logística, árbol, random forest y gradient boosting tradicional.
2. **Reproducir XGBoost desde cero**: ganancia, pesos, `cover`, dirección de faltantes y un modelo completo de 3 árboles de profundidad 2.
3. **Escalabilidad e hiperparámetros**: por qué escala (sketch, sparsity, histogramas) y qué hace cada hiperparámetro sobre el desempeño.
4. **XGBoost para mejores modelos de PD**: escalera de modelos, de dónde viene la ganancia, valor de negocio, calibración, monotonicidad, explicaciones y estabilidad.
5. **Innovaciones recientes (2.0 → 3.4)**, con un ejemplo de lo que resuelven frente a versiones anteriores.

| Bloque | Tiempo | Contenido |
|---|---|---|
| 1 | 25 min | Qué es XGBoost y en qué se diferencia |
| 2 | 15 min | Reproducir XGBoost desde cero |
| 3 | 25 min | Escalabilidad e hiperparámetros |
| 4 | 35 min | XGBoost para mejores modelos de PD |
| 5 | 15 min | Innovaciones 2.0 → 3.4 |
| 6 | 5 min | Ejercicios |

**Datos:** caso conductor con todas las variables disponibles. Entrenamiento 2022-2023, validación 2024 (early stopping y ajuste de hiperparámetros) y prueba fuera de tiempo 2025. Las tres variables de alta cardinalidad (`AGENCIA_ID`, `EMPLEADOR_ID`, `COMERCIO_ALIADO`) entran como *target statistics* por K-fold, un adelanto del Módulo 5.
"""),
("code", SETUP + """
import warnings, time; warnings.filterwarnings("ignore")
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, roc_curve
from scipy.stats import spearmanr
print("Versión de XGBoost:", xgb.__version__)
sigm = lambda z: 1 / (1 + np.exp(-z)); logit = lambda p: np.log(p / (1 - p))
def ks(y_, p_): f, t, _ = roc_curve(y_, p_); return (t - f).max()

app = pd.read_csv(DATA / "hc_application_sintetico.csv").drop_duplicates()
app["EDAD"] = -app.DAYS_BIRTH / 365.25
app["RCI"] = app.AMT_ANNUITY / (app.AMT_INCOME_TOTAL / 12)
app["ANTIG"] = np.where(app.DAYS_EMPLOYED == 365243, np.nan, -app.DAYS_EMPLOYED / 365.25)       # NaN: XGBoost lo trata de forma nativa
app["PENSIONISTA"] = (app.DAYS_EMPLOYED == 365243).astype(int)
app["CREDITO_INGRESO"] = app.AMT_CREDIT / app.AMT_INCOME_TOTAL
app["PLAZO_APROX"] = app.AMT_CREDIT / app.AMT_ANNUITY
app["LTV"] = app.AMT_CREDIT / app.AMT_GOODS_PRICE
NUM = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EDAD", "RCI", "ANTIG", "PENSIONISTA", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
       "AMT_GOODS_PRICE", "CREDITO_INGRESO", "PLAZO_APROX", "LTV", "AMT_REQ_CREDIT_BUREAU_YEAR", "REGION_RATING_CLIENT", "CNT_CHILDREN"]
CATL = ["NAME_CONTRACT_TYPE", "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
        "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE", "CANAL"]                    # baja cardinalidad: categóricas nativas
ALTA = ["AGENCIA_ID", "EMPLEADOR_ID", "COMERCIO_ALIADO"]                                       # alta cardinalidad: target statistics
for c in CATL + ALTA: app[c] = app[c].fillna("Sin dato")
tr = app[app.FECHA_SOLICITUD < "2024-01"].copy(); va = app[(app.FECHA_SOLICITUD >= "2024-01") & (app.FECHA_SOLICITUD < "2025-01")].copy(); te = app[app.FECHA_SOLICITUD >= "2025-01"].copy()

prior, a_ts = tr.TARGET.mean(), 20
def ts_kfold(col, k=5, seed=0):                    # TS por K-fold en entrenamiento; TS con todo el entrenamiento para validación y prueba (Módulo 5)
    f = np.random.default_rng(seed).integers(0, k, len(tr)); out = np.zeros(len(tr))
    for j in range(k):
        s = tr[f != j].groupby(col).TARGET.agg(["sum", "size"])
        out[f == j] = tr.loc[f == j, col].map((s["sum"] + a_ts * prior) / (s["size"] + a_ts)).fillna(prior).values
    s = tr.groupby(col).TARGET.agg(["sum", "size"]); full = (s["sum"] + a_ts * prior) / (s["size"] + a_ts)
    return out, va[col].map(full).fillna(prior).values, te[col].map(full).fillna(prior).values
for c in ALTA: tr[c + "_TS"], va[c + "_TS"], te[c + "_TS"] = ts_kfold(c)
TS = [c + "_TS" for c in ALTA]
for d in (tr, va, te):
    for c in CATL: d[c] = pd.Categorical(d[c], categories=sorted(app[c].unique()))
FULL = NUM + CATL + TS
def to_num(d):                                     # matriz numérica para scikit-learn: faltantes = −1 y one-hot de las categóricas
    return pd.concat([d[NUM].fillna(-1), pd.get_dummies(d[CATL], dtype=float), d[TS]], axis=1)
XN_tr, XN_va, XN_te = to_num(tr), to_num(va), to_num(te)
ytr, yva, yte = tr.TARGET.values, va.TARGET.values, te.TARGET.values
print(f"entrenamiento 2022-2023: {len(tr):,} | validación 2024: {len(va):,} | prueba 2025: {len(te):,} | variables: {len(FULL)} (matriz numérica: {XN_tr.shape[1]})")
print(f"tasa de malos: {ytr.mean():.2%} | {yva.mean():.2%} | {yte.mean():.2%}")
"""),

# ============================== 1. QUÉ ES XGBOOST ==============================
("md", """
## 1. ¿Qué es XGBoost?
> *"Tree boosting is a highly effective and widely used machine learning method. In this paper, we describe a scalable end-to-end tree boosting system called XGBoost."* (Chen y Guestrin, 2016, resumen)

**XGBoost** (*eXtreme Gradient Boosting*) es el gradient boosting de árboles de la sesión 3 reformulado en dos frentes:
1. **Estadístico:** un **objetivo regularizado** que se optimiza con una **aproximación de segundo orden**; la estructura del árbol y los pesos de las hojas salen de la misma fórmula.
2. **Sistema:** un diseño pensado para escalar (*"The most important factor behind the success of XGBoost is its scalability in all scenarios"*, sección 1): búsqueda aproximada con *weighted quantile sketch*, tratamiento nativo de faltantes (*sparsity-aware*), bloques por columna, cómputo fuera de memoria, paralelismo y GPU.

### El objetivo regularizado (sección 2)
Modelo aditivo $\\hat y_i = \\sum_{k=1}^K f_k(x_i)$, con $f_k$ árboles $f(x) = w_{q(x)}$ ($q$ asigna cada caso a una de las $T$ hojas; $w$ son los pesos):
$$\\mathcal{L}(\\phi) = \\sum_i l(\\hat y_i, y_i) + \\sum_k \\Omega(f_k), \\qquad \\Omega(f) = \\gamma T + \\tfrac{1}{2}\\lambda \\|w\\|^2 \\; (+\\,\\alpha\\|w\\|_1)$$
> *"The additional regularization term helps to smooth the final learnt weights to avoid over-fitting."* (sección 2.1)

**Taylor de segundo orden en el paso $t$** (ecuación 3), con $g_i = \\partial_{\\hat y} l$ y $h_i = \\partial^2_{\\hat y} l$ evaluados en $\\hat y^{(t-1)}$:
$$\\tilde{\\mathcal{L}}^{(t)} = \\sum_{j=1}^T \\left[G_j w_j + \\tfrac{1}{2}(H_j + \\lambda) w_j^2\\right] + \\gamma T \\quad\\Rightarrow\\quad w_j^* = -\\frac{G_j}{H_j + \\lambda}, \\quad \\text{Gain} = \\frac{1}{2}\\left[\\frac{G_L^2}{H_L + \\lambda} + \\frac{G_R^2}{H_R + \\lambda} - \\frac{(G_L + G_R)^2}{H_L + H_R + \\lambda}\\right] - \\gamma$$

Para la pérdida logística: $g_i = p_i - y_i$ y $h_i = p_i(1 - p_i)$, los ingredientes del Newton-Raphson del Módulo 3. Con L1, $w_j^* = -\\text{sign}(G_j)\\max(|G_j| - \\alpha, 0)/(H_j + \\lambda)$.

### Diferencias con el gradient boosting clásico (sesión 3)

| Aspecto | Gradient boosting (Friedman, 2001) | XGBoost (Chen y Guestrin, 2016) |
|---|---|---|
| Aproximación de la pérdida | Primer orden: el árbol se ajusta por MCO a los pseudo-residuos | **Segundo orden**: $g_i$ y $h_i$ entran en el criterio de partición |
| Valor de las hojas | Un paso de Newton después de elegir la estructura | El mismo objetivo decide estructura y pesos: $w^* = -G/(H+\\lambda)$ |
| Regularización | Shrinkage, submuestreo, tamaño del árbol | $\\Omega(f) = \\gamma T + \\tfrac{1}{2}\\lambda\\|w\\|^2 + \\alpha\\|w\\|_1$, shrinkage, submuestreo de filas **y columnas** |
| Faltantes | Imputación previa | **Dirección por defecto aprendida** en cada partición |
| Categóricas | One-hot o codificación previa | **Nativas** (particiones por grupos de categorías) |
| Escalabilidad | Secuencial, exacto | Paralelo, sketch ponderado, histogramas, bloques, fuera de memoria, GPU, distribuido |
| Restricciones | — | Monotónicas y de interacción |

### Primer modelo en pocas líneas
"""),
("code", """
def dibujar_arbol(booster, k=0, ax=None, titulo=None, decimales=3):
    \"\"\"Dibuja el árbol k de un Booster a partir de trees_to_dataframe() (sin graphviz).\"\"\"
    df = booster.trees_to_dataframe(); df = df[df.Tree == k].set_index("ID"); pos = {}
    def ubicar(i, nivel, x0, x1):
        pos[i] = ((x0 + x1) / 2, -nivel); r = df.loc[i]
        if r.Feature != "Leaf": ubicar(r.Yes, nivel + 1, x0, (x0 + x1) / 2); ubicar(r.No, nivel + 1, (x0 + x1) / 2, x1)
    ubicar(f"{k}-0", 0, 0, 1); ax = ax or plt.gca()
    for i, (x, yv) in pos.items():
        r = df.loc[i]
        if r.Feature == "Leaf":
            txt, col = f"w = {r.Gain:+.{decimales}f}\\ncover {r.Cover:,.1f}", ("#F6D5DA" if r.Gain > 0 else "#D7EBDD")
        else:
            cond = f"{r.Feature} < {r.Split:.4g}" if pd.notna(r.Split) else f"{r.Feature} ∈ {{{str(r.Category)[1:-1][:28]}}}"
            txt, col = f"{cond}\\ngain {r.Gain:,.1f}", "#DCE6F2"
            for hijo, etiqueta in [(r.Yes, "sí"), (r.No, "no")]:
                xh, yh = pos[hijo]; ax.plot([x, xh], [yv, yh], color=GRIS, lw=1.2, zorder=1)
                ax.text((x + xh) / 2, (yv + yh) / 2, etiqueta + (" + faltantes" if r.Missing == hijo else ""), fontsize=8, color=ROJO if r.Missing == hijo else "k", ha="center", va="center", backgroundcolor="white")
        ax.text(x, yv, txt, ha="center", va="center", fontsize=8.5, bbox=dict(boxstyle="round,pad=0.4", fc=col, ec=AZUL, lw=.8), zorder=2)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(min(p[1] for p in pos.values()) - 0.5, 0.5); ax.axis("off")
    if titulo: ax.set_title(titulo)

t0 = time.time()
mod0 = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.1, max_depth=3, eval_metric="logloss", early_stopping_rounds=100, enable_categorical=True)
mod0.fit(tr[FULL], tr.TARGET, eval_set=[(va[FULL], va.TARGET)], verbose=False)
p0 = mod0.predict_proba(te[FULL])[:, 1]
print(f"XGBoost con valores casi por defecto: {mod0.best_iteration + 1} árboles en {time.time() - t0:.1f} s | AUC 2025 = {roc_auc_score(yte, p0):.4f} | Gini = {2 * roc_auc_score(yte, p0) - 1:.4f}")
fig, ax = plt.subplots(figsize=(18, 5.5)); dibujar_arbol(mod0.get_booster(), 0, ax, "Primer árbol del modelo (profundidad 3): particiones, ganancia, pesos de hoja y dirección de faltantes"); plt.show()
"""),
("md", """
**Lectura:** cada nodo muestra la condición y su **ganancia** (ecuación 7, sin el factor ½); cada hoja, su **peso** $w^* = -G/(H+\\lambda)$ en log-odds y su **cover** $= H = \\sum p(1-p)$. En rojo, hacia dónde van los **faltantes**: el modelo aprendió esa dirección; nadie imputó nada. La PD de un cliente es el sigmoide de la suma de los pesos de las hojas en las que cae en todos los árboles.

### El objetivo regularizado en imágenes
"""),
("code", """
fig, ax = plt.subplots(1, 3, figsize=(19, 4.5))
Hs = np.linspace(0.1, 40, 300); G_ = -0.25 * Hs                                     # hoja con log-odds "verdadero" de +0,25 (G/H constante)
for lam, c in zip([0, 1, 10, 50], [GRIS, AZUL, ORO, ROJO]):
    ax[0].plot(Hs, -G_ / (Hs + lam), color=c, lw=2.5, label=f"λ = {lam}")
ax[0].set_xlabel("H de la hoja (≈ información: Σ p(1−p))"); ax[0].set_ylabel("peso w* = −G/(H+λ)"); ax[0].legend(); ax[0].set_title("λ encoge las hojas con poca información")
p_ini = np.full(len(tr), ytr.mean()); g_, h_ = p_ini - ytr, p_ini * (1 - p_ini)
x_ = tr.EXT_SOURCE_2.values; ok = ~np.isnan(x_); o = np.argsort(x_[ok]); xs, gs, hs_ = x_[ok][o], g_[ok][o], h_[ok][o]
G, H = gs.sum(), hs_.sum(); GL, HL = np.cumsum(gs), np.cumsum(hs_)
for lam, c in zip([1, 200], [AZUL, ROJO]):
    gain = 0.5 * (GL ** 2 / (HL + lam) + (G - GL) ** 2 / (H - HL + lam) - G ** 2 / (H + lam))
    ax[1].plot(xs[::20], gain[::20], color=c, lw=2, label=f"λ = {lam}: máx. en EXT2 = {xs[np.argmax(gain)]:.3f}")
ax[1].axhline(50, color=ORO, ls="--", lw=2, label="γ = 50: ganancia mínima para partir")
ax[1].set_xlabel("umbral candidato de EXT_SOURCE_2"); ax[1].set_ylabel("Gain (ec. 7)"); ax[1].legend(fontsize=9); ax[1].set_title("La ganancia elige el corte; γ decide si vale la pena")
Gs = np.linspace(-60, 60, 400)
for al, c in zip([0, 10, 30], [GRIS, AZUL, ROJO]):
    ax[2].plot(Gs, -np.sign(Gs) * np.maximum(np.abs(Gs) - al, 0) / (100 + 1), color=c, lw=2.5, label=f"α = {al}")
ax[2].set_xlabel("G de la hoja (H = 100, λ = 1)"); ax[2].set_ylabel("peso w*"); ax[2].legend(); ax[2].set_title("α (L1): hojas con poca evidencia → peso 0")
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:**
- **λ (ridge)** encoge el peso de las hojas con poca curvatura acumulada: en crédito, segmentos pequeños o con pocos malos. Con $H$ grande, el peso converge al log-odds del segmento; con $H$ pequeño, se acerca a 0 (la PD del segmento se "parece" al promedio).
- **Gain y γ**: la ganancia de cada corte candidato se calcula con $G$ y $H$ acumulados; γ es el umbral que la ganancia debe superar para que el árbol crezca. λ también suaviza la curva de ganancia.
- **α (lasso)**: si $|G| \\le \\alpha$, la hoja queda en 0: hojas sin evidencia suficiente no aportan nada.

### Comparación con la familia de modelos de los Módulos 3 y 4
Mismas variables, misma partición temporal. Para `scikit-learn` usamos la matriz numérica (faltantes = −1, one-hot); XGBoost usa faltantes y categóricas de forma nativa.
"""),
("code", """
fam, P1 = {}, {}
modelos_fam = {
    "Regresión logística": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), "num"),
    "Árbol de decisión (CART)": (DecisionTreeClassifier(max_depth=6, min_samples_leaf=100, random_state=0), "num"),
    "Random forest": (RandomForestClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=50, n_jobs=-1, random_state=0), "num"),
    "Gradient boosting (scikit-learn)": (GradientBoostingClassifier(n_estimators=300, learning_rate=0.1, max_depth=3, subsample=0.8, random_state=0), "num"),
}
for nombre, (m, tipo) in modelos_fam.items():
    t0 = time.time(); m.fit(XN_tr, ytr); seg = time.time() - t0
    t1 = time.time(); p = m.predict_proba(XN_te)[:, 1]; seg_p = time.time() - t1
    P1[nombre] = p; fam[nombre] = {"AUC 2025": roc_auc_score(yte, p), "KS": ks(yte, p), "log-loss": log_loss(yte, p), "Brier": brier_score_loss(yte, p), "PD media": p.mean(), "s entrenar": seg, "ms / 1 000 clientes": 1000 * seg_p / len(yte) * 1000}
t0 = time.time(); m_x = xgb.XGBClassifier(n_estimators=mod0.best_iteration + 1, learning_rate=0.1, max_depth=3, enable_categorical=True).fit(tr[FULL], ytr); seg = time.time() - t0
t1 = time.time(); p = m_x.predict_proba(te[FULL])[:, 1]; seg_p = time.time() - t1
P1["XGBoost"] = p; fam["XGBoost"] = {"AUC 2025": roc_auc_score(yte, p), "KS": ks(yte, p), "log-loss": log_loss(yte, p), "Brier": brier_score_loss(yte, p), "PD media": p.mean(), "s entrenar": seg, "ms / 1 000 clientes": 1000 * seg_p / len(yte) * 1000}
tab_fam = pd.DataFrame(fam).T
display(tab_fam.style.format({"AUC 2025": "{:.4f}", "KS": "{:.4f}", "log-loss": "{:.4f}", "Brier": "{:.4f}", "PD media": "{:.2%}", "s entrenar": "{:.1f}", "ms / 1 000 clientes": "{:.1f}"}))
fig, ax = plt.subplots(1, 2, figsize=(16, 4.2))
cols = [GRIS, VERDE, ORO, AZUL, ROJO]
ax[0].barh(tab_fam.index, 2 * tab_fam["AUC 2025"] - 1, color=cols); ax[0].set_xlim(0.3, 0.62); ax[0].set_xlabel("Gini 2025")
for i, v in enumerate(2 * tab_fam["AUC 2025"] - 1): ax[0].text(v + 0.003, i, f"{v:.3f}", va="center")
ax[0].set_title("Discriminación fuera de tiempo"); ax[0].invert_yaxis()
ax[1].barh(tab_fam.index, tab_fam["s entrenar"], color=cols); ax[1].set_xscale("log"); ax[1].set_xlabel("segundos de entrenamiento (escala log, 2 núcleos)"); ax[1].set_title("Costo de entrenamiento"); ax[1].invert_yaxis()
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** con las mismas variables, XGBoost tiene el mejor AUC, KS, log-loss y Brier de la familia, y entrena en menos de medio segundo, unas 100 veces más rápido que el gradient boosting de `scikit-learn`. El árbol solo es el peor (varianza, sesión 2) y el random forest queda por debajo de la logística. La logística con variables crudas rinde bien en esta cartera porque recibe las target statistics de las variables de alta cardinalidad y porque la estructura del riesgo es casi aditiva; aun así, XGBoost la supera sin ninguna transformación manual. En la sección 4 lo comparamos con scorecards bien construidos, que es la comparación justa.

| | Regresión logística | Árbol (CART) | Random forest | Gradient boosting clásico | **XGBoost** |
|---|---|---|---|---|---|
| Forma de la relación | Lineal en log-odds (requiere WoE/transformaciones) | Escalones, una sola partición del espacio | Promedio de árboles profundos | Suma de árboles pequeños | Suma de árboles pequeños regularizados |
| Interacciones | Solo si se especifican | Sí, inestables | Sí | Sí | Sí, controlables (restricciones) |
| Faltantes y categóricas | Imputación, WoE | Imputación / surrogates | Imputación | Imputación, one-hot | **Nativos** |
| Sesgo / varianza (sesiones 2-3) | Sesgo alto si la forma es incorrecta | Varianza alta | Reduce varianza | Reduce sesgo | Reduce sesgo con varianza controlada por Ω |
| Regularización explícita | L1/L2 sobre β | Poda | Tamaño de hoja, max_features | Shrinkage, submuestreo | **γ, λ, α**, shrinkage, submuestreo de filas y columnas |
| Monotonicidad garantizada | Por signo de β | No | No | No | **Sí** (`monotone_constraints`) |
| Calibración de la PD | Buena (máxima verosimilitud) | Por hojas | Pobre en los extremos | Buena (pérdida logística) | Buena (pérdida logística), revisar fuera de tiempo |
| Interpretabilidad | Tabla de puntos | Reglas | Baja | Baja | Baja → TreeSHAP exacto y rápido |
| Escala y velocidad | Muy alta | Alta | Media (paralelo) | Baja (secuencial) | **Muy alta** (paralelo, hist, GPU, fuera de memoria) |

### ¿Por qué XGBoost converge mejor que el gradient boosting clásico?
Misma tasa de aprendizaje (0,1), misma profundidad (3), sin submuestreo, la misma matriz numérica: comparamos la log-loss de validación árbol a árbol.
"""),
("code", """
t0 = time.time(); gb_cl = GradientBoostingClassifier(n_estimators=400, learning_rate=0.1, max_depth=3, random_state=0).fit(XN_tr, ytr); t_gb = time.time() - t0
ll_gb = [log_loss(yva, sigm(f.ravel())) for f in gb_cl.staged_decision_function(XN_va)]
res_cmp = {}
for nombre, kw in [("XGBoost λ = 0 (solo segundo orden)", dict(reg_lambda=0)), ("XGBoost λ = 1 (por defecto)", dict(reg_lambda=1)), ("XGBoost λ = 1 + submuestreo filas y columnas 0,8", dict(reg_lambda=1, subsample=0.8, colsample_bytree=0.8))]:
    t0 = time.time(); mm = xgb.XGBClassifier(n_estimators=400, learning_rate=0.1, max_depth=3, eval_metric="logloss", **kw).fit(XN_tr, ytr, eval_set=[(XN_va, yva)], verbose=False)
    res_cmp[nombre] = (mm.evals_result()["validation_0"]["logloss"], time.time() - t0)
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(np.arange(1, 401), ll_gb, color=GRIS, lw=2.5, label=f"Gradient boosting scikit-learn (mín. {min(ll_gb):.4f} en {np.argmin(ll_gb) + 1}; {t_gb:.0f} s)")
for (k, (ll, s)), c in zip(res_cmp.items(), [ORO, AZUL, ROJO]):
    ax.plot(np.arange(1, 401), ll, color=c, lw=2, label=f"{k} (mín. {min(ll):.4f} en {np.argmin(ll) + 1}; {s:.1f} s)")
ax.set_ylim(0.215, 0.255); ax.set_xlabel("árboles"); ax.set_ylabel("log-loss validación 2024"); ax.legend(fontsize=9); ax.set_title("Mismo boosting, distinta optimización: primer orden + Newton en hojas vs. segundo orden regularizado")
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** las cuatro curvas bajan casi igual al principio. El gradient boosting clásico llega a 0,2254; XGBoost, con el criterio de segundo orden, a 0,2245, y con submuestreo de filas y **columnas** (una idea tomada del random forest, sección 2.3 del paper) a 0,2239 y con un sobreajuste más lento. La diferencia estadística es modesta; la de tiempo no: 72 segundos frente a 2-3 segundos para los mismos 400 árboles. Esa velocidad es la que permite validar, ajustar hiperparámetros y reentrenar con frecuencia.

### Fortalezas, en palabras del paper y de la práctica

| Fortaleza | Evidencia |
|---|---|
| Desempeño en datos tabulares | *"Among the 29 challenge winning solutions published at Kaggle's blog during 2015, 17 solutions used XGBoost"*; en la KDD Cup 2015 *"XGBoost was used by every winning team in the top-10"* (sección 1) |
| Velocidad | *"The system runs more than ten times faster than existing popular solutions on a single machine"* (sección 1) |
| Faltantes | El algoritmo *sparsity-aware* *"runs 50 times faster than the naive version"* (sección 3.4) |
| Regularización | Ω suaviza los pesos *"to avoid over-fitting"* (sección 2.1) |
| Escala | Fuera de memoria y distribuido: *"scales beyond billions of examples using far fewer resources than existing systems"* (resumen) |
| Producción | Monotonicidad, interacción, TreeSHAP, categóricas nativas, CPU/GPU con el mismo código |

### Uso en la ciencia y en la industria

| Ámbito | Caso | Fuente |
|---|---|---|
| Física de partículas | Ganó notoriedad en el Higgs Machine Learning Challenge (CERN-Kaggle, 2014); premio *HEP meets ML* 2016 | Chen y Guestrin (2016); Wikipedia "XGBoost" |
| Estadística | Premio John Chambers (American Statistical Association) 2016 | Wikipedia "XGBoost" |
| Benchmarks tabulares | XGBoost supera a modelos profundos para tablas y requiere menos ajuste | Shwartz-Ziv y Armon (2022), *Information Fusion* |
| Benchmarks tabulares | Los modelos de árboles siguen superando al deep learning en datos tabulares medianos | Grinsztajn, Oyallon y Varoquaux (2022), NeurIPS |
| **Riesgo de crédito** | XGBoost es el mejor método en varios conjuntos de datos de crédito reales; las redes profundas no lo superan | Gunnarsson et al. (2021), *European Journal of Operational Research* |
| **Burós de crédito** | Experian documenta el uso de gradient boosting en modelos de riesgo de consumo | Blog de Experian (2018) |
| Plataformas de ML | Uber entrena XGBoost distribuido sobre miles de millones de registros (ETA, fraude, demanda) | Uber Engineering (2019) |
| Banca regulada | 72 % de las firmas financieras del Reino Unido usan o desarrollan ML (2022) | Bank of England y FCA (2022) |
"""),

# ============================== 2. REPRODUCIR ==============================
("md", """
## 2. Reproducir XGBoost desde cero
Si podemos calcular el modelo a mano, podemos auditarlo. Lo hacemos en dos pasos:
1. **Un árbol de un nivel**: ganancia de todos los cortes candidatos de tres variables, dirección de faltantes (algoritmo 3 del paper) y pesos de hoja.
2. **Un modelo completo**: 3 árboles de profundidad 2 con $\\eta = 0{,}3$, construidos recursivamente con $G$ y $H$ y actualizando $g$ y $h$ después de cada árbol, comparado predicción por predicción con XGBoost.
"""),
("code", """
VARS3 = ["EXT_SOURCE_2", "EDAD", "RCI"]
X3 = app[VARS3].values; y3 = app.TARGET.values; base = y3.mean(); lam = 1.0
m1 = xgb.XGBClassifier(n_estimators=1, max_depth=1, learning_rate=1.0, reg_lambda=lam, gamma=0, min_child_weight=0, base_score=base, tree_method="exact").fit(X3, y3)
print("Árbol de XGBoost:\\n" + m1.get_booster().get_dump(with_stats=True)[0])
g = np.full(len(y3), base) - y3; h = np.full(len(y3), base * (1 - base)); G, H = g.sum(), h.sum()
mejor, curvas_gain = (-np.inf, None), {}
for j in range(X3.shape[1]):
    x = X3[:, j]; falt = np.isnan(x)
    o = np.argsort(x[~falt]); xv, gv, hv = x[~falt][o], g[~falt][o], h[~falt][o]
    Gm, Hm = g[falt].sum(), h[falt].sum()
    cg, ch = np.cumsum(gv), np.cumsum(hv)
    valido = np.r_[xv[1:] != xv[:-1], False]
    for direccion in ["derecha", "izquierda"]:
        GL = cg + (Gm if direccion == "izquierda" else 0); HL = ch + (Hm if direccion == "izquierda" else 0); GR, HR = G - GL, H - HL
        gain = GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - G ** 2 / (H + lam)
        gain = np.where(valido, gain, -np.inf); k = int(np.argmax(gain))
        curvas_gain[(VARS3[j], direccion)] = (xv[valido], gain[valido], falt.mean())
        if gain[k] > mejor[0]:
            mejor = (gain[k], dict(variable=VARS3[j], umbral=(xv[k] + xv[k + 1]) / 2, faltantes=direccion,
                                   w_izq=-GL[k] / (HL[k] + lam), w_der=-GR[k] / (HR[k] + lam), cover_izq=HL[k], cover_der=HR[k]))
print(f"Nuestra implementación: ganancia (sin el factor ½) = {mejor[0]:.3f}")
for k_, v_ in mejor[1].items(): print(f"   {k_}: {v_}")
"""),
("code", """
fig, ax = plt.subplots(1, 3, figsize=(19, 4.3))
for a_, v in zip(ax, VARS3):
    for direccion, c, ls in [("derecha", AZUL, "-"), ("izquierda", ORO, "--")]:
        xv_, gv_, fr = curvas_gain[(v, direccion)]
        a_.plot(xv_[::10], gv_[::10], color=c, ls=ls, lw=2, label=f"faltantes a la {direccion}")
    xv_, gv_, fr = curvas_gain[(v, "derecha")]; k = np.argmax(gv_)
    a_.axvline(xv_[k], color=ROJO, lw=1.5, ls=":"); a_.set_title(f"{v}: ganancia máx. {gv_.max():,.0f} ({fr:.0%} faltantes)"); a_.set_xlabel(v)
    if v == "RCI": a_.set_xlim(0, 2)
ax[0].set_ylabel("Gain (sin ½)"); ax[0].legend(); plt.suptitle("Búsqueda exacta: ganancia de cada corte candidato, con los faltantes a cada lado", y=1.03); plt.tight_layout(); plt.show()
"""),
("md", """
**Verificación:** misma variable, mismo umbral, misma dirección de los faltantes, misma ganancia (XGBoost reporta la ganancia **sin** el factor ½), mismos pesos $w^* = -G/(H + \\lambda)$ y mismo `cover` ($H = \\sum p(1-p)$, no el número de casos). El gráfico muestra la búsqueda completa: EXT_SOURCE_2 domina a las otras dos variables, y en EDAD y RCI la curva de ganancia es mucho más baja en todo el rango.

### Un modelo completo: 3 árboles de profundidad 2
"""),
("code", """
def mejor_corte(X, g, h, idx, lam):
    G, H = g[idx].sum(), h[idx].sum(); best = None
    for j in range(X.shape[1]):
        x = X[idx, j]; falt = np.isnan(x); ii = idx[~falt]
        o = np.argsort(x[~falt], kind="stable"); xv, gv, hv = x[~falt][o], g[ii][o], h[ii][o]
        Gm, Hm = g[idx[falt]].sum(), h[idx[falt]].sum(); cg, ch = np.cumsum(gv), np.cumsum(hv)
        valido = np.r_[xv[1:] != xv[:-1], False]
        for izq in (False, True):
            GL = cg + (Gm if izq else 0); HL = ch + (Hm if izq else 0); GR, HR = G - GL, H - HL
            gain = np.where(valido, GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - G ** 2 / (H + lam), -np.inf); k = int(np.argmax(gain))
            if best is None or gain[k] > best[0]: best = (gain[k], j, (xv[k] + xv[k + 1]) / 2, izq)
    return best
def construir(X, g, h, idx, nivel, prof, lam):
    w = -g[idx].sum() / (h[idx].sum() + lam)
    if nivel == prof: return {"hoja": w, "n": len(idx)}
    gain, j, umbral, izq = mejor_corte(X, g, h, idx, lam)
    x = X[idx, j]; va_izq = np.where(np.isnan(x), izq, x < umbral)
    return {"var": j, "umbral": umbral, "faltantes_izq": izq, "gain": gain,
            "izq": construir(X, g, h, idx[va_izq], nivel + 1, prof, lam), "der": construir(X, g, h, idx[~va_izq], nivel + 1, prof, lam)}
def aplicar(nodo, X):
    if "hoja" in nodo: return np.full(len(X), nodo["hoja"])
    x = X[:, nodo["var"]]; izq = np.where(np.isnan(x), nodo["faltantes_izq"], x < nodo["umbral"])
    out = np.empty(len(X)); out[izq] = aplicar(nodo["izq"], X[izq]); out[~izq] = aplicar(nodo["der"], X[~izq]); return out
def xgboost_propio(X, y, n_arboles=3, prof=2, eta=0.3, lam=1.0, base=None):
    margen = np.full(len(y), logit(base)); arboles = []
    for t in range(n_arboles):
        p = sigm(margen); g, h = p - y, p * (1 - p)                    # gradiente y Hessiano de la pérdida logística
        arbol = construir(X, g, h, np.arange(len(y)), 0, prof, lam); arboles.append(arbol)
        margen = margen + eta * aplicar(arbol, X)                      # shrinkage
    return arboles, margen
t0 = time.time(); arboles_p, margen_p = xgboost_propio(X3, y3, base=base); t_propio = time.time() - t0
m3 = xgb.XGBClassifier(n_estimators=3, max_depth=2, learning_rate=0.3, reg_lambda=1, gamma=0, min_child_weight=0, base_score=base, tree_method="exact").fit(app[VARS3], y3)
margen_x = m3.get_booster().predict(xgb.DMatrix(app[VARS3]), output_margin=True)
print(f"Implementación propia en {t_propio:.1f} s | diferencia máxima de margen vs. XGBoost: {np.abs(margen_p - margen_x).max():.2e} | de PD: {np.abs(sigm(margen_p) - sigm(margen_x)).max():.2e}")
def describir(nodo, prof=0):
    if "hoja" in nodo: return [f"{'   ' * prof}hoja: w = {nodo['hoja']:+.4f} ({nodo['n']:,} clientes)"]
    return [f"{'   ' * prof}{VARS3[nodo['var']]} < {nodo['umbral']:.4f}  (gain {nodo['gain']:.1f}; faltantes a la {'izquierda' if nodo['faltantes_izq'] else 'derecha'})"] + describir(nodo["izq"], prof + 1) + describir(nodo["der"], prof + 1)
for t, a_ in enumerate(arboles_p): print(f"Árbol {t + 1} (propio):"); print("\\n".join(describir(a_)))
fig = plt.figure(figsize=(19, 9.5)); gs_ = fig.add_gridspec(2, 3, height_ratios=[1.1, 1])
for t in range(3): dibujar_arbol(m3.get_booster(), t, fig.add_subplot(gs_[0, t]), f"Árbol {t + 1} de XGBoost", decimales=4)
axs = fig.add_subplot(gs_[1, :2]); muestra_ = np.random.default_rng(0).choice(len(y3), 5000, replace=False)
axs.scatter(sigm(margen_x[muestra_]) * 100, sigm(margen_p[muestra_]) * 100, s=6, color=AZUL, alpha=.4); axs.plot([0, 40], [0, 40], "k--", lw=1)
axs.set_xlabel("PD de XGBoost (%)"); axs.set_ylabel("PD de la implementación propia (%)"); axs.set_title("5 000 clientes: las PD coinciden")
axh = fig.add_subplot(gs_[1, 2]); axh.hist((margen_p - margen_x), bins=50, color=ROJO); axh.set_xlabel("diferencia de log-odds"); axh.set_title("Diferencias (error de punto flotante)")
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** unas 40 líneas reproducen XGBoost: el árbol se construye recursivamente con las sumas $G$ y $H$ de cada nodo, los pesos de las hojas son $-G/(H+\\lambda)$, el margen se actualiza con $\\eta$ y, antes de cada árbol, se recalculan $g = p - y$ y $h = p(1-p)$. Las tres estructuras coinciden con las de la librería y las predicciones difieren solo en el error de punto flotante (XGBoost acumula en precisión simple). Es la mejor forma de entender qué significa cada número del modelo: auditar XGBoost es auditar sumas de $g$ y $h$.
"""),

# ============================== 3. ESCALABILIDAD E HIPERPARÁMETROS ==============================
("md", """
## 3. Escalabilidad e hiperparámetros
### 3.1 Por qué escala (secciones 3 y 4 del paper)

| Componente | Idea |
|---|---|
| **Exact greedy** (algoritmo 1) | Enumera todos los cortes; costoso con datos grandes |
| **Aproximado** (algoritmo 2) | Propone cortes candidatos por percentiles y agrega estadísticas por "cubetas" |
| **Weighted quantile sketch** (sección 3.3) | Percentiles ponderados por $h_i$: la pérdida de segundo orden equivale a un MCO ponderado por $h_i$ |
| **Sparsity-aware** (algoritmo 3) | Dirección por defecto aprendida para faltantes y ceros; solo recorre los valores no faltantes |
| **Bloques por columna** (sección 4.1) | Datos preordenados y comprimidos por columna, reutilizados en todas las iteraciones |
| **Cache-aware y out-of-core** (4.2-4.3) | Prefetching, compresión y *sharding* de bloques en disco |
| **hist** (implementación actual) | Histogramas de gradientes con `max_bin` cubetas: el método por defecto desde la versión 2.0 |
"""),
("code", """
tiempos = {}
for tm, mb in [("exact", None), ("approx", 256), ("hist", 16), ("hist", 64), ("hist", 256), ("hist", 1024)]:
    kw = dict(tree_method=tm) | ({} if mb is None else dict(max_bin=mb))
    t0 = time.time(); mm = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, **kw).fit(XN_tr, ytr); s = time.time() - t0
    tiempos[f"{tm}" + ("" if mb is None else f" (max_bin = {mb})")] = {"segundos": s, "AUC 2025": roc_auc_score(yte, mm.predict_proba(XN_te)[:, 1])}
tab_t = pd.DataFrame(tiempos).T
display(tab_t.style.format({"segundos": "{:.2f}", "AUC 2025": "{:.4f}"}))
fig, ax = plt.subplots(figsize=(10, 3.8)); ax.barh(tab_t.index, tab_t.segundos, color=[ROJO, ORO] + [AZUL] * 4); ax.invert_yaxis()
for i, (s, a_) in enumerate(zip(tab_t.segundos, tab_t["AUC 2025"])): ax.text(s + 0.1, i, f"{s:.1f} s · AUC {a_:.4f}", va="center")
ax.set_xlabel("segundos (300 árboles, profundidad 4, 30 000 clientes, 2 núcleos)"); ax.set_title("Métodos de búsqueda de particiones"); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** `hist` agrupa cada variable en `max_bin` cubetas y construye histogramas de $g$ y $h$; con 256 cubetas el AUC es el mismo que con la búsqueda exacta, en una fracción del tiempo. Con 16 cubetas ya se pierde resolución. Con millones de clientes la diferencia de tiempo es de horas a minutos: por eso `hist` es el método por defecto.

### 3.2 Los hiperparámetros principales

| Grupo | Hiperparámetro | Qué controla | Efecto típico sobre el desempeño |
|---|---|---|---|
| Boosting | `learning_rate` (η) | Tamaño de cada paso (shrinkage) | Menor η: más árboles, mejor generalización, más tiempo |
| Boosting | `n_estimators` + `early_stopping_rounds` | Número de árboles | Se fija con early stopping en validación |
| Estructura | `max_depth` / `max_leaves` + `grow_policy` | Orden de las interacciones | Muy profundo: sobreajuste; 1: modelo aditivo |
| Estructura | `min_child_weight` | $H$ mínimo por hoja ($\\sum p(1-p)$) | Protege hojas con pocos malos |
| Regularización | `gamma` (γ) | Ganancia mínima para partir | Poda: menos segmentos espurios |
| Regularización | `reg_lambda` (λ) | Ridge sobre los pesos | Encoge segmentos pequeños |
| Regularización | `reg_alpha` (α) | Lasso sobre los pesos | Hojas sin evidencia → 0 |
| Aleatoriedad | `subsample` | Fracción de clientes por árbol | Menos varianza, menos tiempo |
| Aleatoriedad | `colsample_bytree` / `bylevel` / `bynode` | Fracción de variables | Decorrelaciona árboles (como el random forest) |
| Sistema | `tree_method`, `max_bin`, `device` | Búsqueda de particiones y hardware | Velocidad; `max_bin` bajo pierde resolución |
| Desbalance | `scale_pos_weight` | Peso de los malos | Mueve la PD: **descalibra** |
| Desbalance | `max_delta_step` | Tope a $|w_j|$ | Estabiliza con clases muy desbalanceadas |
| Producción | `monotone_constraints`, `interaction_constraints` | Forma permitida | Coherencia de negocio y regulatoria |

### 3.3 Efecto de cada hiperparámetro (uno a la vez)
Partimos de una configuración base (η = 0,1, profundidad 4, `min_child_weight` = 5, submuestreo 0,8 de filas y columnas, λ = 1) y movemos **un** hiperparámetro por vez. El número de árboles se elige siempre con early stopping en 2024.
"""),
("code", """
BASE = dict(n_estimators=3000, learning_rate=0.1, max_depth=4, min_child_weight=5, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            eval_metric="logloss", early_stopping_rounds=60, enable_categorical=True, random_state=0)
def ajustar(Xtr=None, Xva=None, Xte=None, **kw):
    Xtr = tr[FULL] if Xtr is None else Xtr; Xva = va[FULL] if Xva is None else Xva; Xte = te[FULL] if Xte is None else Xte
    t0 = time.time(); m = xgb.XGBClassifier(**(BASE | kw)).fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False); s = time.time() - t0
    pv, pt = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
    return m, {"árboles": m.best_iteration + 1, "log-loss 2024": log_loss(yva, pv), "AUC 2024": roc_auc_score(yva, pv), "AUC 2025": roc_auc_score(yte, pt), "PD media 2025": pt.mean(), "segundos": s}
BARRIDOS = {"max_depth": [1, 2, 3, 4, 6, 8, 10], "min_child_weight": [0, 1, 5, 20, 50, 100, 200], "gamma": [0, 0.5, 1, 2, 5, 10, 20],
            "reg_lambda": [0, 1, 5, 20, 50, 100, 300], "reg_alpha": [0, 1, 5, 10, 20, 50, 100], "subsample": [0.3, 0.5, 0.6, 0.8, 1.0],
            "colsample_bytree": [0.2, 0.3, 0.5, 0.8, 1.0], "max_delta_step": [0, 0.5, 1, 2, 5]}
t0 = time.time(); filas = []
for prm, vals in BARRIDOS.items():
    for v in vals: _, r = ajustar(**{prm: v}); filas.append({"hiperparámetro": prm, "valor": v} | r)
barridos = pd.DataFrame(filas); print(f"{len(barridos)} modelos en {time.time() - t0:.0f} s")
fig, ax = plt.subplots(2, 4, figsize=(21, 8.5)); ax = ax.ravel()
for a_, (prm, d) in zip(ax, barridos.groupby("hiperparámetro", sort=False)):
    xs_ = np.arange(len(d))
    a_.plot(xs_, d["AUC 2024"], "-o", color=AZUL, lw=2, label="AUC validación 2024"); a_.plot(xs_, d["AUC 2025"], "-s", color=ROJO, lw=2, label="AUC prueba 2025")
    a2 = a_.twinx(); a2.bar(xs_, d["árboles"], color=GRIS, alpha=.25); a2.set_ylabel("árboles (early stopping)", color=GRIS, fontsize=8); a2.grid(False)
    a_.set_zorder(a2.get_zorder() + 1); a_.patch.set_visible(False)
    a_.set_xticks(xs_); a_.set_xticklabels([f"{v:g}" for v in d.valor]); a_.set_title(prm); a_.set_ylim(0.77, 0.81)
ax[0].legend(fontsize=8, loc="lower right"); plt.suptitle("Un hiperparámetro a la vez (base: η = 0,1, profundidad 4, mcw 5, submuestreo 0,8, λ = 1)", y=1.0); plt.tight_layout(); plt.show()
display(barridos.pivot_table(index=["hiperparámetro", "valor"], values=["árboles", "AUC 2024", "AUC 2025"], sort=False).style.format({"árboles": "{:.0f}", "AUC 2024": "{:.4f}", "AUC 2025": "{:.4f}"}))
"""),
("md", """
**Lectura (barras grises: árboles que eligió el early stopping):**
- **`max_depth`** es el que más mueve el desempeño: con profundidad 1-2 el AUC 2025 es el más alto (0,801) y cae a 0,787-0,789 con profundidad 8-10, que memoriza interacciones espurias. En esta cartera el riesgo es casi aditivo y los árboles poco profundos bastan; con menos profundidad, el early stopping elige muchos más árboles (559 con profundidad 1 frente a 37 con profundidad 10).
- **`min_child_weight`, `gamma`, `reg_lambda`, `reg_alpha`** son frenos. En rangos moderados mejoran o no cambian el AUC (por ejemplo, `min_child_weight` = 100: 0,7985; λ = 50: 0,7995); en valores extremos dejan al modelo sin capacidad (α = 100: 0,790; `min_child_weight` = 200: 0,793). Notar cómo los frenos **aumentan el número de árboles**: cada árbol aporta menos y se necesitan más pasos.
- **`subsample` y `colsample_bytree`** tienen efectos pequeños aquí (±0,003); con muchas variables correlacionadas, usar pocas columnas por árbol (0,2) ayuda a decorrelacionar.
- **`max_delta_step`** limita el tamaño de los pasos en las hojas; su efecto es menor en esta cartera (8,7 % de malos) y crece con desbalances más extremos.
- Ninguno de estos ajustes, salvo la profundidad, cambia el AUC más de 0,3 puntos: XGBoost es **robusto** a sus hiperparámetros dentro de rangos razonables.

### 3.4 Tasa de aprendizaje y número de árboles
"""),
("code", """
fig, ax = plt.subplots(1, 2, figsize=(17, 4.5)); res_eta = {}
for eta, c in zip([0.3, 0.1, 0.03, 0.01], [ROJO, ORO, AZUL, VERDE]):
    m, r = ajustar(learning_rate=eta, early_stopping_rounds=200, n_estimators=6000); res_eta[eta] = r
    ll = m.evals_result()["validation_0"]["logloss"]; ax[0].plot(np.arange(1, len(ll) + 1), ll, color=c, lw=2, label=f"η = {eta}: {r['árboles']} árboles, AUC 2025 {r['AUC 2025']:.4f}, {r['segundos']:.0f} s")
ax[0].set_xscale("log"); ax[0].set_ylim(0.215, 0.26); ax[0].set_xlabel("árboles (escala log)"); ax[0].set_ylabel("log-loss validación 2024"); ax[0].legend(fontsize=9); ax[0].set_title("η y el número de árboles se eligen juntos")
res_spw = {}
for spw in [1, 2, 5, round((1 - ytr.mean()) / ytr.mean(), 1)]:
    _, r = ajustar(scale_pos_weight=spw); res_spw[spw] = r
d = pd.DataFrame(res_spw).T; xs_ = np.arange(len(d))
ax[1].bar(xs_ - 0.2, d["PD media 2025"] * 100, 0.4, color=ROJO, label="PD media predicha 2025"); ax[1].axhline(yte.mean() * 100, color="k", ls="--", label=f"tasa observada 2025 ({yte.mean():.2%})")
for i, a_ in enumerate(d["AUC 2025"]): ax[1].text(i - 0.2, d["PD media 2025"].iloc[i] * 100 / 2, f"PD {d['PD media 2025'].iloc[i]:.1%}\\nAUC {a_:.3f}", ha="center", fontsize=9, color="white", fontweight="bold")
ax[1].set_xticks(xs_ - 0.2); ax[1].set_xticklabels([f"scale_pos_weight = {v:g}" for v in d.index], fontsize=9); ax[1].set_ylabel("%"); ax[1].set_ylim(0, 18); ax[1].legend(loc="upper left"); ax[1].set_title("Pesar a los malos no mejora el orden y destruye la PD")
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:**
- **η:** con η = 0,3 el mínimo llega en 30 árboles y es el más alto (AUC 2025: 0,789); con η = 0,1, 73 árboles (0,797); con 0,03, 306 árboles (0,797); con 0,01, 1 049 árboles (0,799). El número de árboles crece en proporción inversa a η y el tiempo con él. En producción se elige el η más pequeño que el tiempo de entrenamiento permita y el early stopping decide los árboles.
- **`scale_pos_weight`:** es la recomendación habitual para clases desbalanceadas, pero en PD es un error: el AUC no mejora (incluso empeora con el peso "balanceado" de 9,7) y la PD media pasa de 8 % a 13-14 %, porque el modelo aprende la PD de una población ficticia con más malos. Si se usa, hay que corregir la PD como en el Módulo 3 (corrección de prior). Mejor no usarlo.

### 3.5 Búsqueda aleatoria: ¿qué hiperparámetros importan?
Combinamos todos los hiperparámetros al azar (40 configuraciones) y medimos cuánto se asocia cada uno con la log-loss de validación. La búsqueda formal (optimización bayesiana con Optuna) es el tema del Módulo 6.
"""),
("code", """
rng = np.random.default_rng(42); filas = []; t0 = time.time()
for i in range(40):
    prm = dict(max_depth=int(rng.integers(1, 9)), min_child_weight=float(np.exp(rng.uniform(np.log(0.5), np.log(200)))), gamma=float(rng.choice([0, 0, rng.uniform(0, 10)])),
               reg_lambda=float(np.exp(rng.uniform(np.log(0.1), np.log(100)))), reg_alpha=float(rng.choice([0, np.exp(rng.uniform(np.log(0.1), np.log(50)))])),
               subsample=float(rng.uniform(0.4, 1.0)), colsample_bytree=float(rng.uniform(0.2, 1.0)))
    _, r = ajustar(**prm); filas.append(prm | r)
busq = pd.DataFrame(filas).sort_values("log-loss 2024"); print(f"40 configuraciones en {time.time() - t0:.0f} s")
display(busq.head(6).style.format({c: "{:.3f}" for c in ["min_child_weight", "gamma", "reg_lambda", "reg_alpha", "subsample", "colsample_bytree"]} | {"log-loss 2024": "{:.5f}", "AUC 2024": "{:.4f}", "AUC 2025": "{:.4f}", "PD media 2025": "{:.2%}", "segundos": "{:.1f}"}))
corr = pd.Series({c: spearmanr(np.log1p(busq[c]) if c not in ["subsample", "colsample_bytree"] else busq[c], busq["log-loss 2024"])[0] for c in ["max_depth", "min_child_weight", "gamma", "reg_lambda", "reg_alpha", "subsample", "colsample_bytree"]})
fig, ax = plt.subplots(1, 2, figsize=(16, 4.3))
ax[0].scatter(busq["AUC 2024"], busq["AUC 2025"], c=busq["max_depth"], cmap="viridis", s=50); ax[0].set_xlabel("AUC validación 2024"); ax[0].set_ylabel("AUC prueba 2025")
sc = ax[0].collections[0]; plt.colorbar(sc, ax=ax[0], label="max_depth"); ax[0].set_title(f"Validación y prueba van juntas (Spearman {spearmanr(busq['AUC 2024'], busq['AUC 2025'])[0]:.2f})")
corr.sort_values().plot(kind="barh", ax=ax[1], color=[ROJO if v > 0 else VERDE for v in corr.sort_values()]); ax[1].axvline(0, color="k", lw=.8)
ax[1].set_xlabel("correlación de Spearman con la log-loss de validación (+ = peor)"); ax[1].set_title("¿Qué hiperparámetros mueven el desempeño?"); plt.tight_layout(); plt.show()
MEJOR = {k: busq.iloc[0][k] for k in ["max_depth", "min_child_weight", "gamma", "reg_lambda", "reg_alpha", "subsample", "colsample_bytree"]}; MEJOR["max_depth"] = int(MEJOR["max_depth"])
print("Mejor configuración (validación 2024):", {k: round(v, 3) if isinstance(v, float) else v for k, v in MEJOR.items()})
"""),
("md", """
**Lectura:** el AUC de validación 2024 y el de prueba 2025 van juntos entre configuraciones (Spearman 0,84): elegir con una validación temporal funciona. La **profundidad** es la que más se asocia con una peor log-loss (más profundidad, peor), seguida por la fracción de columnas por árbol (más columnas, peor) y por α y λ; un `min_child_weight` y un γ mayores se asocian con mejores resultados. La mejor configuración usa árboles de profundidad 2, solo 22 % de las variables y 47 % de los clientes por árbol. Receta práctica: η pequeño con early stopping, profundidad 2-4, `min_child_weight` moderado, submuestreo de filas y columnas, y búsqueda bayesiana para afinar (Módulo 6).
"""),

# ============================== 4. PD ==============================
("md", """
## 4. XGBoost para mejores modelos de PD
Ahora usamos todo lo anterior para construir el mejor modelo de PD posible y lo comparamos con dos scorecards logísticos (WoE con `optbinning`, entrenados con 2022-2024: con un año más de datos que XGBoost):
- **Scorecard WoE estándar**: todas las variables, con las de alta cardinalidad agrupadas por `optbinning` como cualquier categórica (la práctica habitual).
- **Scorecard WoE + target statistics**: el mismo, pero con las variables de alta cardinalidad reemplazadas por las target statistics que usa XGBoost: un scorecard con ingeniería experta adicional (Módulo 5).

### 4.1 La escalera de modelos
"""),
("code", """
from optbinning import BinningProcess
trv = pd.concat([tr, va]); VSC = NUM + CATL + ALTA
S = lambda d: d[VSC].astype({c: str for c in CATL + ALTA})
t0 = time.time()
bp = BinningProcess(VSC, categorical_variables=CATL + ALTA, min_bin_size=0.03,
                    binning_fit_params={c: {"cat_cutoff": 0.003, "max_n_bins": 6} for c in ALTA}).fit(S(trv), trv.TARGET)
lr_sc = LogisticRegression(C=1, max_iter=5000).fit(bp.transform(S(trv), metric="woe"), trv.TARGET); t_sc = time.time() - t0
p_sc = lr_sc.predict_proba(bp.transform(S(te), metric="woe"))[:, 1]
VTS = NUM + CATL + TS; ST = lambda d: d[VTS].astype({c: str for c in CATL})
bpT = BinningProcess(VTS, categorical_variables=CATL, min_bin_size=0.03).fit(ST(trv), trv.TARGET)
lr_scT = LogisticRegression(C=1, max_iter=5000).fit(bpT.transform(ST(trv), metric="woe"), trv.TARGET); p_scT = lr_scT.predict_proba(bpT.transform(ST(te), metric="woe"))[:, 1]
print(f"Scorecard WoE estándar: {len(VSC)} variables candidatas, ajustado en {t_sc:.0f} s | AUC 2025 = {roc_auc_score(yte, p_sc):.4f} | con target statistics: {roc_auc_score(yte, p_scT):.4f}")
FINAL = BASE | MEJOR | dict(learning_rate=0.03, n_estimators=8000, early_stopping_rounds=300)
MONO = {"EXT_SOURCE_1": -1, "EXT_SOURCE_2": -1, "EXT_SOURCE_3": -1, "RCI": 1, "EDAD": -1}
t0 = time.time(); m_fin = xgb.XGBClassifier(**FINAL).fit(tr[FULL], ytr, eval_set=[(tr[FULL], ytr), (va[FULL], yva)], verbose=False); t_fin = time.time() - t0
m_mono = xgb.XGBClassifier(**FINAL, monotone_constraints=MONO).fit(tr[FULL], ytr, eval_set=[(va[FULL], yva)], verbose=False)
p_fin, p_mono = m_fin.predict_proba(te[FULL])[:, 1], m_mono.predict_proba(te[FULL])[:, 1]
escalera = {"Logística con variables crudas": P1["Regresión logística"], "Árbol de decisión (CART)": P1["Árbol de decisión (CART)"], "Random forest": P1["Random forest"],
            "Gradient boosting clásico (scikit-learn)": P1["Gradient boosting (scikit-learn)"], "Scorecard WoE estándar": p_sc, "Scorecard WoE + target statistics": p_scT,
            "XGBoost casi por defecto": p0, "XGBoost ajustado": p_fin, "XGBoost ajustado + monotonicidad": p_mono}
tab_esc = pd.DataFrame({k: {"AUC 2025": roc_auc_score(yte, v), "Gini": 2 * roc_auc_score(yte, v) - 1, "KS": ks(yte, v), "log-loss": log_loss(yte, v), "Brier": brier_score_loss(yte, v)} for k, v in escalera.items()}).T
tab_esc["Δ Gini vs. scorecard"] = tab_esc.Gini - tab_esc.loc["Scorecard WoE estándar", "Gini"]
display(tab_esc.style.format("{:.4f}").format({"Δ Gini vs. scorecard": "{:+.4f}"}))
print(f"XGBoost ajustado: {m_fin.best_iteration + 1} árboles con η = 0,03 en {t_fin:.0f} s")
fig, ax = plt.subplots(1, 2, figsize=(17, 5))
cols8 = [GRIS, "#B0B7C3", VERDE, ORO, AZUL, "#4A6FA5", "#E58A99", ROJO, "#8B0000"]
ax[0].barh(tab_esc.index, tab_esc.Gini, color=cols8); ax[0].invert_yaxis(); ax[0].set_xlim(0.35, 0.63); ax[0].set_xlabel("Gini 2025")
for i, v in enumerate(tab_esc.Gini): ax[0].text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=9)
ax[0].axvline(tab_esc.loc["Scorecard WoE estándar", "Gini"], color=AZUL, ls="--", lw=1); ax[0].set_title("La escalera de modelos (prueba fuera de tiempo 2025)")
for k, c, ls in [("Logística con variables crudas", GRIS, ":"), ("Random forest", VERDE, "-"), ("Scorecard WoE estándar", AZUL, "-"), ("Scorecard WoE + target statistics", AZUL, "--"), ("XGBoost ajustado + monotonicidad", ROJO, "-")]:
    f_, t_, _ = roc_curve(yte, escalera[k]); ax[1].plot(f_, t_, color=c, ls=ls, lw=2.2, label=f"{k} (AUC {roc_auc_score(yte, escalera[k]):.3f})")
ax[1].plot([0, 1], [0, 1], "k--", lw=.8); ax[1].set_xlabel("tasa de falsos positivos (buenos rechazados)"); ax[1].set_ylabel("tasa de verdaderos positivos (malos detectados)"); ax[1].legend(fontsize=9); ax[1].set_title("Curvas ROC 2025")
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:**
- XGBoost ajustado con monotonicidad logra el mejor resultado (AUC 0,801; Gini 0,602): **4,7 puntos de Gini** más que el scorecard WoE estándar (0,555), con mejor log-loss y Brier, aun cuando el scorecard se entrenó con un año más de datos.
- XGBoost casi por defecto ya llega a 0,600: el ajuste de hiperparámetros agrega poco. La restricción monotónica no cuesta discriminación.
- El **scorecard con target statistics** llega a 0,598: con ingeniería experta adicional, el scorecard alcanza a XGBoost en esta cartera. XGBoost llega a ese techo solo; el scorecard necesita que el analista descubra qué transformar.
- Todos los ensembles y la logística cruda superan al scorecard estándar porque usan la información de las variables de alta cardinalidad (empleador, agencia, comercio) que el agrupamiento WoE habitual pierde.

### 4.2 ¿De dónde viene la ganancia?
Descomponemos la diferencia con modelos intermedios: ¿es la forma no lineal de cada variable, las interacciones o el uso de las variables de alta cardinalidad?
"""),
("code", """
desc = {}
desc["Scorecard WoE (todas las variables)"] = roc_auc_score(yte, p_sc)
_, r = ajustar(**(MEJOR | dict(max_depth=1, learning_rate=0.1))); desc["XGBoost con árboles de 1 nivel (aditivo, como un scorecard)"] = r["AUC 2025"]
desc["XGBoost ajustado (con interacciones)"] = roc_auc_score(yte, p_fin)
SIN_TS = NUM + CATL
_, r = ajustar(Xtr=tr[SIN_TS], Xva=va[SIN_TS], Xte=te[SIN_TS], **MEJOR); desc["XGBoost ajustado sin variables de alta cardinalidad"] = r["AUC 2025"]
bp2 = BinningProcess(NUM + CATL, categorical_variables=CATL, min_bin_size=0.03).fit(trv[NUM + CATL].astype({c: str for c in CATL}), trv.TARGET)
lr2 = LogisticRegression(C=1, max_iter=5000).fit(bp2.transform(trv[NUM + CATL].astype({c: str for c in CATL}), metric="woe"), trv.TARGET)
desc["Scorecard WoE sin variables de alta cardinalidad"] = roc_auc_score(yte, lr2.predict_proba(bp2.transform(te[NUM + CATL].astype({c: str for c in CATL}), metric="woe"))[:, 1])
tab_desc = pd.Series(desc).to_frame("AUC 2025"); tab_desc["Gini"] = 2 * tab_desc["AUC 2025"] - 1
display(tab_desc.style.format("{:.4f}"))
"""),
("md", """
**Lectura:**
- Un XGBoost de **árboles de un nivel** es un modelo aditivo, como un scorecard, y logra el mejor AUC (0,802): en esta cartera las **interacciones no aportan**. Es esperable: el riesgo del caso conductor se generó como una suma de efectos por variable.
- Sin las variables de alta cardinalidad, XGBoost (0,767) y el scorecard (0,764) casi empatan.
- La ventaja de XGBoost viene de **cómo usa la información**: encuentra solo la forma de cada variable y aprovecha las target statistics. Cuando el riesgo sí tiene interacciones (datos de comportamiento, sección 4.4), aparece una ventaja adicional.

### 4.3 ¿Cuántos datos necesita?
"""),
("code", """
tams = [2000, 5000, 10000, 20000, len(tr)]; filas = []; rng_ = np.random.default_rng(0)
for n in tams:
    idx = rng_.choice(len(tr), n, replace=False) if n < len(tr) else np.arange(len(tr)); sub = tr.iloc[idx]
    bpn = BinningProcess(VSC, categorical_variables=CATL + ALTA, min_bin_size=0.03, binning_fit_params={c: {"cat_cutoff": 0.003, "max_n_bins": 6} for c in ALTA}).fit(S(sub), sub.TARGET)
    lrn = LogisticRegression(C=1, max_iter=5000).fit(bpn.transform(S(sub), metric="woe"), sub.TARGET)
    a_sc = roc_auc_score(yte, lrn.predict_proba(bpn.transform(S(te), metric="woe"))[:, 1])
    mx = xgb.XGBClassifier(**(BASE | MEJOR)).fit(sub[FULL], sub.TARGET, eval_set=[(va[FULL], yva)], verbose=False)
    filas.append({"clientes": n, "Scorecard WoE": a_sc, "XGBoost ajustado": roc_auc_score(yte, mx.predict_proba(te[FULL])[:, 1])})
curva_n = pd.DataFrame(filas).set_index("clientes"); display(curva_n.style.format("{:.4f}"))
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(curva_n.index, curva_n["Scorecard WoE"], "-o", color=AZUL, lw=2.5, label="Scorecard WoE"); ax.plot(curva_n.index, curva_n["XGBoost ajustado"], "-s", color=ROJO, lw=2.5, label="XGBoost ajustado")
ax.set_xscale("log"); ax.set_xlabel("clientes de entrenamiento (escala log)"); ax.set_ylabel("AUC 2025"); ax.legend(); ax.set_title("Curva de aprendizaje: la ventaja de XGBoost crece con los datos"); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** XGBoost es mejor en todos los tamaños y la brecha es mayor con pocos datos (0,779 frente a 0,695 con 2 000 clientes): el agrupamiento WoE de 31 variables, incluidas las de alta cardinalidad, necesita muchos casos para estabilizarse. **Advertencia:** XGBoost usa además la validación 2024 para el early stopping en todos los tamaños, lo que lo favorece con muestras pequeñas. Con 30 000 clientes la brecha es de 2,1 puntos de AUC.

### 4.4 En datos reales de comportamiento de pago
El caso conductor es sintético y su riesgo es casi aditivo. Repetimos la comparación en un conjunto **real**: *Default of Credit Card Clients* (Taiwán, UCI; 30 000 tarjetas, 22 % de default), con límite, datos demográficos y seis meses de historial de pago, facturación y pagos. Agregamos dos razones habituales (utilización = deuda / límite y pago / deuda anterior). Sin fechas, usamos una partición estratificada: 52,5 % entrenamiento, 17,5 % validación (early stopping) y 30 % prueba.
"""),
("code", """
tw = pd.read_csv(DATA / "taiwan_default.csv"); y_tw = tw.default.values; X_tw = tw.drop(columns=["ID", "default"])
for k in range(1, 7): X_tw[f"UTIL{k}"] = X_tw[f"BILL_AMT{k}"] / X_tw.LIMIT_BAL
for k in range(1, 6): X_tw[f"PAGO_RATIO{k}"] = X_tw[f"PAY_AMT{k}"] / X_tw[f"BILL_AMT{k + 1}"].clip(lower=1)
from sklearn.model_selection import train_test_split
Xa_, Xp_, ya_, yp_ = train_test_split(X_tw, y_tw, test_size=0.3, random_state=0, stratify=y_tw)
Xe_, Xv_, ye_, yv_ = train_test_split(Xa_, ya_, test_size=0.25, random_state=0, stratify=ya_)
res_tw = {}
sc_ = StandardScaler().fit(Xa_); res_tw["Logística con variables crudas"] = LogisticRegression(max_iter=5000).fit(sc_.transform(Xa_), ya_).predict_proba(sc_.transform(Xp_))[:, 1]
bp_tw = BinningProcess(X_tw.columns.tolist(), min_bin_size=0.03).fit(Xa_, ya_)
res_tw["Scorecard WoE"] = LogisticRegression(C=1, max_iter=5000).fit(bp_tw.transform(Xa_, metric="woe"), ya_).predict_proba(bp_tw.transform(Xp_, metric="woe"))[:, 1]
res_tw["Random forest"] = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, max_features="sqrt", n_jobs=-1, random_state=0).fit(Xa_, ya_).predict_proba(Xp_)[:, 1]
for nombre, kw in [("XGBoost profundidad 1 (aditivo)", dict(max_depth=1)), ("XGBoost profundidad 3", dict(max_depth=3)),
                   ("XGBoost profundidad 6 + regularización", dict(max_depth=6, min_child_weight=5, subsample=0.8, colsample_bytree=0.8))]:
    m_ = xgb.XGBClassifier(n_estimators=5000, learning_rate=0.03, eval_metric="logloss", early_stopping_rounds=200, **kw).fit(Xe_, ye_, eval_set=[(Xv_, yv_)], verbose=False)
    res_tw[nombre] = m_.predict_proba(Xp_)[:, 1]
tab_tw = pd.DataFrame({k: {"AUC": roc_auc_score(yp_, v), "Gini": 2 * roc_auc_score(yp_, v) - 1, "KS": ks(yp_, v), "log-loss": log_loss(yp_, v)} for k, v in res_tw.items()}).T
tab_tw["Δ Gini vs. scorecard"] = tab_tw.Gini - tab_tw.loc["Scorecard WoE", "Gini"]
display(tab_tw.style.format("{:.4f}").format({"Δ Gini vs. scorecard": "{:+.4f}"}))
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.barh(tab_tw.index, tab_tw.Gini, color=[GRIS, AZUL, VERDE, "#E58A99", ROJO, "#8B0000"]); ax.invert_yaxis(); ax.set_xlim(0.35, 0.6)
for i, v in enumerate(tab_tw.Gini): ax.text(v + 0.003, i, f"{v:.3f}", va="center")
ax.axvline(tab_tw.loc["Scorecard WoE", "Gini"], color=AZUL, ls="--", lw=1); ax.set_xlabel("Gini en prueba"); ax.set_title("Datos reales (tarjetas de crédito, Taiwán): Gini por modelo"); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** en datos reales con historial de pago, los modelos de árboles superan claramente al scorecard WoE (+1,2 a +2,9 puntos de Gini) y la logística cruda queda muy atrás (las relaciones con los atrasos y la utilización son fuertemente no lineales). Aquí las **interacciones sí aportan**: XGBoost pasa de Gini 0,546 con árboles de 1 nivel a 0,556 con profundidad 6. El random forest queda incluso algo por encima (0,562); con ajuste de hiperparámetros XGBoost llega a un nivel similar (Módulo 6). Nota: el scorecard, la logística y el random forest se entrenaron con el 70 % de los datos; XGBoost, con el 52,5 % y el resto para early stopping.

### 4.5 Early stopping del modelo final
"""),
("code", """
ev = m_fin.evals_result()
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(ev["validation_0"]["logloss"], color=AZUL, label="entrenamiento 2022-2023"); ax.plot(ev["validation_1"]["logloss"], color=ROJO, label="validación 2024")
ax.axvline(m_fin.best_iteration, color=GRIS, ls="--", label=f"mejor iteración = {m_fin.best_iteration + 1}")
ax.set_xlabel("árboles"); ax.set_ylabel("log-loss"); ax.legend(); ax.set_title("Early stopping con validación temporal (η = 0,03)"); plt.tight_layout(); plt.show()
"""),
("md", """
### 4.6 Valor de negocio: tasa de malos y utilidad
Con los supuestos económicos del Módulo 3 (margen de un bueno: 8,25 % del monto; pérdida de un malo: 60 % del monto), comparamos las decisiones de ambos modelos en 2025 para cada tasa de aprobación.
"""),
("code", """
monto = te.AMT_CREDIT.values; MARGEN, PERDIDA = 0.0825, 0.60
def curva_aprob(p):
    o = np.argsort(p); y_o, m_o = yte[o], monto[o]; n = np.arange(1, len(p) + 1)
    malos = np.cumsum(y_o) / n; util = np.cumsum(np.where(y_o == 0, MARGEN * m_o, -PERDIDA * m_o))
    return n / len(p), malos, util
fig, ax = plt.subplots(1, 2, figsize=(17, 4.6)); res_neg = {}
for k, c in [("Scorecard WoE estándar", AZUL), ("Scorecard WoE + target statistics", ORO), ("XGBoost ajustado + monotonicidad", ROJO)]:
    ap, malos, util = curva_aprob(escalera[k]); i80 = int(0.8 * len(ap)) - 1
    ax[0].plot(ap * 100, malos * 100, color=c, lw=2.5, label=k); ax[1].plot(ap * 100, util / 1e6, color=c, lw=2.5, label=f"{k}: máx. S/ {util.max() / 1e6:.2f} MM al {ap[np.argmax(util)]:.0%}")
    res_neg[k] = {"tasa de malos (aprob. 80 %)": malos[i80], "utilidad (aprob. 80 %), S/ MM": util[i80] / 1e6, "utilidad máxima, S/ MM": util.max() / 1e6, "aprobación óptima": ap[np.argmax(util)]}
ax[0].set_xlim(20, 100); ax[0].set_ylim(0, 7); ax[0].set_xlabel("tasa de aprobación (%)"); ax[0].set_ylabel("tasa de malos de los aprobados (%)"); ax[0].legend(); ax[0].set_title("Misma aprobación, menos malos")
ax[1].set_xlabel("tasa de aprobación (%)"); ax[1].set_ylabel("utilidad 2025 (S/ MM)"); ax[1].legend(fontsize=9); ax[1].set_title("Curva de utilidad (margen 8,25 %, pérdida 60 %)")
plt.tight_layout(); plt.show()
tab_neg = pd.DataFrame(res_neg).T; display(tab_neg.style.format({"tasa de malos (aprob. 80 %)": "{:.2%}", "utilidad (aprob. 80 %), S/ MM": "{:.2f}", "utilidad máxima, S/ MM": "{:.2f}", "aprobación óptima": "{:.0%}"}))
corte_sc, corte_x = np.quantile(p_sc, 0.8), np.quantile(p_mono, 0.8)
sw = pd.DataFrame({"Scorecard": np.where(p_sc <= corte_sc, "aprueba", "rechaza"), "XGBoost": np.where(p_mono <= corte_x, "aprueba", "rechaza"), "y": yte, "monto": monto})
display(sw.groupby(["Scorecard", "XGBoost"]).agg(clientes=("y", "size"), tasa_malos=("y", "mean"), monto_MM=("monto", lambda m_: m_.sum() / 1e6)).style.format({"clientes": "{:,}", "tasa_malos": "{:.2%}", "monto_MM": "{:.1f}"}).set_caption("Swap set al 80 % de aprobación"))
"""),
("md", """
**Lectura:** al 80 % de aprobación, la tasa de malos de los aprobados baja de 3,16 % (scorecard estándar) a 2,88 % con XGBoost, y la utilidad sube de S/ 21,3 MM a S/ 22,3 MM: **S/ 1,1 MM más en un año** con la misma cantidad de clientes. El scorecard con target statistics queda en medio (2,99 %, S/ 21,5 MM). El *swap set* lo hace concreto: los 655 clientes que el scorecard aprobaría y XGBoost rechaza tienen 12,2 % de malos; los 655 que entran a cambio, 7,0 %. Así se justifica un modelo retador ante un comité: en soles, no en AUC.

### 4.7 Calibración de la PD
Ningún modelo está calibrado en 2025 (un año más benigno). Igual que en el Módulo 3, se recalibra con Platt en el 1S-2025 y se evalúa en el 2S-2025.
"""),
("code", """
cal = (te.FECHA_SOLICITUD < "2025-07").values; ev_ = ~cal
def platt(p):
    lp = logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1); m_ = LogisticRegression(C=1e6).fit(lp[cal], yte[cal]); return m_.predict_proba(lp)[:, 1]
filas = []; curvas_cal = {}
for nombre, pp in [("Scorecard WoE", p_sc), ("Scorecard WoE + Platt", platt(p_sc)), ("XGBoost monotónico", p_mono), ("XGBoost monotónico + Platt", platt(p_mono))]:
    filas.append({"modelo": nombre, "PD media": pp[ev_].mean(), "tasa observada": yte[ev_].mean(), "Brier": brier_score_loss(yte[ev_], pp[ev_]), "log-loss": log_loss(yte[ev_], pp[ev_]), "AUC": roc_auc_score(yte[ev_], pp[ev_])})
    dec = pd.qcut(pp[ev_], 10, labels=False, duplicates="drop"); curvas_cal[nombre] = pd.DataFrame({"p": pp[ev_], "y": yte[ev_]}).groupby(dec).mean()
display(pd.DataFrame(filas).set_index("modelo").style.format({"PD media": "{:.2%}", "tasa observada": "{:.2%}", "Brier": "{:.5f}", "log-loss": "{:.5f}", "AUC": "{:.4f}"}))
fig, ax = plt.subplots(figsize=(8, 5))
for (k, d), c, ls in zip(curvas_cal.items(), [AZUL, AZUL, ROJO, ROJO], [":", "-", ":", "-"]): ax.plot(d.p * 100, d.y * 100, ls=ls, marker="o", color=c, lw=2, label=k)
ax.plot([0, 30], [0, 30], "k--", lw=1); ax.set_xlabel("PD predicha por decil (%)"); ax.set_ylabel("tasa observada 2S-2025 (%)"); ax.legend(); ax.set_title("Calibración por deciles (2S-2025)"); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** ambos sobreestiman la PD de 2025 por el ciclo; Platt corrige el nivel sin tocar el orden (el AUC no cambia). Después de recalibrar, XGBoost conserva su ventaja en Brier y log-loss: mejor discriminación **y** PD calibrada.

### 4.8 Restricciones monotónicas y de interacción
En crédito, un comité exige que **más score externo nunca aumente la PD** y que **más endeudamiento nunca la reduzca**. `monotone_constraints` lo garantiza: una partición solo se acepta si los pesos respetan el orden, y los pesos de los descendientes quedan acotados.
"""),
("code", """
fila = te[FULL].iloc[[3]].copy(); grid_r = np.linspace(0, 2, 60); grid_e = np.linspace(0.05, 0.85, 60)
fig, ax = plt.subplots(1, 2, figsize=(16, 4.3))
for nombre, m, c in [("sin restricción", m_fin, GRIS), ("monotónico", m_mono, ROJO)]:
    ax[0].plot(grid_r, [m.predict_proba(fila.assign(RCI=r))[0, 1] * 100 for r in grid_r], color=c, lw=2.5, label=nombre)
    ax[1].plot(grid_e, [m.predict_proba(fila.assign(EXT_SOURCE_2=e))[0, 1] * 100 for e in grid_e], color=c, lw=2.5, label=nombre)
ax[0].set_xlabel("RCI"); ax[0].set_ylabel("PD del cliente (%)"); ax[0].legend(); ax[0].set_title("PD al variar la RCI: nunca baja con más carga")
ax[1].set_xlabel("EXT_SOURCE_2"); ax[1].set_ylabel("PD del cliente (%)"); ax[1].legend(); ax[1].set_title("PD al variar EXT_SOURCE_2: nunca sube con mejor score")
plt.tight_layout(); plt.show()
GRUPOS = [["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"], ["EDAD", "RCI", "ANTIG", "PENSIONISTA", "CREDITO_INGRESO"]]
m_int = xgb.XGBClassifier(**FINAL, monotone_constraints=MONO, interaction_constraints=GRUPOS + [[c] for c in FULL if c not in sum(GRUPOS, [])]).fit(tr[FULL], ytr, eval_set=[(va[FULL], yva)], verbose=False)
print(f"AUC 2025: sin restricciones {roc_auc_score(yte, p_fin):.4f} | monotónico {roc_auc_score(yte, p_mono):.4f} | monotónico + interacciones solo dentro de grupos {roc_auc_score(yte, m_int.predict_proba(te[FULL])[:, 1]):.4f}")
"""),
("md", """
### 4.9 Explicaciones por cliente (TreeSHAP nativo)
`pred_contribs=True` descompone el log-odds de cada cliente en aportes por variable que **suman exactamente** la predicción. Promediando sus valores absolutos se obtiene una importancia global consistente.
"""),
("code", """
dm = xgb.DMatrix(te[FULL], enable_categorical=True)
contrib = m_mono.get_booster().predict(dm, pred_contribs=True)
print("Suma de contribuciones = log-odds predicho:", np.allclose(contrib.sum(1), m_mono.get_booster().predict(dm, output_margin=True), atol=1e-3))
imp = pd.Series(np.abs(contrib[:, :-1]).mean(0), index=FULL).sort_values(ascending=False)
fig, ax = plt.subplots(1, 2, figsize=(18, 5.2), gridspec_kw={"width_ratios": [1, 1.2]})
imp.head(15)[::-1].plot(kind="barh", ax=ax[0], color=AZUL); ax[0].set_xlabel("media de |contribución| (log-odds)"); ax[0].set_title("Importancia global (TreeSHAP)")
i_alto = int(np.argsort(p_mono)[-30]); c_ = pd.Series(contrib[i_alto, :-1], index=FULL); top = c_.reindex(c_.abs().sort_values(ascending=False).index[:10])
inicio = contrib[i_alto, -1]; acum = inicio + np.r_[0, np.cumsum(top.values)]
for k_, (nombre, v) in enumerate(top.items()):
    ax[1].barh(k_, v, left=acum[k_], color=ROJO if v > 0 else VERDE); ax[1].text(max(acum[k_], acum[k_] + v) + 0.03, k_, f"{v:+.2f}", va="center", fontsize=9)
def fmt(v): return "faltante" if pd.isna(v) else (f"{v:.3g}" if isinstance(v, (int, float, np.integer, np.floating)) else str(v))
ax[1].set_yticks(range(len(top))); ax[1].set_yticklabels([f"{n} = {fmt(te[n].iloc[i_alto])}" for n in top.index], fontsize=9)
ax[1].invert_yaxis(); ax[1].axvline(inicio, color=GRIS, ls="--"); ax[1].set_xlabel("log-odds acumulado")
ax[1].set_title(f"Un cliente de alto riesgo: de la base ({sigm(inicio):.1%}) a su PD ({p_mono[i_alto]:.1%})"); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** las fuentes externas dominan la importancia, seguidas por las target statistics del empleador y la agencia, la RCI y la edad. La cascada de un cliente muestra **por qué** su PD es alta: cada barra es una razón de decisión cuantificada. Esto es lo que permite usar XGBoost en originación con *reason codes* (Módulo 7).

### 4.10 Estabilidad en el tiempo
"""),
("code", """
def psi(a, b, k=10):
    cortes = np.quantile(a, np.linspace(0, 1, k + 1)); cortes[0], cortes[-1] = -np.inf, np.inf
    pa = np.histogram(a, cortes)[0] / len(a); pb = np.histogram(b, cortes)[0] / len(b); return np.sum((pb - pa) * np.log(pb / pa))
p_sc_va = lr_sc.predict_proba(bp.transform(S(va), metric="woe"))[:, 1]; p_x_va = m_mono.predict_proba(va[FULL])[:, 1]
trim = (te.FECHA_SOLICITUD.str[5:7].astype(int).values - 1) // 3 + 1
est = pd.DataFrame({f"T{q}-2025": {"Scorecard WoE": roc_auc_score(yte[trim == q], p_sc[trim == q]), "XGBoost monotónico": roc_auc_score(yte[trim == q], p_mono[trim == q])} for q in [1, 2, 3, 4]}).T
est.loc["AUC 2024 (validación)"] = [roc_auc_score(yva, p_sc_va), roc_auc_score(yva, p_x_va)]
est.loc["PSI de la PD 2024 → 2025"] = [psi(p_sc_va, p_sc), psi(p_x_va, p_mono)]
display(est.style.format("{:.4f}"))
"""),
("md", """
**Lectura:** la ventaja de XGBoost sobre el scorecard estándar se mantiene en los cuatro trimestres de 2025 (entre 2,0 y 2,8 puntos de AUC), y la distribución de su PD es tan estable como la del scorecard (PSI de 0,003, muy por debajo de 0,10). En 2024 el scorecard parece mejor, pero para él 2024 está dentro de la muestra de entrenamiento; para XGBoost es validación.

### Resumen de la sección 4
| | Scorecard WoE | XGBoost ajustado + monotonicidad |
|---|---|---|
| Discriminación 2025 | Referencia (el scorecard con target statistics lo alcanza) | **+4,7 puntos de Gini** frente al estándar |
| Tasa de malos al 80 % de aprobación | Referencia | **Menor** |
| Utilidad | Referencia | **Mayor** |
| Calibración tras Platt | Buena | Buena |
| Coherencia de negocio | Por construcción | Garantizada con restricciones monotónicas |
| Explicación por cliente | Tabla de puntos | TreeSHAP exacto |
| Estabilidad 2024 → 2025 | Estable | Estable |
| Datos necesarios | Pocos | Más (curva de aprendizaje) |
"""),

# ============================== 5. INNOVACIONES ==============================
("md", """
## 5. Innovaciones recientes de XGBoost (2023-2026)

| Versión (fecha) | Innovación | Relevancia para riesgo de crédito |
|---|---|---|
| **2.0** (sep. 2023) | Parámetro unificado `device` (cpu/cuda); `hist` por defecto; **árboles multi-salida** (`multi_strategy="multi_output_tree"`); **regresión por cuantiles** (`reg:quantileerror`); intercepto estimado automáticamente | Un solo código para CPU y GPU; cuantiles para LGD, EAD o ingresos |
| **2.1** (jun. 2024) | Entrada nativa de DataFrames (pandas, Arrow); modelos en UBJSON por defecto; avances en multi-salida y aprendizaje federado | Menos conversiones y memoria; despliegue más robusto |
| **3.0** (feb. 2025) | `ExtMemQuantileDMatrix`: **memoria externa** rápida en CPU y GPU, también distribuida | Entrenar con carteras que no caben en memoria |
| **3.1** (sep. 2025) | **Re-codificador de categorías**: el modelo guarda las categorías y re-codifica en inferencia; soporte categórico estable; se eliminan `gpu_hist` y `gpu_id` | Consistencia entre entrenamiento y producción |
| **3.2** (feb. 2026) | Árboles **vector-leaf** ampliados (incluye cuantiles); muestreo basado en gradientes en CPU | Varios cuantiles en un solo árbol |
| **3.3** (jun. 2026) | **Expectiles** (`reg:expectileerror`); **categóricas activadas por defecto**; TreeSHAP reescrito; RNG serializado (**reproducible**); `gblinear` deprecado | Reproducibilidad (auditoría); explicaciones más estables |
| **3.4** (ago. 2026) | Vector-leaf completo (categóricas, DART, **restricciones monotónicas y de interacción**) | Modelos multi-salida que cumplen restricciones regulatorias |

Fuentes: notas de versión en `xgboost.readthedocs.io/en/stable/changes`.

### 5.1 Ejemplo: el re-codificador de categorías (3.1) frente a versiones anteriores
Hasta la versión 3.0, XGBoost usaba los **códigos enteros** de las categorías de pandas tal como llegaban. Si en producción un lote no trae una categoría (o trae una nueva), pandas asigna otros códigos y el modelo **lee mal las categorías sin dar ningún error**. Simulamos ese pipeline antiguo (códigos enteros) y lo comparamos con el comportamiento actual en un lote de producción de 2025 en el que **no hay ningún cliente con ocupación "Accountants"**.
"""),
("code", """
CAT5 = ["NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE", "NAME_FAMILY_STATUS"]; NUM5 = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EDAD", "RCI"]
def codigos(d):                                   # pipeline "antiguo": cada lote convierte sus categorías a códigos con las categorías que observa
    out = d[NUM5].copy()
    for c in CAT5: out[c] = pd.Categorical(d[c].astype(str)).codes
    return out
viejo = xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, feature_types=["q"] * 5 + ["c"] * 5, enable_categorical=True).fit(codigos(tr), ytr)
nuevo = xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, enable_categorical=True).fit(tr[NUM5 + CAT5], ytr)
lote = te[te.OCCUPATION_TYPE != "Accountants"].copy()                       # lote de producción sin una categoría
lote_prod = lote.copy()
for c in CAT5: lote_prod[c] = lote_prod[c].astype(str).astype("category")     # en producción, pandas infiere las categorías del lote
p_ok_viejo = viejo.predict_proba(codigos(lote).assign(**{c: pd.Categorical(lote[c].astype(str), categories=sorted(tr[c].astype(str).unique())).codes for c in CAT5}))[:, 1]
p_mal_viejo = viejo.predict_proba(codigos(lote_prod))[:, 1]
p_ok_nuevo = nuevo.predict_proba(lote[NUM5 + CAT5])[:, 1]; p_prod_nuevo = nuevo.predict_proba(lote_prod[NUM5 + CAT5])[:, 1]
yl = lote.TARGET.values
tab_rec = pd.DataFrame({
    "Pipeline antiguo (códigos enteros)": {"AUC con códigos correctos": roc_auc_score(yl, p_ok_viejo), "AUC con el lote de producción": roc_auc_score(yl, p_mal_viejo),
                                           "dif. media de PD (pp)": 100 * np.abs(p_mal_viejo - p_ok_viejo).mean(), "% clientes con PD distinta en > 1 pp": (np.abs(p_mal_viejo - p_ok_viejo) > 0.01).mean()},
    "XGBoost ≥ 3.1 (re-codificador)": {"AUC con códigos correctos": roc_auc_score(yl, p_ok_nuevo), "AUC con el lote de producción": roc_auc_score(yl, p_prod_nuevo),
                                       "dif. media de PD (pp)": 100 * np.abs(p_prod_nuevo - p_ok_nuevo).mean(), "% clientes con PD distinta en > 1 pp": (np.abs(p_prod_nuevo - p_ok_nuevo) > 0.01).mean()}}).T
display(tab_rec.style.format({"AUC con códigos correctos": "{:.4f}", "AUC con el lote de producción": "{:.4f}", "dif. media de PD (pp)": "{:.2f}", "% clientes con PD distinta en > 1 pp": "{:.1%}"}))
fig, ax = plt.subplots(1, 2, figsize=(15, 4.3))
ax[0].scatter(p_ok_viejo * 100, p_mal_viejo * 100, s=4, alpha=.3, color=ROJO); ax[0].plot([0, 50], [0, 50], "k--", lw=1); ax[0].set_title("Pipeline antiguo: PD correcta vs. PD en producción")
ax[1].scatter(p_ok_nuevo * 100, p_prod_nuevo * 100, s=4, alpha=.3, color=VERDE); ax[1].plot([0, 50], [0, 50], "k--", lw=1); ax[1].set_title("XGBoost ≥ 3.1: el modelo re-codifica por nombre")
for a_ in ax: a_.set_xlabel("PD con las categorías de entrenamiento (%)"); a_.set_ylabel("PD con el lote de producción (%)")
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** en el pipeline antiguo, la ausencia de una sola ocupación desplaza los códigos de todas las siguientes y el modelo asigna a miles de clientes la ocupación equivocada: sus PD cambian sin ningún aviso y el AUC cae. Con el re-codificador, el modelo guarda los **nombres** de las categorías y re-codifica cada lote: PD idénticas. Es un error clásico de MLOps que la librería ahora resuelve por diseño (Módulo 12).

### 5.2 Otras innovaciones en código
"""),
("code", """
# Categóricas por defecto (3.3) y dispositivo unificado (2.0)
print("enable_categorical por defecto:", xgb.XGBClassifier().get_params()["enable_categorical"], "| device:", m_fin.get_params().get("device"))
# Muestreo reproducible (3.3): dos entrenamientos con la misma semilla y submuestreo dan el mismo modelo
a = xgb.XGBClassifier(n_estimators=50, subsample=0.7, colsample_bytree=0.7, random_state=7).fit(tr[FULL], ytr).predict_proba(te[FULL])[:, 1]
b = xgb.XGBClassifier(n_estimators=50, subsample=0.7, colsample_bytree=0.7, random_state=7).fit(tr[FULL], ytr).predict_proba(te[FULL])[:, 1]
print("Modelos idénticos con la misma semilla:", np.array_equal(a, b))
"""),
("code", """
# Regresión por cuantiles (2.0) con un árbol vector-leaf (3.2) y expectiles (3.3): ingreso según edad
Xq = app[["EDAD", "PENSIONISTA"]]; yq = np.log(app.AMT_INCOME_TOTAL)
q = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.array([0.1, 0.5, 0.9]), multi_strategy="multi_output_tree", tree_method="hist", n_estimators=100, max_depth=3).fit(Xq, yq)
e = xgb.XGBRegressor(objective="reg:expectileerror", expectile_alpha=np.array([0.1, 0.9]), n_estimators=100, max_depth=3).fit(Xq, yq)
grid_q = pd.DataFrame({"EDAD": np.arange(22, 68), "PENSIONISTA": 0})
fig, ax = plt.subplots(figsize=(10, 4))
qq = np.exp(q.predict(grid_q)); ee = np.exp(e.predict(grid_q))
ax.fill_between(grid_q.EDAD, qq[:, 0], qq[:, 2], color=AZUL, alpha=.2, label="cuantiles 10-90 % (un solo modelo vector-leaf)")
ax.plot(grid_q.EDAD, qq[:, 1], color=AZUL, lw=2, label="mediana"); ax.plot(grid_q.EDAD, ee[:, 0], "--", color=ORO, label="expectil 10 %"); ax.plot(grid_q.EDAD, ee[:, 1], "--", color=ROJO, label="expectil 90 %")
ax.set_xlabel("edad"); ax.set_ylabel("ingreso anual (S/)"); ax.legend(fontsize=9); ax.set_title("Cuantiles y expectiles del ingreso: capacidad de pago con incertidumbre"); plt.show()
"""),
("md", """
**Memoria externa (3.0), en pseudocódigo:** para carteras que no caben en RAM, se define un iterador que entrega lotes desde disco o una base de datos, y `ExtMemQuantileDMatrix` construye el índice de cuantiles por lotes:
```python
class LotesDeCartera(xgb.DataIter):
    def __init__(self, rutas): self.rutas, self.i = rutas, 0; super().__init__(cache_prefix="cache")
    def next(self, input_data):
        if self.i == len(self.rutas): return False
        df = pd.read_parquet(self.rutas[self.i]); input_data(data=df[FEATS], label=df.TARGET); self.i += 1; return True
    def reset(self): self.i = 0
dtrain = xgb.ExtMemQuantileDMatrix(LotesDeCartera(rutas), max_bin=256)
booster = xgb.train({"tree_method": "hist", "objective": "binary:logistic", "device": "cuda"}, dtrain, num_boost_round=500)
```

## 6. Ejercicios
1. Extiende la implementación propia de la sección 2 con `gamma` y `min_child_weight` y verifica contra XGBoost con γ = 50 y `min_child_weight` = 100.
2. Agrega `reg_alpha = 50` al árbol de un nivel y verifica el soft-thresholding de los pesos.
3. Repite el barrido de la sección 3.3 para `colsample_bynode` y `grow_policy="lossguide"` con `max_leaves`. ¿Qué cambia respecto de `max_depth`?
4. Calcula el valor de negocio (sección 4.6) con la PD recalibrada y el corte de equilibrio (PD = 12,1 %) en lugar de una tasa de aprobación fija.
5. Entrena un modelo con `multi_strategy="multi_output_tree"` para predecir a la vez el incumplimiento y "alto uso de buró" (`AMT_REQ_CREDIT_BUREAU_YEAR > 3`) y compáralo con dos modelos separados.
"""),
]

build(f"{M4}/notebooks/M04_S04_XGBoost_Derivacion_Aplicacion_e_Innovaciones.ipynb",
      "Módulo 4 · Sesión 4: XGBoost: qué es, cómo se reproduce, cómo se configura y cómo mejora los modelos de PD",
      "Laboratorio: objetivo regularizado, XGBoost reproducido desde cero, escalabilidad, hiperparámetros, escalera de modelos de PD, valor de negocio, calibración, monotonicidad, SHAP e innovaciones 2.0-3.4",
      cells, execute=EXEC)
