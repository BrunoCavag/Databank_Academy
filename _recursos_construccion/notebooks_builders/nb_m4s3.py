from nbhelper import build, SETUP
import sys
M4 = sys.argv[1]
EXEC = len(sys.argv) < 3 or sys.argv[2] != "noexec"

cells = [
("md", """
## Objetivos de la sesión (2 horas)

Pasar del bagging al **boosting** y derivar, implementar y usar el **gradient boosting** de Friedman, *"Greedy Function Approximation: A Gradient Boosting Machine"*, *The Annals of Statistics* 29(5), 2001:

1. **AdaBoost** y la diferencia entre **promediar en paralelo** (random forest) y **corregir en secuencia** (boosting).
2. Estimación de funciones como **optimización numérica en el espacio de funciones** (Friedman, secciones 1-3): el hilo que une AdaBoost con el gradient boosting.
3. **Funciones de pérdida**: qué son, cómo se optimizan y cómo cada una define su propio algoritmo.
4. **El gradient boosting en la práctica**: comparación de código, resultados y comportamiento frente a la regresión logística y el random forest.
5. **L2_TreeBoost** para PD (algoritmo 5): pérdida binomial y paso de Newton en cada hoja, implementado desde cero.
6. **Regularización**: shrinkage, número de iteraciones y submuestreo (Friedman, 2002).
7. **Interpretación**: influencia relativa, dependencia parcial, ICE e interacciones (sección 8).

| Bloque | Tiempo | Contenido |
|---|---|---|
| 1 | 20 min | AdaBoost: paralelo vs. secuencia |
| 2 | 15 min | Descenso de gradiente en el espacio de funciones |
| 3 | 10 min | Funciones de pérdida |
| 4 | 20 min | El gradient boosting en la práctica |
| 5 | 20 min | L2_TreeBoost: derivación e implementación |
| 6 | 10 min | Shrinkage, número de iteraciones y submuestreo |
| 7 | 15 min | Interpretación |
| 8 | 10 min | Ejercicios |
"""),
("code", SETUP + """
import warnings, time; warnings.filterwarnings("ignore")
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, BaggingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, roc_curve
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
sigm = lambda z: 1 / (1 + np.exp(-z)); logit = lambda p: np.log(p / (1 - p))
app = pd.read_csv(DATA / "hc_application_sintetico.csv").drop_duplicates()
app["EDAD"] = -app.DAYS_BIRTH / 365.25
app["RCI"] = app.AMT_ANNUITY / (app.AMT_INCOME_TOTAL / 12)
app["EXT1"] = app.EXT_SOURCE_1.fillna(-1); app["EXT2"] = app.EXT_SOURCE_2.fillna(-1); app["EXT3"] = app.EXT_SOURCE_3.fillna(-1)
app["ANTIG"] = np.where(app.DAYS_EMPLOYED == 365243, -1, -app.DAYS_EMPLOYED / 365.25)
FEATS = ["EXT1", "EXT2", "EXT3", "EDAD", "RCI", "ANTIG", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_REQ_CREDIT_BUREAU_YEAR", "REGION_RATING_CLIENT"]
dev = app[app.FECHA_SOLICITUD < "2025-01"]; oot = app[app.FECHA_SOLICITUD >= "2025-01"]
X, y, Xo, yo = dev[FEATS].values, dev.TARGET.values, oot[FEATS].values, oot.TARGET.values
def ks(y_, p_): f, t, _ = roc_curve(y_, p_); return (t - f).max()
print(X.shape, Xo.shape, f"tasa de malos: desarrollo {y.mean():.2%}, 2025 {yo.mean():.2%}")
"""),

# ============================== 1. ADABOOST ==============================
("md", """
## 1. Del bagging al boosting: AdaBoost
En la sesión 2, bagging y random forest **redujeron la varianza** promediando árboles **profundos e independientes**, entrenados **en paralelo**. El **boosting** sigue la estrategia opuesta: entrena modelos **débiles** (de alto sesgo, p. ej. árboles de una partición) **en secuencia**, cada uno concentrado en los errores de los anteriores, para **reducir el sesgo**.

**Breve historia.** Kearns y Valiant (1988-89) preguntaron si un conjunto de aprendices "débiles" (apenas mejores que el azar) podía combinarse en uno "fuerte". Schapire (1990) probó que sí; Freund (1995) mejoró el método, y **AdaBoost** (*Adaptive Boosting*, Freund y Schapire, 1997; premio Gödel 2003) fue la primera versión práctica. Breiman (1996) lo llamó "el mejor clasificador listo para usar del mundo" y Friedman, Hastie y Tibshirani (2000) explicaron **por qué** funciona: es un modelo aditivo ajustado por etapas que minimiza la **pérdida exponencial**. Friedman (2001) generalizó la idea a cualquier pérdida diferenciable: el **gradient boosting**, base de XGBoost (2016), LightGBM (2017) y CatBoost (2018).

### Algoritmo (AdaBoost discreto, con $y \\in \\{-1, 1\\}$)
1. Pesos iniciales $w_i = 1/n$.
2. Para $m = 1, \\dots, M$:
   - Ajustar un clasificador débil $h_m(x) \\in \\{-1, 1\\}$ con los pesos $w_i$.
   - Error ponderado $\\varepsilon_m = \\sum_i w_i\\,\\mathbb{1}(y_i \\ne h_m(x_i)) / \\sum_i w_i$.
   - Peso del modelo $\\alpha_m = \\tfrac{1}{2}\\log\\frac{1 - \\varepsilon_m}{\\varepsilon_m}$: cuanto menor el error, más voto.
   - Repesar $w_i \\leftarrow w_i\\,e^{-\\alpha_m y_i h_m(x_i)}$: los mal clasificados se multiplican por $e^{\\alpha_m}$, los bien clasificados por $e^{-\\alpha_m}$.
3. Clasificador final: $F(x) = \\sum_m \\alpha_m h_m(x)$ y $\\hat y = \\text{sign}\\,F(x)$.

Usamos $\\alpha_m$ con el factor $\\tfrac{1}{2}$ (Friedman, Hastie y Tibshirani, 2000); así $F(x)$ estima la **mitad del log-odds** y se puede convertir en probabilidad con $p(x) = 1/(1 + e^{-2F(x)})$.
"""),
("code", """
def adaboost(X_, y_pm, M, nu=1.0, X_eval=None, guardar_pesos=False, checkpoints=None):
    \"\"\"AdaBoost discreto desde cero con tocones; y en {-1, 1}. Devuelve F en entrenamiento y (opcional) en evaluación por iteración.\"\"\"
    n = len(y_pm); w = np.full(n, 1 / n)
    F = np.zeros(n); Fe = None if X_eval is None else np.zeros(len(X_eval))
    tocones, alphas, pesos, hist_tr, hist_ev = [], [], [w.copy()], {}, {}
    for m in range(M):
        h = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X_, y_pm, sample_weight=w)
        pred = h.predict(X_)
        eps = np.clip(w[pred != y_pm].sum() / w.sum(), 1e-10, 1 - 1e-10)
        a = nu * 0.5 * np.log((1 - eps) / eps)
        w = w * np.exp(-a * y_pm * pred); w /= w.sum()
        F += a * pred; tocones.append(h); alphas.append(a)
        if guardar_pesos: pesos.append(w.copy())
        if X_eval is not None: Fe += a * h.predict(X_eval)
        if checkpoints is not None and m + 1 in checkpoints:
            hist_tr[m + 1] = F.copy()
            if X_eval is not None: hist_ev[m + 1] = Fe.copy()
    return dict(tocones=tocones, alphas=np.array(alphas), pesos=pesos, F=F, hist_tr=hist_tr, hist_ev=hist_ev)

# Ejemplo de juguete: dos variables y una región elíptica de "malos" que un solo corte no puede capturar
def juguete(n, seed, ruido=0.0):
    r = np.random.default_rng(seed); Z = r.uniform(0, 1, (n, 2))
    yy = np.where((Z[:, 0] - 0.40) ** 2 / 0.07 + (Z[:, 1] - 0.55) ** 2 / 0.12 < 1, 1, -1)
    voltear = r.random(n) < ruido; yy[voltear] *= -1
    return Z, yy, voltear
Zt, yt, _ = juguete(300, 1)
ab = adaboost(Zt, yt, 300, guardar_pesos=True)
fig, ax = plt.subplots(1, 4, figsize=(19, 4.6))
for a_, m in zip(ax, [1, 2, 3, 20]):
    w = ab["pesos"][m - 1]; h = ab["tocones"][m - 1].tree_
    a_.scatter(Zt[:, 0], Zt[:, 1], s=w * 300 * 25, c=np.where(yt == 1, ROJO, AZUL), alpha=.55, edgecolor="white", lw=.4)
    (a_.axvline if h.feature[0] == 0 else a_.axhline)(h.threshold[0], color=ORO, lw=3)
    err = (w * (ab["tocones"][m - 1].predict(Zt) != yt)).sum()
    a_.set_title(f"Ronda {m}: ε = {err:.2f}, α = {ab['alphas'][m - 1]:.2f}"); a_.set_xlim(0, 1); a_.set_ylim(0, 1); a_.set_xlabel("x₁ (puntaje de buró, escalado)")
ax[0].set_ylabel("x₂ (carga financiera, escalada)")
fig.suptitle("AdaBoost: el tamaño de cada punto es su peso al inicio de la ronda; rojo = malo, azul = bueno; línea dorada = tocón de la ronda", y=1.02)
plt.tight_layout(); plt.show()
print("Participación del peso en los 10 % de casos más pesados tras 20 rondas:", f"{np.sort(ab['pesos'][20])[::-1][:30].sum():.1%}")
"""),
("md", """
**Lectura:** en la ronda 1 todos pesan igual y el tocón hace el mejor corte posible. Los casos que ese corte clasifica mal **crecen**, y el tocón de la ronda 2 se ve obligado a atenderlos; así sucesivamente. Tras unas rondas, el peso se concentra en los casos **difíciles**: los que están cerca de la frontera de la elipse. Cada modelo es débil, pero cada uno trabaja sobre lo que los anteriores no resolvieron.
"""),
("code", """
from sklearn.ensemble import RandomForestClassifier
g = np.linspace(0, 1, 200); GX, GY = np.meshgrid(g, g); G = np.c_[GX.ravel(), GY.ravel()]
fig, ax = plt.subplots(1, 5, figsize=(22, 4.4))
for a_, M in zip(ax, [1, 10, 30, 300]):
    Fg = sum(al * h.predict(G) for h, al in zip(ab["tocones"][:M], ab["alphas"][:M]))
    Ft = sum(al * h.predict(Zt) for h, al in zip(ab["tocones"][:M], ab["alphas"][:M]))
    a_.contourf(GX, GY, Fg.reshape(GX.shape), levels=[-99, 0, 99], colors=["#DCE6F2", "#F6D5DA"])
    a_.scatter(Zt[:, 0], Zt[:, 1], s=12, c=np.where(yt == 1, ROJO, AZUL))
    a_.set_title(f"AdaBoost, M = {M} tocones\\nerror de entrenamiento {np.mean(np.sign(Ft) != yt):.1%}")
rf_t = RandomForestClassifier(n_estimators=300, random_state=0).fit(Zt, yt)
ax[4].contourf(GX, GY, rf_t.predict(G).reshape(GX.shape), levels=[-99, 0, 99], colors=["#DCE6F2", "#F6D5DA"])
ax[4].scatter(Zt[:, 0], Zt[:, 1], s=12, c=np.where(yt == 1, ROJO, AZUL)); ax[4].set_title("Random forest, 300 árboles profundos\\n(promedio en paralelo)")
for a_ in ax: a_.set_xticks([]); a_.set_yticks([])
plt.tight_layout(); plt.show()
Zp, yp, _ = juguete(20000, 99)
print(f"Exactitud en 20 000 casos nuevos: AdaBoost (300 tocones) {np.mean(np.sign(sum(al * h.predict(Zp) for h, al in zip(ab['tocones'], ab['alphas']))) == yp):.1%} | random forest {np.mean(rf_t.predict(Zp) == yp):.1%}")
"""),
("md", """
**Lectura:** un tocón solo puede partir el plano en dos con una recta vertical u horizontal: **alto sesgo**. La suma ponderada de 10 tocones ya dibuja un rectángulo (error 4,3 %); con 30 y 300 la frontera se redondea hacia la elipse: **el boosting reduce el sesgo sumando modelos simples**. Con 300 tocones el error de entrenamiento llega a 0 %, pero en 20 000 casos nuevos la exactitud es 96,9 %: memorizar la muestra no es lo mismo que aprender la forma. El random forest llega a una frontera parecida por el camino contrario: promedia árboles profundos (bajo sesgo) para bajar su varianza.

### ¿Por qué funciona? La pérdida exponencial
Friedman, Hastie y Tibshirani (2000) mostraron que AdaBoost minimiza, **una etapa a la vez**, la pérdida exponencial $L(y, F) = e^{-yF(x)}$, donde $yF(x)$ es el **margen**: positivo si el caso está bien clasificado y grande si lo está con holgura. Dos consecuencias:
- El peso de cada caso en la ronda $m$ es $w_i \\propto e^{-y_i F_{m-1}(x_i)}$, **exactamente** la magnitud de la derivada de la pérdida (lo verificaremos en la sección 2).
- La pérdida crece **exponencialmente** con los márgenes negativos: un caso muy mal clasificado (p. ej. un **error de etiqueta**) puede acaparar el peso. Lo comprobamos con ruido.
"""),
("code", """
res_ruido, part_peso = [], []
for seed in range(5):
    Zn, yn, volteado = juguete(2000, 10 + seed, ruido=0.10)
    abn = adaboost(Zn, yn, 300, guardar_pesos=True)
    part_peso.append([w[volteado].sum() for w in abn["pesos"]])
    F_ab = sum(al * h.predict(Zp) for h, al in zip(abn["tocones"], abn["alphas"]))
    rf_n = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=0).fit(Zn, yn)
    gb_n = GradientBoostingClassifier(n_estimators=300, max_depth=1, learning_rate=0.1, random_state=0).fit(Zn, yn)
    ab_c = adaboost(Zn[~volteado], yn[~volteado], 300)
    F_c = sum(al * h.predict(Zp) for h, al in zip(ab_c["tocones"], ab_c["alphas"]))
    res_ruido.append({"AdaBoost sin ruido": np.mean(np.sign(F_c) == yp), "AdaBoost con 10 % de etiquetas erradas": np.mean(np.sign(F_ab) == yp),
                      "Random forest con ruido": np.mean(rf_n.predict(Zp) == yp), "Gradient boosting (pérdida logística) con ruido": np.mean(gb_n.predict(Zp) == yp)})
part_peso = np.array(part_peso).mean(0)
display(pd.DataFrame(res_ruido).agg(["mean", "std"]).T.rename(columns={"mean": "exactitud media (5 repeticiones)", "std": "desv."}).style.format("{:.2%}"))
fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.35, 1]})
ax[0].plot(np.arange(len(part_peso)), part_peso * 100, color=ROJO, lw=2.5); ax[0].axhline(10, color=GRIS, ls="--"); ax[0].text(150, 12, "10 %: su participación en la muestra", color=GRIS)
ax[0].set_xlabel("ronda m"); ax[0].set_ylabel("% del peso total"); ax[0].set_title("Peso acumulado en los casos con etiqueta errada")
w_fin = abn["pesos"][-1]; top = np.argsort(w_fin)[::-1][:100]
ax[1].scatter(Zn[:, 0], Zn[:, 1], s=4, c=GRIS, alpha=.4)
ax[1].scatter(Zn[top, 0], Zn[top, 1], s=w_fin[top] * 2000 * 15, c=np.where(volteado[top], ROJO, AZUL), alpha=.7, edgecolor="k", lw=.3)
ax[1].set_title(f"Los 100 casos más pesados tras 300 rondas:\\n{volteado[top].mean():.0%} tienen la etiqueta errada (rojo)"); ax[1].set_xticks([]); ax[1].set_yticks([])
ax[1].set_xlim(0, 1); ax[1].set_ylim(0, 1); ax[1].set_aspect("equal")
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** los casos con etiqueta errada son el 10 % de la muestra, pero AdaBoost les asigna cerca de un tercio del peso total, porque nunca logra "clasificarlos bien"; los 100 casos más pesados al final son **todos** errores de etiqueta. En exactitud sobre datos limpios nuevos, AdaBoost pierde unos 2 puntos con el ruido (98,1 % → 95,9 %). El gradient boosting con pérdida logística (también con tocones) pierde casi lo mismo (96,1 %): acotar la influencia de cada caso no impide que un método secuencial persiga los casos difíciles. El random forest casi no se entera (97,9 %): **promediar en paralelo es más robusto al ruido en la etiqueta** (Dietterich, 2000). En crédito esto importa, porque el default es ruidoso: dos clientes iguales pueden tener resultados distintos. Por eso el boosting se usa con regularización (shrinkage, submuestreo, tamaño mínimo de hoja) y validación fuera de tiempo.

### Paralelo vs. secuencia en sesgo y varianza
Repetimos la simulación de la sesión 2 (PD verdadera conocida, 50 muestras de 3 000 clientes) con cuatro modelos: un tocón, el boosting de 200 tocones, un árbol profundo y el random forest.
"""),
("code", """
def f_true(x):                                   # PD verdadera de la sesión 2: pico de riesgo en x ≈ 0,25 y escalón en x > 0,7
    return sigm(-3.0 + 2.5 * np.exp(-((x - 0.25) / 0.08) ** 2) + 1.5 * (x > 0.7))
xg = np.linspace(0, 1, 200)
def muestra(n, seed):
    r = np.random.default_rng(seed); x = r.uniform(0, 1, n); return x, (r.random(n) < f_true(x)).astype(int)
def bv(P): return ((P.mean(0) - f_true(xg)) ** 2).mean(), P.var(0).mean()
MOD_PS = {"Tocón (1 partición)": lambda: DecisionTreeClassifier(max_depth=1),
          "Boosting de 200 tocones (secuencia)": lambda: GradientBoostingClassifier(n_estimators=200, max_depth=1, learning_rate=0.1, random_state=0),
          "Árbol profundo (hojas ≥ 20)": lambda: DecisionTreeClassifier(min_samples_leaf=20),
          "Random forest, 100 árboles profundos (paralelo)": lambda: RandomForestClassifier(n_estimators=100, min_samples_leaf=20, n_jobs=-1, random_state=0)}
t0 = time.time()
curvas_ps = {k: np.array([m().fit(x[:, None], y_).predict_proba(xg[:, None])[:, 1] for x, y_ in (muestra(3000, s) for s in range(50))]) for k, m in MOD_PS.items()}
tab_ps = pd.DataFrame({k: dict(zip(["sesgo²", "varianza"], bv(P))) for k, P in curvas_ps.items()}).T; tab_ps["error total"] = tab_ps.sum(1)
display((tab_ps * 1e4).style.format("{:.1f}").set_caption("×10⁻⁴"))
fig, ax = plt.subplots(1, 4, figsize=(19, 4.3), sharey=True)
for a_, (k, P) in zip(ax, curvas_ps.items()):
    for p_ in P[:12]: a_.plot(xg, p_ * 100, color=GRIS, lw=.7, alpha=.7)
    a_.plot(xg, P.mean(0) * 100, color=AZUL, lw=2.5); a_.plot(xg, f_true(xg) * 100, "k--", lw=1.8)
    s2, v = bv(P); a_.set_title(f"{k}\\nsesgo² {s2 * 1e4:.1f} · varianza {v * 1e4:.1f} (×10⁻⁴)", fontsize=10); a_.set_xlabel("x")
ax[0].set_ylabel("PD (%)"); ax[0].set_ylim(0, 45); plt.tight_layout(); plt.show()
print(f"{time.time() - t0:.0f} s")
"""),
("md", """
**Lectura:** los dos ensembles parten de extremos opuestos y llegan al mismo lugar:
- **Secuencia:** el tocón tiene mucho sesgo y poca varianza; sumar 200 tocones corregidos uno tras otro **elimina casi todo el sesgo** a cambio de algo de varianza.
- **Paralelo:** el árbol profundo tiene poco sesgo y mucha varianza; promediar 100 árboles **reduce la varianza** sin tocar el sesgo.

### En la cartera: ¿qué pasa al agregar modelos?
Comparamos, en desarrollo y en 2025, el random forest (árboles profundos en paralelo), AdaBoost (tocones en secuencia) y el gradient boosting con pérdida logística (árboles de 8 hojas en secuencia, $\\nu = 0{,}1$), a medida que crece el número de modelos.
"""),
("code", """
t0 = time.time()
MS = [1, 2, 3, 5, 10, 20, 35, 50, 75, 100, 150, 200, 300, 400, 500]
rf_w = RandomForestClassifier(n_estimators=1, max_features=3, min_samples_leaf=50, warm_start=True, n_jobs=-1, random_state=0)
curv = {"Random forest": {}, "AdaBoost": {}, "Gradient boosting": {}}
for M in MS:
    rf_w.set_params(n_estimators=M).fit(X, y)
    curv["Random forest"][M] = (roc_auc_score(y, rf_w.predict_proba(X)[:, 1]), roc_auc_score(yo, rf_w.predict_proba(Xo)[:, 1]))
t_rf = time.time() - t0
ab_r = adaboost(X, 2 * y - 1, 500, nu=0.5, X_eval=Xo, checkpoints=set(MS) | {200})
for M in MS: curv["AdaBoost"][M] = (roc_auc_score(y, ab_r["hist_tr"][M]), roc_auc_score(yo, ab_r["hist_ev"][M]))
gb500 = GradientBoostingClassifier(n_estimators=500, learning_rate=0.1, max_leaf_nodes=8, max_depth=None, random_state=0).fit(X, y)
for M, (ftr, fev) in enumerate(zip(gb500.staged_decision_function(X), gb500.staged_decision_function(Xo)), 1):
    if M in MS: curv["Gradient boosting"][M] = (roc_auc_score(y, ftr), roc_auc_score(yo, fev))
fig, ax = plt.subplots(1, 2, figsize=(16, 4.6))
for (k, d), c in zip(curv.items(), [VERDE, ORO, ROJO]):
    tr, ev = np.array(list(d.values())).T
    ax[0].plot(MS, ev, "-o", color=c, lw=2, ms=4, label=f"{k} (máx. {ev.max():.3f} con M = {MS[int(ev.argmax())]})")
    ax[1].plot(MS, tr - ev, "-o", color=c, lw=2, ms=4, label=k)
for a_ in ax: a_.set_xscale("log"); a_.set_xlabel("número de modelos M (escala log)"); a_.legend()
ax[0].set_ylabel("AUC 2025"); ax[0].set_title("Discriminación fuera de tiempo"); ax[0].set_ylim(0.64, 0.76)
ax[1].set_ylabel("AUC desarrollo − AUC 2025"); ax[1].set_title("Brecha de sobreajuste")
plt.tight_layout(); plt.show()
print(f"Tiempos: random forest {t_rf:.0f} s (2 núcleos) | total {time.time() - t0:.0f} s")
"""),
("md", """
**Lectura:**
- **Random forest:** con unos 20 árboles ya está cerca de su techo (0,751) y agregar más no lo empeora: la curva se aplana. Su brecha de sobreajuste es grande (≈ 0,10 de AUC) y **estable**: memoriza el desarrollo, pero el promedio no se deteriora fuera de tiempo.
- **AdaBoost:** con tocones sube lentamente y se estabiliza en 0,746, con una brecha muy pequeña: modelos muy débiles, poco sobreajuste, algo de sesgo remanente.
- **Gradient boosting:** sube a medida que corrige, alcanza su máximo (0,752 con unos 100 árboles) y luego **empieza a caer**, mientras su brecha crece sin parar (casi 0,10 con 500 árboles). Si se agregan árboles sin control, termina sobreajustando: el número de iteraciones es un hiperparámetro (sección 6).
"""),
("code", """
from sklearn.tree import DecisionTreeClassifier
comp0 = {}
for nombre, m in [("Árbol podado (1 árbol)", DecisionTreeClassifier(min_samples_leaf=50, ccp_alpha=1.2e-4, random_state=0)),
                  ("Bagging (100 árboles)", BaggingClassifier(DecisionTreeClassifier(min_samples_leaf=50), n_estimators=100, n_jobs=-1, random_state=0)),
                  ("Random forest (300 árboles)", RandomForestClassifier(n_estimators=300, max_features=3, min_samples_leaf=50, n_jobs=-1, random_state=0)),
                  ("AdaBoost de scikit-learn (200 tocones)", AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=200, learning_rate=0.5, random_state=0))]:
    p = m.fit(X, y).predict_proba(Xo)[:, 1]
    comp0[nombre] = {"AUC 2025": roc_auc_score(yo, p), "PD media": p.mean(), "tasa observada": yo.mean(), "log-loss": log_loss(yo, p)}
p_ab = sigm(2 * ab_r["hist_ev"][200])                                  # AdaBoost propio, 200 tocones, enlace de Friedman-Hastie-Tibshirani
comp0["AdaBoost propio (200 tocones) con p = 1/(1+e^(−2F))"] = {"AUC 2025": roc_auc_score(yo, p_ab), "PD media": p_ab.mean(), "tasa observada": yo.mean(), "log-loss": log_loss(yo, p_ab)}
pd.DataFrame(comp0).T.style.format({"AUC 2025": "{:.4f}", "PD media": "{:.2%}", "tasa observada": "{:.2%}", "log-loss": "{:.4f}"})
"""),
("md", """
**Lectura:** AdaBoost, con árboles de **una sola partición**, discrimina casi como los ensembles de árboles profundos. Pero la "probabilidad" de `scikit-learn` (un promedio normalizado de votos) **no es una PD**: se concentra cerca de 0,5 (PD media de 28,7 %). Con el enlace de Friedman, Hastie y Tibshirani, $p = 1/(1 + e^{-2F})$, la escala se corrige casi por completo (PD media de 7,8 %, log-loss 0,203, como el bagging): el problema estaba en **cómo se traduce $F$ en probabilidad**. Aun así, la pérdida exponencial no está diseñada para estimar probabilidades y con muchas rondas tiende a empujarlas a los extremos (Niculescu-Mizil y Caruana, 2005); el gradient boosting con pérdida logística resuelve esto de raíz.

| | Promediar en paralelo (bagging, random forest) | Corregir en secuencia (boosting) |
|---|---|---|
| Modelos base | Árboles profundos (bajo sesgo, alta varianza) | Árboles pequeños (alto sesgo, baja varianza) |
| Entrenamiento | Independiente: paralelizable | Secuencial: cada árbol depende de los anteriores |
| Reduce | Varianza | Sesgo (y algo de varianza con shrinkage y submuestreo) |
| Al agregar modelos | El error converge: no sobreajusta | Mejora y luego puede sobreajustar |
| Validación interna | OOB gratis | Requiere validación o early stopping |
| Sensibilidad a hiperparámetros | Baja (funciona "de fábrica") | Alta: ν, M, J, submuestreo |
| Techo de desempeño | Limitado por el sesgo de los árboles promediados | Generalmente más alto en datos tabulares |
| Ruido en la etiqueta | Robusto | Más sensible: persigue los casos difíciles |
"""),

# ============================== 2. ESPACIO DE FUNCIONES ==============================
("md", """
## 2. Optimización en el espacio de funciones (Friedman, secciones 1-3)
El objetivo de todo modelo de PD es encontrar la función que minimiza la pérdida esperada:
$$F^*(x) = \\arg\\min_F E_{y,x}\\,L(y, F(x))$$

### 2.1 En el espacio de parámetros (lo que ya conocemos)
Si restringimos $F$ a una familia paramétrica $F(x; P)$, por ejemplo la logística $F(x) = \\beta_0 + \\beta_1 x$, el problema es encontrar $P$. El **descenso más pronunciado** (sección 2) avanza en contra del gradiente:
$$P_m = P_{m-1} - \\rho_m g_m, \\qquad g_m = \\nabla_P \\Phi(P)\\big|_{P_{m-1}}$$
y la solución final es la **suma de los pasos**: $P^* = P_0 + \\sum_m (-\\rho_m g_m)$. Newton-Raphson (Módulo 3) es la versión que además usa la curvatura.
"""),
("code", """
m2 = dev.EXT_SOURCE_2.notna().values
x_e2 = dev.EXT_SOURCE_2.values[m2]; y_e2 = y[m2]
zx = (x_e2 - x_e2.mean()) / x_e2.std()
B0, B1 = np.meshgrid(np.linspace(-3.6, -1.2, 90), np.linspace(-1.6, 0.4, 90))
sub = np.random.default_rng(0).choice(len(zx), 6000, replace=False)
eta = B0.ravel()[:, None] + B1.ravel()[:, None] * zx[sub][None, :]
Lg = (np.logaddexp(0, eta) - y_e2[sub][None, :] * eta).mean(1).reshape(B0.shape)
def grad_hess(b):
    p = sigm(b[0] + b[1] * zx); Xd = np.c_[np.ones_like(zx), zx]
    return Xd.T @ (p - y_e2) / len(zx), (Xd * (p * (1 - p))[:, None]).T @ Xd / len(zx)
def camino(metodo, pasos, lr=4.0):
    b = np.array([-1.5, 0.2]); P = [b.copy()]
    for _ in range(pasos):
        gr, H = grad_hess(b); b = b - (lr * gr if metodo == "gd" else np.linalg.solve(H, gr)); P.append(b.copy())
    return np.array(P)
c_gd, c_nw = camino("gd", 40), camino("newton", 6)
fig, ax = plt.subplots(figsize=(9, 5.6))
cs = ax.contour(B0, B1, Lg, levels=20, cmap="Blues_r"); ax.clabel(cs, fontsize=7, fmt="%.3f")
ax.plot(c_gd[:, 0], c_gd[:, 1], "-o", color=ORO, ms=3, lw=1.8, label="descenso de gradiente (40 pasos, ρ fijo)")
ax.plot(c_nw[:, 0], c_nw[:, 1], "-s", color=ROJO, ms=6, lw=2, label="Newton-Raphson (6 pasos)")
ax.set_xlabel("β₀ (intercepto)"); ax.set_ylabel("β₁ (EXT2 estandarizada)"); ax.legend(); ax.set_title("Log-loss de la logística con EXT2: descenso en el espacio de 2 parámetros")
plt.tight_layout(); plt.show()
print(f"Solución: β = ({c_nw[-1, 0]:.3f}, {c_nw[-1, 1]:.3f}); gradiente tras 40 pasos: β = ({c_gd[-1, 0]:.3f}, {c_gd[-1, 1]:.3f})")
"""),
("md", """
### 2.2 En el espacio de funciones (la idea de Friedman)
Friedman propone **no fijar una forma** para $F$ y tratar el valor $F(x)$ **en cada punto** como un "parámetro". Con $n$ clientes de entrenamiento, la función queda descrita por el vector $\\big(F(x_1), \\dots, F(x_n)\\big) \\in \\mathbb{R}^n$, y el descenso de gradiente se aplica a ese vector:
$$g_m(x_i) = \\left[\\frac{\\partial L(y_i, F(x_i))}{\\partial F(x_i)}\\right]_{F = F_{m-1}}, \\qquad \\tilde y_{im} = -g_m(x_i) \\quad \\text{(pseudo-residuos)}$$

Dos problemas y una solución:
1. Ese gradiente **solo existe en los $n$ puntos de entrenamiento**: no dice nada de un cliente nuevo.
2. Si avanzamos libremente en los $n$ puntos, memorizamos la muestra.
3. **Solución (ecuación 11):** aproximar la dirección $\\tilde y$ con un **aprendiz base** $h(x; a)$ —un árbol de regresión pequeño— ajustado por **mínimos cuadrados**. El árbol es la "proyección" del gradiente sobre funciones simples que sí se pueden evaluar en cualquier $x$, y obliga a que clientes parecidos se muevan juntos.

Luego se busca el tamaño del paso con la pérdida original (ecuación 12) y se actualiza $F_m = F_{m-1} + \\rho_m h(x; a_m)$. La solución final es otra vez la **suma de los pasos**, ahora pasos que son funciones: un **modelo aditivo de árboles**.

Para PD con $y \\in \\{0, 1\\}$ y $F$ = log-odds, la pérdida es $L = \\log(1 + e^F) - yF$ y el pseudo-residuo es $\\tilde y_i = y_i - p_i$: **observado menos PD predicha**, el residuo de toda la vida. Lo vemos en la simulación 1D.
"""),
("code", """
x1, y1 = muestra(3000, 0); X1 = x1[:, None]
xt1, yt1 = muestra(20000, 777)
nu1, J1 = 0.3, 4
F = np.full(len(y1), logit(y1.mean())); Fg = np.full(len(xg), F[0]); Ft = np.full(len(xt1), F[0])
snap, ll_tr, ll_te = {}, [], []
for m in range(1, 301):
    p = sigm(F); r = y1 - p                                               # pseudo-residuos
    t = DecisionTreeRegressor(max_leaf_nodes=J1, min_samples_leaf=100, random_state=0).fit(X1, r) # el árbol aproxima el gradiente
    hj = t.apply(X1); gam = {l: r[hj == l].sum() / (p * (1 - p))[hj == l].sum() for l in np.unique(hj)}   # paso de Newton por hoja
    step = lambda Z: np.vectorize(gam.get)(t.apply(Z))
    if m in (1, 2, 5, 50):
        bins = np.digitize(x1, np.linspace(0, 1, 41)); rb = pd.Series(r).groupby(bins).mean(); xb = pd.Series(x1).groupby(bins).mean()
        snap[m] = dict(Fg_antes=Fg.copy(), xb=xb.values, rb=rb.values, hg=t.predict(xg[:, None]), r=r.copy())
    F += nu1 * step(X1); Fg += nu1 * step(xg[:, None]); Ft += nu1 * step(xt1[:, None])
    if m in snap: snap[m]["Fg_despues"] = Fg.copy()
    ll_tr.append(log_loss(y1, sigm(F))); ll_te.append(log_loss(yt1, sigm(Ft)))
fig, ax = plt.subplots(2, 4, figsize=(20, 8), sharex=True)
for j, (m, s) in enumerate(snap.items()):
    ax[0, j].axhline(0, color="k", lw=.6); ax[0, j].plot(s["xb"], s["rb"], "o", color=GRIS, ms=4, label="residuo medio por tramo (y − p)")
    ax[0, j].plot(xg, s["hg"], color=ORO, lw=3, label=f"árbol hₘ ({J1} hojas)"); ax[0, j].set_title(f"Iteración {m}: pseudo-residuos y árbol"); ax[0, j].set_ylim(-0.25, 0.4)
    ax[1, j].plot(xg, f_true(xg) * 100, "k--", lw=1.6, label="PD verdadera"); ax[1, j].plot(xg, sigm(s["Fg_antes"]) * 100, color=GRIS, lw=1.5, label="Fₘ₋₁")
    ax[1, j].plot(xg, sigm(s["Fg_despues"]) * 100, color=ROJO, lw=2.5, label="Fₘ = Fₘ₋₁ + ν·hₘ"); ax[1, j].set_ylim(0, 40); ax[1, j].set_xlabel("x")
ax[0, 0].legend(fontsize=8); ax[1, 0].legend(fontsize=8); ax[0, 0].set_ylabel("pseudo-residuo"); ax[1, 0].set_ylabel("PD (%)")
fig.suptitle(f"Descenso de gradiente en el espacio de funciones (ν = {nu1}, árboles de {J1} hojas)", y=1.0); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** en la iteración 1 el modelo es una constante (la tasa de malos) y los residuos muestran dónde se equivoca: positivos en el pico de riesgo y en el escalón, negativos en el resto. El árbol resume esa señal en 4 escalones y el modelo **se mueve un 30 % en esa dirección**. En las iteraciones siguientes los residuos ya no tienen la forma del pico, sino de lo que **falta** corregir; a la iteración 5 la curva roja ya sigue el pico. A la iteración 50 los residuos son casi ruido, pero el modelo sigue ajustándolo: en la zona de $x > 0{,}7$, donde hay pocos datos y mucha varianza, la curva empieza a **perseguir el ruido**. Es el sobreajuste que vemos a continuación.
"""),
("code", """
s1 = snap[1]
fig, ax = plt.subplots(1, 2, figsize=(16, 4.5))
jit = np.random.default_rng(1).normal(0, 0.012, len(x1))
ax[0].scatter(x1, s1["r"] + jit, s=3, alpha=.25, color=AZUL, label="−gradiente en cada cliente (y − p)")
ax[0].plot(xg, s1["hg"], color=ORO, lw=3, label="árbol: la proyección que sí se puede evaluar en cualquier x")
ax[0].set_ylim(-0.25, 1.05); ax[0].set_xlabel("x"); ax[0].set_ylabel("pseudo-residuo"); ax[0].legend(loc="center right", framealpha=.95); ax[0].set_title("Iteración 1: el gradiente solo existe en los datos")
ax[1].plot(np.arange(1, 301), ll_tr, color=AZUL, lw=2, label="entrenamiento (3 000)"); ax[1].plot(np.arange(1, 301), ll_te, color=ROJO, lw=2, label="muestra nueva (20 000)")
pd_true_ll = log_loss(yt1, f_true(xt1)); ax[1].axhline(pd_true_ll, color="k", ls="--", lw=1.2, label=f"PD verdadera ({pd_true_ll:.4f})")
ax[1].set_xscale("log"); ax[1].set_xlabel("iteración m (escala log)"); ax[1].set_ylabel("log-loss"); ax[1].legend(); ax[1].set_title("Cada árbol es un paso de descenso")
plt.tight_layout(); plt.show()
print(f"Log-loss muestra nueva: mínimo {min(ll_te):.4f} en m = {int(np.argmin(ll_te)) + 1}; con m = 300: {ll_te[-1]:.4f}")
"""),
("md", """
**Lectura:** el gradiente "crudo" es un vector de 3 000 valores muy ruidosos: cada cliente solo puede tener residuo $-p$ o $1 - p$. Avanzar en esa dirección sería memorizar quién cayó en default. El árbol **promedia** esos residuos en regiones y produce una dirección suave que sirve para clientes nuevos. La pérdida de entrenamiento baja en cada paso (descenso). La de la muestra nueva baja hasta un mínimo de 0,349 en la iteración 10, cerca del de la PD verdadera (0,346), y luego sube (0,359 con 300 árboles): con $\nu = 0{,}3$ el modelo sobreajusta pronto. Es el sobreajuste que se controla con un $\nu$ menor y eligiendo $M$ (sección 6).

### 2.3 El algoritmo 1: Gradient_Boost
1. $F_0(x) = \\arg\\min_\\rho \\sum_{i} L(y_i, \\rho)$
2. Para $m = 1, \\dots, M$:
   - $\\tilde{y}_{i} = -\\left[\\partial L(y_i, F(x_i)) / \\partial F(x_i)\\right]_{F = F_{m-1}}$
   - $a_m = \\arg\\min_{a, \\beta} \\sum_i [\\tilde{y}_i - \\beta h(x_i; a)]^2$
   - $\\rho_m = \\arg\\min_\\rho \\sum_i L(y_i, F_{m-1}(x_i) + \\rho\\, h(x_i; a_m))$
   - $F_m(x) = F_{m-1}(x) + \\rho_m h(x; a_m)$

### 2.4 El hilo conductor: AdaBoost es descenso de gradiente con pérdida exponencial
Con $L(y, F) = e^{-yF}$, la derivada es $\\partial L/\\partial F = -y\\,e^{-yF}$. Su magnitud en cada caso, $e^{-y_iF_{m-1}(x_i)}$, es **exactamente el peso** que AdaBoost asigna en la ronda $m$. El "repeso" de AdaBoost no es un truco: es el gradiente de su pérdida. Lo verificamos con el AdaBoost propio de la sección 1.
"""),
("code", """
for m in [1, 5, 20, 100]:
    F_prev = sum(al * h.predict(Zt) for h, al in zip(ab["tocones"][:m - 1], ab["alphas"][:m - 1])) if m > 1 else np.zeros(len(yt))
    grad = np.exp(-yt * F_prev); grad /= grad.sum()                    # |∂L/∂F| normalizado, con L = exp(−yF)
    print(f"Ronda {m:>3}: máx |peso AdaBoost − |gradiente| normalizado| = {np.abs(ab['pesos'][m - 1] - grad).max():.1e}")
"""),
("md", """
**Lectura:** los pesos y el gradiente coinciden hasta el error de redondeo. AdaBoost es un caso particular del algoritmo 1 con pérdida exponencial y tocones; el gradient boosting permite cambiar la pérdida por la que realmente nos importa. En PD, esa es la **log-verosimilitud binomial** del Módulo 3.

| | AdaBoost | Gradient boosting (L2_TreeBoost) |
|---|---|---|
| Pérdida | Exponencial $e^{-yF}$ | Binomial $\\log(1 + e^{-2yF})$ |
| Dirección | Repesar casos | Ajustar un árbol a los pseudo-residuos |
| "Peso" de un caso mal clasificado | Crece exponencialmente | Acotado (pseudo-residuo ≤ 2) |
| Probabilidad | No calibrada | Estimador de máxima verosimilitud de la PD |
"""),

# ============================== 3. PÉRDIDAS ==============================
("md", """
## 3. Funciones de pérdida
Una **función de pérdida** $L(y, F)$ mide cuánto nos cuesta predecir $F$ cuando el valor real es $y$. Es la pieza que define **qué** aprende el modelo:
- **Riesgo empírico:** el modelo minimiza $\\frac{1}{n}\\sum_i L(y_i, F(x_i))$, una aproximación de $E[L(y, F(x))]$.
- **Minimizador poblacional:** cada pérdida "apunta" a un objeto distinto: la media (cuadrática), la mediana (absoluta), un cuantil (pinball) o el log-odds de la PD (binomial).
- **Gradiente:** en el gradient boosting la pérdida entra **dos veces**: define el pseudo-residuo al que se ajusta el árbol (la **dirección**) y el valor óptimo de cada hoja (el **tamaño del paso**).

### ¿Cómo se optimizan?
El árbol siempre se ajusta por mínimos cuadrados a $\\tilde y$, sea cual sea $L$: eso solo define las **regiones** $R_{jm}$. Luego, en cada región, se resuelve un problema de **una dimensión**: $\\gamma_{jm} = \\arg\\min_\\gamma \\sum_{x_i \\in R_{jm}} L(y_i, F_{m-1}(x_i) + \\gamma)$ (TreeBoost, sección 4.3). Según la pérdida tiene forma cerrada (media, mediana) o se aproxima con un paso de Newton (binomial).
"""),
("code", """
r_ = np.linspace(-3, 3, 400); d = 1.0; tau = 0.9
z_ = np.linspace(-2, 3, 400)
fig, ax = plt.subplots(1, 4, figsize=(21, 4.3))
ax[0].plot(r_, 0.5 * r_ ** 2, color=AZUL, lw=2.5, label="cuadrática ½r²"); ax[0].plot(r_, np.abs(r_), color=VERDE, lw=2.5, label="absoluta |r|")
ax[0].plot(r_, np.where(np.abs(r_) <= d, 0.5 * r_ ** 2, d * (np.abs(r_) - d / 2)), color=ORO, lw=2.5, label="Huber (δ = 1)")
ax[0].plot(r_, np.where(r_ >= 0, tau * r_, (tau - 1) * r_), color=ROJO, lw=2, ls="--", label="pinball (cuantil 90 %)")
ax[0].set_title("Regresión: pérdida vs. residuo r = y − F"); ax[0].set_ylim(0, 3.5); ax[0].legend(fontsize=9); ax[0].set_xlabel("r")
ax[1].plot(r_, r_, color=AZUL, lw=2.5, label="r"); ax[1].plot(r_, np.sign(r_), color=VERDE, lw=2.5, label="sign(r)")
ax[1].plot(r_, np.clip(r_, -d, d), color=ORO, lw=2.5, label="r truncado en ±δ"); ax[1].plot(r_, np.where(r_ >= 0, tau, tau - 1), color=ROJO, lw=2, ls="--", label="τ o τ − 1")
ax[1].set_title("Regresión: pseudo-residuo −∂L/∂F"); ax[1].legend(fontsize=9); ax[1].set_xlabel("r")
ax[2].plot(z_, (z_ < 0).astype(float), color="k", lw=2, label="0-1 (error de clasificación)"); ax[2].plot(z_, np.exp(-z_), color=ORO, lw=2.5, label="exponencial e^(−yF) (AdaBoost)")
ax[2].plot(z_, np.log2(1 + np.exp(-2 * z_)), color=ROJO, lw=2.5, label="binomial log₂(1 + e^(−2yF))"); ax[2].plot(z_, np.maximum(0, 1 - z_), color=GRIS, lw=2, ls="--", label="bisagra (SVM)")
ax[2].set_ylim(0, 4); ax[2].set_xlabel("margen yF"); ax[2].set_title("Clasificación: pérdida vs. margen"); ax[2].legend(fontsize=9)
ax[3].plot(z_, np.exp(-z_), color=ORO, lw=2.5, label="exponencial: e^(−yF), sin cota"); ax[3].plot(z_, 2 / (1 + np.exp(2 * z_)), color=ROJO, lw=2.5, label="binomial: 2/(1 + e^(2yF)) ≤ 2")
ax[3].set_ylim(0, 6); ax[3].set_xlabel("margen yF"); ax[3].set_title("Clasificación: |pseudo-residuo| = influencia del caso"); ax[3].legend(fontsize=9)
plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:**
- En **regresión**, la cuadrática da a los residuos grandes una influencia **proporcional** a su tamaño; la absoluta y Huber la **acotan**: son robustas a valores extremos.
- En **clasificación**, las pérdidas son funciones del **margen** $yF$. La exponencial y la binomial se parecen cerca de cero, pero para márgenes negativos la exponencial explota y la binomial crece linealmente. Su pseudo-residuo (la influencia de cada caso) está **acotado por 2**: es la explicación de la robustez al ruido que vimos con AdaBoost.

### Cómo se resuelve el paso en cada hoja
Verificamos que el valor óptimo de una hoja depende de la pérdida: tomamos un grupo de clientes y minimizamos numéricamente cada pérdida.
"""),
("code", """
grupo = dev[(dev.EXT_SOURCE_2 < 0.3)]
yl = np.log(grupo.AMT_INCOME_TOTAL.values); F_base = np.log(dev.AMT_INCOME_TOTAL).mean()
r_g = yl - F_base
huber = lambda r: np.where(np.abs(r) <= 0.5, 0.5 * r ** 2, 0.5 * (np.abs(r) - 0.25))
filas = {}
for nombre, Lf, cerrada in [("Cuadrática", lambda r: 0.5 * r ** 2, r_g.mean()), ("Absoluta", np.abs, np.median(r_g)), ("Huber (δ = 0,5)", huber, None)]:
    num = minimize_scalar(lambda c: Lf(r_g - c).sum(), bounds=(-3, 3), method="bounded").x
    filas[nombre + " · log(ingreso)"] = {"γ numérico": num, "γ fórmula": cerrada, "fórmula": {"Cuadrática": "media de r", "Absoluta": "mediana de r", "Huber (δ = 0,5)": "M-estimador (sin forma cerrada)"}[nombre]}
yb = grupo.TARGET.values; F0b = logit(y.mean()); p0 = sigm(F0b)
num = minimize_scalar(lambda c: (np.logaddexp(0, F0b + c) - yb * (F0b + c)).sum(), bounds=(-3, 3), method="bounded").x
newton = (yb - p0).sum() / (len(yb) * p0 * (1 - p0))
filas["Binomial · default (log-odds)"] = {"γ numérico": num, "γ fórmula": newton, "fórmula": "un paso de Newton: Σ(y − p) / Σ p(1 − p)"}
print(f"Grupo: {len(grupo):,} clientes con EXT2 < 0,3 | tasa de malos {yb.mean():.2%} vs. {y.mean():.2%} global")
pd.DataFrame(filas).T.style.format({"γ numérico": "{:+.4f}", "γ fórmula": "{:+.4f}"}, na_rep="—")
"""),
("md", """
**Lectura:** para la cuadrática y la absoluta, el valor óptimo de la hoja tiene forma cerrada (media y mediana) y coincide con el óptimo numérico. Para Huber no hay fórmula, y Friedman usa una aproximación (M_TreeBoost). Para la binomial tampoco: el valor exacto lleva el log-odds de la hoja a $\text{logit}(\text{tasa del grupo})$ (+1,41), y **un paso de Newton se pasa** (+2,45), porque la curvatura se evalúa en la PD inicial (8,7 %) y el grupo tiene 28 % de malos. Es la aproximación que usa L2_TreeBoost (sección 5) y la razón para avanzar con un $\nu$ pequeño.

### Ejemplo: la pérdida importa con datos contaminados
Una variable continua de riesgo (ingreso, LGD, EAD) suele tener errores de captura. Contaminamos el 5 % del objetivo de entrenamiento —`log(ingreso)` multiplicado por 20, un error de digitación— y comparamos tres pérdidas en datos **limpios** de 2025. También usamos la pérdida **pinball** para estimar los cuantiles 10 % y 90 %: un intervalo de predicción por cliente.
"""),
("code", """
VARS_R = ["EDAD", "ANTIG", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "EXT2", "REGION_RATING_CLIENT", "CNT_CHILDREN"]
rng = np.random.default_rng(3)
dv_r = dev.sample(20000, random_state=0); te_r = oot.sample(10000, random_state=0)
Xr, yr = dv_r[VARS_R].fillna(-1).values, np.log(dv_r.AMT_INCOME_TOTAL.values)
Xrt, yrt = te_r[VARS_R].fillna(-1).values, np.log(te_r.AMT_INCOME_TOTAL.values)
yr_cont = yr.copy(); cont = rng.random(len(yr)) < 0.05; yr_cont[cont] += np.log(20)
kw = dict(n_estimators=200, max_depth=3, learning_rate=0.1, random_state=0)
reg = {}
for nombre, yy_, loss in [("Cuadrática, datos limpios (referencia)", yr, "squared_error"), ("Cuadrática, 5 % contaminado", yr_cont, "squared_error"),
                          ("Absoluta, 5 % contaminado", yr_cont, "absolute_error"), ("Huber, 5 % contaminado", yr_cont, "huber")]:
    pr = GradientBoostingRegressor(loss=loss, **kw).fit(Xr, yy_).predict(Xrt)
    reg[nombre] = {"MAE": np.abs(pr - yrt).mean(), "RMSE": np.sqrt(((pr - yrt) ** 2).mean()), "sesgo medio": (pr - yrt).mean(), "ingreso medio predicho / real": np.exp(pr).mean() / np.exp(yrt).mean()}
display(pd.DataFrame(reg).T.style.format({"MAE": "{:.4f}", "RMSE": "{:.4f}", "sesgo medio": "{:+.4f}", "ingreso medio predicho / real": "{:.2f}"}))
q10 = GradientBoostingRegressor(loss="quantile", alpha=0.1, **kw).fit(Xr, yr).predict(Xrt)
q50 = GradientBoostingRegressor(loss="quantile", alpha=0.5, **kw).fit(Xr, yr).predict(Xrt)
q90 = GradientBoostingRegressor(loss="quantile", alpha=0.9, **kw).fit(Xr, yr).predict(Xrt)
cob = np.mean((yrt >= q10) & (yrt <= q90))
fig, ax = plt.subplots(figsize=(13, 4.3))
o = np.argsort(q50)[::50]
ax.fill_between(np.arange(len(o)), np.exp(q10[o]) / 1e3, np.exp(q90[o]) / 1e3, color=AZUL, alpha=.2, label="intervalo 10 %-90 % (pérdida pinball)")
ax.plot(np.arange(len(o)), np.exp(q50[o]) / 1e3, color=AZUL, lw=2, label="mediana predicha"); ax.scatter(np.arange(len(o)), np.exp(yrt[o]) / 1e3, s=8, color=ROJO, label="ingreso real")
ax.set_xlabel("200 clientes de 2025, ordenados por la mediana predicha"); ax.set_ylabel("ingreso (miles)"); ax.set_yscale("log"); ax.legend()
ax.set_title(f"Regresión por cuantiles con gradient boosting: cobertura real del intervalo 80 % = {cob:.1%}"); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** con la pérdida cuadrática, 5 % de errores de captura **arrastran** toda la predicción hacia arriba: el sesgo y el RMSE se disparan. Las pérdidas absoluta y Huber casi no se enteran de la contaminación, porque acotan la influencia de los residuos grandes. La pérdida pinball, por su parte, entrega un **intervalo por cliente**, útil para estrés de capacidad de pago o para LGD. Mismo algoritmo, otra pérdida, otro objetivo.

| Algoritmo (Friedman) | Pérdida $L(y, F)$ | Pseudo-residuo $\\tilde{y}$ | Valor de la hoja | Uso en riesgo |
|---|---|---|---|---|
| LS_Boost | $\\tfrac{1}{2}(y - F)^2$ | $y - F$ | media de los residuos | EAD, ingreso, LGD (sin atípicos) |
| LAD_TreeBoost | $|y - F|$ | $\\text{sign}(y - F)$ | mediana de los residuos | Recuperaciones con atípicos |
| M_TreeBoost | Huber | residuo truncado | M-estimador | Datos con errores de captura |
| Cuantil | pinball $\\tau$ | $\\tau$ o $\\tau - 1$ | cuantil $\\tau$ de los residuos | Intervalos, estrés |
| AdaBoost | $e^{-yF}$ | $y\\,e^{-yF}$ | ½ log-odds ponderado | Clasificación (no PD) |
| **L2_TreeBoost** | $\\log(1 + e^{-2yF})$, $y \\in \\{-1, 1\\}$ | $2y / (1 + e^{2yF})$ | un paso de Newton | **PD** |
"""),

# ============================== 4. GB EN LA PRÁCTICA ==============================
("md", """
## 4. El gradient boosting en la práctica
Juntando las piezas, un modelo de gradient boosting para PD es
$$F_M(x) = F_0 + \\nu \\sum_{m=1}^{M} h_m(x), \\qquad \\text{PD}(x) = \\frac{1}{1 + e^{-F_M(x)}}$$
- $F_0$: el log-odds de la tasa de malos (un "intercepto").
- $h_m$: árboles pequeños (aquí 8 hojas), cada uno ajustado a los residuos $y - p$ que dejaron los anteriores.
- $\\nu$: la tasa de aprendizaje, cuánto se avanza en cada paso.

Es, como la logística, un modelo en **escala log-odds**; la diferencia es que cada término ya no es $\\beta_j x_j$ sino un árbol que puede capturar no linealidades e interacciones. Comparamos los tres modelos con el mismo código, las mismas 10 variables y la misma partición.
"""),
("code", """
modelos = {
    "Regresión logística": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "Random forest": RandomForestClassifier(n_estimators=300, max_features=3, min_samples_leaf=50, n_jobs=-1, random_state=0),
    "Gradient boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_leaf_nodes=8, max_depth=None, random_state=0),
}
P4, tab4 = {}, {}
for nombre, m in modelos.items():
    t0 = time.time(); m.fit(X, y); seg = time.time() - t0
    p = m.predict_proba(Xo)[:, 1]; P4[nombre] = p
    if nombre == "Regresión logística": npar = X.shape[1] + 1
    elif nombre == "Random forest": npar = sum(e.tree_.n_leaves for e in m.estimators_)
    else: npar = sum(e[0].tree_.n_leaves for e in m.estimators_)
    tab4[nombre] = {"AUC 2025": roc_auc_score(yo, p), "Gini": 2 * roc_auc_score(yo, p) - 1, "KS": ks(yo, p), "Brier": brier_score_loss(yo, p), "log-loss": log_loss(yo, p),
                    "PD media": p.mean(), "segundos": seg, "parámetros / hojas": npar}
gb = modelos["Gradient boosting"]
print(f"Tasa observada 2025: {yo.mean():.2%}")
pd.DataFrame(tab4).T.style.format({"AUC 2025": "{:.4f}", "Gini": "{:.4f}", "KS": "{:.4f}", "Brier": "{:.4f}", "log-loss": "{:.4f}", "PD media": "{:.2%}", "segundos": "{:.1f}", "parámetros / hojas": "{:,.0f}"})
"""),
("md", """
**Lectura:** con exactamente las mismas variables, el gradient boosting supera a la logística en discriminación (AUC 0,752 vs. 0,731; KS 0,377 vs. 0,348) y en pérdida probabilística (log-loss 0,202 vs. 0,210). Frente al random forest, **empata**: misma AUC y log-loss, con 1 200 hojas en lugar de casi 118 000. Con hiperparámetros por defecto, el boosting no se separa del random forest; su ventaja aparece cuando se regulariza y se elige $M$ con validación (sesión 4). La logística, con variables crudas y sin transformaciones, queda por debajo: en el Módulo 3 cerramos esa brecha con WoE y transformaciones hechas a mano (el scorecard final del Módulo 3 llega a 0,772 con su propia selección de variables); el boosting las **descubre**. En la sesión 4 comparamos ambos enfoques con el mismo conjunto de 31 variables. Todos sobreestiman la PD de 2025, un año más benigno que el desarrollo (Módulo 3).

### ¿Qué forma tiene lo que aprende cada modelo?
Volvemos a la PD verdadera conocida de la simulación 1D.
"""),
("code", """
MOD_1D = {"Regresión logística": lambda: LogisticRegression(C=1e6),
          "Random forest (100 árboles, hojas ≥ 20)": lambda: RandomForestClassifier(n_estimators=100, min_samples_leaf=20, n_jobs=-1, random_state=0),
          "Gradient boosting (150 árboles de 4 hojas, ν = 0,1)": lambda: GradientBoostingClassifier(n_estimators=150, max_leaf_nodes=4, learning_rate=0.1, random_state=0)}
curvas_1d = {k: np.array([m().fit(x[:, None], y_).predict_proba(xg[:, None])[:, 1] for x, y_ in (muestra(3000, s) for s in range(30))]) for k, m in MOD_1D.items()}
fig, ax = plt.subplots(1, 3, figsize=(18, 4.3), sharey=True)
for a_, (k, P), c in zip(ax, curvas_1d.items(), [AZUL, VERDE, ROJO]):
    for p_ in P[:10]: a_.plot(xg, p_ * 100, color=GRIS, lw=.7, alpha=.7)
    a_.plot(xg, P.mean(0) * 100, color=c, lw=2.5, label="promedio de 30 muestras"); a_.plot(xg, f_true(xg) * 100, "k--", lw=1.8, label="PD verdadera")
    s2, v = bv(P); a_.set_title(f"{k}\\nsesgo² {s2 * 1e4:.1f} · varianza {v * 1e4:.1f} (×10⁻⁴)", fontsize=10); a_.set_xlabel("x")
ax[0].set_ylabel("PD (%)"); ax[0].set_ylim(0, 45); ax[0].legend(); plt.tight_layout(); plt.show()
"""),
("code", """
m2d = (dev.EXT2 >= 0).values; m2o = (oot.EXT2 >= 0).values
X2, X2o = dev.loc[m2d, ["EXT2", "EDAD"]].values, oot.loc[m2o, ["EXT2", "EDAD"]].values
lo_e, hi_e = np.percentile(X2[:, 0], [2, 98]); lo_a, hi_a = np.percentile(X2[:, 1], [2, 98])      # grilla limitada a la zona con datos
e2g, edg = np.meshgrid(np.linspace(lo_e, hi_e, 120), np.linspace(lo_a, hi_a, 120)); G2 = np.c_[e2g.ravel(), edg.ravel()]
fig, ax = plt.subplots(1, 3, figsize=(19, 4.8))
for a_, (k, m) in zip(ax, {"Regresión logística": make_pipeline(StandardScaler(), LogisticRegression()),
                           "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=50, n_jobs=-1, random_state=0),
                           "Gradient boosting": GradientBoostingClassifier(n_estimators=150, max_leaf_nodes=8, max_depth=None, min_samples_leaf=200, learning_rate=0.1, random_state=0)}.items()):
    m.fit(X2, y[m2d]); auc2 = roc_auc_score(yo[m2o], m.predict_proba(X2o)[:, 1])
    im = a_.imshow(m.predict_proba(G2)[:, 1].reshape(e2g.shape) * 100, origin="lower", aspect="auto", extent=[lo_e, hi_e, lo_a, hi_a], cmap="RdYlGn_r", vmin=0, vmax=25)
    a_.set_title(f"{k} · AUC 2025 = {auc2:.3f}"); a_.set_xlabel("EXT2"); a_.contour(e2g, edg, m.predict_proba(G2)[:, 1].reshape(e2g.shape), levels=[0.121], colors="k", linewidths=1.5)
ax[0].set_ylabel("edad"); fig.colorbar(im, ax=ax, label="PD (%)", shrink=.9)
fig.suptitle("PD estimada con dos variables (percentiles 2-98 de cada una); línea negra = PD de equilibrio 12,1 %", y=1.02); plt.show()
"""),
("md", """
**Lectura:**
- En la simulación 1D, la logística no puede ver el pico (sesgo² 74,5); el random forest y el boosting lo capturan con sesgo bajo y una varianza parecida (40,6 y 34,0). El boosting es algo más suave en el centro, pero inestable en los bordes, donde hay pocos datos.
- Con dos variables reales, la **logística** impone una superficie suave y monótona, con líneas de iso-PD rectas. Aquí **gana** (AUC 0,731 frente a 0,727 del boosting y 0,716 del random forest): la relación entre EXT2, edad y riesgo es casi monótona y aditiva, y la flexibilidad de los árboles solo agrega ruido.
- El **random forest** produce una superficie granulada; el **gradient boosting**, una más ordenada (suma de escalones). Aun limitando la grilla a la zona con datos (percentiles 2-98) y exigiendo hojas de al menos 200 clientes, el boosting deja franjas y escalones espurios (p. ej. en las edades más altas): son cortes que responden a pocos clientes, no a una relación real.
- Lección: la flexibilidad no es gratis. El boosting gana cuando hay forma o interacciones que la logística no puede ver; si no las hay, un modelo simple es igual o mejor.

### Anatomía de una predicción
Cada árbol suma o resta un poco de log-odds. Seguimos a tres clientes de 2025 a lo largo de los 150 árboles.
"""),
("code", """
st = np.array([f.ravel() for f in gb.staged_decision_function(Xo)])                        # (M, n): F_m(x) en log-odds
pf = P4["Gradient boosting"]; idx3 = [int(np.argsort(pf)[int(q * len(pf))]) for q in (0.10, 0.50, 0.99)]
fig, ax = plt.subplots(1, 2, figsize=(16, 4.4))
F0g = logit(y.mean())
for i, c, lab in zip(idx3, [VERDE, ORO, ROJO], ["percentil 10", "mediana", "percentil 99"]):
    ax[0].plot(np.r_[0, np.arange(1, len(st) + 1)], sigm(np.r_[F0g, st[:, i]]) * 100, color=c, lw=2.5, label=f"cliente {lab}: PD final {pf[i]:.1%} (y = {yo[i]})")
ax[0].axhline(sigm(F0g) * 100, color=GRIS, ls="--"); ax[0].set_xlabel("árboles sumados m"); ax[0].set_ylabel("PD (%)"); ax[0].legend(); ax[0].set_title("La PD se construye árbol a árbol, desde la tasa de malos")
contrib = np.diff(np.r_[F0g, st[:, idx3[2]]])
ax[1].bar(np.arange(1, 41), contrib[:40], color=np.where(contrib[:40] > 0, ROJO, VERDE)); ax[1].set_xlabel("árbol m"); ax[1].set_ylabel("aporte al log-odds (ν·γ)")
ax[1].set_title("Cliente del percentil 99: aporte de los primeros 40 árboles"); plt.tight_layout(); plt.show()
print(f"F0 = {F0g:.4f} = log-odds de {sigm(F0g):.2%}; suma de aportes del cliente del p99: {contrib.sum():+.3f}")
"""),
("code", """
fig, ax = plt.subplots(1, 2, figsize=(16, 4.5))
for (k, p), c in zip(P4.items(), [AZUL, VERDE, ROJO]):
    dec = pd.qcut(p, 10, labels=False, duplicates="drop"); g_ = pd.DataFrame({"p": p, "y": yo}).groupby(dec).mean()
    ax[0].plot(g_.p * 100, g_.y * 100, "-o", color=c, lw=2, label=k)
    ax[1].hist(np.log10(p), bins=60, histtype="step", lw=2, color=c, density=True, label=k)
ax[0].plot([0, 35], [0, 35], "k--", lw=1); ax[0].set_xlabel("PD media predicha por decil (%)"); ax[0].set_ylabel("tasa observada 2025 (%)"); ax[0].legend(); ax[0].set_title("Calibración por deciles")
ax[1].set_xlabel("log₁₀(PD)"); ax[1].set_title("Distribución de la PD predicha"); ax[1].legend(); plt.tight_layout(); plt.show()
"""),
("code", """
corte = 0.80                                                                  # se aprueba el 80 % de menor PD
ap_lr = P4["Regresión logística"] <= np.quantile(P4["Regresión logística"], corte); ap_gb = pf <= np.quantile(pf, corte)
swap = pd.DataFrame({"LR": np.where(ap_lr, "aprueba", "rechaza"), "GB": np.where(ap_gb, "aprueba", "rechaza"), "y": yo})
tab_sw = swap.groupby(["LR", "GB"]).y.agg(clientes="size", tasa_malos="mean")
display(tab_sw.style.format({"clientes": "{:,}", "tasa_malos": "{:.2%}"}).set_caption("Swap set: logística vs. gradient boosting, aprobando el 80 % de 2025"))
print(f"Tasa de malos de los aprobados: logística {yo[ap_lr].mean():.2%} | gradient boosting {yo[ap_gb].mean():.2%} | reducción relativa {1 - yo[ap_gb].mean() / yo[ap_lr].mean():.1%}")
print("Correlación de Spearman entre PD:", {f"{a} vs {b}": round(spearmanr(P4[a], P4[b])[0], 3) for a, b in [("Regresión logística", "Gradient boosting"), ("Random forest", "Gradient boosting"), ("Regresión logística", "Random forest")]})
"""),
("md", """
**Lectura:** los tres modelos ordenan parecido a la mayoría de los clientes (correlación de Spearman alta), pero difieren en el **margen**, donde se decide. Con la misma tasa de aprobación del 80 %, el *swap set* muestra que los clientes que el gradient boosting rechaza y la logística aprobaría tienen una tasa de malos **muy superior** a la de los que entran a cambio. Es la forma correcta de comunicar el valor de un modelo nuevo al negocio: no "sube el AUC", sino "a igual volumen, cambia esta población por esta otra".

### Hiperparámetros del gradient boosting
| Hiperparámetro | `scikit-learn` | Controla | Efecto típico |
|---|---|---|---|
| Número de árboles $M$ | `n_estimators` | Cuántos pasos se dan | Pocos: sesgo; demasiados: sobreajuste |
| Tasa de aprendizaje $\\nu$ | `learning_rate` | Tamaño de cada paso | Menor $\\nu$ → más árboles, mejor generalización |
| Tamaño del árbol $J$ | `max_leaf_nodes` / `max_depth` | Orden de las interacciones | $J = 2$: aditivo; $J$ grande: interacciones altas |
| Submuestreo | `subsample` | Fracción de casos por árbol | < 1: menos varianza y menos tiempo |
| Tamaño mínimo de hoja | `min_samples_leaf` | Estabilidad de cada $\\gamma$ | Evita hojas con pocos malos |
| Variables por partición | `max_features` | Aleatoriedad tipo random forest | Decorrelaciona los árboles |
"""),

# ============================== 5. L2_TREEBOOST ==============================
("md", """
## 5. L2_TreeBoost (sección 4.5, algoritmo 5)
Friedman escribe la clasificación binaria con $y \\in \\{-1, 1\\}$ y la deviance binomial $L(y, F) = \\log(1 + e^{-2yF})$. Su minimizador poblacional es $F^*(x) = \\tfrac{1}{2}\\log\\frac{P(y=1|x)}{P(y=-1|x)}$, **la mitad** del log-odds (la misma escala que AdaBoost). Por eso:
- $F_0 = \\tfrac{1}{2}\\log\\frac{1+\\bar y}{1-\\bar y}$
- $\\tilde{y}_i = \\dfrac{2y_i}{1 + \\exp(2y_iF_{m-1}(x_i))}$
- Con **TreeBoost** (sección 4.3), cada hoja $R_{jm}$ recibe su propio valor óptimo $\\gamma_{jm} = \\arg\\min_\\gamma \\sum_{x_i \\in R_{jm}} L(y_i, F_{m-1}(x_i) + \\gamma)$. No tiene forma cerrada; Friedman usa **un paso de Newton-Raphson** (ecuación 23):
$$\\gamma_{jm} = \\frac{\\sum_{x_i \\in R_{jm}} \\tilde{y}_i}{\\sum_{x_i \\in R_{jm}} |\\tilde{y}_i|\\,(2 - |\\tilde{y}_i|)}$$
- Probabilidad: $p_+(x) = 1 / (1 + e^{-2F_M(x)})$.

**Derivación del denominador:** $\\partial^2 L/\\partial F^2 = 4p(1-p)$ y, con $|\\tilde{y}| = 2(1-p_{y})$, se cumple $|\\tilde{y}|(2 - |\\tilde{y}|) = 4p(1-p)$. El numerador es menos el gradiente. Es exactamente el paso de Newton del Módulo 3 aplicado hoja por hoja.

**¿Por qué importa?** Tres ventajas frente a ajustar el árbol y usar directamente sus valores:
1. **El árbol encuentra regiones, la pérdida decide el valor.** Cada hoja recibe el paso óptimo para la verosimilitud binomial, no el promedio de los residuos.
2. **Un paso por hoja, no uno por árbol.** El algoritmo 1 usa un solo $\\rho_m$ para todo el árbol; TreeBoost tiene $J$ pasos, uno por región, y converge más rápido.
3. **La salida es una PD de máxima verosimilitud**, en la misma escala que la logística: se puede calibrar, auditar y comparar.
"""),
("code", """
def l2_treeboost(X, y01, M=100, J=8, nu=0.1, subsample=1.0, X_eval=None, seed=0, hoja="newton"):
    \"\"\"L2_TreeBoost de Friedman (2001), algoritmo 5, con y en {-1, 1}.
    hoja = "newton" (TreeBoost, ec. 23) | "media" (promedio de pseudo-residuos, sin búsqueda) | "rho" (un solo paso por árbol, algoritmo 1)\"\"\"
    rng = np.random.default_rng(seed)
    yy = 2 * y01 - 1
    ybar = yy.mean()
    F0 = 0.5 * np.log((1 + ybar) / (1 - ybar))
    F = np.full(len(yy), F0); Fe = None if X_eval is None else np.full(len(X_eval), F0)
    arboles, hist = [], []
    for m in range(M):
        ytil = 2 * yy / (1 + np.exp(2 * yy * F))                               # pseudo-residuos
        idx = np.arange(len(yy)) if subsample == 1.0 else rng.choice(len(yy), int(subsample * len(yy)), replace=False)
        arbol = DecisionTreeRegressor(max_leaf_nodes=J, criterion="friedman_mse", random_state=seed).fit(X[idx], ytil[idx])
        hojas = arbol.apply(X[idx])
        if hoja == "newton":                                                   # un paso de Newton por hoja
            gam = {h: ytil[idx][hojas == h].sum() / np.sum(np.abs(ytil[idx][hojas == h]) * (2 - np.abs(ytil[idx][hojas == h]))) for h in np.unique(hojas)}
        else:
            gam = {h: ytil[idx][hojas == h].mean() for h in np.unique(hojas)}
            if hoja == "rho":                                                  # búsqueda lineal: un ρ para todo el árbol
                hx = np.vectorize(gam.get)(arbol.apply(X))
                rho = minimize_scalar(lambda r: np.logaddexp(0, -2 * yy * (F + r * hx)).sum(), bounds=(0, 20), method="bounded").x
                gam = {h: rho * v for h, v in gam.items()}
        F += nu * np.vectorize(gam.get)(arbol.apply(X))
        if X_eval is not None:
            Fe += nu * np.vectorize(gam.get)(arbol.apply(X_eval)); hist.append(Fe.copy())
        arboles.append((arbol, gam))
    return F0, arboles, hist

def proba(F): return 1 / (1 + np.exp(-2 * F))

t0 = time.time()
F0, arboles, hist = l2_treeboost(X, y, M=150, J=8, nu=0.1, X_eval=Xo)
p_own = proba(hist[-1]); p_sk = P4["Gradient boosting"]
print(f"L2_TreeBoost desde cero (150 árboles de 8 hojas) en {time.time() - t0:.0f} s | F0 = {F0:.4f} = ½·log-odds = {0.5 * np.log(y.mean() / (1 - y.mean())):.4f}")
print(f"AUC fuera de tiempo: propio {roc_auc_score(yo, p_own):.4f} | scikit-learn {roc_auc_score(yo, p_sk):.4f}")
print(f"Diferencia media absoluta de PD: {np.abs(p_own - p_sk).mean():.4f} | correlación: {np.corrcoef(p_own, p_sk)[0, 1]:.4f}")
arbol_sk = gb.estimators_[0, 0].tree_; arbol_pr = arboles[0][0].tree_
print("Primer árbol, primeras particiones (variable, umbral):")
print("  propio:      ", [(FEATS[f], round(t, 4)) for f, t in zip(arbol_pr.feature[:3], arbol_pr.threshold[:3])])
print("  scikit-learn:", [(FEATS[f], round(t, 4)) for f, t in zip(arbol_sk.feature[:3], arbol_sk.threshold[:3])])
fig, ax = plt.subplots(1, 2, figsize=(14, 4.3))
ax[0].scatter(p_sk * 100, p_own * 100, s=3, alpha=.3, color=AZUL); ax[0].plot([0, 60], [0, 60], "k--", lw=1)
ax[0].set_xlabel("PD scikit-learn (%)"); ax[0].set_ylabel("PD implementación propia (%)"); ax[0].set_title("15 000 clientes de 2025")
ax[1].hist((p_own - p_sk) * 100, bins=80, color=AZUL); ax[1].set_xlabel("diferencia de PD (pp)"); ax[1].set_title("Diferencias individuales"); plt.tight_layout(); plt.show()
"""),
("md", """
**Verificación:** la implementación de unas 25 líneas reproduce a `GradientBoostingClassifier`, que parametriza con $y \\in \\{0,1\\}$ y $F$ igual al log-odds completo; las diferencias de escala se compensan exactamente. Las primeras particiones son idénticas y el AUC coincide. Las diferencias individuales aparecen porque, en niveles profundos, hay **casi-empates** entre particiones: un desempate distinto cambia un árbol y el cambio se propaga a los siguientes. Es la misma inestabilidad de los árboles vista en la sesión 2.

### Un paso del algoritmo, en detalle
"""),
("code", """
yy = 2 * y - 1
F = np.full(len(yy), F0)
ytil = 2 * yy / (1 + np.exp(2 * yy * F))
print(f"Iteración 1: pseudo-residuos de los buenos = {ytil[y == 0][0]:.4f}, de los malos = {ytil[y == 1][0]:.4f}")
arbol1, gam1 = arboles[0]
hojas = arbol1.apply(X)
t = pd.DataFrame({"hoja": hojas, "y": y, "ytil": ytil}).groupby("hoja").agg(n=("y", "size"), tasa_malos=("y", "mean"), suma_ytil=("ytil", "sum"),
                                                                           denom=("ytil", lambda r: np.sum(np.abs(r) * (2 - np.abs(r)))))
t["gamma (Newton)"] = t.suma_ytil / t.denom; t["gamma árbol"] = [gam1[h] for h in t.index]
t["PD tras el paso (ν = 1)"] = proba(F0 + t["gamma (Newton)"]); t["PD tras el paso (ν = 0,1)"] = proba(F0 + 0.1 * t["gamma (Newton)"])
t = t.sort_values("tasa_malos")
display(t.style.format({"tasa_malos": "{:.2%}", "suma_ytil": "{:.1f}", "denom": "{:.1f}", "gamma (Newton)": "{:+.4f}", "gamma árbol": "{:+.4f}", "PD tras el paso (ν = 1)": "{:.2%}", "PD tras el paso (ν = 0,1)": "{:.2%}"}))
fig, ax = plt.subplots(figsize=(12, 4.2)); xx = np.arange(len(t)); w = .27
ax.bar(xx - w, t.tasa_malos * 100, w, color=GRIS, label="tasa de malos observada en la hoja")
ax.bar(xx, t["PD tras el paso (ν = 1)"] * 100, w, color=ROJO, label="PD tras un paso de Newton completo (ν = 1)")
ax.bar(xx + w, t["PD tras el paso (ν = 0,1)"] * 100, w, color=AZUL, label="PD tras el paso con ν = 0,1")
ax.axhline(proba(F0) * 100, color="k", ls="--", lw=1, label=f"PD inicial F₀ ({proba(F0):.1%})")
ax.set_xticks(xx); ax.set_xticklabels([f"hoja {h}\\n{n:,} clientes" for h, n in zip(t.index, t.n)], fontsize=9); ax.set_ylabel("%"); ax.legend(fontsize=9)
ax.set_title("Primer árbol: el paso de Newton acierta cerca del promedio y se pasa en los extremos"); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:** el paso de Newton es una **aproximación** de un solo paso. En las hojas con tasa de malos cercana al promedio, lleva la PD casi exactamente a la tasa observada. En las hojas extremas **se pasa**: la curvatura evaluada en la PD inicial subestima el tamaño del cambio en la escala logística. Con $\\nu = 0{,}1$ el modelo avanza un 10 % por iteración y las iteraciones siguientes corrigen el exceso.

### ¿Cuánto aporta el paso por hoja?
Comparamos tres formas de dar el paso con los mismos árboles: el promedio de los pseudo-residuos (sin búsqueda), un solo $\\rho_m$ óptimo por árbol (algoritmo 1) y un paso de Newton por hoja (TreeBoost).
"""),
("code", """
t0 = time.time(); curvas_hoja = {}
for nombre, h in [("Promedio de pseudo-residuos (sin búsqueda)", "media"), ("Un ρ por árbol (algoritmo 1)", "rho"), ("Newton por hoja (TreeBoost, ec. 23)", "newton")]:
    _, _, hh = l2_treeboost(X, y, M=150, J=8, nu=0.1, X_eval=Xo, hoja=h) if h != "newton" else (None, None, hist)
    curvas_hoja[nombre] = [log_loss(yo, proba(Fm)) for Fm in hh]
fig, ax = plt.subplots(figsize=(11, 4.4))
for (k, ll), c in zip(curvas_hoja.items(), [GRIS, ORO, ROJO]):
    ax.plot(np.arange(1, len(ll) + 1), ll, color=c, lw=2.5, label=f"{k}: {ll[-1]:.4f} con M = 150 (mín. {min(ll):.4f})")
ax.set_xlabel("número de árboles M"); ax.set_ylabel("log-loss 2025"); ax.set_ylim(0.195, 0.235); ax.legend(); ax.set_title("Mismo algoritmo, distinta forma de dar el paso (ν = 0,1, J = 8)")
plt.tight_layout(); plt.show(); print(f"{time.time() - t0:.0f} s")
"""),
("md", """
**Lectura:** el promedio de los pseudo-residuos avanza en la dirección correcta, pero con pasos **demasiado cortos** (los pseudo-residuos están en escala de probabilidad, no de log-odds). Un solo $\\rho$ por árbol corrige la escala, pero con el mismo factor para todas las hojas. El paso de Newton por hoja ajusta cada región a su propia curvatura y llega antes y más abajo: es la contribución central de TreeBoost, y la idea que XGBoost lleva al límite con su aproximación de segundo orden (sesión 4).
"""),

# ============================== 6. REGULARIZACIÓN ==============================
("md", """
## 6. Regularización: shrinkage, número de iteraciones y submuestreo
**Shrinkage** (sección 5, ecuación 36): $F_m = F_{m-1} + \\nu\\,\\rho_m h(x; a_m)$, con $0 < \\nu \\le 1$. Friedman muestra que valores pequeños ($\\nu \\le 0{,}1$) mejoran mucho el error de prueba, a costa de necesitar más iteraciones $M$: $\\nu$ y $M$ deben elegirse **juntos**.

**Gradient boosting estocástico** (Friedman, 2002): cada árbol se ajusta con una submuestra sin reposición (típicamente 50 %). Reduce varianza y tiempo de cómputo.
"""),
("code", """
resultados = {}
for nombre, kw in [("ν = 1,0", dict(nu=1.0)), ("ν = 0,3", dict(nu=0.3)), ("ν = 0,1", dict(nu=0.1)), ("ν = 0,1 + submuestreo 50 %", dict(nu=0.1, subsample=0.5))]:
    _, _, h = l2_treeboost(X, y, M=300, J=8, X_eval=Xo, **kw)
    resultados[nombre] = [log_loss(yo, proba(Fm)) for Fm in h]
fig, ax = plt.subplots(figsize=(11, 4.5))
for (nombre, ll), c in zip(resultados.items(), [ROJO, ORO, AZUL, VERDE]):
    ax.plot(np.arange(1, len(ll) + 1), ll, color=c, lw=2, label=f"{nombre} (mín. {min(ll):.4f} en M = {int(np.argmin(ll)) + 1})")
ax.set_xlabel("número de árboles M"); ax.set_ylabel("log-loss fuera de tiempo"); ax.set_ylim(0.185, 0.22); ax.legend(); ax.set_title("Shrinkage y número de iteraciones (Friedman, sección 5)"); plt.show()
"""),
("md", """
**Lectura:** con $\\nu = 1$ el modelo alcanza su mejor punto en pocas iteraciones y luego **sobreajusta** rápidamente. Con $\\nu$ pequeño la curva es más plana y el mínimo es más bajo: el patrón que reporta Friedman. Por eso en la práctica se fija un $\\nu$ pequeño y se elige $M$ con **early stopping** en una muestra de validación (sesión 4).
"""),

# ============================== 7. INTERPRETACIÓN ==============================
("md", """
## 7. Interpretación: influencia relativa, dependencia parcial e interacciones (sección 8)
Un scorecard se interpreta leyendo su tabla de puntos. Un modelo de 150 árboles no: Friedman dedicó la sección 8 del artículo a herramientas para "abrir" el modelo. Responden a tres preguntas distintas:

| Pregunta | Herramienta | Definición |
|---|---|---|
| ¿Qué variables usa el modelo? | **Influencia relativa** (ec. 43-44) | $\\hat I_j^2 = \\frac{1}{M}\\sum_m \\sum_{t} \\hat i_t^2 \\,\\mathbb{1}(v_t = j)$: mejora de la pérdida en las particiones que usan $x_j$, promediada en los árboles |
| ¿Qué variables importan fuera de muestra? | **Importancia por permutación** (Breiman, 2001) | Caída del AUC en 2025 al desordenar $x_j$ |
| ¿Qué forma tiene el efecto? | **Dependencia parcial** (sección 8.2) | $\\bar F_S(x_S) = \\frac{1}{n}\\sum_i F(x_S, x_{i,C})$: el efecto promedio de $x_S$ integrando sobre las demás variables |
| ¿Es igual para todos los clientes? | **ICE** (Goldstein et al., 2015) | Una curva $F(x_S, x_{i,C})$ por cliente; su promedio es la dependencia parcial |
| ¿Hay interacciones? | **Estadístico H** (Friedman y Popescu, 2008) | Fracción de la varianza de la dependencia parcial conjunta que no explica la suma de las individuales |
"""),
("code", """
pi = permutation_importance(gb, Xo, yo, scoring="roc_auc", n_repeats=5, random_state=0, n_jobs=-1)
imp = pd.DataFrame({"influencia relativa (Friedman)": gb.feature_importances_, "permutación: caída de AUC 2025": pi.importances_mean}, index=FEATS)
imp = imp.sort_values("influencia relativa (Friedman)")
fig, ax = plt.subplots(1, 2, figsize=(16, 4.6))
(imp.iloc[:, 0] * 100).plot(kind="barh", ax=ax[0], color=AZUL); ax[0].set_title("Influencia relativa (% de la mejora total)"); ax[0].set_xlabel("%")
imp.iloc[:, 1].plot(kind="barh", ax=ax[1], color=ROJO, xerr=pd.Series(pi.importances_std, index=FEATS)[imp.index]); ax[1].set_title("Importancia por permutación en 2025"); ax[1].set_xlabel("caída de AUC")
plt.tight_layout(); plt.show()
display(imp.style.format({"influencia relativa (Friedman)": "{:.1%}", "permutación: caída de AUC 2025": "{:.4f}"}))
"""),
("md", """
**Lectura:** las dos medidas ordenan casi igual las variables: EXT2 domina (47 % de la influencia y 0,092 de caída de AUC), seguida de EXT3, RCI, EDAD y ANTIG. La permutación agrega lo que la influencia no dice: cuatro variables (buró, ingreso, monto y región) aportan **menos de 0,003 de AUC** fuera de tiempo, aunque el modelo las usa en el desarrollo. Son candidatas a salir de un modelo de producción: menos variables, menos riesgo de deriva y más fácil de explicar. La influencia relativa se calcula **en el desarrollo** y puede premiar a variables con muchos cortes posibles (el sesgo del MDI de la sesión 2); la permutación en 2025 es la referencia para decidir.
"""),
("code", """
rng_s = np.random.default_rng(0); Xs = X[rng_s.choice(len(X), 2000, replace=False)]
def pdp_ice(model, Xs, j, grid):
    Z = np.repeat(Xs[None, :, :], len(grid), 0); Z[:, :, j] = grid[:, None]
    out = model.decision_function(Z.reshape(-1, Xs.shape[1])).reshape(len(grid), len(Xs))
    return out.mean(1), out                                                   # dependencia parcial y curvas ICE
VARS_PDP = ["EXT2", "EXT3", "EDAD", "RCI"]
fig, ax = plt.subplots(1, 4, figsize=(21, 4.6))
for a_, var in zip(ax, VARS_PDP):
    j = FEATS.index(var); v = X[:, j]; v = v[v >= 0]
    grid = np.linspace(np.percentile(v, 1), np.percentile(v, 99), 30)
    pdv, ice = pdp_ice(gb, Xs, j, grid)
    ice_c = ice - ice.mean(0) + pdv.mean()                                    # ICE centradas en el nivel de la dependencia parcial
    sel = rng_s.choice(len(Xs), 60, replace=False)
    for k in sel: a_.plot(grid, ice_c[:, k], color=GRIS, lw=.5, alpha=.45)
    lo, hi = np.percentile(ice_c, [1, 99]); pad = 0.15 * (hi - lo); a_.set_ylim(lo - pad, hi + pad)   # eje en el rango del 98 % central de las ICE
    a_.plot(grid, pdv, color=ROJO, lw=3, label="dependencia parcial")
    if (X[:, j] < 0).mean() >= 0.01:
        pdm, _ = pdp_ice(gb, Xs, j, np.array([-1.0])); a_.axhline(pdm[0], color=ORO, ls="--", lw=2, label=f"valor faltante ({(X[:, j] < 0).mean():.0%} de los casos)")
    sec = a_.secondary_yaxis("right", functions=(lambda f: sigm(f) * 100, lambda p: logit(np.clip(p, 1e-4, 99.99) / 100))); sec.set_ylabel("PD (%)")
    a_.set_title(var); a_.set_xlabel(var); a_.legend(fontsize=8)
ax[0].set_ylabel("log-odds (dependencia parcial)"); fig.suptitle("Dependencia parcial (rojo) y curvas ICE centradas de 60 clientes (gris); eje vertical en el rango del 98 % central de las ICE", y=1.02); plt.tight_layout(); plt.show()
"""),
("md", """
**Lectura:**
- **EXT2 y EXT3:** relación decreciente y casi lineal en log-odds en la mayor parte del rango, con escalones: el boosting aproxima una relación suave con muchos cortes pequeños. La línea dorada muestra el riesgo que el modelo asigna a un cliente **sin** EXT3 (20 % de los casos): equivale a un EXT3 de alrededor de 0,37, un valor intermedio. El árbol aprende su propio tratamiento del faltante (sesión 1).
- **EDAD:** el riesgo baja con la edad, de forma no lineal y con algunos escalones poco intuitivos (p. ej. cerca de 58 años) que un validador debería cuestionar.
- **RCI:** plana hasta una carga de ≈ 0,5, luego creciente, con un salto fuerte cerca de 1,4: la forma que sugería el logit empírico del Módulo 3, **sin especificarla**.
- **ICE:** las curvas grises son casi paralelas a la roja: el efecto de cada variable es parecido para todos los clientes. Si se cruzaran, habría **interacciones** que el promedio esconde. Las pocas curvas con picos aislados son clientes en zonas con pocos datos.

### Interacciones: dependencia parcial conjunta y estadístico H
"""),
("code", """
def h_stat(model, Xs, j, k):
    n = len(Xs); A = np.repeat(Xs[None, :, :], n, 0)                          # A[a, b] = x_b con las variables S tomadas de x_a
    def pd_at(cols):
        Z = A.copy(); Z[:, :, cols] = Xs[:, None, cols]
        f = model.decision_function(Z.reshape(-1, Xs.shape[1])).reshape(n, n).mean(1); return f - f.mean()
    fjk, fj, fk = pd_at([j, k]), pd_at([j]), pd_at([k])
    return np.sum((fjk - fj - fk) ** 2) / np.sum(fjk ** 2)
gb_toc = GradientBoostingClassifier(n_estimators=300, max_depth=1, learning_rate=0.1, random_state=0).fit(X, y)
Xh = X[np.random.default_rng(1).choice(len(X), 300, replace=False)]
PARES = [("EXT1", "EXT2"), ("EXT2", "EXT3"), ("EXT2", "EDAD"), ("RCI", "AMT_INCOME_TOTAL"), ("EDAD", "ANTIG")]
tab_h = pd.DataFrame({f"{a} × {b}": {"H² gradient boosting (J = 8)": h_stat(gb, Xh, FEATS.index(a), FEATS.index(b)),
                                     "H² boosting de tocones (J = 2)": h_stat(gb_toc, Xh, FEATS.index(a), FEATS.index(b))} for a, b in PARES}).T
display(tab_h.style.format("{:.3f}"))
j, k = FEATS.index("EXT2"), FEATS.index("EDAD")
g1 = np.linspace(0.05, 0.8, 25); g2 = np.linspace(22, 65, 25); A1, A2 = np.meshgrid(g1, g2)
Xs1 = Xs[:800]; Z = np.repeat(Xs1[None, :, :], A1.size, 0); Z[:, :, j] = A1.ravel()[:, None]; Z[:, :, k] = A2.ravel()[:, None]
pd2 = gb.decision_function(Z.reshape(-1, X.shape[1])).reshape(A1.size, -1).mean(1).reshape(A1.shape)
fig, ax = plt.subplots(1, 2, figsize=(16, 4.8))
im = ax[0].contourf(A1, A2, sigm(pd2) * 100, levels=20, cmap="RdYlGn_r"); fig.colorbar(im, ax=ax[0], label="PD (%)")
ax[0].set_xlabel("EXT2"); ax[0].set_ylabel("EDAD"); ax[0].set_title("Dependencia parcial conjunta EXT2 × EDAD")
for e, c in zip([22, 35, 50, 65], [ROJO, ORO, VERDE, AZUL]):
    ax[1].plot(g1, pd2[np.argmin(np.abs(g2 - e))], color=c, lw=2.5, label=f"edad {e}")
sec = ax[1].secondary_yaxis("right", functions=(lambda f: sigm(f) * 100, lambda p: logit(np.clip(p, 1e-4, 99.99) / 100))); sec.set_ylabel("PD (%)")
ax[1].set_xlabel("EXT2"); ax[1].set_ylabel("log-odds (dependencia parcial)"); ax[1].legend(); ax[1].set_title("Cortes por edad: ¿curvas paralelas en log-odds?"); plt.tight_layout(); plt.show()
dif = pd.DataFrame({e: pd2[np.argmin(np.abs(g2 - e))] for e in [22, 35, 50, 65]}, index=g1)
print("Distancia en log-odds respecto de la curva de 65 años (mín. / máx. a lo largo de EXT2):")
for e in [22, 35, 50]: print(f"  edad {e}: {(dif[e] - dif[65]).min():+.3f} / {(dif[e] - dif[65]).max():+.3f}")
"""),
("md", """
**Lectura:** el estadístico H cuantifica las interacciones que el modelo **usa**. Con tocones ($J = 2$) cada árbol usa una sola variable: el modelo es **aditivo** y H es exactamente cero en todos los pares, una verificación de la teoría (Friedman, sección 7: $J$ controla el orden de las interacciones). Con árboles de 8 hojas aparecen interacciones, pero **pequeñas**: las mayores (EDAD × ANTIG y RCI × ingreso) explican alrededor del 3 % de la variación conjunta, y EXT2 × EDAD menos del 1 %. En el gráfico (en log-odds, la escala en la que un modelo aditivo da curvas paralelas), las curvas por edad son aproximadamente paralelas: la edad desplaza el riesgo hacia arriba o hacia abajo. Pero la distancia no es constante: entre 22 y 65 años va de 0,55 a 1,16 log-odds, y es menor cuando EXT2 es alto. Es decir, la edad pesa menos en los clientes con buena fuente externa: una interacción moderada que en el H global de este par pesa poco (0,007), porque EXT2 por sí sola domina la variación. Un modelo casi aditivo como este sugiere que un scorecard bien construido (Módulo 3) captura casi todo lo que el boosting aprende con estas variables. Esa es una de las preguntas que un validador debería hacer antes de aprobar un modelo de boosting.

Estas herramientas son la base del Módulo 7 (SHAP, PDP e ICE).
"""),

# ============================== 8. EJERCICIOS ==============================
("md", """
## 8. Ejercicios
1. Implementa **LS_Boost** (regresión con pérdida cuadrática) para predecir `log(AMT_INCOME_TOTAL)` y compáralo con `GradientBoostingRegressor`.
2. Cambia $J$ (hojas por árbol) a 2 (tocones, modelo aditivo puro) y a 32. ¿Cómo cambia el log-loss óptimo? (Friedman, sección 7: $J$ controla el orden de las interacciones.)
3. Agrega *influence trimming* (sección 4.5): omite los casos con $|\\tilde y|(2 - |\\tilde y|)$ muy pequeño al ajustar cada árbol. ¿Cambia el resultado? ¿Y el tiempo?
4. ¿Qué pasa con la calibración (PD media vs. tasa observada) cuando $M$ es muy grande con $\\nu = 1$?
5. Calibra el AdaBoost propio de la sección 1 con una regresión logística sobre $F$ (Platt) ajustada en 2024 y compara su log-loss 2025 con el gradient boosting.
6. Calcula el estadístico H para todos los pares de variables. ¿Qué pares concentran las interacciones? ¿Coinciden con las variables de mayor importancia?
"""),
]

build(f"{M4}/notebooks/M04_S03_Gradient_Boosting_Friedman.ipynb",
      "Módulo 4 · Sesión 3: Del AdaBoost al gradient boosting (Friedman, 2001)",
      "Laboratorio: AdaBoost, descenso de gradiente en el espacio de funciones, funciones de pérdida, gradient boosting vs. logística y random forest, L2_TreeBoost desde cero, shrinkage e interpretación",
      cells, execute=EXEC)
