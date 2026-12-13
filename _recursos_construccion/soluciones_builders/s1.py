CELLS = [
("md", """
---
# Soluciones

### Ejercicio 1. Agregar `RCI²` al modelo
Comparamos el modelo `EXT2 + EDAD + RCI` con el que agrega `RCI²` mediante una prueba de razón de verosimilitudes (LR = 2·Δℓ, 1 grado de libertad).
"""),
("code", """
X1 = sm.add_constant(pd.DataFrame({"EXT2": app.EXT2 * 10, "EDAD": app.EDAD, "RCI": app.RCI}))
X2 = X1.assign(RCI2=app.RCI ** 2)
m1, m2 = sm.Logit(y, X1).fit(disp=0), sm.Logit(y, X2).fit(disp=0)
from scipy import stats
LR = 2 * (m2.llf - m1.llf)
print(f"logLik sin RCI²: {m1.llf:,.2f} | con RCI²: {m2.llf:,.2f} | LR = {LR:.2f} | p-valor = {stats.chi2.sf(LR, 1):.2e}")
print(f"AIC sin RCI²: {m1.aic:,.1f} | con RCI²: {m2.aic:,.1f}")
print(m2.params[["RCI", "RCI2"]].round(4).to_string())
vertice = -m2.params["RCI"] / (2 * m2.params["RCI2"])
print(f"Vértice de la parábola en RCI = {vertice:.2f} | percentil de la RCI en ese punto: {(app.RCI < vertice).mean():.1%}")
# Curva implícita vs. logit empírico
b = pd.qcut(app.RCI, 20, duplicates="drop"); g = app.groupby(b, observed=True).agg(x=("RCI", "mean"), p=("TARGET", "mean"))
xs = np.linspace(g.x.min(), g.x.max(), 200)
base1 = m1.params["const"] + m1.params["EXT2"] * (app.EXT2 * 10).mean() + m1.params["EDAD"] * app.EDAD.mean()
base2 = m2.params["const"] + m2.params["EXT2"] * (app.EXT2 * 10).mean() + m2.params["EDAD"] * app.EDAD.mean()
plt.figure(figsize=(10, 4.2))
plt.plot(g.x, logit(g.p), "o", color=AZUL, label="logit empírico (20 tramos de RCI)")
plt.plot(xs, base1 + m1.params["RCI"] * xs, color=GRIS, lw=2, label="lineal en RCI (resto en la media)")
plt.plot(xs, base2 + m2.params["RCI"] * xs + m2.params["RCI2"] * xs ** 2, color=ROJO, lw=2, label="con RCI² (resto en la media)")
plt.xlabel("RCI"); plt.ylabel("log-odds"); plt.legend(); plt.title("Ejercicio 1: ¿la RCI necesita un término cuadrático?"); plt.show()
"""),
("md", """
**Respuesta (ejercicio 1).** Sí mejora: la log-verosimilitud pasa de −14 935,95 a −14 929,50 (LR = 12,9, p = 0,0003) y el AIC baja de 29 879,9 a 29 869,0. Los coeficientes (RCI +0,837, RCI² −0,114) describen una curva **cóncava**: el log-odds sube con la RCI, pero cada vez más lento. El vértice de la parábola está en RCI = 3,66, por encima de todos los datos, así que dentro del rango observado la curva nunca baja: no hay un efecto contraintuitivo. Coincide con el logit empírico de la sección 1, que crece rápido en las RCI bajas y medias y se aplana en las altas (pocos clientes, valores extremos). La mejora es real pero pequeña: en la práctica el mismo efecto se captura mejor con **tramos/WoE** (sesión 3) o **splines** (sesión 2), que no imponen una forma polinomial.

### Ejercicio 2. Número de condición de $X^\\top W X$ en cada iteración
"""),
("code", """
def newton_raphson_cond(X, y, tol=1e-10, max_iter=25):
    beta = np.zeros(X.shape[1]); hist = []
    for t in range(max_iter):
        eta = X @ beta; p_ = expit(eta)
        ll = np.sum(y * eta - np.logaddexp(0, eta)); grad = X.T @ (y - p_)
        H = X.T @ (X * (p_ * (1 - p_))[:, None])
        paso = np.linalg.solve(H, grad); beta = beta + paso
        hist.append((t, ll, np.linalg.norm(grad), np.abs(paso).max(), np.linalg.cond(H)))
        print(f"iter {t}: logLik = {ll:,.4f} | ‖grad‖ = {np.linalg.norm(grad):.2e} | cond(XᵀWX) = {np.linalg.cond(H):,.0f}")
        if np.abs(paso).max() < tol: break
    return beta, pd.DataFrame(hist, columns=["iter", "logLik", "norma_gradiente", "max_paso", "cond"])
beta_c, hist_c = newton_raphson_cond(Xm, y)
Xm_std = np.column_stack([np.ones(len(app)), (Xm[:, 1:] - Xm[:, 1:].mean(0)) / Xm[:, 1:].std(0)])
print("\\nMismo modelo con variables estandarizadas:")
_ = newton_raphson_cond(Xm_std, y)
"""),
("md", """
**Respuesta (ejercicio 2).** Con las variables en sus unidades originales, el número de condición de $X^\\top W X$ es de ~52 000 en la primera iteración y se estabiliza en ~33 700 al converger: cambia moderadamente porque los pesos $W = p(1-p)$ se ajustan, pero el orden de magnitud lo define la **escala** de las variables (la edad en decenas, EXT2 en décimas, la RCI cerca de 0,3). Con variables estandarizadas cae a entre 1 y 4. Las log-verosimilitudes por iteración son idénticas en ambos casos. Newton-Raphson converge igual en ambos casos (resuelve el sistema exactamente), pero un número de condición alto indica que el sistema lineal es sensible a errores de redondeo y que los coeficientes están mal determinados en alguna dirección; es la misma idea de **multicolinealidad** de la sesión 2.

### Ejercicio 3. Descenso de gradiente sin estandarizar
"""),
("code", """
def gd_crudo(X, y, lr, iters):
    b = np.zeros(X.shape[1]); gap = []
    for _ in range(iters):
        eta = X @ b; b += lr * X.T @ (y - expit(eta)) / len(y)
        eta = X @ b; gap.append(ref.llf - np.sum(y * eta - np.logaddexp(0, eta)))
    return np.array(gap), b
res = []
for lr_ in [0.5, 0.05, 0.005]:
    gap, b_ = gd_crudo(Xm, y, lr_, 5000)
    ok = np.where(gap < 1e-3)[0]
    res.append({"tasa de aprendizaje": lr_, "brecha final ℓ(β̂) − ℓ(β)": gap[-1], "iteraciones hasta brecha < 0,001": ok[0] + 1 if len(ok) else "no converge en 5 000",
                "β EDAD final": b_[2], "β EDAD MLE": ref.params[2]})
gap_std = ref.llf - descenso_gradiente(Xm, y, lr=0.5, iters=5000)
ok = np.where(gap_std < 1e-3)[0]
res.append({"tasa de aprendizaje": "0,5 (estandarizado)", "brecha final ℓ(β̂) − ℓ(β)": gap_std[-1], "iteraciones hasta brecha < 0,001": ok[0] + 1 if len(ok) else "no converge en 5 000", "β EDAD final": np.nan, "β EDAD MLE": ref.params[2]})
display(pd.DataFrame(res).set_index("tasa de aprendizaje"))
"""),
("md", """
**Respuesta (ejercicio 3).** Sin estandarizar, el descenso de gradiente **no converge en 5 000 iteraciones con ninguna tasa**: con 0,5 diverge (brecha de ~787 000 en log-verosimilitud, coeficiente de edad +0,41 contra −0,023 del MLE); con 0,05 la brecha final es ~3 900 y con 0,005 sigue en ~125. Los pasos grandes desbordan la dirección de la edad (escala mucho mayor) y los pequeños casi no mueven a las demás. Con las variables estandarizadas, la tasa 0,5 alcanza una brecha < 0,001 en **401 iteraciones**, contra 7 de Newton-Raphson. Es el problema del mal condicionamiento del ejercicio 2: la superficie de la log-verosimilitud es un "valle" muy alargado. Newton-Raphson no tiene este problema porque usa la curvatura (el Hessiano) para escalar cada dirección.

### Ejercicio 4. Separación con n = 400
En el ejemplo original, los incumplimientos **solo** aparecen con historial negativo por construcción: la separación es estructural. Comparamos además un caso más realista, donde los clientes sin historial negativo incumplen con 3 % de probabilidad.
"""),
("code", """
def caso(n, p0, seed=3):
    rng = np.random.default_rng(seed); h_ = rng.integers(0, 2, n)
    y_ = np.where(h_ == 1, (rng.random(n) < 0.45).astype(int), (rng.random(n) < p0).astype(int))
    X_ = np.column_stack([np.ones(n), h_])
    malos_sin = int(y_[h_ == 0].sum())
    try:
        r_ = sm.Logit(y_, X_).fit(disp=0, maxiter=200); b_mle, se_mle = r_.params[1], r_.bse[1]
    except Exception:
        b_mle, se_mle = np.inf, np.inf
    bf_, sef_ = firth_logit(X_, y_)
    tasa1 = y_[h_ == 1].mean(); tasa0 = y_[h_ == 0].mean()
    or_emp = (tasa1 / (1 - tasa1)) / (tasa0 / (1 - tasa0)) if tasa0 > 0 else np.inf
    return {"n": n, "p(malo | sin historial)": p0, "malos sin historial": malos_sin, "β MLE": b_mle, "SE MLE": se_mle, "β Firth": bf_[1], "SE Firth": sef_[1],
            "OR Firth": np.exp(bf_[1]), "OR empírico": or_emp}
import warnings; warnings.simplefilter("ignore")
filas = [caso(n_, 0.0) for n_ in [40, 400, 4000]] + [caso(n_, 0.03) for n_ in [40, 400, 4000]]
pd.DataFrame(filas).style.format({"β MLE": "{:.2f}", "SE MLE": "{:.1f}", "β Firth": "{:.3f}", "SE Firth": "{:.3f}", "OR Firth": "{:,.1f}", "OR empírico": "{:,.1f}"}).hide(axis="index")
"""),
("md", """
**Respuesta (ejercicio 4).**
- **Separación estructural (p = 0):** aumentar n a 400 (o 4 000) **no resuelve** la separación: sigue sin haber malos sin historial negativo, el MLE sigue divergiendo (coeficiente y error estándar enormes). Firth da siempre un valor finito, pero su odds ratio **crece con n**: la corrección de Firth equivale a agregar media observación a cada celda, y con más datos esa media observación pesa menos. La diferencia MLE − Firth no se cierra porque el MLE es infinito.
- **Separación estructural, números:** con n = 40, 400 y 4 000, el β del MLE queda en ~26 con un error estándar de decenas de miles (no converge); el odds ratio de Firth pasa de 26 a 317 y a 3 342.
- **Separación muestral (p = 3 %):** con n = 40 no se observa ningún malo sin historial (separación por azar) y el MLE falla igual. Con n = 400 aparecen 2 malos: el MLE converge (β 4,36) y Firth da 4,14 (OR 63 vs. 78 empírico), todavía con diferencia. Con n = 4 000 (63 malos) son prácticamente iguales (β 3,25 vs. 3,24; OR 25,5 vs. 25,7). Firth importa cuando hay pocos eventos; con muestras grandes su sesgo hacia cero desaparece.
- Lección de negocio: si un segmento "nunca incumple" en la muestra, hay que preguntarse si es estructural (una regla de política lo garantiza) o si es falta de datos; en el segundo caso, Firth (o un prior) da una estimación prudente y finita.
"""),
]
