const L = require("./lib2");
const OUT = process.argv[2];
const IMG = "/home/claude/curso/img/m5s2/";
const B = (t, c) => ({ text: t, options: { bold: true, color: c || L.HEX.navy } });
const G = L.HEX.green, R = L.HEX.crimson;

(async () => {
  const D = L.newDeck({ title: "M5 S2 - CatBoost: árboles simétricos, hiperparámetros, benchmarks e innovaciones", footer: "DataBank Academy · Módulo 5 · Sesión 2 · CatBoost: árboles simétricos, hiperparámetros, benchmarks e innovaciones" });
  D.sec("Apertura");
  L.sTitle(D, { kicker: "MÓDULO 5 · SESIÓN 2 DE 2", title: "CatBoost: árboles simétricos, hiperparámetros, benchmarks e innovaciones",
    subtitle: "De la estructura del árbol a la optimización, la PD y las nuevas variables de entrada", meta: "Programa Ejecutivo en Gestión Integral del Riesgo de Crédito Minorista · DataBank Academy · 2027",
    notes: "Notebook ejecutado con CatBoost 1.2.10, XGBoost 3.4.1 y LightGBM 4.7. Fuentes: Prokhorenkova et al. (2018), Dorogush, Ershov y Gulin (2018), documentación en catboost.ai, notas de versión en GitHub y benchmarks independientes." });
  L.sAgenda(D, { items: [
    { t: "Árboles simétricos (oblivious)", d: "Qué son, cómo se eligen, vs. CART, XGBoost y LightGBM; regularización y velocidad", min: 25 },
    { t: "Hiperparámetros, objetivos y métricas", d: "Qué controla cada uno, cuándo moverlo y cuánto se gana optimizando", min: 30 },
    { t: "CatBoost para PD", d: "Monotonicidad, calibración, SHAP, razones de rechazo, negocio y estabilidad", min: 20 },
    { t: "Benchmarks y réplicas", d: "Literatura y réplica en German Credit, Taiwán y la cartera", min: 15 },
    { t: "Innovaciones y caso de uso", d: "Embeddings, texto, grafos, MultiQuantile para capacidad de pago, Polars", min: 20 },
    { t: "Ejercicios", d: "Lossguide, embeddings, texto, grafos, cuantiles, optimización por AUC", min: 10, lab: true },
  ] });
  L.sCards(D, { title: "Al terminar la sesión podrás", cols: 3, cards: [
    { h: "Explicar el árbol simétrico", t: "Cómo se construye, en qué se diferencia de CART, XGBoost y LightGBM, y por qué regulariza y predice más rápido." },
    { h: "Configurar y optimizar CatBoost", t: "Elegir hiperparámetros, función objetivo y métrica con criterio, y medir cuánto aporta optimizarlos." },
    { h: "Llevarlo a un modelo de PD", t: "Monotonicidad, calibración, explicaciones, estabilidad y comparación justa con otros modelos." },
  ] });

  // ======================= 1. ARBOLES SIMETRICOS =======================
  D.sec("Árboles simétricos");
  L.sSection(D, { num: 1, title: "Árboles simétricos (oblivious trees)", sub: "La misma pregunta en todo el nivel" });
  L.sFormula(D, { title: "Qué es un árbol simétrico", formula: "hoja(x) = Σ_{l=0}^{d−1} 2ˡ · 1{ x_{jₗ} > bₗ }", tex: "\\text{hoja}(x) = \\sum_{l=0}^{d-1} 2^{l}\\cdot \\mathbf{1}\\{x_{j_l} > b_l\\}", fsize: 32,
    where: [["d", "Profundidad: d condiciones y 2ᵈ hojas"], ["jₗ, bₗ", "Variable y umbral del nivel l, iguales en todas las ramas"], ["Hoja", "Un número binario de d bits: el árbol es una tabla de decisión"], ["Paper", "Prokhorenkova et al. (2018), sección 5"]],
    example: { h: "Cita del paper original", t: ["\"CatBoost uses oblivious decision trees, where the same splitting criterion is used across an entire level of the tree.\"", "\"Such trees are balanced, less prone to overfitting, and allow speeding up prediction significantly at testing time.\""] },
    notes: "El paper cita para los árboles oblivious a Ferov y Modrý (2016), 'Enhancing LambdaMART using oblivious trees', y a Gulin, Kuralenok y Pavlov (2011), YetiRank. Dorogush, Ershov y Gulin (2018), sección 4: 'Such trees are balanced and less prone to overfitting'." });
  L.sTable(D, { title: "CART, XGBoost, LightGBM y CatBoost: cuatro formas de crecer un árbol", colW: [2.6, 2.3, 2.4, 2.4, 2.43], rowH: 0.68, fsize: 13,
    header: ["", "CART (Breiman, 1984)", "XGBoost (depthwise)", "LightGBM (leaf-wise)", "CatBoost (simétrico)"],
    rows: [[B("Pregunta en cada nodo"), "La mejor del nodo", "La mejor del nodo", "La mejor del nodo", B("La misma en todo el nivel", G)],
      [B("Cómo crece"), "Nodo a nodo, luego poda", "Nivel a nivel hasta max_depth", "La hoja de mayor ganancia, hasta num_leaves", "Nivel a nivel: d preguntas"],
      [B("Forma"), "Asimétrica", "Asimétrica, profundidad acotada", "Muy asimétrica, ramas profundas", B("Perfectamente balanceada", G)],
      [B("Condiciones por árbol"), "Hasta 2ᵈ − 1", "Hasta 2ᵈ − 1", "num_leaves − 1", B("d", G)],
      [B("Riesgo de sobreajuste"), B("Alto", R), "Medio", B("Alto con pocos datos", R), B("Bajo", G)],
      [B("Predicción"), "Recorrer ramas", "Recorrer ramas", "Recorrer ramas", B("d comparaciones vectorizadas", G)]],
    notes: "LightGBM: Ke et al. (NeurIPS 2017). XGBoost también ofrece grow_policy='lossguide'; CatBoost ofrece Depthwise y Lossguide como alternativas." });
  L.sImage(D, { title: "Las tres políticas de crecimiento, en un dibujo", img: IMG + "diag_politicas.png",
    points: ["Con la misma profundidad, XGBoost usa hasta 7 preguntas distintas; CatBoost, 3", "LightGBM crece donde más gana: ramas profundas que pueden aislar a pocos clientes", "El árbol simétrico no puede especializarse en un rincón de los datos: regularización estructural"] });
  L.sImage(D, { title: "El árbol simétrico es una tabla de decisión", img: IMG + "diag_tabla_decision.png",
    points: ["El primer árbol del modelo del notebook: 3 condiciones y 8 hojas", "La hoja del cliente es un número binario: 3 comparaciones y una lectura de memoria", "Hojas 2 y 3 vacías (RCI > 1,37 pero ≤ 0,65): el precio de usar dos veces la misma variable"] });
  L.sCode(D, { title: "Leer un árbol de CatBoost y reproducir su predicción", left: { h: "Exportar el modelo a JSON", size: 12, code:
`m3 = CatBoostClassifier(iterations=50, depth=3)
m3.fit(tr[["EXT_SOURCE_2", "EDAD", "RCI"]], y)
m3.save_model("arbol.json", format="json")
J = json.load(open("arbol.json"))
t0 = J["oblivious_trees"][0]
t0["splits"]        # d condiciones (variable, borde)
t0["leaf_values"]   # 2^d valores
t0["leaf_weights"]  # casos por hoja` },
    right: { h: "Índice binario = predicción de CatBoost", size: 12, code:
`idx = np.zeros(len(X), int)
for l, s in enumerate(t0["splits"]):
    j, b = s["float_feature_index"], s["border"]
    idx += (X[:, j] > b).astype(int) << l
propio = np.array(t0["leaf_values"])[idx]
cb = m3.predict(X, prediction_type="RawFormulaVal",
                ntree_end=1) - sesgo
np.allclose(propio, cb)   # True` },
    note: "el notebook verifica que el índice binario reproduce exactamente la predicción del primer árbol." });
  L.sFormula(D, { title: "Cómo se elige la pregunta de un nivel", formula: "T = argmin_{T_c} Σᵢ ( Δ_{T_c}(xᵢ) − gᵢ )²", tex: "T = \\operatorname*{arg\\,min}_{T_c} \\sum_i \\big(\\Delta_{T_c}(x_i) - g_i\\big)^2", fsize: 30,
    where: [["T_c", "Árbol candidato: el actual más una nueva condición (variable, umbral) en todo el nivel"], ["Δ(xᵢ)", "Valor de la hoja del cliente i en el candidato"], ["gᵢ", "Gradiente del cliente i"], ["En la librería", "score_function = Cosine (por defecto) o L2 (la fórmula de arriba)"]],
    example: { h: "Diferencia con XGBoost y LightGBM", t: ["Ellos maximizan la ganancia de cada nodo por separado: G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ)", "CatBoost suma el ajuste de todas las hojas del nivel", "Una condición buena para todo el nivel le gana a una muy buena para un solo nodo"] },
    notes: "Prokhorenkova et al. (2018), algoritmo 2 (BuildTree): se elige el candidato con menor loss(T_c), definido como la distancia L2 entre los valores de las hojas y los gradientes." });
  L.sCode(D, { title: "Las tres políticas desde cero (notebook 1.2)", left: { h: "Depthwise y Lossguide", size: 11.5, code:
`def depthwise(prof=3):      # XGBoost / CART
    for _ in range(prof):
        for idx in hojas:   # cada nodo, su pregunta
            _, j, b = mejor_en(idx)
            ...
def lossguide(n_hojas=8):   # LightGBM
    while len(hojas) < n_hojas:
        cand = [mejor_en(i) for i in hojas]
        k = argmax(ganancias)  # la hoja que más gana
        ...` },
    right: { h: "Simétrico (CatBoost)", size: 11.5, code:
`def simetrico(prof=3):
    for _ in range(prof):
        for j, b in candidatos:
            # ganancia SUMADA en todas las hojas
            v = sum(gan(G, n, GL, nL)
                    for idx in hojas)
        _, j, b = mejor   # una sola pregunta
        hojas = [mitad for idx in hojas
                 for mitad in partir(idx, j, b)]` },
    note: "mismo gradiente (y − ȳ), mismas dos variables (EXT_SOURCE_2 y EDAD), 31 umbrales candidatos por variable y 8 hojas." });
  L.sImage(D, { title: "Mismo gradiente, tres particiones del plano", img: IMG + "c06_0.png",
    points: ["Depthwise (XGBoost, CART) y Lossguide (LightGBM): 7 condiciones distintas; con 8 hojas, aquí coinciden", "Simétrico: 3 condiciones que atraviesan todo el plano; 4 celdas con menos de 1 % de los clientes", "Como árbol individual es menos flexible: AUC 2025 de 0,692 frente a 0,711", "El árbol simétrico es una cuadrícula: sus cortes atraviesan todo el plano"] });
  L.sImage(D, { title: "Profundidad y sobreajuste según la política", img: IMG + "c08_1.png",
    points: ["El árbol simétrico logra el mejor AUC 2025 con profundidad 2 a 8 (0,795 con 2-4)", "Depthwise es el que más se degrada: 0,779 con profundidad 10", "La brecha crece con la profundidad en las tres políticas: el simétrico no memoriza menos, pero lo que aprende generaliza mejor", "Con árboles simétricos se puede dejar depth = 6 sin mucho riesgo"] });
  L.sTable(D, { title: "Profundidad y política: los números", colW: [1.33, 1.8, 1.8, 1.8, 1.8, 1.8, 1.8], rowH: 0.5, fsize: 13,
    header: ["Profundidad", "AUC 2025 Simétrico", "AUC 2025 Depthwise", "AUC 2025 Lossguide", "Brecha Simétrico", "Brecha Depthwise", "Brecha Lossguide"],
    rows: [["2", "0,795", "0,793", "0,793", "0,064", "0,053", "0,055"], ["4", B("0,796", L.HEX.green), "0,793", "0,789", "0,071", "0,063", "0,065"], ["6", B("0,793", L.HEX.green), "0,790", "0,788", "0,085", "0,082", "0,075"], ["8", B("0,790", L.HEX.green), "0,787", "0,786", "0,117", "0,110", "0,092"], ["10", "0,786", B("0,779", L.HEX.crimson), "0,787", "0,109", B("0,136", L.HEX.crimson), "0,110"]],
    note: "Brecha = AUC entrenamiento − AUC 2025. CatBoost con las 31 variables, η = 0,1 y early stopping en 2024; Lossguide con max_leaves = mín(2ᵈ, 64)." });
  L.sStats(D, { title: "Velocidad de predicción: el beneficio práctico", stats: [{ v: "0,075 s", l: "CatBoost simétrico: 298 160 solicitudes, 500 árboles", color: L.HEX.green }, { v: "13×", l: "Más lento: el mismo CatBoost con Depthwise", color: L.HEX.gold }, { v: "18×", l: "Más lento: XGBoost (profundidad 6)", color: L.HEX.crimson }, { v: "59×", l: "Más lento: LightGBM (63 hojas)", color: L.HEX.crimson }],
    points: ["0,25 µs por solicitud con el árbol simétrico: la velocidad viene de la forma del árbol, no de la librería", "Dorogush, Ershov y Gulin (2018): scorer ~25 veces más rápido que XGBoost y ~60 veces más rápido que LightGBM", "Importa en originación digital, en el recálculo masivo para provisiones (Módulo 9) y en estrés"] });
  L.sTable(D, { title: "Fortalezas y costos del árbol simétrico", colW: [3.0, 5.0, 4.13], rowH: 0.75, fsize: 13,
    header: ["Fortaleza", "Por qué", "Costo"],
    rows: [[B("Regularización estructural", G), "Solo d condiciones: no puede aislar un grupo pequeño en una rama", "Cada árbol es menos flexible: se necesitan más árboles"],
      [B("Robustez a hiperparámetros", G), "La profundidad casi no cambia el resultado", "—"],
      [B("Predicción muy rápida", G), "Índice binario de d bits, vectorizable en CPU y GPU", "—"],
      [B("Interpretabilidad por árbol", G), "Cada árbol es una tabla de decisión de d preguntas", "Hojas vacías si dos niveles usan la misma variable"],
      [B("Buen ajuste con categóricas", G), "Las combinaciones de CTR se construyen nivel a nivel", "Interacciones muy localizadas requieren más niveles"]] });
  L.sCode(D, { title: "Elegir la política de crecimiento en la librería", left: { h: "Por defecto: simétrico", size: 12.5, code:
`CatBoostClassifier(
    grow_policy="SymmetricTree",  # por defecto
    depth=6,                      # 2^6 = 64 hojas
    score_function="Cosine")      # criterio por nivel` },
    right: { h: "Alternativas", size: 12.5, code:
`# como XGBoost: nivel a nivel, nodo a nodo
CatBoostClassifier(grow_policy="Depthwise",
                   depth=6, min_data_in_leaf=50)

# como LightGBM: hoja a hoja
CatBoostClassifier(grow_policy="Lossguide",
                   max_leaves=31, min_data_in_leaf=50)` },
    note: "con Depthwise y Lossguide se pierde la predicción por índice binario y conviene regularizar el tamaño de las hojas (min_data_in_leaf)." });

  // ======================= 2. HIPERPARAMETROS =======================
  D.sec("Hiperparámetros");
  L.sSection(D, { num: 2, title: "Hiperparámetros, funciones objetivo y métricas", sub: "Qué controla cada uno, cuándo moverlo y cuánto se gana optimizando" });
  L.sTable(D, { title: "Mapa de hiperparámetros (1/2): boosting, árbol y regularización", colW: [1.5, 2.3, 3.9, 1.4, 3.03], rowH: 0.56, fsize: 12,
    header: ["Grupo", "Hiperparámetro", "Qué controla", "Por defecto", "Cuándo moverlo"],
    rows: [["Boosting", B("iterations"), "Número máximo de árboles", "1000", "Siempre con early stopping (od_type, od_wait)"],
      ["Boosting", B("learning_rate"), "Tamaño de cada paso", "automático", "0,03-0,1 y early stopping"],
      ["Boosting", B("boosting_type"), "Plain u Ordered (sesión 1)", "Plain", "Ordered en muestras chicas"],
      ["Árbol", B("depth"), "Profundidad: 2ᵈ hojas", "6", "4-8; rara vez más de 10"],
      ["Árbol", B("grow_policy"), "SymmetricTree, Depthwise, Lossguide", "SymmetricTree", "Interacciones localizadas, datos grandes"],
      ["Regularización", B("l2_leaf_reg"), "Penalización L2 de las hojas (λ)", "3", "Datos ruidosos, segmentos chicos"],
      ["Regularización", B("random_strength"), "Ruido en el puntaje de las particiones", "1", "Más diversidad entre árboles"],
      ["Regularización", B("model_size_reg"), "Penaliza combinaciones de CTR grandes", "0,5", "Modelos muy grandes"]] });
  L.sTable(D, { title: "Mapa de hiperparámetros (2/2): muestreo, categóricas, hojas y desbalance", colW: [1.5, 2.5, 3.7, 1.4, 3.03], rowH: 0.52, fsize: 12,
    header: ["Grupo", "Hiperparámetro", "Qué controla", "Por defecto", "Cuándo moverlo"],
    rows: [["Muestreo", B("bootstrap_type"), "MVS (por gradiente), Bayesian, Bernoulli, No", "MVS", "Diversidad y velocidad"],
      ["Muestreo", B("subsample · bagging_temperature"), "Fracción de filas; pesos bayesianos (−log U)ᵗ", "0,8 · 1", "Regularización por muestreo"],
      ["Muestreo", B("rsm"), "Fracción de variables por partición (CPU)", "1", "Muchas variables correlacionadas"],
      ["Cuantización", B("border_count"), "Umbrales candidatos por variable numérica", "254", "Menos = más rápido"],
      ["Categóricas", B("one_hot_max_size"), "Hasta cuántos niveles usa one-hot", "2", "Pocos niveles"],
      ["Categóricas", B("max_ctr_complexity"), "Categóricas por combinación", "4", "1 desactiva combinaciones"],
      ["Hojas", B("leaf_estimation_*"), "Paso de Newton o gradiente; pasos por hoja", "Newton; 10 pasos", "Rara vez"],
      ["Desbalance", B("auto_class_weights"), "Pesos por clase (Balanced, SqrtBalanced)", "ninguno", B("No si se necesita PD calibrada", R)],
      ["Gobierno", B("monotone_constraints · nan_mode"), "Forma de la relación; faltantes", "— · Min", "Modelos regulatorios"]],
    notes: "Los valores por defecto se leyeron del propio modelo con get_all_params() en estos datos (CatBoost 1.2.10)." });
  L.sTable(D, { title: "Funciones objetivo: qué se optimiza", colW: [2.4, 5.6, 4.13], rowH: 0.7, fsize: 13,
    header: ["Tipo", "loss_function", "Caso en riesgo de crédito"],
    rows: [[B("Binaria"), B("Logloss (por defecto)") , "PD: la verosimilitud Bernoulli (Módulo 2)"], ["Binaria", "CrossEntropy, Focal", "Target entre 0 y 1; eventos muy raros (fraude)"],
      [B("Multiclase"), "MultiClass, MultiClassOneVsAll", "Estados de mora: al día, 30, 60, 90+"], [B("Regresión"), "RMSE, MAE, Huber, Quantile, MultiQuantile, Expectile, RMSEWithUncertainty, Tweedie", "LGD, EAD, ingresos (sección 5.4)"],
      [B("Supervivencia"), "Cox, SurvivalAft", "Tiempo hasta el incumplimiento: PD de vida (NIIF 9)"], [B("Ranking"), "YetiRank, PairLogit, QueryRMSE", "Priorizar cobranza u ofertas"]] });
  L.sTable(D, { title: "Métricas: para qué sirve cada una", colW: [2.6, 4.4, 2.0, 3.13], rowH: 0.52, fsize: 13,
    header: ["Métrica", "Qué mide", "Valor 2025", "Uso en PD"],
    rows: [[B("Logloss"), "Probabilidad: calibración y orden", "0,1910", "Objetivo y early stopping"], [B("BrierScore"), "Probabilidad: error cuadrático", "0,0500", "Reporte de calibración"], [B("AUC · NormalizedGini"), "Orden", "0,7956 · 0,5912", "Discriminación"], [B("PRAUC"), "Orden con foco en los malos", "0,2584", "Eventos raros"], ["F1 · Precision · Recall", "Clasificación con umbral 0,5", "0,148 · 0,583 · 0,085", B("Poco útiles en PD", L.HEX.crimson)], ["MCC · BalancedAccuracy", "Clasificación con umbral 0,5", "0,207 · 0,541", B("Poco útiles en PD", L.HEX.crimson)]],
    note: "Las métricas de clasificación usan un umbral de 0,5, que no tiene sentido con una PD de 6 %: el corte se fija con la economía del negocio (PD de equilibrio 12,1 %)." });
  L.sCode(D, { title: "Objetivo, métricas y early stopping en código", left: { h: "Clasificación (PD)", size: 12, code:
`m = CatBoostClassifier(
    loss_function="Logloss",          # objetivo: PD
    eval_metric="Logloss",            # early stopping
    custom_metric=["AUC", "PRAUC",    # solo para reportar
                   "BrierScore"],
    iterations=3000, learning_rate=0.08,
    od_type="Iter", od_wait=100)  # paciencia
m.fit(tr_pool, eval_set=va_pool, use_best_model=True)
m.get_evals_result()["validation"]   # curvas por iteración` },
    right: { h: "Otras tareas de riesgo", size: 12, code:
`# LGD / EAD / ingreso: cuantiles en un solo modelo
CatBoostRegressor(
    loss_function="MultiQuantile:alpha=0.1,0.5,0.9")
# Estados de mora
CatBoostClassifier(loss_function="MultiClass")
# Tiempo hasta el incumplimiento (NIIF 9)
CatBoostRegressor(loss_function="Cox")
# Fraude (eventos muy raros)
CatBoostClassifier(
    loss_function="Focal:focal_alpha=0.25;focal_gamma=2")` },
    note: "el objetivo se optimiza; eval_metric decide cuándo parar; custom_metric solo se reporta." });
  L.sImage(D, { title: "Tasa de aprendizaje y número de árboles", img: IMG + "c15_3.png",
    points: ["η = 0,02: 1 120 árboles, log-loss 0,2226 y AUC 0,795 (57 s)", "η = 0,08 (base): 284 árboles, 0,2237 y 0,796 (16 s)", "η = 0,3: 49 árboles, 0,2240 y 0,790: paso grande, mínimo peor", "Automática: CatBoost eligió η = 0,046; 443 árboles, 0,2230 y 0,796", "Regla: η de 0,03 a 0,1 y early stopping para el número de árboles"] });
  L.sFormula(D, { title: "Qué hacen los reguladores de CatBoost", formula: "wₕₒⱼₐ = − Σ gᵢ / ( Σ hᵢ + λ )     ·     wᵢ = (−log Uᵢ)ᵗ", tex: "w_{\\text{hoja}} = -\\frac{\\sum_i g_i}{\\sum_i h_i + \\lambda} \\qquad\\qquad w_i = \\left(-\\log U_i\\right)^{t}", fsize: 26,
    where: [["λ = l2_leaf_reg", "Encoge el valor de las hojas con poca evidencia (como en XGBoost)"], ["random_strength", "Ruido que se suma al puntaje de cada candidato: árboles más diversos"], ["t = bagging_temperature", "Bayesian: t = 0 sin remuestreo; t = 1 pesos exponenciales; t alto, más aleatorio"], ["MVS", "Muestrea más a los clientes con gradientes grandes (por defecto en CPU)"]],
    example: { h: "Intuición", t: ["λ y la simetría controlan cuánto se cree a cada hoja", "random_strength y el muestreo controlan cuán parecidos son los árboles entre sí", "Los dos tipos de freno reducen la varianza; demasiado freno, sesgo"] } });
  L.sImage(D, { title: "Cada hiperparámetro, uno a la vez", img: IMG + "c17_4.png",
    points: ["Casi todo cabe en ±0,2 puntos de AUC: CatBoost es robusto", "Mejoran un poco: profundidad 4, l2 = 30-100, random_strength = 5", "Empeoran: temperatura bayesiana 5 (−0,9), árboles no simétricos (−0,5 a −0,7), max_ctr_complexity = 1 y one-hot de 255 niveles (−0,4 a −0,5)", "auto_class_weights = Balanced: −0,5 puntos y PD media de 36 % (la log-loss se dispara)"] });
  L.sTable(D, { title: "Los resultados de la grilla (selección)", colW: [4.0, 1.4, 2.2, 1.9, 2.1], rowH: 0.44, fsize: 13, w: 11.6,
    header: ["Configuración", "Árboles", "Log-loss valid. 2024", "AUC 2025", "PD media 2025"],
    rows: [[B("base (prof. 6, l2 = 3)"), "284", "0,2237", "0,7956", "8,20 %"], ["profundidad 4", "485", "0,2225", B("0,7965", L.HEX.green), "8,27 %"], ["l2_leaf_reg = 30", "334", B("0,2221", L.HEX.green), "0,7960", "8,21 %"], ["l2_leaf_reg = 100", "481", "0,2226", B("0,7965", L.HEX.green), "8,19 %"], ["random_strength = 5", "377", "0,2234", "0,7964", "8,27 %"], ["Bayesian, temperatura 5", "460", "0,2254", B("0,7869", L.HEX.crimson), "8,13 %"], ["rsm = 0,5", "245", "0,2225", "0,7947", "8,21 %"], ["max_ctr_complexity = 1", "178", "0,2242", B("0,7909", L.HEX.crimson), "8,11 %"], ["grow_policy = Lossguide", "143", "0,2247", B("0,7890", L.HEX.crimson), "8,06 %"], ["auto_class_weights = Balanced", "175", B("0,5501", L.HEX.crimson), "0,7909", B("35,51 %", L.HEX.crimson)]],
    note: "Base: profundidad 6, l2 = 3, η = 0,08, early stopping en 2024. Tasa observada 2025: 5,86 %." });
  L.sImage(D, { title: "Función objetivo y métrica de early stopping", img: IMG + "c19_5.png",
    points: ["Focal: AUC 0,797 pero PD media de 19 % frente a 5,9 % observado; log-loss 0,276", "SqrtBalanced: AUC 0,795 y PD media de 19 %", "Early stopping por AUC: el mismo modelo que por log-loss (286 vs. 284 árboles)", "Para PD: Logloss como objetivo y log-loss para detenerse"] });
  L.sStats(D, { title: "Pesos por clase y Focal: lo que le pasa a la PD", stats: [
    { v: "8,2 %", l: "PD media con Logloss (tasa observada 2025: 5,9 %)", color: L.HEX.green },
    { v: "18,8 %", l: "PD media con auto_class_weights = SqrtBalanced", color: L.HEX.gold },
    { v: "19,2 %", l: "PD media con Focal loss (α = 0,25; γ = 2)", color: L.HEX.crimson },
    { v: "35,5 %", l: "PD media con auto_class_weights = Balanced", color: L.HEX.crimson },
  ], points: ["El orden casi no cambia (AUC 0,791-0,797), pero la escala de la \"PD\" sí", "Pesos por clase y Focal sirven para clasificar o para eventos muy raros, no para estimar una PD", "Si se usan, la PD debe recalibrarse (Platt o isotónica) antes de provisionar o tarifar"] });
  L.sTable(D, { title: "Cómo ajustar CatBoost: una estrategia por etapas", colW: [1.2, 3.4, 3.6, 3.93], rowH: 0.66, fsize: 13,
    header: ["Paso", "Qué ajustar", "Rango razonable", "Por qué en este orden"],
    rows: [[B("1"), "learning_rate + early stopping", "η 0,05-0,1; od_wait 100", "Fija el presupuesto de árboles para todo lo demás"],
      [B("2"), "depth (y grow_policy)", "4-8; SymmetricTree", "Es el parámetro de estructura con más efecto"],
      [B("3"), "l2_leaf_reg, random_strength", "1-100 (log); 0-5", "Frenos: reducen la varianza"],
      [B("4"), "Muestreo: bootstrap_type, bagging_temperature, subsample, rsm", "Bayesian 0-1; MVS 0,6-1; rsm 0,5-1", "Diversidad entre árboles"],
      [B("5"), "Categóricas: one_hot_max_size, max_ctr_complexity", "2-10; 2-4", "Solo si hay muchas categóricas"],
      [B("6"), "Bajar η y reentrenar con más árboles", "η 0,02-0,03", "Ganancia final pequeña pero casi segura"]],
    note: "En el Módulo 6, Optuna explorará estos rangos de forma conjunta (no uno a uno) con optimización bayesiana." });
  L.sImage(D, { title: "¿Vale la pena optimizar? Búsqueda aleatoria de 20 configuraciones", img: IMG + "c23_6.png",
    points: ["20 configuraciones al azar de 8 hiperparámetros, evaluadas por log-loss de validación 2024", "La mejor: profundidad 4, η = 0,028, l2 = 2,7, 1 234 árboles", "Las 5 mejores usan árboles poco profundos o mucha regularización", "La peor pierde más de 1 punto de AUC: optimizar evita malas configuraciones"] });
  L.sTable(D, { title: "El beneficio de optimizar, en números", colW: [4.2, 2.4, 1.8, 1.9, 1.5], rowH: 0.6, fsize: 14, w: 11.8,
    header: ["Modelo", "Log-loss valid. 2024", "AUC 2025", "Log-loss 2025", "Árboles"],
    rows: [["Valores por defecto de CatBoost", "0,2230", "0,7964", "0,1907", "443"], ["Configuración base de la sesión", "0,2237", "0,7956", "0,1910", "284"], [B("Mejor de la búsqueda aleatoria", L.HEX.green), B("0,2221", L.HEX.green), B("0,7983", L.HEX.green), B("0,1901", L.HEX.green), "1 234"], [B("Peor de la búsqueda aleatoria", L.HEX.crimson), "0,2256", B("0,7845", L.HEX.crimson), "0,1935", "105"]],
    note: "La prueba 2025 no se usó para elegir. Ganancia frente a los valores por defecto: +0,2 puntos de AUC; frente a la peor configuración: +1,4 puntos. 20 configuraciones en 9,6 minutos." });
  L.sCode(D, { title: "La búsqueda aleatoria en código (y su versión con Optuna)", left: { h: "Búsqueda aleatoria (notebook 2.7)", size: 10.5, code:
`rs = np.random.default_rng(2027)
for k in range(20):
    cfg = {"depth": rs.integers(4, 11),
           "learning_rate": exp(rs.uniform(log(.02), log(.2))),
           "l2_leaf_reg": exp(rs.uniform(0, log(100))),
           "random_strength": rs.uniform(0, 5),
           "bootstrap_type": "Bayesian",
           "bagging_temperature": rs.uniform(0, 3), ...}
    m = CatBoostClassifier(**BASE, **cfg).fit(...)
    ll = m.get_best_score()["validation"]["Logloss"]` },
    right: { h: "Avance del Módulo 6: Optuna", size: 10.5, code:
`import optuna
def objetivo(trial):
    cfg = {"depth": trial.suggest_int("depth", 4, 10),
           "learning_rate": trial.suggest_float(
               "learning_rate", .02, .2, log=True),
           "l2_leaf_reg": trial.suggest_float(
               "l2_leaf_reg", 1, 100, log=True), ...}
    m = CatBoostClassifier(**BASE, **cfg).fit(...)
    return m.get_best_score()["validation"]["Logloss"]
estudio = optuna.create_study(direction="minimize")
estudio.optimize(objetivo, n_trials=50)` },
    note: "el mismo espacio de búsqueda; Optuna (TPE) aprende de cada prueba para proponer la siguiente." });
  L.sCards(D, { title: "De la búsqueda aleatoria a Optuna (Módulo 6)", cols: 3, cards: [
    { h: "Búsqueda aleatoria (hoy)", t: ["Cada configuración se sortea sin aprender de las anteriores", "Simple y paralelizable", "Necesita muchas pruebas para encontrar zonas buenas"] },
    { h: "Optimización bayesiana", t: ["Un modelo (TPE en Optuna) aprende qué zonas del espacio son prometedoras", "Propone la siguiente configuración donde más espera ganar", "Menos entrenamientos para el mismo resultado"] },
    { h: "Qué veremos en el Módulo 6", t: ["Espacios de búsqueda para CatBoost, XGBoost y LightGBM", "Poda de pruebas malas (pruning)", "Validación temporal y criterios de negocio"] },
  ] });

  // ======================= 3. PD =======================
  D.sec("CatBoost para PD");
  L.sSection(D, { num: 3, title: "CatBoost para PD", sub: "Monotonicidad, calibración, explicaciones, negocio y estabilidad" });
  L.sImage(D, { title: "Restricciones monotónicas: un cliente", img: IMG + "c26_7.png",
    points: ["monotone_constraints: PD decreciente en EXT_SOURCE_1-3, creciente en la RCI", "Sin restricción, la PD de este cliente baja en tramos donde sube la RCI", "Costo: AUC 2025 de 0,796 a 0,791 (−0,45 puntos)", "Para originación, el comité suele preferir el modelo monotónico"] });
  L.sImage(D, { title: "Dependencia parcial: el promedio de 400 clientes", img: IMG + "c27_8.png",
    points: ["En promedio, ambos modelos coinciden en la forma de la relación", "La restricción elimina los quiebres que contradicen la intuición de riesgo", "La edad, sin restricción, conserva su forma no lineal"] });
  L.sImage(D, { title: "Calibración: 2025 fue más benigno", img: IMG + "c29_9.png",
    points: ["PD media 2S-2025: 8,34 % sin calibrar frente a 5,91 % observado", "Platt (1S-2025): 5,61 %; log-loss 0,1912 → 0,1862", "El AUC no cambia (0,805): recalibrar mueve el nivel, no el orden"] });
  L.sTable(D, { title: "SHAP exacto: contribuciones de tres clientes", colW: [3.4, 2.2, 2.2, 2.2], rowH: 0.48, fsize: 14, w: 10.0,
    header: ["Variable", "Cliente 1", "Cliente 2", "Cliente 3"],
    rows: [["EXT_SOURCE_2", "+0,270", "−0,803", "+0,090"], ["EMPLEADOR_ID", "−0,018", "−0,262", "+0,357"], ["EXT_SOURCE_3", "+0,305", "+0,305", "−0,038"], ["NAME_INCOME_TYPE", "+0,119", "+0,142", "−0,248"], ["REGION_RATING_CLIENT", "−0,023", "+0,225", "−0,162"], ["NAME_EDUCATION_TYPE", "−0,202", "−0,218", "−0,217"], ["EDAD", "−0,027", "−0,087", "−0,188"], ["ANTIG", "+0,028", "−0,169", "+0,096"]],
    side: ["Suma de SHAP + base = log-odds predicho: verificado", "EMPLEADOR_ID aparece como una contribución más", "Positivo = sube la PD; negativo = la baja"] });
  L.sImage(D, { title: "Importancia global y razones de rechazo", img: IMG + "c32_10.png",
    points: ["Global: los scores externos y EMPLEADOR_ID son los que más mueven la PD", "Cliente rechazado: razones en orden de contribución", "1) EXT_SOURCE_2 = 0,20 (+1,38) · 2) RCI = 2,05 (+0,69) · 3) EXT_SOURCE_3 = 0,09 (+0,39) · 4) EDAD = 32 (+0,21)", "Base para las cartas de rechazo; más en el Módulo 7"] });
  L.sTable(D, { title: "Comparación final fuera de tiempo 2025", colW: [5.4, 1.6, 1.5, 1.6, 1.5], rowH: 0.48, fsize: 14, w: 11.6,
    header: ["Modelo", "AUC 2025", "Gini", "Log-loss", "Segundos"],
    rows: [[B("CatBoost (categóricas en bruto)", L.HEX.green), B("0,7956"), "0,5912", "0,1910", "18"], ["CatBoost monotónico", "0,7911", "0,5822", "0,1934", "—"], [B("CatBoost solo numéricas", L.HEX.crimson), B("0,7497", L.HEX.crimson), "0,4994", "0,2034", "1"], ["XGBoost (categóricas nativas)", "0,7759", "0,5519", "0,1954", "4"], ["Scorecard WoE estándar (M4 S4)", "0,7776", "0,5552", "0,1959", "—"], ["Scorecard WoE + target statistics (M4 S4)", "0,7990", "0,5981", "0,1889", "—"], [B("XGBoost + TS K-fold, ajustado y monotónico (M4 S4)"), B("0,8011"), "0,6021", "0,1896", "—"]],
    note: "CatBoost supera por 2 puntos a XGBoost nativo y al scorecard estándar gracias a las TS ordenadas. Con TS K-fold (M4 S4), XGBoost y el scorecard llegan al mismo nivel: CatBoost lo hace por defecto y sin fuga." });
  L.sImage(D, { title: "Valor de negocio y estabilidad del score", img: IMG + "c35_11.png",
    points: ["Al 80 % de aprobación: CatBoost 2,99 % de malos y S/ 22,1 MM; monotónico 3,04 % y S/ 21,3 MM", "XGBoost nativo: 3,18 % y S/ 21,0 MM; CatBoost sin categóricas: 3,45 % y S/ 20,4 MM", "PSI del score 2024 → 2025 = 0,002: la población no cambió, cambió la tasa (el ciclo)", "Por eso se recalibra la PD sin reentrenar; monitoreo en el Módulo 12"] });

  // ======================= 4. BENCHMARKS =======================
  D.sec("Benchmarks");
  L.sSection(D, { num: 4, title: "Benchmarks independientes", sub: "Qué dice la literatura y qué pasa cuando lo replicamos" });
  L.sTable(D, { title: "Lo que dicen los benchmarks", colW: [3.2, 2.9, 6.03], rowH: 0.9, fsize: 12,
    header: ["Estudio", "Alcance", "Resultado principal"],
    rows: [[B("Prokhorenkova et al. (Yandex), NeurIPS 2018"), "9 datasets, varios con categóricas", "CatBoost gana en todos; XGBoost: +17 % de log-loss en Amazon, +11 % en Epsilon, +7,9 % en KDD Internet, +3,2 % en Kick"],
      [B("McElfresh et al., NeurIPS 2023 (TabZilla)"), "19 algoritmos, 176 datasets (tabla 1: 98)", "Rango medio: CatBoost 5,50; TabPFN 5,89; XGBoost 6,87; ResNet 7,65; RandomForest 8,26; LightGBM 8,46"],
      [B("Florek y Zagdański (2023)"), "12 datasets; con y sin tuning", "Sin tuning, XGBoost y CatBoost son los mejores en AUC; con tuning, LightGBM es el más consistente y rápido"],
      [B("Erickson et al., TabArena (NeurIPS 2025)"), "51 datasets curados, 16 modelos", "CatBoost 1.º con tuning estándar; con ensembles post-hoc: TabM, LightGBM, RealMLP, CatBoost (4.º), XGBoost (5.º)"],
      [B("Prokhorenkova et al. (2018)"), "Tiempo por árbol (Epsilon)", "CatBoost Plain 1,1 s; Ordered 1,9 s; XGBoost 3,9 s; LightGBM 1,1 s"]] });
  L.sChart(D, { title: "TabZilla: rango medio sobre 98 datasets (menor es mejor)", chart: { type: "bar", labels: ["CatBoost", "TabPFN", "XGBoost", "ResNet", "RandomForest", "LightGBM"], series: [{ name: "Rango medio", values: [5.50, 5.89, 6.87, 7.65, 8.26, 8.46] }], opts: { barDir: "bar", chartColors: [L.HEX.purple], showValue: true, dataLabelFormatCode: "0.00", catAxisOrientation: "maxMin", valAxisMinVal: 4, valAxisMaxVal: 9 } },
    points: ["McElfresh et al. (NeurIPS 2023), tabla 1", "CatBoost tiene el mejor rango medio, por delante de redes como TabPFN y ResNet", "Mensaje del paper: un ligero ajuste del GBDT importa más que elegir entre GBDT y redes"] });
  L.sTable(D, { title: "Réplica: tres datasets de crédito, valores por defecto (AUC)", colW: [3.6, 1.9, 1.9, 1.9, 2.4], rowH: 0.62, fsize: 14, w: 11.7,
    header: ["Dataset", "CatBoost", "XGBoost", "LightGBM", "Logística + one-hot"],
    rows: [["German Credit (1 000; 13 categóricas)", B("0,791", L.HEX.green), "0,770", "0,769", "0,782"], ["Taiwán (30 000; solo numéricas)", B("0,775", L.HEX.green), "0,755", "0,775", "0,715"], ["Cartera (31 var.; alta cardinalidad)", "0,794", B("0,730", L.HEX.crimson), "0,775", B("0,796", L.HEX.green)], [B("Rango medio por log-loss (1 = mejor)"), B("1,33", L.HEX.green), "3,67", "2,33", "2,67"]],
    note: "German Credit: validación cruzada 5 × 3; Taiwan: 70/30; cartera: 2022-2023 → 2025. Valores por defecto de cada librería, sin early stopping ni ajuste." });
  L.sImage(D, { title: "Réplica: AUC y log-loss por dataset", img: IMG + "c38_12.png",
    points: ["CatBoost: mejor AUC en German y Taiwán, y mejor log-loss en los tres datasets", "XGBoost por defecto es el más débil, sobre todo con alta cardinalidad (0,730)", "La logística con one-hot es fuerte donde el riesgo es casi aditivo (cartera sintética, German); en Taiwán queda atrás", "Costo de CatBoost: más tiempo de entrenamiento (1 000 árboles por defecto)"] });
  L.sCards(D, { title: "Cómo leer los benchmarks (y nuestra réplica)", cols: 3, cards: [
    { h: "Robusto por defecto", t: ["CatBoost es de los mejores con configuración por defecto", "Menos costo de ajuste y de gobierno"] },
    { h: "Brilla con categóricas", t: ["Mayor ventaja en Amazon, Kick, KDD y en nuestra cartera", "Con datos solo numéricos, las diferencias son pequeñas"] },
    { h: "No hay ganador universal", t: ["Con ajuste intensivo y ensembles, otros modelos lo alcanzan", "En la cartera: XGBoost con TS bien hecha empata con CatBoost (sesión 1)"] },
  ] });

  // ======================= 5. INNOVACIONES =======================
  D.sec("Innovaciones");
  L.sSection(D, { num: 5, title: "Innovaciones 2022-2026", sub: "Nuevos tipos de variables de entrada y un caso de uso" });
  L.sTable(D, { title: "Innovaciones de CatBoost (versiones 1.1 a 1.2.10)", colW: [2.0, 6.3, 3.83], rowH: 0.44, fsize: 12,
    header: ["Versión", "Innovación", "Uso en riesgo de crédito"],
    rows: [[B("1.1 · sep 2022"), "Regresión multiquantile; texto y embeddings para regresión y ranking", "Cuantiles de LGD o ingreso"], [B("1.1.1 · nov 2022"), "Embeddings en el aplicador C/C++; API tipo DataFrame en Spark", "Despliegue con embeddings"],
      [B("1.2 · may 2023"), "Focal loss; RMSEWithUncertainty en GPU; MultiLogloss con texto", "Eventos raros; incertidumbre"], [B("1.2.1 · ago 2023"), "Kernel gradient boosting; MultiRMSE en GPU", "Muestreo de modelos"],
      [B("1.2.3 · feb 2024"), "Python 3.12, Spark 3.5, target booleano", "—"], [B("1.2.5 · abr 2024"), "Métricas personalizadas en GPU", "—"],
      [B("1.2.6 · sep 2024", R), "Graph aggregated features; objetivos personalizados en GPU; GroupQuantile", "Redes de clientes"], [B("1.2.8 · abr 2025"), "Python 3.13 y NumPy 2", "Compatibilidad del stack"],
      [B("1.2.9 · feb 2026", R), "Entrada Polars; Python 3.14; carga zero-copy (mmap); Lossguide más rápido", "Pipelines modernos, baja latencia"], [B("1.2.10 · feb 2026"), "Spark 4.0 y 4.1; predictTransposed en JVM", "Scoring masivo distribuido"]],
    note: "Fuente: notas de versión de CatBoost (GitHub) y documentación en catboost.ai." });
  L.sCompare(D, { title: "Embeddings y texto como variables de entrada", left: { h: "embedding_features", icon: "E", items: ["Columnas cuyo valor es un vector denso (transacciones, descripción del negocio)", "Calcers por defecto: LDA y KNN, con el esquema ordenado", "En el caso (señal débil): 4.ª variable más importante, pero AUC 0,796 → 0,791. Importancia ≠ aporte fuera de muestra"] },
    right: { h: "text_features", icon: "T", items: ["Tokenizador → diccionarios de unigramas y bigramas → calcers", "Calcers: BoW, NaiveBayes, BM25", "Campo \"destino del crédito\" (simulado): AUC 0,796 → 0,797"] },
    verdict: "CatBoost integra datos no estructurados en el mismo modelo tabular; el valor depende de la señal real y de validarlo fuera de tiempo." });
  L.sFormula(D, { title: "Graph aggregated features (1.2.6, basado en TabGraphs)", formula: "mean / max / min { Fᵢ(u) : (v, u) ∈ G }   para cada variable numérica Fᵢ", tex: "\\{\\text{mean},\\ \\max,\\ \\min\\}\\ \\big\\{\\,F_i(u) : (v,u)\\in G\\,\\big\\} \\qquad \\text{para cada variable numérica } F_i", fsize: 24,
    where: [["G", "Lista de aristas [u, v] entre observaciones (índices de fila)"], ["Resultado", "3 variables nuevas por variable numérica: 51 en el caso"], ["Requisitos", "group_id con grupos contiguos; datos como arreglo NumPy; el grafo también al predecir"], ["Casos de uso", "Referidos, avales, compañeros de trabajo, transferencias, datos compartidos (fraude)"]],
    example: { h: "Red de referidos por agencia (simulada)", t: ["Sin grafo: AUC 0,794", "Red aleatoria: 0,790 (no aporta)", "Red con homofilia (h = 0,3): 0,804", "Min y mean de EXT_SOURCE_2 de los vecinos entre las 6 variables más importantes"] },
    notes: "Cuidados: construir la red solo con información previa a la decisión, evitar que las variables de los vecinos incorporen sus desenlaces futuros, y revisar equidad y protección de datos personales." });
  L.sCode(D, { title: "Caso de uso: rango de ingresos con MultiQuantile (capacidad de pago)", left: { h: "Un modelo, tres cuantiles", size: 12, code:
`VQ = [c for c in NUM if c not in
      ("AMT_INCOME_TOTAL", "RCI", "CREDITO_INGRESO")]
mq = CatBoostRegressor(
    loss_function="MultiQuantile:alpha=0.1,0.5,0.9",
    iterations=3000, learning_rate=0.08, depth=6)
mq.fit(Pool(tr[VQ + CAT], np.log(tr.AMT_INCOME_TOTAL),
            cat_features=CAT), eval_set=..., use_best_model=True)
Q = mq.predict(te[VQ + CAT])   # (n, 3): p10, p50, p90` },
    right: { h: "Uso en originación", size: 12, code:
`ing = te.AMT_INCOME_TOTAL
p10, p50, p90 = np.exp(Q).T
fuera = np.select([ing > p90, ing < p10],
                  ["encima del p90", "debajo del p10"],
                  "dentro del rango")
# 1) verificar ingresos atípicos
# 2) RCI conservadora con p10
rci_cons = te.AMT_ANNUITY / (p10 / 12)` },
    note: "el modelo no usa el ingreso declarado: estima qué ingreso es plausible para el perfil del cliente." });
  L.sImage(D, { title: "MultiQuantile: resultados del caso de uso", img: IMG + "c48_13.png",
    points: ["193 árboles; 3 cuantiles por cliente en una sola predicción", "Cobertura del intervalo 10-90 % en 2025: 79,4 % (nominal 80 %); 0 % de cuantiles cruzados", "Pérdida pinball: q10 0,065 · q50 0,148 · q90 0,066", "Por edad, la mediana estimada sigue al ingreso declarado"] });
  L.sTable(D, { title: "Ingreso declarado frente al rango estimado", colW: [2.4, 1.5, 1.5, 1.7, 1.7], rowH: 0.62, fsize: 13, w: 8.8,
    header: ["Ingreso declarado", "Clientes 2025", "Tasa de malos", "Ingreso mediano", "p50 estimado (mediana)"],
    rows: [["Dentro del rango", "11 841", "5,63 %", "45 000", "44 752"], [B("Por debajo del p10", L.HEX.crimson), "1 573", B("7,44 %", L.HEX.crimson), "23 700", "44 414"], ["Por encima del p90", "1 494", "5,96 %", "86 900", "45 318"]],
    side: ["Quienes declaran menos de lo esperado para su perfil incumplen más: 7,4 % frente a 5,6 %", "Uso: marcar para verificación y calcular una RCI conservadora con el p10", "El mismo esquema sirve para LGD y EAD (Módulo 9)"] });
  L.sCards(D, { title: "Polars y cuidados al usar las innovaciones", cols: 2, cards: [
    { h: "Entrada nativa de Polars (1.2.9)", t: ["predict_proba(polars.DataFrame) sin conversión a pandas", "Verificado en el notebook: la PD es idéntica con pandas y con Polars (diferencia 0,0)", "Encaja en pipelines modernos de datos"] },
    { h: "Cuidados en crédito", t: ["Toda variable nueva se valida fuera de tiempo: importancia ≠ aporte", "Redes y textos: solo información previa a la decisión", "Equidad, explicabilidad y protección de datos personales"] },
  ] });
  L.sQuestion(D, { q: "Tu banco puede construir una red de clientes con las transferencias entre cuentas. ¿Qué validarías antes de usarla como variable en el modelo de originación?",
    hint: "homofilia real (¿el riesgo de los contactos predice el propio?), disponibilidad al momento de la decisión, fuga temporal, explicabilidad ante el cliente rechazado, equidad y normativa de datos personales." });

  D.sec("Ejercicios y cierre");
  L.sLab(D, { notebook: "M05_S02_CatBoost_Arboles_Simetricos_Benchmarks_e_Innovaciones.ipynb", data: ["hc_application_sintetico.csv", "german_credit.csv · taiwan_default.csv", "Train 2022-23 · valid 2024 · test 2025"], steps: [
    { h: "Árboles simétricos", t: "JSON, tres políticas desde cero, profundidad y velocidad" },
    { h: "Hiperparámetros", t: "Mapa, η, grilla, objetivos, métricas y búsqueda aleatoria" },
    { h: "CatBoost para PD", t: "Monotonicidad, calibración, SHAP, negocio y PSI" },
    { h: "Benchmarks", t: "Réplica en German Credit, Taiwán y la cartera" },
    { h: "Innovaciones", t: "Embeddings, texto, grafos, MultiQuantile y Polars" },
    { h: "Ejercicios", t: "Seis ejercicios; soluciones en notebooks_solucion" },
  ] });
  L.sTakeaways(D, { items: [
    "El árbol simétrico usa la misma pregunta en todo el nivel: regulariza, es robusto a la profundidad y predice mucho más rápido.",
    "CatBoost es poco sensible a sus hiperparámetros; los que más importan son la profundidad, la regularización y el número de árboles con early stopping.",
    "Para PD: Logloss como objetivo, log-loss para el early stopping, nada de pesos por clase sin recalibrar.",
    "Optimizar ayuda sobre todo a evitar malas configuraciones; en el Módulo 6 lo haremos con optimización bayesiana (Optuna).",
    "Las innovaciones (embeddings, texto, grafos, cuantiles) amplían las fuentes de información, pero cada una debe validarse fuera de tiempo.",
  ], next: "Módulo 6 · Optimización bayesiana de hiperparámetros con Optuna." });
  await L.save(D, OUT);
})();
