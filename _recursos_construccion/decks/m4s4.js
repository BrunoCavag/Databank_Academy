const L = require("./lib2");
const OUT = process.argv[2];
const IMG = "/home/claude/curso/img/m4s4/";
const B = (t, c) => ({ text: t, options: { bold: true, color: c || L.HEX.navy } });
const R = (t) => ({ text: t, options: { bold: true, color: L.HEX.crimson } });
const G = (t) => ({ text: t, options: { bold: true, color: L.HEX.green } });
const I = (t) => ({ text: t, options: { italic: true, color: L.HEX.muted } });

(async () => {
  const D = L.newDeck({ title: "M4 S4 - XGBoost: qué es, cómo se reproduce, cómo se configura y cómo mejora la PD", footer: "DataBank Academy · Módulo 4 · Sesión 4 · XGBoost (Chen y Guestrin, 2016) y sus innovaciones 2.0 → 3.4" });
  D.sec("Apertura");
  L.sTitle(D, { kicker: "MÓDULO 4 · SESIÓN 4 DE 4", title: "XGBoost: el boosting regularizado de segundo orden y su aplicación a la PD",
    subtitle: "Chen y Guestrin (2016), \"XGBoost: A Scalable Tree Boosting System\", KDD · arXiv 1603.02754", meta: "Programa Ejecutivo en Gestión Integral del Riesgo de Crédito Minorista · DataBank Academy · 2027",
    notes: "Notebook ejecutado con XGBoost 3.4.1. Hilo: qué es XGBoost y qué agrega al gradient boosting de la sesión 3; cómo se reproduce a mano; cómo escala y qué hace cada hiperparámetro; cómo construye mejores modelos de PD; qué cambió en la librería entre 2023 y 2026." });
  L.sAgenda(D, { items: [
    { t: "¿Qué es XGBoost?", d: "Objetivo regularizado, diferencias con el boosting clásico, fortalezas, comparación y adopción", min: 25 },
    { t: "Reproducir XGBoost desde cero", d: "Ganancia, pesos, cover, faltantes y un modelo completo de 3 árboles", min: 15 },
    { t: "Escalabilidad e hiperparámetros", d: "Sketch, sparsity, hist y el efecto de cada hiperparámetro", min: 25 },
    { t: "XGBoost para mejores modelos de PD", d: "Escalera de modelos, datos reales, valor de negocio, calibración, restricciones, SHAP", min: 35 },
    { t: "Innovaciones 2.0 → 3.4", d: "Multi-salida, cuantiles, memoria externa, re-codificador de categorías", min: 15 },
    { t: "Ejercicios", d: "Notebook M04_S04", min: 5, lab: true },
  ] });

  // ======================= 1. QUÉ ES XGBOOST =======================
  L.sSection(D, { num: 1, title: "¿Qué es XGBoost?", sub: "eXtreme Gradient Boosting: el boosting de la sesión 3, reformulado como objetivo regularizado y como sistema" });
  L.sCards(D, { title: "XGBoost en una frase", cols: 3,
    lead: "\"Tree boosting is a highly effective and widely used machine learning method. In this paper, we describe a scalable end-to-end tree boosting system called XGBoost.\" (Chen y Guestrin, 2016)",
    cards: [
      { h: "El modelo", t: ["Una suma de árboles: ŷ = Σₖ fₖ(x)", "Cada árbol asigna un peso wⱼ a cada hoja", "PD = σ(suma de pesos), igual que en la sesión 3"] },
      { h: "El objetivo", t: ["Pérdida + penalización por complejidad", "Ω(f) = γT + ½λ‖w‖² + α‖w‖₁", "Se optimiza con una aproximación de segundo orden (g y h)"] },
      { h: "El sistema", t: ["\"The most important factor behind the success of XGBoost is its scalability in all scenarios\" (sección 1)", "Sketch ponderado, faltantes nativos, bloques, GPU, fuera de memoria"] },
    ] });
  L.sTimeline(D, { title: "De Friedman a XGBoost 3.4", events: [
    { y: "2001", h: "Gradient boosting", t: "Friedman: descenso en el espacio de funciones (sesión 3)." },
    { y: "2014", h: "Origen", t: "Tianqi Chen (U. de Washington) lo usa en el Higgs ML Challenge (CERN-Kaggle)." },
    { y: "2016", h: "El paper", t: "Chen y Guestrin, KDD 2016. Premios John Chambers (ASA) y HEP meets ML." },
    { y: "2017-18", h: "Competencia", t: "LightGBM (Microsoft) y CatBoost (Yandex, Módulo 5)." },
    { y: "2023", h: "Versión 2.0", t: "hist por defecto, device unificado, multi-salida, cuantiles." },
    { y: "2026", h: "Versión 3.4", t: "Categóricas por defecto, vector-leaf con restricciones, reproducibilidad." },
  ], note: "una década después, XGBoost sigue siendo la referencia para datos tabulares, incluido el riesgo de crédito." });
  L.sFormula(D, { title: "El objetivo regularizado y su expansión de segundo orden", formula: "L⁽ᵗ⁾ ≈ Σᵢ [gᵢ fₜ(xᵢ) + ½ hᵢ fₜ²(xᵢ)] + Ω(fₜ)        Ω(f) = γT + ½λ‖w‖² + α‖w‖₁", tex: "\\mathcal{L}^{(t)} \\approx \\sum_i\\Big[g_i f_t(x_i) + \\tfrac12 h_i f_t^2(x_i)\\Big] + \\Omega(f_t) \\qquad\\qquad \\Omega(f) = \\gamma T + \\tfrac12\\lambda\\lVert w\\rVert^2 + \\alpha\\lVert w\\rVert_1", fsize: 22,
    where: [["gᵢ, hᵢ", "Primera y segunda derivada de la pérdida en ŷᵢ⁽ᵗ⁻¹⁾"], ["Logística", "gᵢ = pᵢ − yᵢ;  hᵢ = pᵢ(1 − pᵢ): los de Newton-Raphson (Módulo 3)"], ["T, w", "Número de hojas y vector de pesos del árbol"], ["γ, λ, α", "Penalización por hoja, ridge y lasso sobre los pesos"], ["Agrupando", "Σⱼ [Gⱼwⱼ + ½(Hⱼ + λ)wⱼ²] + γT: una cuadrática por hoja"]],
    example: { h: "En palabras del paper (sección 2.1)", t: ["\"The additional regularization term helps to smooth the final learnt weights to avoid over-fitting.\"", "Sin Ω (γ = λ = 0) el objetivo vuelve al gradient boosting clásico"] } });
  L.sFormula(D, { title: "Pesos óptimos y ganancia de una partición (ecuaciones 5-7)", formula: "wⱼ* = −Gⱼ / (Hⱼ + λ)        Gain = ½ [ G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ) ] − γ", tex: "w_j^{*} = -\\frac{G_j}{H_j + \\lambda} \\qquad\\qquad \\text{Gain} = \\frac12\\left[\\frac{G_L^2}{H_L+\\lambda} + \\frac{G_R^2}{H_R+\\lambda} - \\frac{G^2}{H+\\lambda}\\right] - \\gamma", fsize: 22,
    where: [["wⱼ*", "Paso de Newton encogido por λ: hojas con poca curvatura (pocos malos) pesan menos"], ["Score", "−½ Σⱼ Gⱼ²/(Hⱼ+λ) + γT mide la calidad de una estructura"], ["Gain", "Mejora del objetivo al partir; si Gain < 0 no se parte (γ poda)"], ["α", "Soft-thresholding: w* = −sign(G)·max(|G| − α, 0)/(H + λ)"]],
    example: { h: "Nota práctica", t: ["El \"gain\" que reporta XGBoost omite el ½ y no resta γ", "cover = Σ hᵢ = Σ p(1−p): la \"cantidad de información\" de la hoja, no el número de clientes"] } });
  L.sImage(D, { title: "El objetivo regularizado en imágenes", img: IMG + "c06_1.png", wide: true,
    points: [[B("λ: "), { text: "con H grande el peso converge al log-odds del segmento; con H pequeño (segmentos chicos, pocos malos) se acerca a 0" }], [B("Gain y γ: "), { text: "la ganancia de cada corte de EXT_SOURCE_2 se calcula con G y H acumulados; γ es la valla que debe superar para crecer" }], [B("α: "), { text: "si |G| ≤ α la hoja queda en 0: hojas sin evidencia suficiente no aportan" }]] });
  L.sTable(D, { title: "¿Qué cambia respecto del gradient boosting de la sesión 3?", colW: [2.6, 4.6, 4.93], rowH: 0.6, fsize: 13.5,
    header: ["Aspecto", "Gradient boosting (Friedman, 2001)", "XGBoost (Chen y Guestrin, 2016)"],
    rows: [["Aproximación", "Primer orden: árbol por MCO a los pseudo-residuos", B("Segundo orden: g y h en el criterio de partición")], ["Valor de las hojas", "Newton después de elegir la estructura", "El mismo objetivo decide estructura y pesos"], ["Regularización", "Shrinkage, submuestreo, tamaño del árbol", B("γ, λ, α + submuestreo de filas y columnas")],
      ["Faltantes", "Imputación previa", B("Dirección por defecto aprendida")], ["Categóricas", "One-hot o codificación previa", B("Nativas (particiones por grupos)")], ["Escalabilidad", "Secuencial, exacto", "Paralelo, sketch, hist, bloques, fuera de memoria, GPU"], ["Restricciones", "—", B("Monotónicas y de interacción")]] });
  L.sCode(D, { title: "Un modelo de PD con XGBoost en pocas líneas", left: { h: "Entrenar con validación temporal", size: 11.5, code: "import xgboost as xgb\n\nmodelo = xgb.XGBClassifier(\n    n_estimators=2000,          # tope; decide el early stopping\n    learning_rate=0.1,          # η\n    max_depth=3,\n    eval_metric=\"logloss\",\n    early_stopping_rounds=100,\n    enable_categorical=True)    # categóricas nativas\n\nmodelo.fit(train[VARS], train.TARGET,          # 2022-2023\n           eval_set=[(valid[VARS], valid.TARGET)])  # 2024\n\npd_2025 = modelo.predict_proba(test[VARS])[:, 1]" },
    right: { h: "Resultado en la cartera", size: 12, code: "# 31 variables: 17 numéricas (con faltantes),\n# 11 categóricas nativas, 3 target statistics\n\n# 148 árboles en 2,5 segundos\n# AUC 2025 = 0,7998  ·  Gini = 0,600\n\n# Sin imputar faltantes\n# Sin one-hot\n# Sin agrupar variables a mano\n\nbooster = modelo.get_booster()\nbooster.trees_to_dataframe()   # cada árbol\nbooster.get_dump(with_stats=True)" },
    note: "con valores casi por defecto, XGBoost ya supera a todos los modelos de la familia (siguiente diapositiva). Ajustarlo bien agrega poco más: su principal ventaja es que llega lejos con poco trabajo manual." });
  L.sImage(D, { title: "Un árbol de XGBoost, por dentro", img: IMG + "c04_0.png", wide: true,
    points: ["Cada nodo: condición y ganancia (ec. 7, sin el ½). Cada hoja: peso w* = −G/(H+λ) en log-odds y cover = Σ p(1−p)", "En rojo, hacia dónde van los faltantes: la dirección se aprendió en el entrenamiento, nadie imputó nada", "La PD de un cliente es el sigmoide de la suma de los pesos de sus hojas en los 148 árboles"] });
  L.sTable(D, { title: "La familia de modelos: 31 variables, prueba 2025", colW: [3.4, 1.1, 1.0, 1.1, 1.1, 1.2, 1.4, 1.73], rowH: 0.6, fsize: 13.5,
    header: ["Modelo", "AUC", "KS", "Log-loss", "Brier", "PD media", "s entrenar", "ms / 1 000 clientes"],
    rows: [["Regresión logística (variables crudas)", "0,790", "0,445", "0,197", "0,0518", "8,67 %", "0,1", "0,6"], ["Árbol de decisión (CART)", R("0,749"), "0,380", "0,205", "0,0532", "8,51 %", "0,4", "0,3"], ["Random forest", "0,780", "0,434", "0,200", "0,0512", "8,68 %", "7,5", "20,5"],
      ["Gradient boosting (scikit-learn)", "0,793", "0,435", "0,193", "0,0510", "8,43 %", R("44,4"), "4,6"], [G("XGBoost"), G("0,800"), G("0,447"), G("0,191"), G("0,0500"), "8,42 %", G("0,4"), "2,4"]],
    note: "Tasa observada 2025: 5,86 %. scikit-learn usa una matriz numérica (faltantes = −1 y one-hot, 77 columnas); XGBoost usa faltantes y categóricas de forma nativa. Tiempos con 2 núcleos." });
  L.sImage(D, { title: "Mejor discriminación y menor costo", img: IMG + "c08_2.png", wide: true,
    points: ["XGBoost tiene el mejor Gini fuera de tiempo (0,600) y entrena unas 100 veces más rápido que el gradient boosting de scikit-learn", "El árbol solo es el peor (varianza, sesión 2); el random forest queda por debajo de la logística", "La logística cruda rinde bien aquí: recibe las target statistics y el riesgo de esta cartera es casi aditivo. La comparación justa con scorecards está en la sección 4"] });
  L.sTable(D, { title: "Comparación cualitativa: cinco formas de modelar la PD", colW: [2.3, 2.0, 1.85, 1.85, 2.0, 2.13], rowH: 0.58, fsize: 11.5,
    header: ["", "Logística", "Árbol (CART)", "Random forest", "GB clásico", "XGBoost"],
    rows: [["Forma de la relación", "Lineal en log-odds (requiere WoE)", "Escalones, una partición", "Promedio de árboles profundos", "Suma de árboles pequeños", B("Suma de árboles pequeños regularizados")], ["Sesgo / varianza", "Sesgo si la forma es incorrecta", "Varianza alta", "Reduce varianza", "Reduce sesgo", B("Reduce sesgo con varianza controlada por Ω")],
      ["Faltantes y categóricas", "Imputación, WoE", "Imputación / surrogates", "Imputación", "Imputación, one-hot", B("Nativos")], ["Regularización explícita", "L1/L2 sobre β", "Poda", "Hoja mínima, max_features", "Shrinkage, submuestreo", B("γ, λ, α, shrinkage, submuestreo")],
      ["Monotonicidad", "Por el signo de β", "No", "No", "No", B("Garantizada")], ["Calibración de la PD", "Buena", "Por hojas", "Pobre en extremos", "Buena", "Buena (revisar fuera de tiempo)"], ["Interpretación", "Tabla de puntos", "Reglas", "Baja", "Baja", "Baja → TreeSHAP exacto"], ["Escala y velocidad", "Muy alta", "Alta", "Media", "Baja (secuencial)", B("Muy alta: hist, GPU, fuera de memoria")]] });
  L.sImage(D, { title: "Mismo boosting, distinta optimización", img: IMG + "c10_3.png", wide: true,
    points: ["Misma η (0,1), misma profundidad (3), misma matriz, 400 árboles: log-loss de validación 2024 árbol a árbol", "Gradient boosting clásico: 0,2254 · XGBoost (segundo orden): 0,2245 · con submuestreo de filas y columnas: 0,2239, con sobreajuste más lento", "La ganancia estadística es modesta; la de tiempo no: 72 s frente a 2-3 s. Esa velocidad permite validar, ajustar y reentrenar con frecuencia"] });
  L.sTable(D, { title: "Fortalezas, en palabras del paper", colW: [2.4, 7.0, 2.73], rowH: 0.66, fsize: 13,
    header: ["Fortaleza", "Cita (Chen y Guestrin, 2016)", "Sección"],
    rows: [[B("Desempeño"), I("\"Among the 29 challenge winning solutions published at Kaggle's blog during 2015, 17 solutions used XGBoost.\""), "1"], [B("Competencias"), I("KDD Cup 2015: \"XGBoost was used by every winning team in the top-10.\""), "1"],
      [B("Velocidad"), I("\"The system runs more than ten times faster than existing popular solutions on a single machine.\""), "1"], [B("Faltantes"), I("El algoritmo sparsity-aware \"runs 50 times faster than the naive version.\""), "3.4"],
      [B("Regularización"), I("\"The additional regularization term helps to smooth the final learnt weights to avoid over-fitting.\""), "2.1"], [B("Escala"), I("\"XGBoost scales beyond billions of examples using far fewer resources than existing systems.\""), "Resumen"]] });
  L.sTable(D, { title: "Uso en la ciencia y en la industria", colW: [2.4, 6.0, 3.73], rowH: 0.58, fsize: 12.5,
    header: ["Ámbito", "Caso", "Fuente"],
    rows: [["Física de partículas", "Higgs Machine Learning Challenge (CERN-Kaggle, 2014); premio HEP meets ML 2016", "Chen y Guestrin (2016)"], ["Estadística", "Premio John Chambers de la American Statistical Association (2016)", "ASA"],
      ["Benchmarks tabulares", "XGBoost supera a los modelos profundos para tablas y requiere mucho menos ajuste", "Shwartz-Ziv y Armon (2022), Information Fusion"], ["Benchmarks tabulares", "Los árboles siguen superando al deep learning en datos tabulares medianos", "Grinsztajn et al. (2022), NeurIPS"],
      [B("Riesgo de crédito"), "XGBoost es el mejor método en conjuntos de datos de crédito reales; las redes profundas no lo superan", "Gunnarsson et al. (2021), EJOR"], [B("Burós de crédito"), "Gradient boosting en modelos de riesgo de consumo", "Experian (2018)"],
      ["Plataformas de ML", "XGBoost distribuido sobre miles de millones de registros (ETA, fraude, demanda)", "Uber Engineering (2019)"], ["Banca regulada", "72 % de las firmas financieras del Reino Unido usan o desarrollan ML", "Bank of England y FCA (2022)"]] });

  // ======================= 2. REPRODUCIR =======================
  L.sSection(D, { num: 2, title: "Reproducir XGBoost desde cero", sub: "Si podemos calcularlo a mano, podemos auditarlo" });
  L.sCode(D, { title: "Paso 1: la búsqueda exacta de un corte", left: { h: "Ganancia de todos los cortes, con faltantes a cada lado", size: 10.5, code: "p = base                         # PD inicial = tasa de malos\ng, h = p - y, p * (1 - p)        # gradiente y Hessiano\nG, H = g.sum(), h.sum()\nfor j, x in enumerate(X.T):\n    falt = np.isnan(x); o = np.argsort(x[~falt])\n    xv, gv, hv = x[~falt][o], g[~falt][o], h[~falt][o]\n    cg, ch = np.cumsum(gv), np.cumsum(hv)\n    for izq in (False, True):     # algoritmo 3: faltantes\n        GL = cg + izq * g[falt].sum()\n        HL = ch + izq * h[falt].sum()\n        gain = (GL**2/(HL+lam) + (G-GL)**2/(H-HL+lam)\n                - G**2/(H+lam))\n        k = gain.argmax()          # mejor corte\nw_izq, w_der = -GL/(HL+lam), -(G-GL)/(H-HL+lam)" },
    right: { h: "XGBoost 3.4.1 vs. implementación propia", size: 11, code: "# XGBoost (tree_method=\"exact\"):\n0:[f0<0.390238523] yes=1,no=2,missing=2,\n   gain=2219.98071,cover=4407.59814\n  1:leaf=1.74366617,cover=625.438171\n  2:leaf=-0.288726568,cover=3782.15991\n\n# Propia:\n# variable:  EXT_SOURCE_2\n# umbral:    0.3902385\n# faltantes: derecha\n# gain:      2219.980\n# w_izq:     +1.743666   cover 625.44\n# w_der:     −0.288727   cover 3782.16" },
    note: "misma variable, mismo umbral, misma dirección de faltantes, misma ganancia, mismos pesos y mismo cover (Σ p(1−p), no el número de clientes)." });
  L.sImage(D, { title: "La búsqueda completa: ganancia de cada corte candidato", img: IMG + "c14_4.png", wide: true,
    points: ["Azul: faltantes a la derecha; dorado: a la izquierda. La línea punteada marca el mejor corte de cada variable", "EXT_SOURCE_2 domina: su mejor ganancia (2 220) es varias veces la de EDAD o RCI en todo el rango", "Con faltantes, el algoritmo prueba los dos lados y se queda con el que más gana: el tratamiento del faltante se aprende"] });
  L.sCode(D, { title: "Paso 2: un modelo completo en unas 40 líneas", left: { h: "Construcción recursiva y boosting", size: 10.5, code: "def construir(X, g, h, idx, nivel, prof, lam):\n    w = -g[idx].sum() / (h[idx].sum() + lam)\n    if nivel == prof: return {\"hoja\": w}\n    gain, j, umbral, izq = mejor_corte(X, g, h, idx, lam)\n    x = X[idx, j]\n    va_izq = np.where(np.isnan(x), izq, x < umbral)\n    return {\"var\": j, \"umbral\": umbral, \"faltantes_izq\": izq,\n            \"izq\": construir(..., idx[va_izq], nivel + 1, ...),\n            \"der\": construir(..., idx[~va_izq], nivel + 1, ...)}\n\ndef xgboost_propio(X, y, n_arboles=3, prof=2, eta=0.3):\n    margen = np.full(len(y), logit(base))\n    for t in range(n_arboles):\n        p = sigm(margen); g, h = p - y, p * (1 - p)\n        arbol = construir(X, g, h, todos, 0, prof, lam=1)\n        margen += eta * aplicar(arbol, X)   # shrinkage\n    return margen" },
    right: { h: "Resultado", size: 11.5, code: "# 60 000 clientes, 3 árboles de profundidad 2,\n# η = 0,3, λ = 1\n\n# Árbol 1 (propio = XGBoost):\n# EXT_SOURCE_2 < 0.3902   gain 2220.0\n#    EXT_SOURCE_2 < 0.2203   gain 535.8\n#       hoja w = +3.8042  (1 420 clientes)\n#       hoja w = +1.3247  (7 094)\n#    EXT_SOURCE_2 < 0.5915   gain 519.5\n#       hoja w = +0.2153  (18 064)\n#       hoja w = −0.5611  (33 422)\n\n# Diferencia máxima de log-odds: 1,9 × 10⁻⁷\n# Diferencia máxima de PD:       2,8 × 10⁻⁸" },
    note: "auditar XGBoost es auditar sumas de g y h: cada corte, cada peso y cada PD del modelo se puede recalcular." });
  L.sImage(D, { title: "Los tres árboles de XGBoost y la verificación", img: IMG + "c16_5.png", wide: true, psize: 13.5,
    points: ["Arriba: los tres árboles de la librería; las estructuras coinciden con las de la implementación propia", "El árbol 2 ya usa EDAD y el 3, RCI: cada árbol trabaja sobre lo que dejó el anterior (g y h se recalculan)", "Abajo: las PD de 5 000 clientes coinciden; las diferencias son del orden de 10⁻⁷ (XGBoost acumula en precisión simple)"] });
  L.sCards(D, { title: "Qué significa cada número de un árbol de XGBoost", cols: 4, cards: [
    { h: "gain", t: ["Mejora del objetivo al partir", "Se reporta sin el ½ y sin restar γ", "Base de la importancia \"gain\""] },
    { h: "cover", t: ["H = Σ p(1−p) de la hoja", "Información, no número de clientes", "min_child_weight lo acota"] },
    { h: "leaf (w)", t: ["−G/(H+λ) en log-odds", "Se suma en todos los árboles", "Multiplicado por η al entrenar"] },
    { h: "missing", t: ["Rama por defecto de los faltantes", "Elegida por máxima ganancia", "Algoritmo 3 del paper"] },
  ] });

  // ======================= 3. ESCALABILIDAD E HIPERPARÁMETROS =======================
  L.sSection(D, { num: 3, title: "Escalabilidad e hiperparámetros", sub: "Por qué escala y qué hace cada perilla" });
  L.sTable(D, { title: "Por qué XGBoost escala (secciones 3 y 4 del paper)", colW: [3.6, 8.53], rowH: 0.6, fsize: 14,
    header: ["Componente", "Idea"],
    rows: [["Exact greedy (algoritmo 1)", "Enumera todos los cortes; costoso con datos grandes"], ["Aproximado (algoritmo 2)", "Cortes candidatos por percentiles; estadísticas agregadas por cubetas"], ["Weighted quantile sketch (3.3)", "Percentiles ponderados por hᵢ: la pérdida de segundo orden es un MCO ponderado por hᵢ"],
      ["Sparsity-aware (algoritmo 3)", "Dirección por defecto para faltantes y ceros; solo recorre los valores no faltantes"], ["Bloques por columna (4.1)", "Datos preordenados y comprimidos, reutilizados en cada iteración y en paralelo"], ["Cache-aware y out-of-core (4.2-4.3)", "Prefetching, compresión y sharding de bloques en disco"], [B("hist (actual, por defecto)"), "Histogramas de g y h con max_bin cubetas por variable"]] });
  L.sImage(D, { title: "Métodos de búsqueda en la cartera", img: IMG + "c19_6.png",
    points: ["300 árboles de profundidad 4, 30 000 clientes, 77 columnas", "exact: 9,2 s · approx: 13,2 s · hist: 0,7-1,1 s", "AUC 2025 prácticamente igual (0,787-0,792); max_bin = 16 pierde algo de resolución", "Con millones de clientes: de horas a minutos"] });
  L.sTable(D, { title: "Hiperparámetros principales (1/2): boosting y estructura", colW: [2.3, 2.9, 3.4, 3.53], rowH: 0.7, fsize: 13,
    header: ["Hiperparámetro", "En las ecuaciones", "Qué controla", "Efecto en el desempeño"],
    rows: [[B("learning_rate (η)"), "ŷ⁽ᵗ⁾ = ŷ⁽ᵗ⁻¹⁾ + η fₜ", "Tamaño de cada paso", "Menor η: más árboles, mejor generalización"], [B("n_estimators + early stopping"), "Número de términos fₜ", "Cuántos pasos se dan", "Se fija con validación temporal"],
      [B("max_depth / max_leaves"), "T y orden de las interacciones", "Complejidad de cada árbol", "1: aditivo; muy profundo: sobreajuste"], [B("min_child_weight"), "Hⱼ ≥ umbral", "Información mínima por hoja", "Protege hojas con pocos malos"], [B("gamma (γ)"), "Gain − γ > 0", "Ganancia mínima para partir", "Poda segmentos espurios"]] });
  L.sTable(D, { title: "Hiperparámetros principales (2/2): regularización y sistema", colW: [2.3, 2.9, 3.4, 3.53], rowH: 0.62, fsize: 13,
    header: ["Hiperparámetro", "En las ecuaciones", "Qué controla", "Efecto en el desempeño"],
    rows: [[B("reg_lambda (λ)"), "w* = −G/(H + λ)", "Ridge sobre los pesos", "Encoge segmentos pequeños"], [B("reg_alpha (α)"), "Soft-thresholding de G", "Lasso sobre los pesos", "Hojas sin evidencia → 0"], [B("subsample"), "Muestra de filas por árbol", "Aleatoriedad (Friedman, 2002)", "Menos varianza y tiempo"],
      [B("colsample_bytree / bynode"), "Muestra de columnas", "Aleatoriedad (random forest)", "Decorrelaciona los árboles"], [B("scale_pos_weight"), "Multiplica g y h de los malos", "Peso de los malos", R("Descalibra la PD")], [B("max_delta_step"), "|wⱼ| ≤ tope", "Tamaño máximo de una hoja", "Estabiliza con desbalance extremo"], [B("tree_method, max_bin, device"), "Búsqueda de particiones", "Velocidad y hardware", "hist + GPU para escalar"]] });
  L.sImage(D, { title: "Un hiperparámetro a la vez", img: IMG + "c21_7.png", wide: true, psize: 13.5,
    points: ["Base: η = 0,1, profundidad 4, min_child_weight 5, submuestreo 0,8, λ = 1. Azul: AUC validación 2024; rojo: AUC prueba 2025; barras grises: árboles elegidos por early stopping",
      [B("max_depth "), { text: "es el que más importa: 1-2 → 0,801; 8-10 → 0,787-0,789. Los frenos (min_child_weight, γ, λ, α) ayudan en rangos moderados y aumentan el número de árboles; en valores extremos (α = 100) quitan capacidad" }]] });
  L.sTable(D, { title: "Lo que muestran los barridos", colW: [2.6, 3.0, 2.8, 3.73], rowH: 0.6, fsize: 13,
    header: ["Hiperparámetro", "Mejor zona", "AUC 2025 (rango)", "Lectura"],
    rows: [[B("max_depth"), "1-2", "0,787 → 0,801", "La estructura de la cartera es casi aditiva"], [B("min_child_weight"), "20-100", "0,793 → 0,799", "Hojas con suficiente información"], [B("gamma"), "0-5", "0,796 → 0,799", "Efecto pequeño"], [B("reg_lambda"), "20-50", "0,796 → 0,800", "Encoger ayuda un poco"],
      [B("reg_alpha"), "0-10", "0,790 → 0,798", "Valores altos quitan capacidad"], [B("subsample / colsample"), "0,2-1,0", "0,794 → 0,799", "Efecto pequeño aquí"], [B("max_delta_step"), "0-1", "0,795 → 0,799", "Relevante con más desbalance"]],
    note: "Salvo la profundidad, ningún ajuste mueve el AUC más de 0,3 puntos en rangos razonables: XGBoost es robusto a sus hiperparámetros." });
  L.sImage(D, { title: "Tasa de aprendizaje y scale_pos_weight", img: IMG + "c23_8.png", wide: true,
    points: [[B("η: "), { text: "0,3 → 30 árboles, AUC 0,789; 0,1 → 73 árboles, 0,797; 0,03 → 306 árboles, 0,797; 0,01 → 1 049 árboles, 0,799. Elegir el η más pequeño que el tiempo permita" }],
      [B("scale_pos_weight: "), { text: "la receta habitual para desbalance es un error en PD: el AUC no mejora y la PD media pasa de 8 % a 13-14 %. Si se usa, hay que corregir el prior (Módulo 3)" }]] });
  L.sImage(D, { title: "Búsqueda aleatoria: ¿qué hiperparámetros importan?", img: IMG + "c25_9.png", wide: true,
    points: ["40 configuraciones al azar. Validación 2024 y prueba 2025 van juntas (Spearman 0,84): elegir con validación temporal funciona", "Más profundidad y más columnas por árbol se asocian con peor log-loss; más min_child_weight y γ, con mejor. Mejor configuración: profundidad 2, 22 % de las variables y 47 % de los clientes por árbol"] });
  L.sCode(D, { title: "Receta práctica de configuración para PD", left: { h: "Punto de partida", size: 11.5, code: "params = dict(\n    learning_rate=0.03,          # pequeño\n    n_estimators=10_000,         # tope\n    early_stopping_rounds=300,   # decide los árboles\n    max_depth=3,                 # 2-4 en PD minorista\n    min_child_weight=20,         # Σ p(1−p) por hoja\n    reg_lambda=5, gamma=1,       # frenos moderados\n    subsample=0.7, colsample_bytree=0.5,\n    tree_method=\"hist\", max_bin=256,\n    eval_metric=\"logloss\",\n    monotone_constraints={\"EXT_SOURCE_2\": -1,\n                          \"RCI\": +1},\n    enable_categorical=True)" },
    right: { h: "Reglas", size: 12, code: "# 1. Validar en un período posterior (2024),\n#    no en una partición aleatoria del desarrollo.\n# 2. η pequeño + early stopping: no ajustar\n#    n_estimators a mano.\n# 3. Ajustar primero profundidad y\n#    min_child_weight; luego submuestreo;\n#    al final λ, α, γ.\n# 4. Nunca scale_pos_weight para PD.\n# 5. Restricciones monotónicas en las\n#    variables con sentido de negocio claro.\n# 6. Búsqueda bayesiana (Optuna, Módulo 6)\n#    para afinar." },
    note: "en esta cartera, XGBoost casi por defecto (0,7998) y ajustado (0,8002) quedan muy cerca: la configuración importa menos que la validación temporal y la calidad de las variables." });

  // ======================= 4. PD =======================
  L.sSection(D, { num: 4, title: "XGBoost para mejores modelos de PD", sub: "Entrenamiento 2022-2023 · validación 2024 · prueba fuera de tiempo 2025" });
  L.sFlow(D, { title: "Cómo se construye un modelo de PD con XGBoost", steps: [
    { h: "1. Variables", t: ["Todas las disponibles", "Faltantes y categóricas nativas", "Alta cardinalidad → target statistics (M5)"] },
    { h: "2. Validación", t: ["Temporal: 2024", "Early stopping", "Ajuste de hiperparámetros (sección 3)"] },
    { h: "3. Restricciones", t: ["Monotonicidad de negocio", "Interacciones permitidas"] },
    { h: "4. Calibración", t: ["Platt o isotónica", "En un período reciente (M3)"] },
    { h: "5. Explicación", t: ["TreeSHAP por cliente", "Reason codes (M7)"] },
    { h: "6. Decisión", t: ["Swap set y utilidad", "Estabilidad (PSI)", "Comité champion–challenger"] },
  ], note: "cada paso conecta con algo ya visto: WoE y calibración (M3), árboles y validación (M4 S1-S3), hiperparámetros (sección 3)." });
  L.sTable(D, { title: "La escalera de modelos (prueba fuera de tiempo 2025)", colW: [4.3, 1.2, 1.2, 1.2, 1.2, 1.2, 1.83], rowH: 0.44, fsize: 12.5,
    header: ["Modelo", "AUC", "Gini", "KS", "Log-loss", "Brier", "Δ Gini vs. estándar"],
    rows: [["Logística con variables crudas", "0,790", "0,580", "0,445", "0,197", "0,0518", "+0,025"], ["Árbol de decisión (CART)", "0,749", "0,497", "0,380", "0,205", "0,0532", R("−0,058")], ["Random forest", "0,780", "0,561", "0,434", "0,200", "0,0512", "+0,006"], ["Gradient boosting clásico (scikit-learn)", "0,793", "0,586", "0,435", "0,193", "0,0510", "+0,030"],
      [B("Scorecard WoE estándar"), "0,778", "0,555", "0,413", "0,196", "0,0514", "—"], [B("Scorecard WoE + target statistics"), "0,799", "0,598", "0,447", "0,189", "0,0498", "+0,043"], ["XGBoost casi por defecto", "0,800", "0,600", "0,447", "0,191", "0,0500", "+0,044"], ["XGBoost ajustado", "0,800", "0,600", "0,448", "0,190", "0,0497", "+0,045"], [G("XGBoost ajustado + monotonicidad"), G("0,801"), G("0,602"), G("0,448"), G("0,190"), "0,0498", G("+0,047")]],
    note: "Scorecards entrenados con 2022-2024 (un año más de datos); XGBoost con 2022-2023 y 2024 para early stopping. El scorecard con target statistics usa la misma ingeniería de variables de alta cardinalidad que XGBoost (Módulo 5)." });
  L.sImage(D, { title: "La escalera en imágenes", img: IMG + "c28_10.png", wide: true,
    points: [[B("+4,7 puntos de Gini "), { text: "de XGBoost ajustado y monotónico frente al scorecard WoE estándar; XGBoost casi por defecto ya llega a 0,600: ajustar agrega poco" }], [B("El scorecard con target statistics llega a 0,598: "), { text: "con ingeniería experta adicional, el scorecard alcanza a XGBoost en esta cartera. XGBoost llega a ese techo solo" }]] });
  L.sTable(D, { title: "¿De dónde viene la ganancia?", colW: [5.4, 1.3, 1.3], rowH: 0.62, fsize: 14, w: 8.0,
    header: ["Modelo (prueba 2025)", "AUC", "Gini"],
    rows: [["Scorecard WoE estándar (todas las variables)", "0,778", "0,555"], [B("XGBoost con árboles de 1 nivel (aditivo, como un scorecard)"), B("0,802"), B("0,603")], ["XGBoost ajustado (con interacciones)", "0,800", "0,600"], ["XGBoost sin variables de alta cardinalidad", "0,767", "0,534"], ["Scorecard WoE sin variables de alta cardinalidad", "0,764", "0,529"]],
    side: ["Un XGBoost aditivo (profundidad 1) ya logra todo: en esta cartera sintética las interacciones no aportan", "Sin las variables de alta cardinalidad, XGBoost y el scorecard casi empatan", "La ventaja está en cómo se usa la información: formas no lineales encontradas solas y target statistics de empleador, agencia y comercio"] });
  L.sImage(D, { title: "¿Cuántos datos necesita cada modelo?", img: IMG + "c32_11.png",
    points: ["Scorecard WoE estándar vs. XGBoost ajustado, entrenados con 2 000 a 30 000 clientes", "Con 2 000 clientes: 0,695 vs. 0,779; con 30 000: 0,779 vs. 0,800", "El agrupamiento WoE de 31 variables necesita muchos datos para estabilizarse", "Advertencia: XGBoost usa además la validación 2024 para el early stopping en todos los tamaños"] });
  L.sTable(D, { title: "En datos reales de comportamiento de pago (Taiwán, UCI)", colW: [4.7, 1.35, 1.35, 1.35, 1.35, 1.93], rowH: 0.56, fsize: 13.5,
    header: ["Modelo (30 % de prueba)", "AUC", "Gini", "KS", "Log-loss", "Δ Gini vs. scorecard"],
    rows: [["Logística con variables crudas", R("0,714"), "0,428", "0,379", "0,471", R("−0,106")], [B("Scorecard WoE"), "0,767", "0,534", "0,402", "0,437", "—"], ["Random forest", G("0,781"), G("0,562"), "0,422", "0,429", G("+0,029")],
      ["XGBoost profundidad 1 (aditivo)", "0,773", "0,546", "0,417", "0,435", "+0,012"], ["XGBoost profundidad 3", "0,775", "0,551", "0,417", "0,431", "+0,017"], [B("XGBoost profundidad 6 + regularización"), B("0,778"), B("0,556"), G("0,423"), "0,431", B("+0,022")]],
    note: "30 000 tarjetas, 22 % de default, seis meses de historial de pago. Aquí las interacciones sí aportan (profundidad 1 → 6: +1 punto de Gini) y los árboles superan al scorecard por 1,2 a 2,9 puntos. El random forest queda algo arriba; con ajuste (Módulo 6) XGBoost llega a un nivel similar. RF, logística y scorecard usan 70 % de los datos; XGBoost 52,5 % más validación." });
  L.sImage(D, { title: "Early stopping del modelo final", img: IMG + "c36_13.png",
    points: ["Modelo final: η = 0,03, profundidad 2, 22 % de columnas y 47 % de clientes por árbol; la validación 2024 detiene el entrenamiento en 903 árboles (23 s)", "La log-loss de entrenamiento sigue bajando; la de validación 2024 se aplana y empieza a subir", "Sin early stopping el modelo memorizaría 2022-2023", "Validar en un período distinto al de entrenamiento, no en una partición aleatoria"] });
  L.sImage(D, { title: "Valor de negocio: menos malos, más utilidad", img: IMG + "c38_14.png", wide: true,
    points: [[B("Al 80 % de aprobación: "), { text: "tasa de malos de 3,16 % (scorecard estándar) → 2,99 % (con target statistics) → 2,88 % (XGBoost)" }], [B("Utilidad 2025: "), { text: "S/ 21,3 MM → S/ 21,5 MM → S/ 22,3 MM al 80 % de aprobación: S/ 1,1 MM más al año con el mismo número de clientes. Máximo: S/ 21,9 MM (84 %) vs. S/ 22,8 MM (86 %)" }]] });
  L.sTable(D, { title: "El swap set: lo que el comité necesita ver", colW: [2.4, 2.4, 1.9, 2.0, 2.0], rowH: 0.58, fsize: 14.5, w: 10.7,
    lead: "Misma tasa de aprobación (80 % de menor PD en 2025): ¿qué clientes cambian de decisión entre el scorecard estándar y XGBoost?",
    header: ["Scorecard estándar", "XGBoost", "Clientes", "Tasa de malos", "Monto (S/ MM)"],
    rows: [["Aprueba", "Aprueba", "11 271", "2,64 %", "340,1"], ["Aprueba", R("Rechaza"), "655", R("12,21 %"), "20,8"], [R("Rechaza"), G("Aprueba"), "655", G("7,02 %"), "25,5"], ["Rechaza", "Rechaza", "2 327", "19,34 %", "88,3"]],
    note: "Los 655 clientes que el scorecard aprobaría y XGBoost rechaza tienen 12,2 % de malos; los 655 que entran a cambio, 7,0 %. Es la forma de presentar un modelo retador: en clientes y soles, no en AUC." });
  L.sTable(D, { title: "Calibración: ambos se desplazan, ambos se corrigen", colW: [4.2, 1.6, 1.9, 1.5, 1.5, 1.43], rowH: 0.6, fsize: 14,
    header: ["Modelo (evaluado en 2S-2025)", "PD media", "Tasa observada", "Brier", "Log-loss", "AUC"],
    rows: [["Scorecard WoE estándar", R("7,90 %"), "5,91 %", "0,0512", "0,1935", "0,792"], [B("Scorecard WoE + Platt"), "5,69 %", "5,91 %", "0,0504", "0,1904", "0,792"], ["XGBoost monotónico", R("8,24 %"), "5,91 %", "0,0494", "0,1870", "0,815"], [G("XGBoost monotónico + Platt"), G("5,64 %"), "5,91 %", G("0,0486"), G("0,1829"), G("0,815")]],
    note: "Recalibración ajustada en el 1S-2025 y evaluada en el 2S-2025 (Módulo 3). Platt corrige el nivel sin tocar el orden; después de recalibrar, XGBoost conserva su ventaja en Brier y log-loss." });
  L.sImage(D, { title: "Calibración por deciles (2S-2025)", img: IMG + "c40_15.png",
    points: ["Punteado: modelos originales, por debajo de la diagonal en los deciles altos (sobreestiman la PD de un año benigno)", "Continuo: después de Platt, ambos cerca de la diagonal", "XGBoost llega a deciles de mayor riesgo: separa mejor a los peores clientes"] });
  L.sImage(D, { title: "Restricciones monotónicas: coherencia garantizada", img: IMG + "c42_16.png", wide: true,
    points: ["PD de un cliente al variar la RCI y EXT_SOURCE_2: sin restricción hay tramos que un comité no aceptaría; con restricción, la PD nunca baja con más carga ni sube con mejor score", "AUC 2025: sin restricciones 0,8002 · monotónico 0,8011 · monotónico + interacciones solo dentro de grupos 0,8024: la coherencia no cuesta discriminación"] });
  L.sImage(D, { title: "Explicaciones por cliente con TreeSHAP", img: IMG + "c44_17.png", wide: true,
    points: ["Izquierda: importancia global (media de |contribución|); dominan las fuentes externas, seguidas por las target statistics de empleador y agencia", "Derecha: un cliente de alto riesgo, de la PD base a su PD final; cada barra es una razón de decisión cuantificada (pred_contribs=True; la suma es exacta)"] });
  L.sTable(D, { title: "Estabilidad en el tiempo", colW: [4.0, 2.6, 2.6], rowH: 0.56, fsize: 14, w: 9.2,
    header: ["", "Scorecard WoE estándar", "XGBoost monotónico"],
    rows: [["AUC T1-2025", "0,782", B("0,805")], ["AUC T2-2025", "0,746", B("0,771")], ["AUC T3-2025", "0,786", B("0,814")], ["AUC T4-2025", "0,796", B("0,816")], ["AUC 2024", "0,800 (dentro de muestra)", "0,796 (validación)"], ["PSI de la PD 2024 → 2025", "0,001", "0,003"]],
    side: ["La ventaja de XGBoost se mantiene en los cuatro trimestres de 2025", "La distribución de su PD es tan estable como la del scorecard (PSI muy por debajo de 0,10)", "El scorecard se entrenó con 2024; XGBoost solo lo usó para validar"] });
  L.sCompare(D, { title: "Por qué XGBoost construye mejores modelos de PD", left: { h: "Lo que aporta", icon: "+", items: ["Encuentra solo las formas no lineales de cada variable", "Usa faltantes, categóricas y target statistics sin pérdida de información", "Interacciones cuando existen (datos de comportamiento)", "Regularización y early stopping: generaliza fuera de tiempo", "Monotonicidad, calibración y TreeSHAP: apto para gobierno"] },
    right: { h: "Lo que exige", icon: "!", items: ["Validación temporal rigurosa", "Calibración en un período reciente", "Restricciones de negocio explícitas", "Explicabilidad (Módulo 7) y monitoreo (Módulo 12)", "Comparar siempre contra el mejor scorecard posible"] },
    verdict: "XGBoost llega al techo predictivo con poco trabajo manual y lo supera cuando hay estructura no lineal; el scorecard solo lo alcanza con ingeniería experta." });
  L.sQuestion(D, { q: "Si un scorecard con ingeniería experta empata con XGBoost en esta cartera, ¿qué modelo llevarías a producción?",
    hint: "costo de construir y mantener la ingeniería manual, velocidad de reentrenamiento, explicabilidad exigida, valor del swap set, y si hay datos (comportamiento, transaccionales) donde XGBoost sí se separa." });

  // ======================= 5. INNOVACIONES =======================
  L.sSection(D, { num: 5, title: "Innovaciones 2.0 → 3.4", sub: "Lo que cambió en XGBoost entre 2023 y 2026" });
  L.sTimeline(D, { title: "Tres años de evolución de la librería", events: [
    { y: "2.0 · 2023", h: "Unificación", t: "device cpu/cuda, hist por defecto, multi-salida, cuantiles" },
    { y: "2.1 · 2024", h: "Datos", t: "DataFrames nativos (pandas, Arrow), UBJSON" },
    { y: "3.0 · 2025", h: "Escala", t: "Memoria externa rápida (CPU, GPU, distribuida)" },
    { y: "3.1 · 2025", h: "Producción", t: "Re-codificador de categorías" },
    { y: "3.2 · 2026", h: "Multi-salida", t: "Vector-leaf con cuantiles" },
    { y: "3.3 · 2026", h: "Auditoría", t: "Expectiles, categóricas por defecto, RNG reproducible" },
    { y: "3.4 · 2026", h: "Regulación", t: "Vector-leaf con restricciones monotónicas" },
  ], note: "las innovaciones recientes apuntan a producción y gobierno: consistencia, reproducibilidad y restricciones." });
  L.sTable(D, { title: "Innovaciones 2023-2025: versiones 2.0 a 3.0", colW: [2.0, 5.8, 4.33], rowH: 0.95, fsize: 14,
    header: ["Versión", "Innovación", "Relevancia en riesgo de crédito"],
    rows: [[B("2.0 · sep 2023"), "device unificado (cpu/cuda); hist por defecto; árboles multi-salida; regresión por cuantiles (reg:quantileerror); intercepto automático", "Un código para CPU y GPU; cuantiles para LGD, EAD o ingresos"],
      [B("2.1 · jun 2024"), "Entrada nativa de DataFrames (pandas, Arrow); UBJSON por defecto; aprendizaje federado", "Menos conversiones; despliegue más robusto"],
      [B("3.0 · feb 2025"), "ExtMemQuantileDMatrix: memoria externa rápida en CPU, GPU y distribuida", "Entrenar carteras que no caben en memoria"]],
    note: "Fuente: notas de versión en xgboost.readthedocs.io (changes v2.0 a v3.4)." });
  L.sTable(D, { title: "Innovaciones 2025-2026: versiones 3.1 a 3.4", colW: [2.0, 5.8, 4.33], rowH: 0.82, fsize: 14,
    header: ["Versión", "Innovación", "Relevancia en riesgo de crédito"],
    rows: [[B("3.1 · sep 2025"), "Re-codificador de categorías guardado en el modelo; soporte categórico estable; se eliminan gpu_hist y gpu_id", R("Consistencia entrenamiento–producción")],
      [B("3.2 · feb 2026"), "Árboles vector-leaf ampliados (incluye cuantiles); muestreo basado en gradientes en CPU", "Varios cuantiles en un solo árbol"],
      [B("3.3 · jun 2026"), "Expectiles (reg:expectileerror); categóricas por defecto; TreeSHAP reescrito; RNG serializado; gblinear deprecado", "Reproducibilidad para auditoría; SHAP más estable"],
      [B("3.4 · ago 2026"), "Vector-leaf completo: categóricas, DART, restricciones monotónicas y de interacción", "Multi-salida que cumple restricciones regulatorias"]],
    note: "Todas se prueban en el notebook con la versión 3.4.1." });
  L.sTable(D, { title: "Re-codificador de categorías (3.1) vs. versiones anteriores", colW: [4.2, 2.0, 2.2, 1.8, 2.0], rowH: 0.7, fsize: 14, w: 12.2,
    lead: "Lote de producción de 2025 sin ningún cliente con ocupación \"Accountants\": pandas asigna otros códigos a las categorías restantes.",
    header: ["Pipeline", "AUC (códigos correctos)", "AUC (lote de producción)", "Dif. media de PD", "Clientes con PD distinta en > 1 pp"],
    rows: [[R("Antiguo (≤ 3.0): códigos enteros del lote"), "0,757", R("0,746"), R("2,5 pp"), R("59,9 %")], [G("XGBoost ≥ 3.1: re-codifica por nombre"), "0,757", G("0,757"), G("0,0 pp"), G("0,0 %")]],
    note: "Sin ningún error ni advertencia, el pipeline antiguo asigna la ocupación equivocada a miles de clientes y cambia sus PD. El modelo actual guarda los nombres de las categorías y re-codifica cada lote: un error clásico de MLOps resuelto por diseño (Módulo 12)." });
  L.sImage(D, { title: "El mismo lote, antes y después del re-codificador", img: IMG + "c49_18.png", wide: true,
    points: ["Izquierda: pipeline antiguo; cada punto es un cliente: PD correcta (eje x) vs. PD calculada con los códigos del lote (eje y). Los puntos fuera de la diagonal son errores silenciosos", "Derecha: XGBoost 3.1+: todos los clientes sobre la diagonal"] });
  L.sCards(D, { title: "Otras innovaciones verificadas en código", cols: 3, cards: [
    { h: "Categóricas por defecto (3.3)", t: ["enable_categorical = True sin configurarlo", "device unificado (2.0): el mismo código en CPU o GPU"] },
    { h: "Muestreo reproducible (3.3)", t: ["El estado del generador aleatorio se guarda con el modelo", "Dos entrenamientos con la misma semilla: modelos idénticos", "Requisito de auditoría"] },
    { h: "Cuantiles y expectiles", t: ["Un solo modelo vector-leaf estima los cuantiles 10-90 % del ingreso", "Expectiles (3.3): pérdida cuadrática asimétrica", "Capacidad de pago con incertidumbre"] },
  ] });
  L.sImage(D, { title: "Cuantiles del ingreso en un solo árbol multi-salida", img: IMG + "c52_19.png", wide: true,
    points: ["reg:quantileerror con multi_strategy=\"multi_output_tree\": un árbol, tres cuantiles", "Uso: ingreso conservador (p10) para la RCI, no solo el ingreso medio", "Expectiles 10 % y 90 %: alternativa suave con pérdida cuadrática asimétrica", "Aplicaciones: LGD (Módulo 9), EAD, estrés de capacidad de pago"] });

  D.sec("Laboratorio y cierre");
  L.sLab(D, { notebook: "M04_S04_XGBoost_Derivacion_Aplicacion_e_Innovaciones.ipynb", data: ["hc_application_sintetico.csv · taiwan_default.csv", "XGBoost 3.4.1 · train 2022-23, valid 2024, test 2025"], steps: [
    { h: "Qué es XGBoost", t: "Objetivo en imágenes, familia de modelos, convergencia vs. GB clásico" },
    { h: "Reproducir XGBoost", t: "Búsqueda exacta, faltantes y un modelo de 3 árboles desde cero" },
    { h: "Hiperparámetros", t: "hist vs. exact, barridos, η, scale_pos_weight, búsqueda aleatoria" },
    { h: "PD", t: "Escalera, datos reales, curva de aprendizaje, utilidad, swap set" },
    { h: "Gobierno", t: "Calibración, monotonicidad, TreeSHAP, estabilidad" },
    { h: "Innovaciones y ejercicios", t: "Re-codificador, cuantiles, reproducibilidad; cinco ejercicios" },
  ] });
  L.sTakeaways(D, { title: "Cierre del Módulo 4", items: [
    "CART da el ladrillo; bagging y random forest reducen su varianza; el boosting reduce su sesgo.",
    "XGBoost es boosting de segundo orden con regularización explícita: pesos −G/(H+λ) y ganancia del objetivo.",
    "Se puede reproducir a mano: auditar XGBoost es auditar sumas de g y h.",
    "Su ingeniería (hist, sparsity, GPU, memoria externa) y su robustez a hiperparámetros explican su adopción.",
    "En PD: mejor discriminación, menos malos y más utilidad, con validación temporal, monotonicidad, calibración y SHAP.",
  ], next: "Módulo 5 · CatBoost y el tratamiento de variables categóricas." });
  await L.save(D, OUT);
})();
