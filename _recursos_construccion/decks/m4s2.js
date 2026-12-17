const L = require("./lib2");
const OUT = process.argv[2];
const IMG = "/home/claude/curso/img/m4s2/";
const B = (t, c) => ({ text: t, options: { bold: true, color: c || L.HEX.navy } });

(async () => {
  const D = L.newDeck({ title: "M4 S2 - Ensembles: bootstrap, bagging y random forest", footer: "DataBank Academy · Módulo 4 · Sesión 2 · Ensemble learning: bootstrap, bagging y random forest" });
  D.sec("Apertura");
  L.sTitle(D, { kicker: "MÓDULO 4 · SESIÓN 2 DE 4", title: "Ensemble learning: bootstrap, bagging y random forest",
    subtitle: "Sesgo, varianza y estabilidad: cómo convertir muchos árboles inestables en un modelo de PD estable", meta: "Programa Ejecutivo en Gestión Integral del Riesgo de Crédito Minorista · DataBank Academy · 2027",
    notes: "Referencias: Efron (1979) para el bootstrap; Breiman (1996) Bagging predictors; Breiman (2001) Random forests. El puente hacia el boosting se ve al inicio de la sesión 3." });
  L.sAgenda(D, { items: [
    { t: "Sesgo, varianza, estabilidad y convergencia", d: "Simulación con PD conocida; logística vs. árboles; cartera real", min: 30 },
    { t: "Bootstrap", d: "Historia, problema que resuelve, aplicaciones y cuándo no funciona", min: 25 },
    { t: "Bagging", d: "Cómo se descubrió, por qué funciona, a qué modelos ayuda", min: 25 },
    { t: "Random forest", d: "Decorrelación, fuerza vs. correlación, fortalezas, casos de éxito", min: 30 },
    { t: "Laboratorio", d: "Notebook M04_S02", min: 10, lab: true },
  ] });
  L.sCards(D, { title: "Al terminar la sesión podrás", cols: 2, cards: [
    { h: "Diagnosticar sesgo y varianza", t: "Explicar por qué la logística es estable pero sesgada, y un árbol profundo flexible pero inestable." },
    { h: "Usar el bootstrap con criterio", t: "Construir intervalos para AUC, Gini y KS, y reconocer cuándo el bootstrap falla." },
    { h: "Explicar por qué promediar funciona", t: "Derivar la varianza del bagging, ρσ² + (1 − ρ)σ²/B, y saber a qué modelos ayuda." },
    { h: "Configurar un random forest", t: "Elegir max_features, número de árboles y tamaño de hoja, y leer sus importancias correctamente." },
  ] });

  // ======================================================================= 1. SESGO Y VARIANZA
  L.sSection(D, { num: 1, title: "Sesgo, varianza, estabilidad y convergencia", sub: "El problema que resuelven los ensembles" });
  L.sCards(D, { title: "Cinco conceptos para entender cualquier modelo", cols: 3, cards: [
    { h: "Sesgo", t: ["Cuánto se equivoca el modelo en promedio, sobre todas las muestras posibles", "Aparece si el modelo es demasiado rígido (logística lineal frente a un riesgo en U)"] },
    { h: "Varianza", t: ["Cuánto cambia la PD de un mismo cliente al entrenar con otra muestra", "Aparece si el modelo es demasiado flexible (árbol profundo)"] },
    { h: "Error irreducible", t: ["El default individual es aleatorio aun conociendo la PD verdadera", "Ningún modelo lo elimina"] },
    { h: "Estabilidad", t: ["Pequeños cambios en los datos → pequeños cambios en la PD y en la estructura", "La otra cara de la varianza"] },
    { h: "Convergencia", t: ["Qué pasa cuando n → ∞", "La varianza suele caer; el sesgo de un modelo mal especificado no"] },
    { h: "El compromiso", t: ["Más flexibilidad: menos sesgo, más varianza", "El mejor modelo equilibra ambos"] },
  ] });
  L.sFormula(D, { title: "La descomposición del error", formula: "E_D[ (f̂(x) − f(x))² ] = ( E_D[f̂(x)] − f(x) )² + E_D[ (f̂(x) − E_D[f̂(x)])² ]", tex: "E_D\\big[(\\hat f(x) - f(x))^2\\big] = \\underbrace{\\big(E_D[\\hat f(x)] - f(x)\\big)^2}_{\\text{sesgo}^2} + \\underbrace{E_D\\big[(\\hat f(x) - E_D[\\hat f(x)])^2\\big]}_{\\text{varianza}}", fsize: 21,
    where: [["f(x)", "PD verdadera del cliente con características x"], ["f̂(x)", "PD estimada por un modelo entrenado con la muestra D"], ["E_D", "Promedio sobre todas las muestras D que pudimos haber tenido"], ["1.er término", "Sesgo²: error sistemático"], ["2.º término", "Varianza: error por depender de la muestra"]],
    example: { h: "Cómo lo vemos", t: ["Necesitamos conocer f(x): simulamos una población", "PD verdadera con un pico de riesgo y un escalón", "100 muestras de 3 000 clientes", "Entrenamos cada modelo en cada muestra y comparamos"] } });
  L.sImage(D, { title: "Sesgo y varianza, visibles: 100 muestras, cuatro modelos", img: IMG + "c04_0.png", wide: true,
    points: ["Gris: cada modelo entrenado con otra muestra; azul: su promedio; punteado: la PD verdadera", "Logística lineal: todas las curvas iguales (varianza mínima) pero lejos de la verdad: sesgo alto, no puede dibujar el pico ni el escalón", "Árbol profundo: su promedio sigue a la verdad (sesgo bajo), pero cada árbol es muy ruidoso (varianza alta)"] });
  L.sTable(D, { title: "Sesgo² y varianza de cada modelo (×10⁻⁴)", colW: [3.6, 1.5, 1.5, 1.7], rowH: 0.62, fsize: 15, w: 8.3,
    header: ["Modelo", "Sesgo²", "Varianza", "Error total"],
    rows: [["Logística lineal", B("74,5", L.HEX.crimson), "0,7", "75,2"], ["Árbol de 2 niveles", "35,0", "17,1", "52,0"], [B("Árbol moderado (hojas ≥ 100)", L.HEX.green), "0,4", "19,9", B("20,3", L.HEX.green)], ["Árbol profundo (hojas ≥ 20)", "0,9", B("93,3", L.HEX.crimson), "94,2"]],
    side: ["El error de la logística es casi todo sesgo: más datos no lo arreglan", "El del árbol profundo es casi todo varianza: promediar sí lo arregla", "El árbol moderado equilibra ambos y tiene el menor error; el árbol profundo, solo, es peor que la logística", "Promedio sobre 200 puntos de x; sin contar el error irreducible"] });
  L.sImage(D, { title: "El compromiso sesgo-varianza según la complejidad del árbol", img: IMG + "c06_1.png",
    points: ["Al bajar el mínimo de clientes por hoja (árbol más complejo), el sesgo cae y la varianza sube", "El error total tiene forma de U: óptimo con hojas de ~200 clientes", "La logística lineal (línea punteada) queda por encima del árbol óptimo: su sesgo no se corrige ajustando nada", "La poda por costo-complejidad (S1) busca este mínimo con validación cruzada"] });
  L.sImage(D, { title: "Convergencia: qué pasa con más datos", img: IMG + "c08_2.png", wide: true,
    points: ["Sesgo: la logística mal especificada queda constante con 500 o 30 000 clientes: converge a la respuesta equivocada. El árbol moderado sí se acerca a la verdad", "Varianza: la de la logística cae como 1/n; la de un árbol con tamaño de hoja fijo casi no cae, porque con más datos crea más hojas del mismo tamaño", "Por eso la logística necesita que el analista especifique la forma (WoE, splines, Módulo 3) y los árboles no"] });
  L.sTable(D, { title: "En la cartera real: ¿cuánto cambia la PD si cambia la muestra?", colW: [3.5, 2.4, 1.9, 2.1], rowH: 0.6, fsize: 14, w: 9.9,
    header: ["Modelo (30 submuestras de 15 000)", "Desv. media de la PD", "AUC 2025 medio", "Desv. del AUC"],
    rows: [[B("Logística (12 variables)", L.HEX.green), B("0,60 pp", L.HEX.green), "0,729", "0,002"], ["Árbol de profundidad 2", "1,71 pp", "0,686", "0,008"], ["Árbol de profundidad 6", "4,02 pp", "0,709", "0,006"], ["Árbol de profundidad 10", "7,28 pp", "0,662", "0,009"], [B("Árbol sin límite", L.HEX.crimson), B("9,33 pp", L.HEX.crimson), "0,637", "0,010"]],
    note: "Sin conocer la PD verdadera no se puede medir el sesgo, pero sí la varianza: la PD de los mismos 500 clientes de 2025 con modelos entrenados en submuestras distintas." });
  L.sImage(D, { title: "Estabilidad de la PD: logística vs. árbol sin límite", img: IMG + "c10_3.png",
    points: ["Cada punto es un cliente de 2025: su PD con un modelo entrenado en la muestra A (eje x) y en la muestra B (eje y)", "Logística: correlación 0,99; la PD casi no depende de la muestra", "Árbol sin límite: correlación 0,40; el mismo cliente puede tener PD de 0 % con una muestra y 40 % con otra", "Para un comité, una PD que cambia así en cada recalibración es inaceptable"] });
  L.sImage(D, { title: "Estabilidad de la estructura: reglas y coeficientes", img: IMG + "c11_4.png", wide: true,
    points: ["50 árboles de profundidad 3, cada uno con 3 000 clientes distintos: la raíz es siempre EXT2, pero su umbral va de 0,23 a 0,60, y la variable del segundo nivel cambia de una muestra a otra", "Logística: las variables importantes mantienen el signo en todas las muestras; solo las débiles cambian de signo"] });
  L.sCompare(D, { title: "Logística vs. árbol: dónde está el error de cada uno", left: { h: "Logística", icon: "L", items: ["Sesgo alto si la forma no es lineal en el logit", "Varianza baja: PD y coeficientes estables", "Converge a la respuesta equivocada si está mal especificada", "Remedio: especificar la forma (WoE, splines)", "Promediarla no ayuda"] },
    right: { h: "Árbol profundo", icon: "Á", items: ["Sesgo bajo: se adapta a cualquier forma", "Varianza alta: PD, umbrales y reglas cambian con la muestra", "El sesgo baja con n si crece con los datos", "Remedio: podar (S1) o promediar muchos árboles", "Candidato ideal para bagging y random forest"] },
    verdict: "si el error de un modelo es varianza, se reduce promediando; si es sesgo, hay que cambiar el modelo." });
  L.sCode(D, { title: "La simulación en código", left: { h: "Generar muestras y entrenar", size: 11.5, code: "def f_true(x):   # PD verdadera conocida\n    return sigm(-3 + 2.5*np.exp(-((x-.25)/.08)**2)\n                + 1.5*(x > 0.7))\n\ndef muestra(n, seed):\n    r = np.random.default_rng(seed)\n    x = r.uniform(0, 1, n)\n    return x, (r.random(n) < f_true(x)).astype(int)\n\nxg = np.linspace(0, 1, 200)\nP = np.array([\n    DecisionTreeClassifier(min_samples_leaf=20)\n    .fit(x[:, None], y)\n    .predict_proba(xg[:, None])[:, 1]\n    for x, y in (muestra(3000, s) for s in range(100))])" },
    right: { h: "Medir sesgo² y varianza", size: 11.5, code: "def sesgo_varianza(P):\n    # P: (muestras × puntos) de PD predicha\n    sesgo2 = ((P.mean(0) - f_true(xg))**2).mean()\n    varianza = P.var(0).mean()\n    return sesgo2, varianza\n\n# en la cartera real (sin f verdadera):\n# solo la varianza\nP_real = np.array([\n    modelo().fit(X[i], y[i]).predict_proba(X_ref)[:, 1]\n    for i in submuestras])\ndesv_pd = P_real.std(0).mean()" } });

  // ======================================================================= 2. BOOTSTRAP
  L.sSection(D, { num: 2, title: "Bootstrap", sub: "Simular nuevas muestras a partir de la que tenemos" });
  L.sTimeline(D, { title: "Historia del remuestreo", events: [
    { y: "1949-1958", h: "Jackknife", t: "Quenouille y Tukey: recalcular el estadístico dejando fuera un caso a la vez; sesgo y error estándar." },
    { y: "1979", h: "Bootstrap", t: "Efron, \"Bootstrap methods: another look at the jackknife\" (Annals of Statistics): remuestrear con reemplazo." },
    { y: "1987", h: "Intervalos BCa", t: "Efron: intervalos corregidos por sesgo y asimetría." },
    { y: "1989", h: "Bootstrap por bloques", t: "Künsch: remuestrear bloques para datos dependientes (series de tiempo)." },
    { y: "1993", h: "El libro", t: "Efron y Tibshirani, An Introduction to the Bootstrap: el bootstrap se vuelve estándar." },
    { y: "1996-2001", h: "Para construir modelos", t: "Breiman: bagging y random forest usan el bootstrap para crear modelos distintos." },
  ], note: "el bootstrap reemplazó fórmulas por cómputo: cualquier estadístico, por complejo que sea, tiene una distribución muestral estimable." });
  L.sFormula(D, { title: "Qué problema resuelve y cómo funciona", formula: "P(caso i no elegido) = (1 − 1/n)ⁿ → e⁻¹ ≈ 0,368", tex: "P(\\text{caso } i \\text{ no elegido}) = \\Big(1 - \\frac{1}{n}\\Big)^{n} \\;\\to\\; e^{-1} \\approx 0{,}368", fsize: 30,
    where: [["El problema", "Para la media existe s/√n; para el AUC, el KS, una mediana o una diferencia de AUC no hay fórmulas simples"], ["La idea", "Tratar la muestra como si fuera la población y extraer de ella muchas muestras de tamaño n con reemplazo"], ["63,2 %", "Fracción esperada de clientes distintos en cada muestra bootstrap"], ["OOB", "El 36,8 % no elegido: fuera de bolsa, una validación gratuita"]],
    example: { h: "Verificación", t: ["Fracción distinta simulada: 0,6322", "Teoría: 1 − e⁻¹ = 0,6321", "(1−1/n)ⁿ: n = 5 → 0,328; n = 100 → 0,366; n = 10 000 → 0,368"] } });
  L.sImage(D, { title: "La mecánica: con reemplazo, unos se repiten y otros quedan fuera", img: IMG + "c13_5.png", wide: true,
    points: ["Izquierda: 10 clientes y 5 muestras bootstrap; algunos aparecen 2, 3 o 4 veces y otros 0 veces (fuera de bolsa, en rojo)", "Derecha: la probabilidad de quedar fuera converge rápido a e⁻¹ = 36,8 % al crecer n"] });
  L.sTable(D, { title: "Aplicación: intervalos de confianza para la validación (logística, 2025)", colW: [3.4, 1.6, 2.2, 2.3], rowH: 0.6, fsize: 14, w: 9.5,
    header: ["Métrica", "Estimación", "Error estándar bootstrap", "IC 95 %"],
    rows: [["AUC", "0,731", "0,009", "[0,713; 0,746]"], ["Gini", "0,461", "0,018", "[0,427; 0,492]"], ["KS", "0,348", "0,016", "[0,320; 0,380]"], [B("ΔAUC logística − árbol podado"), B("+0,012"), "0,006", B("[0,001; 0,024]", L.HEX.green)]],
    side: ["500 réplicas bootstrap de los clientes de 2025", "AUC: error estándar analítico (Hanley y McNeil, 1982) 0,0099 vs. bootstrap 0,0088", "El KS no tiene una fórmula simple: el bootstrap la reemplaza", "Bootstrap pareado: P(ΔAUC ≤ 0) = 2,2 % → la ventaja de la logística es significativa"] });
  L.sImage(D, { title: "Las distribuciones bootstrap de las métricas", img: IMG + "c15_6.png", wide: true,
    points: ["Cada histograma tiene 500 réplicas; las líneas rojas son los percentiles 2,5 % y 97,5 % (intervalo percentil)", "El intervalo de la diferencia de AUC no incluye el cero: la comparación de modelos se hace sobre los mismos clientes (bootstrap pareado)"] });
  L.sCards(D, { title: "Aplicaciones del bootstrap en riesgo de crédito", cols: 3, cards: [
    { h: "Validación", t: ["IC de AUC, Gini, KS", "Comparar modelos sobre los mismos clientes"] },
    { h: "Calibración", t: ["IC de la tasa de malos por grado o banda", "Complemento de Jeffreys y Vasicek (M3)"] },
    { h: "Selección de variables", t: ["Estabilidad de coeficientes y de la selección", "Stability selection (M3, S2)"] },
    { h: "Pérdidas", t: ["Incertidumbre de la pérdida esperada", "Percentiles de pérdida de la cartera (con cuidado)"] },
    { h: "Construir modelos", t: ["Bagging y random forest", "Validación OOB gratuita"] },
    { h: "Inferencia sin fórmulas", t: ["Medianas, ratios, métricas de negocio", "Cualquier estadístico calculable"] },
  ] });
  L.sImage(D, { title: "Cuándo el bootstrap no funciona", img: IMG + "c17_7.png", wide: true,
    points: ["(a) Extremos: el 63 % de las réplicas repite exactamente el máximo observado; el bootstrap no puede \"imaginar\" valores más allá de la muestra", "(b) Muestras pequeñas y asimétricas: el IC 95 % de la media de una pérdida lognormal cubre solo 77 % con n = 10 y 87 % con n = 100", "(c) Datos dependientes: la tasa de malos mensual tiene autocorrelación 0,87; el bootstrap ingenuo subestima el error a la mitad (0,31 vs. 0,66 pp por bloques)"] });
  L.sTable(D, { title: "Cuándo usarlo y cuándo no", colW: [3.2, 4.6, 4.33], rowH: 0.7, fsize: 13,
    header: ["Situación", "Qué pasa", "Alternativa"],
    rows: [[B("Estadísticos extremos"), "Máximo, mínimo, percentil 99,9 con pocos datos: las réplicas no superan el máximo observado", "Teoría de valores extremos; m-out-of-n bootstrap"], [B("Muestras pequeñas y asimétricas"), "LGD o pérdidas de pocos castigos: intervalos que cubren menos de lo nominal", "BCa, bootstrap studentizado, más datos"],
      [B("Datos dependientes"), "Cosechas, series de tiempo, varios créditos por cliente: subestima el error", "Bootstrap por bloques o por conglomerados"], [B("Población distinta"), "Solo representa la muestra que se tiene; no anticipa el cambio de ciclo", "Validación fuera de tiempo; no hay sustituto"],
      [B("Datos con selección"), "Solo aprobados: replica el sesgo de selección", "Inferencia de rechazados (Módulo 8)"], [B("Funciona bien", L.HEX.green), "Estadísticos suaves (medias, AUC, Gini, KS, coeficientes) con datos independientes y n moderado o grande", "—"]] });
  L.sCode(D, { title: "El bootstrap en código", left: { h: "IC percentil de AUC, KS y ΔAUC", code: "B = 500\nidx = [rng.integers(0, n, n) for _ in range(B)]\nboot = pd.DataFrame([{\n    \"AUC\": roc_auc_score(y[i], p_lr[i]),\n    \"KS\": ks(y[i], p_lr[i]),\n    \"dAUC\": roc_auc_score(y[i], p_lr[i])\n            - roc_auc_score(y[i], p_arbol[i])}\n    for i in idx])        # mismos clientes: pareado\nboot.quantile([.025, .975])\n(boot.dAUC <= 0).mean()   # p-valor aproximado" },
    right: { h: "Bootstrap por bloques (datos dependientes)", code: "def bloques(serie, L, seed):\n    r = np.random.default_rng(seed)\n    T = len(serie)\n    ini = r.integers(0, T - L + 1,\n                     int(np.ceil(T / L)))\n    return np.concatenate(\n        [serie[i:i + L] for i in ini])[:T]\n\nse = np.std([bloques(tasa_mensual, 6, s).mean()\n             for s in range(2000)])" } });

  // ======================================================================= 3. BAGGING
  L.sSection(D, { num: 3, title: "Bagging", sub: "Bootstrap aggregating (Breiman, 1996)" });
  L.sFlow(D, { title: "Cómo se descubrió y cómo funciona", steps: [
    { h: "El problema", t: ["Breiman estudiaba procedimientos inestables: árboles, stepwise, redes", "Un cambio pequeño en los datos → un modelo muy distinto"] },
    { h: "La idea (1994-1996)", t: ["Si el procedimiento es inestable, entrenarlo en muchas muestras bootstrap", "\"Bagging predictors\", Machine Learning, 1996"] },
    { h: "1. Remuestrear", t: ["B muestras bootstrap de los n clientes", "Cada una deja fuera ~36,8 % (OOB)"] },
    { h: "2. Entrenar", t: ["Un árbol profundo por muestra, sin podar", "Bajo sesgo, alta varianza"] },
    { h: "3. Agregar", t: ["PD = promedio de las PD de los árboles", "Clasificación: voto"] },
  ], note: "Breiman mostró que el bagging mejora a los procedimientos inestables y casi no cambia a los estables (regresión lineal, logística)." });
  L.sFormula(D, { title: "Por qué promediar funciona, y hasta dónde", formula: "Var( (1/B) Σ_b f̂_b(x) ) = ρσ² + (1 − ρ) σ² / B", tex: "\\text{Var}\\Big(\\frac{1}{B}\\sum_b \\hat f_b(x)\\Big) = \\rho\\,\\sigma^2 + \\frac{1-\\rho}{B}\\,\\sigma^2", fsize: 30,
    where: [["f̂_b", "Árbol profundo entrenado en la muestra bootstrap b"], ["σ²", "Varianza de un árbol individual"], ["ρ", "Correlación entre las predicciones de dos árboles"], ["Sesgo", "E[promedio] = E[un árbol]: el sesgo no cambia"], ["B → ∞", "El segundo término desaparece; queda el piso ρσ²"]],
    example: { h: "Conexión con la sección 1", t: ["Bagging ataca la varianza, no el sesgo", "Por eso se promedian árboles profundos (bajo sesgo)", "Promediar logísticas no ayuda: su error es sesgo", "Para bajar el piso hay que reducir ρ → random forest"] } });
  L.sSteps(D, { title: "Calculémoslo juntos: la varianza de un promedio de árboles",
    datos: { h: "Supuestos", lines: ["B árboles", "Cada uno con varianza σ²", "Correlación ρ entre dos árboles cualesquiera", "En la cartera: ρ = 0,42"] },
    steps: [
      { label: "Varianza de un promedio", tex: "\\text{Var}\\Big(\\frac1B\\sum_b \\hat f_b\\Big) = \\frac{1}{B^2}\\Big[\\sum_b \\text{Var}(\\hat f_b) + \\sum_{b\\neq c} \\text{Cov}(\\hat f_b, \\hat f_c)\\Big]" },
      { label: "Sustituyo varianzas y covarianzas", tex: "= \\frac{1}{B^2}\\big[B\\sigma^2 + B(B-1)\\rho\\sigma^2\\big]" },
      { label: "Simplifico", tex: "= \\rho\\sigma^2 + \\frac{1-\\rho}{B}\\,\\sigma^2" },
      { label: "Con muchos árboles", tex: "B \\to \\infty \\;\\Rightarrow\\; \\text{Var} \\to \\rho\\sigma^2 = 0{,}42\\,\\sigma^2" } ],
    result: "Promediar elimina la parte independiente; el piso ρσ² solo baja si los árboles se parecen menos (random forest)." });
  L.sImage(D, { title: "La prueba con la PD verdadera: el bagging junta las curvas", img: IMG + "c19_8.png", wide: true,
    points: ["Izquierda: un árbol profundo por muestra; centro: bagging de 100 árboles por muestra. Las curvas se juntan alrededor de la PD verdadera", "Derecha: el bagging reduce mucho la varianza del árbol (de 91,8 a 58,6 × 10⁻⁴, −36 %) y deja el sesgo casi igual; en la logística no cambia nada"] });
  L.sTable(D, { title: "Sesgo² y varianza: árbol vs. bagging, logística vs. bagging (×10⁻⁴)", colW: [4.2, 1.6, 1.6, 1.8], rowH: 0.62, fsize: 15, w: 9.2,
    header: ["Modelo", "Sesgo²", "Varianza", "Error total"],
    rows: [["Árbol profundo (hojas ≥ 20)", "2,7", B("91,8", L.HEX.crimson), "94,5"], [B("Bagging de 100 árboles profundos", L.HEX.green), "1,7", B("58,6", L.HEX.green), B("60,3", L.HEX.green)], ["Logística lineal", "74,5", "0,7", "75,2"], ["Bagging de 25 logísticas", "74,5", "0,8", "75,3"]],
    side: ["El bagging recorta la varianza del árbol y no toca su sesgo", "No la elimina: los árboles entrenados con muestras de la misma muestra están correlacionados (piso ρσ²)", "Promediar logísticas no cambia nada: procedimiento estable, error de sesgo"] });
  L.sImage(D, { title: "Bagging desde cero en la cartera de consumo", img: IMG + "c21_9.png", wide: true,
    points: ["100 árboles profundos (hojas ≥ 50), implementación propia (47 s): cada cliente quedó fuera de bolsa en 36,8 árboles. AUC OOB 0,739; AUC 2025 0,744 (scikit-learn: 0,747)", "Con ρ = 0,42 la varianza de la PD cae rápido hasta B ≈ 20 y luego se acerca al piso ρσ²: más árboles nunca empeoran, solo dejan de mejorar"] });
  L.sTable(D, { title: "¿A quién ayuda el bagging? Modelos estables vs. inestables", colW: [4.0, 2.0, 2.3, 1.6], rowH: 0.66, fsize: 15, w: 9.9,
    header: ["Modelo base", "AUC 2025 solo", "AUC 2025 con bagging", "Ganancia"],
    rows: [["Logística", "0,731", "0,730", "−0,001"], ["Árbol de profundidad 3", "0,713", "0,734", "+0,020"], ["Árbol profundo (hojas ≥ 50)", "0,679", "0,747", B("+0,067", L.HEX.green)], [B("Árbol sin límite (hojas ≥ 1)"), B("0,542", L.HEX.crimson), "0,716", B("+0,175", L.HEX.green)]],
    note: "Cuanto más inestable el modelo base, más gana. El árbol de profundidad 3 gana poco porque su error es sobre todo sesgo; la logística no gana nada porque es estable. Bagging con 100 árboles (30 logísticas)." });
  L.sCode(D, { title: "Bagging en código", left: { h: "Desde cero, con validación OOB", size: 11.5, code: "def bagging(X, y, Xt, B=100, **kw):\n    n = len(y); pred = np.zeros((B, len(Xt)))\n    oob_sum, oob_cnt = np.zeros(n), np.zeros(n)\n    for b in range(B):\n        idx = rng.integers(0, n, n)          # bootstrap\n        oob = np.setdiff1d(np.arange(n), idx)\n        t = DecisionTreeClassifier(**kw).fit(\n            X[idx], y[idx])\n        pred[b] = t.predict_proba(Xt)[:, 1]\n        oob_sum[oob] += t.predict_proba(X[oob])[:, 1]\n        oob_cnt[oob] += 1\n    return pred.mean(0), oob_sum / oob_cnt" },
    right: { h: "Con scikit-learn", size: 11.5, code: "from sklearn.ensemble import BaggingClassifier\n\nbag = BaggingClassifier(\n    DecisionTreeClassifier(min_samples_leaf=50),\n    n_estimators=100,\n    max_samples=1.0,       # tamaño de cada muestra\n    bootstrap=True,        # con reemplazo\n    oob_score=True,        # validación OOB\n    n_jobs=-1, random_state=0)\nbag.fit(X_dev, y_dev)\npd_2025 = bag.predict_proba(X_oot)[:, 1]\nbag.oob_decision_function_[:, 1]  # PD OOB" } });

  // ======================================================================= 4. RANDOM FOREST
  L.sSection(D, { num: 4, title: "Random forest", sub: "Decorrelacionar los árboles (Breiman, 2001)" });
  L.sFlow(D, { title: "Qué es un random forest y qué lo diferencia del bagging", steps: [
    { h: "Antecedentes", t: ["Ho (1995): random decision forests", "Amit y Geman (1997): randomized trees", "Breiman (2001) une ambas ideas con el bagging"] },
    { h: "1. Bootstrap", t: ["Igual que el bagging: una muestra por árbol"] },
    { h: "2. Sorteo de variables", t: ["En cada nodo solo se evalúan m < p variables al azar (max_features)", "Por defecto m = √p"] },
    { h: "3. Árboles profundos", t: ["Sin podar; hojas pequeñas"] },
    { h: "4. Promedio", t: ["PD = promedio de los árboles", "OOB e importancias incluidas"] },
  ], note: "con una variable dominante (EXT2), en el bagging todos los árboles empiezan igual y se parecen (ρ alta). El sorteo obliga a muchos nodos a explorar otras variables: los árboles se decorrelacionan." });
  L.sFormula(D, { title: "Por qué funciona: fuerza vs. correlación (Breiman, 2001)", formula: "PE* ≤ ρ̄ (1 − s²) / s²", tex: "PE^{*} \\le \\bar\\rho\\,\\frac{1 - s^2}{s^2}", fsize: 34,
    where: [["PE*", "Error de generalización del bosque"], ["s", "Fuerza: precisión de los árboles individuales"], ["ρ̄", "Correlación media entre los árboles"], ["max_features ↓", "ρ̄ baja (bueno) pero s también baja (malo)"], ["Teorema 1.2", "Al agregar árboles, el error converge: no hay sobreajuste por número de árboles"]],
    example: { h: "En el caso", t: ["max_features = 1: ρ 0,38, AUC de un árbol 0,658", "max_features = 3: ρ 0,48, AUC de un árbol 0,679 → bosque 0,750", "max_features = 12 (bagging): ρ 0,48, bosque 0,747"] } });
  L.sTable(D, { title: "max_features: el parámetro que controla ρ", colW: [2.2, 1.9, 2.2, 1.7, 1.8], rowH: 0.58, fsize: 14, w: 9.8,
    header: ["max_features", "ρ entre árboles", "AUC de un árbol", "AUC OOB", "AUC 2025"],
    rows: [["1", "0,378", "0,658", "0,747", "0,742"], ["2", "0,464", "0,675", "0,750", "0,747"], [B("3 (≈ √12)", L.HEX.green), "0,481", "0,679", B("0,751"), B("0,750", L.HEX.green)], ["6", "0,493", "0,679", "0,747", "0,749"], ["12 (= bagging)", "0,483", "0,675", "0,745", "0,747"]],
    note: "200 árboles, hojas ≥ 50, 12 variables. El óptimo suele estar cerca de √p en clasificación; con una variable dominante, forzar m pequeño obliga a explorar las demás." });
  L.sImage(D, { title: "Fuerza, correlación y la variable de la raíz", img: IMG + "c24_10.png", wide: true,
    points: ["Izquierda: al bajar max_features baja la correlación (rojo) pero también la fuerza de cada árbol (oro); el AUC del bosque (azul) es máximo en un punto intermedio", "Derecha: en el bagging todos los árboles empiezan con EXT2; en el random forest la raíz se reparte entre EXT2, EXT3, edad, RCI y otras: árboles distintos"] });
  L.sImage(D, { title: "Más árboles nunca empeoran: el AUC converge", img: IMG + "c26_11.png",
    points: ["El AUC sube rápido hasta ~100 árboles y luego se estabiliza (teorema 1.2 de Breiman)", "El AUC OOB (línea continua) sigue de cerca al de 2025: validación interna casi gratuita", "El random forest supera al bagging con cualquier número de árboles", "En producción: 300-1 000 árboles; el límite es el tiempo, no el sobreajuste"] });
  L.sImage(D, { title: "Robustez a variables irrelevantes: el costo del sorteo", img: IMG + "c28_12.png",
    points: ["Agregamos hasta 60 variables de ruido puro a las 12 reales", "Árbol y bagging casi no se afectan: en cada nodo evalúan todas las variables y eligen una real", "El random forest pierde casi un punto (0,750 → 0,741) y queda por debajo del bagging: con 72 candidatas y 8 sorteadas por nodo, muchos nodos solo ven ruido", "Lección: con muchas candidatas irrelevantes, depurar variables o subir max_features"] });
  L.sImage(D, { title: "Importancia de variables: impureza (MDI) vs. permutación", img: IMG + "c30_13.png", wide: true,
    points: ["Agregamos 5 variables de ruido puro (rojo): la importancia MDI les asigna 15 % del total, más que a variables reales como el monto o el ingreso", "La importancia por permutación en 2025 las deja en cero: mide el aporte real a la discriminación fuera de tiempo", "Para gobierno de modelos: reportar permutación fuera de tiempo (y SHAP, Módulo 7)"] });
  L.sTable(D, { title: "Comparación fuera de tiempo (2025)", colW: [4.1, 1.5, 1.4, 1.4, 1.4, 1.5], rowH: 0.62, fsize: 14, w: 11.3,
    header: ["Modelo (12 variables)", "AUC 2025", "Brier", "Log-loss", "PD media", "Segundos"],
    rows: [["Árbol podado (1 árbol)", "0,718", "0,0537", "0,209", "7,98 %", "0,5"], ["Logística (variables crudas)", "0,731", "0,0543", "0,210", "8,18 %", "0,0"], ["Bagging (100 árboles)", "0,747", "0,0526", "0,203", "8,02 %", "15,1"],
      [B("Random forest (300 árboles)", L.HEX.green), B("0,750", L.HEX.green), B("0,0521", L.HEX.green), B("0,202", L.HEX.green), "8,04 %", "12,6"]],
    note: "Tasa observada 2025: 5,86 %; todos sobreestiman la PD de un año benigno y deben recalibrarse (Módulo 3). La logística sobre WoE del Módulo 3 (0,772) sigue siendo un rival fuerte en esta cartera." });
  L.sImage(D, { title: "Calibración del random forest", img: IMG + "c32_14.png",
    points: ["Todos los modelos quedan bajo la diagonal: sobreestiman la PD de 2025 en todos los deciles", "El random forest promedia PD de hojas: tiende a comprimir las probabilidades extremas hacia el centro", "Antes de usar su PD para precio o provisiones: recalibrar (intercepto, Platt o isotónica; Módulo 3)"] });
  L.sTable(D, { title: "Los hiperparámetros del random forest", colW: [3.0, 4.3, 4.83], rowH: 0.66, fsize: 13,
    header: ["Parámetro", "Qué controla", "Recomendación práctica"],
    rows: [[B("n_estimators"), "Número de árboles", "300-1 000; más nunca empeora, solo cuesta tiempo"], [B("max_features"), "Variables sorteadas por nodo (decorrelación)", "√p; probar p/3 y log₂p; subir si hay mucho ruido"],
      [B("min_samples_leaf / max_depth"), "Tamaño de las hojas (varianza y calibración)", "Hojas de 20-100 clientes en PD; árboles profundos"], [B("max_samples"), "Tamaño de cada muestra bootstrap", "50-100 %; menor = árboles más distintos y más rápido"],
      [B("class_weight"), "Costos o desbalance", "\"balanced_subsample\" o pesos L/m; recalibrar después"], [B("oob_score"), "Validación fuera de bolsa", "Activar siempre"]] });
  L.sCode(D, { title: "Random forest en código", left: { h: "Entrenar y validar", code: "from sklearn.ensemble import RandomForestClassifier\n\nrf = RandomForestClassifier(\n    n_estimators=300,\n    max_features=\"sqrt\",      # √12 ≈ 3\n    min_samples_leaf=50,\n    oob_score=True,\n    n_jobs=-1, random_state=0)\nrf.fit(X_dev, y_dev)\nrf.oob_decision_function_[:, 1]   # PD OOB\npd_2025 = rf.predict_proba(X_oot)[:, 1]" },
    right: { h: "Curva por número de árboles e importancia", code: "rf = RandomForestClassifier(n_estimators=5,\n    warm_start=True, oob_score=True,\n    max_features=3, min_samples_leaf=50)\nfor k in [5, 25, 100, 400]:\n    rf.set_params(n_estimators=k).fit(X, y)\n    print(k, roc_auc_score(y,\n          rf.oob_decision_function_[:, 1]))\n\nfrom sklearn.inspection import permutation_importance\nperm = permutation_importance(rf, X_oot, y_oot,\n    scoring=\"roc_auc\", n_repeats=5)" } });
  L.sTable(D, { title: "Uno de los algoritmos más usados del mundo: investigación", colW: [3.3, 1.9, 6.93], rowH: 0.55, fsize: 11.5,
    header: ["Estudio", "Área", "Resultado"],
    rows: [[B("Breiman (2001), Machine Learning"), "Método", "Uno de los artículos más citados del aprendizaje automático: más de 126 000 citas hasta 2024"],
      [B("Fernández-Delgado et al. (2014), JMLR"), "Benchmark general", "179 clasificadores de 17 familias en 121 bases de datos: el random forest fue la familia con más probabilidad de ser la mejor (94,1 % de la exactitud máxima)*"],
      [B("Lessmann, Baesens, Seow y Thomas (2015), EJOR"), "Credit scoring", "41 clasificadores en 8 bases de crédito: los ensembles heterogéneos lideran y los autores recomiendan el random forest como benchmark para nuevos modelos"],
      [B("Díaz-Uriarte y Alvarez de Andrés (2006), BMC Bioinformatics"), "Genómica", "Clasificación de microarreglos y selección de genes: rendimiento comparable a los mejores métodos con conjuntos de genes mucho menores"],
      [B("Cutler et al. (2007), Ecology"), "Ecología", "Especies invasoras, líquenes raros y nidos: alta precisión e interacciones complejas sin especificarlas"],
      [B("Wager y Athey (2018), JASA"), "Economía causal", "Causal forests: efectos heterogéneos de tratamientos con intervalos de confianza válidos (medicina personalizada, políticas)"],
      [B("Grinsztajn et al. (2022), NeurIPS"), "Datos tabulares", "En 45 bases tabulares, los modelos de árboles (random forest, XGBoost) superan al deep learning"]],
    note: "* Wainberg et al. (2016, JMLR) mostraron que la ventaja del random forest sobre los siguientes métodos no es estadísticamente significativa: es de los mejores, no necesariamente el mejor." });
  L.sTable(D, { title: "Uno de los algoritmos más usados del mundo: industria", colW: [3.2, 8.93], rowH: 0.78, fsize: 13,
    header: ["Caso", "Cómo se usa el random forest"],
    rows: [[B("Microsoft Kinect (Xbox 360)"), "Shotton et al. (CVPR 2011): un bosque de decisión aleatorio clasifica cada píxel de la imagen de profundidad en una parte del cuerpo, en tiempo real. Es un componente central del reconocimiento de postura de Kinect"],
      [B("Teledetección y agricultura"), "Mapas de cobertura terrestre, cultivos y bosques con imágenes satelitales; Belgiu y Drăguţ (2016) documentan su adopción masiva por su precisión, manejo de alta dimensionalidad y multicolinealidad"],
      [B("Banca: fraude"), "Modelo de referencia para detectar transacciones fraudulentas y para generar reglas antifraude a partir de árboles (p. ej., Computers & Security, 2022)"],
      [B("Banca: riesgo de crédito"), "Modelo retador (challenger) del scorecard en originación y comportamiento; segmentación y detección de interacciones; el benchmark recomendado por Lessmann et al. (2015)"],
      [B("Salud y ciencia de datos"), "Diagnóstico, selección de biomarcadores, competencias de datos tabulares: suele ser la primera línea de base por su robustez y poco ajuste"]] });
  L.sCompare(D, { title: "Fortalezas y debilidades del random forest", left: { h: "Fortalezas", icon: "+", items: ["Gran discriminación con poco ajuste de hiperparámetros", "No sobreajusta al agregar árboles; validación OOB gratuita", "Captura no linealidades e interacciones; sin escalado ni WoE", "Paralelizable; robusto a multicolinealidad", "Importancias y dependencias parciales para interpretar"] },
    right: { h: "Debilidades", icon: "−", items: ["Caja más negra que un scorecard: requiere SHAP (Módulo 7)", "PD comprimidas: necesita recalibración", "Sensible a muchas variables irrelevantes (sorteo)", "Importancia MDI sesgada; usar permutación", "Pesado en producción (cientos de árboles); en tabulares, el boosting suele ganarle"] },
    verdict: "el random forest es la mejor línea de base para datos tabulares; en esta cartera supera al árbol y al bagging, pero aún no a la logística sobre WoE." });
  L.sQuestion(D, { q: "Un random forest con 300 árboles mejora 3 puntos de AUC sobre un árbol. ¿Qué le preguntaría el área de validación antes de aprobarlo?",
    hint: "explicabilidad de un rechazo individual, calibración de la PD, estabilidad fuera de tiempo, costo computacional en producción y cómo se monitorea." });

  D.sec("Laboratorio y cierre");
  L.sLab(D, { notebook: "M04_S02_Ensembles_Bootstrap_Bagging_y_Random_Forest.ipynb", data: ["hc_application_sintetico.csv", "Simulación con PD conocida", "Desarrollo 2022-2024, fuera de tiempo 2025"], steps: [
    { h: "Sesgo y varianza", t: "100 muestras, compromiso por complejidad, convergencia, estabilidad en la cartera" },
    { h: "Bootstrap", t: "63,2 %, IC de AUC/Gini/KS, comparación pareada, cuándo falla" },
    { h: "Bagging", t: "Simulación con PD verdadera, desde cero, modelos estables vs. inestables" },
    { h: "Random forest", t: "max_features, fuerza vs. correlación, convergencia, ruido, importancias, calibración" },
  ] });
  L.sTakeaways(D, { items: [
    "El error de un modelo es sesgo + varianza: la logística es estable pero sesgada si la forma no es lineal; el árbol profundo es flexible pero inestable.",
    "El bootstrap reemplaza fórmulas por cómputo para AUC, KS o diferencias de modelos; falla con extremos, muestras pequeñas y datos dependientes.",
    "El bagging reduce la varianza sin tocar el sesgo: ayuda a modelos inestables (árboles) y no a los estables (logística).",
    "Random forest decorrelaciona los árboles sorteando variables; equilibra fuerza y correlación con max_features.",
    "Es una de las mejores líneas de base del mundo para datos tabulares, pero requiere recalibración y explicabilidad.",
  ], next: "Sesión 3 · Del bagging al boosting y gradient boosting (Friedman, 2001)." });
  await L.save(D, OUT);
})();
