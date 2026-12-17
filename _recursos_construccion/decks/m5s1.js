const L = require("./lib2");
const OUT = process.argv[2];
const IMG = "/home/claude/curso/img/m5s1/";
const B = (t, c) => ({ text: t, options: { bold: true, color: c || L.HEX.navy } });
const G = L.HEX.green, R = L.HEX.crimson;

(async () => {
  const D = L.newDeck({ title: "M5 S1 - CatBoost: target statistics y ordered boosting", footer: "DataBank Academy · Módulo 5 · Sesión 1 · CatBoost: categóricas, target statistics y ordered boosting" });
  D.sec("Apertura");
  L.sTitle(D, { kicker: "MÓDULO 5 · SESIÓN 1 DE 2", title: "CatBoost: variables categóricas, target statistics y ordered boosting",
    subtitle: "Prokhorenkova et al. (2018), \"CatBoost: unbiased boosting with categorical features\", NeurIPS · arXiv 1706.09516", meta: "Programa Ejecutivo en Gestión Integral del Riesgo de Crédito Minorista · DataBank Academy · 2027",
    notes: "La idea central del paper: tanto la codificación de categóricas por tasa de malos como el boosting clásico sufren la misma fuga de información (target leakage). La solución también es la misma: usar solo el pasado en una permutación aleatoria." });
  L.sAgenda(D, { items: [
    { t: "De XGBoost a CatBoost", d: "Qué dejó pendiente XGBoost; historia de CatBoost y Yandex", min: 10 },
    { t: "Categóricas de alta cardinalidad", d: "One-hot, WoE, CART y XGBoost nativo: cómo lo hacen y dónde fallan", min: 15 },
    { t: "Target statistics", d: "Greedy, holdout, leave-one-out y ordenada: ejemplos, gráficos y código", min: 25 },
    { t: "Efecto en la PD", d: "AUC, importancia, calibración, segmentos y valor de negocio", min: 15 },
    { t: "Prediction shift y ordered boosting", d: "El sesgo en datos reales, teorema 1, algoritmo 1 desde cero", min: 30 },
    { t: "CatBoost en la cartera y ejercicios", d: "Comparación final, niveles nuevos y fortalezas", min: 25, lab: true },
  ] });
  L.sCards(D, { title: "Al terminar la sesión podrás", cols: 2, cards: [
    { h: "Explicar por qué existe CatBoost", t: "Qué debilidades de XGBoost y de los modelos clásicos ataca, y de dónde viene." },
    { h: "Codificar categóricas sin fuga", t: "Programar las cuatro target statistics, elegir la que no filtra el target y compararla con WoE, one-hot y XGBoost nativo." },
    { h: "Entender el prediction shift", t: "Ver el sesgo en los gradientes con datos reales y por simulación, y cómo lo corrige el ordered boosting." },
    { h: "Usar CatBoost con criterio", t: "Saber cuándo su ventaja es real (categóricas ricas, muestras chicas) y cuándo otro modelo bien codificado rinde igual." },
  ] });

  // ======================= 0. DE XGBOOST A CATBOOST =======================
  D.sec("De XGBoost a CatBoost");
  L.sSection(D, { num: 0, title: "De XGBoost a CatBoost", sub: "Lo que dejó pendiente el Módulo 4" });
  L.sStats(D, { title: "Dónde quedó XGBoost en el Módulo 4", stats: [
    { v: "0,776", l: "XGBoost con categóricas nativas (31 variables, AUC 2025)", color: R },
    { v: "0,801", l: "XGBoost con target statistics K-fold programadas a mano y ajuste", color: G },
    { v: "−2,8", l: "Puntos de AUC si la codificación se hace mal (TS greedy, esta sesión)", color: L.HEX.gold },
    { v: "1/n", l: "Orden del sesgo de los gradientes del boosting clásico (teorema 1)", color: L.HEX.navy },
  ], points: ["La mejor PD del Módulo 4 dependió de un trabajo manual: codificar empleador, agencia y comercio sin fuga", "Sin ese trabajo, XGBoost pierde 2,5 puntos de AUC; hecho mal, pierde aún más", "CatBoost nace para resolver exactamente esto, por defecto"],
    notes: "Hilo conductor: en M4 S4 la escalera de modelos mostró que XGBoost llegaba a 0,801 solo con target statistics bien construidas. Esta sesión explica qué son, cómo se hacen mal y cómo CatBoost las hace bien sin intervención del analista." });
  L.sTable(D, { title: "Debilidades de XGBoost y respuesta de CatBoost", colW: [3.3, 4.2, 4.6], rowH: 0.95, fsize: 14,
    header: ["Debilidad de XGBoost", "Consecuencia en riesgo de crédito", "Respuesta de CatBoost"],
    rows: [[B("Categóricas: one-hot o particiones por subconjuntos de niveles"), "Sobreajuste con miles de empleadores; niveles pequeños desperdiciados", B("Ordered target statistics + combinaciones automáticas", G)],
      [B("La codificación por tasa de malos es manual"), "Riesgo de fuga (greedy, leave-one-out) si se programa mal", B("TS ordenadas por defecto, sin código adicional", G)],
      [B("El gradiente se calcula con un modelo que ya vio al cliente"), "Prediction shift: sesgo de orden 1/n, mayor en muestras chicas", B("Ordered boosting (algoritmo 1)", G)],
      [B("Muchos hiperparámetros sensibles"), "Costo de ajuste y de gobierno del modelo", B("Árboles simétricos; buen desempeño por defecto (sesión 2)", G)]] });
  L.sTimeline(D, { title: "Historia: de MatrixNet a CatBoost", events: [
    { y: "2009", h: "MatrixNet", t: "Yandex desarrolla su boosting propietario (Andrey Gulin) para ordenar resultados de búsqueda" },
    { y: "2009-2016", h: "Uso masivo interno", t: "Ranking, pronóstico del tiempo, recomendaciones, fraude; desde 2016 un equipo dirigido por Anna Dorogush rediseña el boosting" },
    { y: "jun 2017", h: "Paper en arXiv", t: "\"CatBoost: unbiased boosting with categorical features\" (1706.09516)" },
    { y: "18 jul 2017", h: "Código abierto", t: "Licencia Apache 2.0; ya se usaba en el experimento LHCb del CERN" },
    { y: "2018", h: "NeurIPS", t: "Publicación del paper: ordered TS y ordered boosting" },
    { y: "2022-2026", h: "Versiones 1.x", t: "Embeddings, texto, grafos, Polars, Spark 4 (sesión 2)" },
  ], note: "CatBoost = Categorical Boosting. Es la sucesora de MatrixNet dentro de Yandex.",
    notes: "Fuentes: comunicado de prensa de Yandex (18-jul-2017), blog de Yandex y catboost.ai/news; Wikipedia (CatBoost, MatrixNet). En LHCb se usó para identificación de partículas." });
  L.sCards(D, { title: "Yandex y CatBoost", cols: 3, cards: [
    { h: "Quién es Yandex", t: ["Principal buscador y empresa tecnológica de Rusia", "Larga tradición en machine learning aplicado a búsqueda", "Liberó antes ClickHouse (base de datos)"] },
    { h: "Para qué la usa", t: ["Ranking de resultados de búsqueda", "Pronóstico del tiempo hiperlocal", "Recomendaciones, taxi y detección de fraude"] },
    { h: "Quién más la usa", t: ["CERN: experimento LHCb (identificación de partículas)", "JetBrains: autocompletado de código", "Cloudflare: detección de bots", "Bancos y fintech: scoring con categóricas"] },
  ], notes: "Usos externos según Wikipedia y el comunicado de lanzamiento. El uso en bancos es genérico (sin nombres)." });
  L.sImage(D, { title: "CatBoost en una diapositiva", img: IMG + "diag_caracteristicas.png",
    points: [[B("Categóricas en bruto: "), { text: "target statistics ordenadas, combinaciones y prior (secciones 1-3)" }], [B("Ordered boosting: "), { text: "gradientes sin prediction shift (sección 4)" }],
      [B("Árboles simétricos: "), { text: "una misma pregunta por nivel; predicción por índice binario, muy rápida (sesión 2)" }], [B("Robusto por defecto: "), { text: "primer lugar en el rango medio de TabZilla (McElfresh et al., 2023); CPU y GPU" }]],
    notes: "El panel del ordered boosting es un esquema; los datos reales están en la sección 4. El ranking de TabZilla es el rango medio sobre 98 datasets (tabla 1 del paper de McElfresh et al., NeurIPS 2023)." });
  L.sImage(D, { title: "Su otra seña de identidad: el árbol simétrico", img: IMG + "diag_arbol_simetrico.png",
    points: ["XGBoost elige una pregunta distinta en cada nodo; CatBoost usa la misma pregunta en todo el nivel", "Con profundidad d hay siempre 2ᵈ hojas y la hoja se calcula como un número binario", "Regulariza (estructura rígida) y acelera la predicción unas 20 veces en la cartera; lo estudiamos en la sesión 2"] });

  // ======================= 1. ALTA CARDINALIDAD =======================
  D.sec("Categóricas de alta cardinalidad");
  L.sSection(D, { num: 1, title: "Categóricas de alta cardinalidad", sub: "Cómo las tratan hoy los modelos anteriores, y dónde fallan" });
  L.sStats(D, { title: "El caso: empleadores, agencias y comercios aliados", stats: [
    { v: "2 881", l: "Empleadores distintos en entrenamiento", color: L.HEX.navy },
    { v: "81 %", l: "Empleadores con menos de 10 clientes", color: R },
    { v: "4", l: "Clientes por empleador (mediana)", color: L.HEX.gold },
    { v: "1,0 %", l: "Clientes 2025 de un empleador nunca visto", color: G },
  ], points: ["Agencias (180 niveles) y comercios aliados (41) completan las tres variables de alta cardinalidad", "Contienen riesgo real: empleadores con alta rotación, comercios con fraude", "Pero la mitad de los niveles tiene tan pocos clientes que su tasa de malos es casi puro ruido"] });
  L.sImage(D, { title: "El embudo del ruido: tasa de malos por empleador", img: IMG + "c04_0.png",
    points: ["Empleadores pequeños: tasas de 0 % o 50 % por puro azar", "Cualquier codificación por tasa de malos debe suavizar hacia el promedio (prior)", "Y, sobre todo, no debe usar el propio target del cliente", "Además debe saber qué hacer con empleadores nuevos"] });
  L.sTable(D, { title: "Cómo lo resuelven hoy los modelos anteriores", colW: [2.4, 4.3, 5.43], rowH: 0.9, fsize: 14,
    header: ["Modelo", "Tratamiento habitual", "Debilidad"],
    rows: [[B("Logística"), "One-hot: una columna por nivel", "Miles de coeficientes estimados con 2 o 3 clientes cada uno"],
      [B("Scorecard (WoE)"), "Agrupar niveles con optbinning y usar el WoE del grupo", "Los niveles poco frecuentes van a \"otros\": se pierde su información. El WoE por nivel sin agrupar es la TS greedy: fuga"],
      [B("CART"), "Códigos enteros, o niveles ordenados por tasa de malos (Breiman)", "Los enteros imponen un orden arbitrario; el orden por tasa usa el target de todos: fuga"],
      [B("XGBoost nativo"), "Particiones por subconjuntos de niveles, ordenados por el gradiente en cada nodo", "Busca entre miles de niveles con pocos casos: sobreajuste y early stopping prematuro"]] });
  L.sCompare(D, { title: "Logística y scorecard: dos extremos", left: { h: "Logística con one-hot", icon: "1", items: ["2 881 columnas, una por empleador", "Regularización L2 para contener el ruido", "AUC 0,772 en entrenamiento y 0,604 en 2025: 17 puntos de brecha", "Un empleador nuevo recibe el efecto base"] },
    right: { h: "Scorecard: WoE con optbinning", icon: "2", items: ["Corte de frecuencia 0,3 %: 2 844 de 2 881 empleadores van a \"otros\"", "\"Otros\" concentra el 67 % de los clientes", "Estable (AUC 0,568 → 0,543) pero desperdicia información", "Sin agrupar (WoE por nivel): 0,756 → 0,598, fuga"] },
    verdict: "o se memoriza cada nivel (brecha grande), o se agrupa casi todo en \"otros\" (información perdida). Ninguno usa todos los niveles sin fuga.",
    notes: "Un solo predictor, EMPLEADOR_ID, para aislar el efecto de la codificación. Entrenamiento 2022-2023, prueba 2025." });
  L.sCompare(D, { title: "CART y XGBoost nativo: árboles frente a miles de niveles", left: { h: "CART", icon: "3", items: ["Códigos enteros: cortes en orden alfabético sin sentido de riesgo (0,693 → 0,580)", "Niveles ordenados por su tasa de malos (Breiman; también LightGBM): 0,804 → 0,577", "Ese orden es una TS greedy: usa el propio target"] },
    right: { h: "XGBoost con categóricas nativas", icon: "4", items: ["En cada nodo ordena los niveles por su gradiente y busca la mejor partición", "Con 2 881 niveles y pocos casos por nivel, encuentra particiones espurias", "0,706 → 0,590; el early stopping lo detiene en 27 árboles"] },
    verdict: "cuando el árbol ordena los niveles con el target de los mismos clientes con los que se entrena, reaparece la fuga." });
  L.sTable(D, { title: "Resultado: EMPLEADOR_ID como único predictor", colW: [4.0, 2.1, 1.6, 1.4, 3.0], rowH: 0.56, fsize: 14,
    header: ["Enfoque", "AUC entrenamiento", "AUC 2025", "Brecha", "Comentario"],
    rows: [["Logística + one-hot", "0,772", B("0,604"), B("+0,168", R), "2 881 columnas"], ["Scorecard: WoE con optbinning", "0,568", "0,543", "+0,024", "67 % de clientes en \"otros\""],
      ["WoE por nivel, sin agrupar", B("0,756", R), "0,598", B("+0,158", R), "fuga"], ["CART con códigos enteros", "0,693", "0,580", "+0,113", "orden arbitrario"],
      ["CART con niveles ordenados por tasa", B("0,804", R), "0,577", B("+0,227", R), "fuga"], ["XGBoost con categóricas nativas", "0,706", "0,590", "+0,115", "sobreajuste"]],
    note: "Brecha = AUC entrenamiento − AUC 2025. Mide cuánto del poder aparente es memorización o fuga. Fuente: notebook M05_S01, sección 1.1." });
  L.sCards(D, { title: "Tres fallas recurrentes que CatBoost tiene que resolver", cols: 3, cards: [
    { h: "Información desperdiciada", t: ["Agrupar en \"otros\" borra a casi todos los empleadores", "El one-hot estima cada nivel por separado, sin compartir evidencia"] },
    { h: "Fuga de información", t: ["WoE por nivel, orden de Breiman y TS greedy usan el propio target", "AUC de entrenamiento inflado que no se sostiene en 2025"] },
    { h: "Sobreajuste y niveles nuevos", t: ["Particiones entre miles de niveles con pocos casos", "Un empleador nuevo necesita una regla explícita"] },
  ], notes: "Puente a la sección 2: la target statistic ordenada ataca las tres fallas a la vez." });

  // ======================= 2. TARGET STATISTICS =======================
  D.sec("Target statistics");
  L.sSection(D, { num: 2, title: "Target statistics", sub: "Reemplazar la categoría por una estimación de E[y | categoría], sin mirar el propio target" });
  L.sFormula(D, { title: "Target statistic con prior (sección 3 del paper)", formula: "x̂ₖ = ( Σ_{j ∈ Dₖ} 1{xⱼ = xₖ} · yⱼ + a·p ) / ( Σ_{j ∈ Dₖ} 1{xⱼ = xₖ} + a )", tex: "\\hat x_k = \\frac{\\sum_{j\\in\\mathcal{D}_k}\\mathbf{1}\\{x_j = x_k\\}\\cdot y_j + a\\,p}{\\sum_{j\\in\\mathcal{D}_k}\\mathbf{1}\\{x_j = x_k\\} + a}", fsize: 26,
    where: [["p", "Prior: tasa de malos global"], ["a", "Peso del prior: suaviza los niveles pequeños"], ["Dₖ", "Clientes usados para calcular la TS del cliente k: aquí está todo el problema"], ["P1", "La TS de entrenamiento debe distribuirse igual que la de prueba"], ["P2", "Usar todos los datos para entrenar y para calcular TS"]],
    example: { h: "Las cuatro opciones de Dₖ", t: ["Greedy: todos, incluido k → fuga", "Holdout: una parte reservada → desperdicia datos", "Leave-one-out: todos menos k → fuga inversa", "Ordenada: los anteriores a k en una permutación aleatoria → cumple P1 y P2"] } });
  L.sTable(D, { title: "Un ejemplo a mano: 10 clientes, prior p = 0,3 y a = 1", colW: [1.0, 1.2, 0.8, 1.1, 1.5, 1.3, 1.5], rowH: 0.42, fsize: 13, w: 8.4,
    header: ["Cliente", "Empleador", "Malo", "Greedy", "Leave-one-out", "Ordenada", "Clientes previos"],
    rows: [["1", "A", B("1", R), "0,383", B("0,260", R), "0,300", "0"], ["2", "A", "0", "0,383", "0,460", "0,650", "1"], ["3", "B", "0", "0,325", "0,433", "0,300", "0"], ["4", "A", "0", "0,383", "0,460", "0,433", "2"],
      ["5", "A", B("1", R), "0,383", B("0,260", R), "0,325", "3"], ["6", "C", "0", "0,100", "0,150", "0,300", "0"], ["7", "B", B("1", R), "0,325", B("0,100", R), "0,150", "1"], ["8", "B", "0", "0,325", "0,433", "0,433", "2"],
      ["9", "A", "0", "0,383", "0,460", "0,460", "4"], ["10", "C", "0", "0,100", "0,150", "0,150", "1"]],
    side: ["Greedy: A = (2 + 0,3)/(5 + 1) = 0,383 para todos, con su propio target", "Leave-one-out: dentro de A los malos reciben 0,26 y los buenos 0,46: separación perfecta al revés", "Ordenada: el cliente 5 ve a 1, 2 y 4 (un malo de tres): (1 + 0,3)/(3 + 1) = 0,325", "El primero de cada empleador recibe el prior"],
    notes: "Ejercicio en vivo: pedir a los alumnos que calculen la TS ordenada del cliente 9 (empleador A, previos 1, 2, 4 y 5: dos malos de cuatro): (2 + 0,3)/(4 + 1) = 0,46." });
  L.sSteps(D, { title: "Calculémoslo juntos: la TS ordenada",
    datos: { h: "Empleador A, en el orden de la permutación", lines: ["Cliente 1: malo · 2: bueno · 4: bueno · 5: malo · 9: bueno", "Prior p = 0,3 y peso a = 1", "TS = (malos previos + a·p) / (clientes previos + a)"] },
    steps: [
      { label: "Cliente 1: no hay nadie antes", tex: "\\text{TS}_1 = \\frac{0 + 0{,}3}{0 + 1} = 0{,}30" },
      { label: "Cliente 2: ve al cliente 1 (malo)", tex: "\\text{TS}_2 = \\frac{1 + 0{,}3}{1 + 1} = 0{,}65" },
      { label: "Cliente 5: ve a 1, 2 y 4 (un malo)", tex: "\\text{TS}_5 = \\frac{1 + 0{,}3}{3 + 1} = 0{,}325" },
      { label: "Cliente 9: ve a 1, 2, 4 y 5 (dos malos)", tex: "\\text{TS}_9 = \\frac{2 + 0{,}3}{4 + 1} = 0{,}46" },
      { label: "Greedy, para comparar (usa su propio target)", tex: "\\text{TS}_{\\text{greedy}} = \\frac{2 + 0{,}3}{5 + 1} = 0{,}383" } ],
    result: "La TS ordenada nunca usa el target del propio cliente: solo el de quienes vinieron antes." });
  L.sImage(D, { title: "La TS ordenada solo mira \"el pasado\" de una permutación", img: IMG + "diag_permutacion.png",
    points: ["Se ordena a los clientes al azar (σ); para cada cliente, \"el pasado\" son los anteriores en σ", "Su TS usa solo los malos y clientes previos de su mismo nivel; nunca su propio target", "Con todos los datos y sin fuga: cumple P1 y P2", "La misma permutación se usa después para el boosting (sección 4)"] });
  L.sImage(D, { title: "El prior: cuánto se encoge cada empleador", img: IMG + "c13_1.png",
    points: ["TS = n/(n + a) · tasa del nivel + a/(n + a) · prior: el shrinkage del Módulo 2", "a = 1: casi la tasa cruda, con extremos de 0 % y 80 %", "a = 10: un empleador de 3 clientes y 2 malos (67 %) recibe 23 %; los grandes conservan su tasa", "El prior dice al modelo cuánta evidencia respalda cada nivel"] });
  L.sImage(D, { title: "La TS ordenada de un empleador, cliente por cliente", img: IMG + "c15_2.png",
    points: ["Empleador de 49 clientes con 34,7 % de malos", "La TS arranca en el prior (9,3 %) y aprende a medida que aparecen los clientes", "Cada malo (punto rojo) recibe el valor previo: su desenlace solo afecta a los siguientes", "La TS greedy asigna a todos 0,342, que incluye su propio desenlace"] });
  L.sCode(D, { title: "Las cuatro TS desde cero (notebook, sección 2)", left: { h: "Greedy y leave-one-out: con fuga", size: 12, code:
`def ts_greedy(col):
    s, n = _stats(tr, col)              # todos, incluido k
    return _aplicar(s, n, tr[col]), ...

def ts_loo(col):
    s, n = _stats(tr, col)
    x = (tr[col].map(s) - tr.TARGET + A*p0) \\
        / (tr[col].map(n) - 1 + A)       # todos menos k
    return x, ...` },
    right: { h: "Ordenada: solo el pasado", size: 12, code:
`def ts_ordenada(col, seed=0):
    perm = rng(seed).permutation(len(tr))
    suma, cuenta = {}, {}
    for i, (k, t) in enumerate(zip(xs, ys)):
        s_ = suma.get(k, 0.0); n_ = cuenta.get(k, 0)
        out[i] = (s_ + A*p0) / (n_ + A)  # antes de
        suma[k] = s_ + t                  # incorporar
        cuenta[k] = n_ + 1                # al cliente i
    ...` },
    note: "en prueba las cuatro usan todo el entrenamiento; la diferencia está en lo que el modelo aprende al entrenar." });
  L.sTable(D, { title: "Las cuatro TS: AUC de la variable sola", colW: [2.6, 1.9, 1.9, 1.9, 1.9], rowH: 0.62, fsize: 15, w: 10.2,
    header: ["Variable", "Greedy", "Holdout", "Leave-one-out", "Ordenada"],
    rows: [["ID_FALSO (1 nivel por cliente)", B("1,000 / 0,50", R), "0,50 / 0,50", "0,50 / 0,50", "0,50 / 0,50"], ["CONSTANTE (1 nivel)", "0,50 / 0,50", "0,50 / 0,50", B("0,000 / 0,50", R), "0,50 / 0,50"],
      ["EMPLEADOR_ID", B("0,80 / 0,59", R), "0,56 / 0,57", "0,59 / 0,59", B("0,58 / 0,59", G)], ["COMERCIO_ALIADO", "0,54 / 0,54", "0,53 / 0,54", B("0,16 / 0,54", R), "0,52 / 0,54"]],
    note: "Cada celda: AUC en entrenamiento / AUC en prueba 2025 (a = 1). Fuente: notebook M05_S01, sección 2.",
    notes: "ID_FALSO es el ejemplo del paper: con TS greedy, x̂ = (y + ap)/(1 + a) separa perfectamente. CONSTANTE es el ejemplo de leave-one-out. COMERCIO_ALIADO se comporta como la constante porque el nivel 'Sin dato' agrupa a la mayoría." });
  L.sCompare(D, { title: "Los dos ejemplos de fuga del paper", left: { h: "Greedy con una variable tipo ID", icon: "G", items: ["Cada cliente es su propio nivel", "x̂ₖ = (yₖ + ap)/(1 + a): contiene su propio target", "Una partición separa perfectamente: AUC entren. = 1,000", "En prueba todos reciben el prior: AUC = 0,5"] },
    right: { h: "Leave-one-out con una variable constante", icon: "L", items: ["Un solo nivel para todos", "x̂ₖ = (n⁺ − yₖ + ap)/(n − 1 + a)", "Los malos reciben un valor algo menor que los buenos", "Separación perfecta invertida: AUC entren. = 0,000"] },
    verdict: "ambas variables no tienen información, pero un árbol encontraría en ellas una partición \"perfecta\". La TS ordenada no tiene este problema." });
  L.sImage(D, { title: "La propiedad P1: lo que ve el modelo al entrenar vs. en producción", img: IMG + "c17_3.png",
    points: ["Greedy en entrenamiento: los malos tienen TS más altas porque su propio target las empuja (AUC 0,80)", "En 2025 esa separación desaparece (AUC 0,59): el modelo aprendió de una distribución que no existe en producción", "La ordenada en entrenamiento (0,58) se parece a la de prueba: cumple P1"] });
  L.sImage(D, { title: "TS ordenada frente a los enfoques de los modelos anteriores", img: IMG + "c19_4.png",
    points: ["Un solo predictor: EMPLEADOR_ID", "TS ordenada (a = 10): 0,593 en entrenamiento y 0,603 en 2025, la única sin brecha", "Iguala el mejor AUC de prueba (one-hot 0,604) con 1 columna en lugar de 2 881", "Los enfoques con fuga prometen 0,76-0,80 y entregan menos de 0,60"] });
  L.sTable(D, { title: "Por qué la TS ordenada es superior", colW: [3.0, 1.75, 1.75, 1.75, 1.75, 2.13], rowH: 0.6, fsize: 13,
    header: ["Criterio", "One-hot", "WoE agrupado", "WoE por nivel", "XGBoost nativo", "TS ordenada"],
    rows: [["Usa todos los niveles", "Sí", B("No (\"otros\")", R), "Sí", "Sí", B("Sí", G)], ["Comparte evidencia (prior)", "Solo con L2", "Por grupo", "No", "No", B("Sí", G)],
      ["Sin fuga del target", "Sí", "Sí", B("No", R), "Parcial", B("Sí", G)], ["Brecha entren. − 2025", B("+0,168", R), "+0,024", B("+0,158", R), "+0,115", B("−0,010", G)],
      ["Columnas", B("2 881", R), "1", "1", "1", B("1", G)], ["Nivel nuevo", "Efecto base", "WoE de \"otros\"", "Regla manual", "Rama por defecto", B("Prior, automático", G)]] });

  // ======================= 3. EFECTO EN LA PD =======================
  D.sec("Efecto en la PD");
  L.sSection(D, { num: 3, title: "Efecto en un modelo de PD", sub: "Mismo XGBoost, tres codificaciones de las variables de alta cardinalidad" });
  L.sTable(D, { title: "XGBoost con tres codificaciones de las categóricas de alta cardinalidad", colW: [2.4, 1.4, 2.0, 2.1, 1.9], rowH: 0.62, fsize: 15, w: 9.8,
    header: ["TS", "Árboles", "AUC entrenamiento", "AUC validación 2024", "AUC prueba 2025"],
    rows: [[B("Greedy", R), "250", B("0,904", R), "0,761", "0,770"], ["K-fold (5)", "312", "0,856", "0,790", B("0,797", G)], [B("Ordenada", G), "314", "0,851", "0,792", B("0,798", G)]],
    side: ["Con TS greedy el modelo confía en una variable que \"conoce\" el target", "Early stopping temprano y 2,8 puntos menos de AUC fuera de tiempo", "K-fold y ordenada: el mismo resultado, muy superior"],
    note: "Mismo XGBoost (prof. 4, η = 0,03, submuestreo 0,8); 17 numéricas, 11 categóricas nativas y AGENCIA_ID, EMPLEADOR_ID y COMERCIO_ALIADO como TS (a = 10)." });
  L.sCode(D, { title: "Cómo entra la TS al modelo (notebook, sección 3)", left: { h: "K-fold: la práctica habitual (M4 S4)", size: 12, code:
`def ts_kfold(col, k=5):
    x = np.zeros(len(tr))
    kf = KFold(k, shuffle=True)
    for f_, h_ in kf.split(tr):
        # TS con los otros pliegues
        s, n = _stats(tr.iloc[f_], col)
        x[h_] = _aplicar(s, n, tr[col].iloc[h_])
    s, n = _stats(tr, col)   # todo el train
    return (x, _aplicar(s, n, va[col]),
               _aplicar(s, n, te[col]))` },
    right: { h: "Matriz para XGBoost", size: 12, code:
`def matriz(d, enc, k):
    X = d[NUM].copy()
    for c in BAJA:     # baja cardinalidad
        X[c] = pd.Categorical(d[c])
    for j, c in enumerate(ALTA):
        X[c + "_TS"] = enc[j][k]   # alta
    return X

xgb.XGBClassifier(...,
    enable_categorical=True)` },
    note: "validación y prueba siempre usan la TS calculada con todo el entrenamiento; solo cambia la TS con la que se entrena." });
  L.sImage(D, { title: "Dónde se ve la diferencia: AUC por muestra y peso de las TS", img: IMG + "c23_5.png",
    points: ["Greedy: el AUC de entrenamiento (0,90) se aleja del de 2024 y 2025", "Con TS greedy las tres TS concentran el 47 % de la ganancia del modelo", "Con K-fold u ordenada, solo el 18-20 %: el resto lo explican las variables genuinas", "El modelo greedy aprendió a confiar en una variable que en producción vale mucho menos"] });
  L.sImage(D, { title: "Efecto en la PD: calibración y la misma solicitud con dos PD", img: IMG + "c25_6.png",
    points: ["Calibración por deciles 2025 parecida en nivel: la fuga no se ve en la PD media", "Pero la PD de cada solicitud cambia: mediana 1,95 pp de diferencia", "En el 5 % de las solicitudes la diferencia supera 15 pp: otra decisión de crédito"] });
  L.sTable(D, { title: "Discriminación por tamaño del empleador (AUC 2025)", colW: [3.6, 1.8, 2.0, 2.0, 2.0], rowH: 0.56, fsize: 15, w: 11.4,
    header: ["Clientes del empleador en entrenamiento", "Clientes 2025", "Greedy", "K-fold (5)", "Ordenada"],
    rows: [["Nuevo (0)", "154", "0,740", "0,762", B("0,764", G)], ["1-3", "1 783", B("0,745", R), "0,760", "0,760"], ["4-9", "2 995", B("0,753", R), "0,795", B("0,801", G)], ["10-29", "2 783", B("0,768", R), "0,806", "0,800"], ["30+", "7 193", "0,791", "0,805", B("0,806", G)]],
    note: "El modelo greedy pierde en todos los tamaños; la pérdida mayor (4-5 puntos) está en empleadores de 4 a 29 clientes, donde la TS greedy parecía informativa pero estaba dominada por el propio desenlace." });
  L.sTable(D, { title: "La fuga cuesta dinero: decisión al 80 % de aprobación", colW: [2.6, 3.2, 3.0], rowH: 0.6, fsize: 15, w: 8.8,
    header: ["TS", "Tasa de malos de los aprobados", "Utilidad 2025 (S/ MM)"],
    rows: [[B("Greedy", R), B("3,36 %", R), "20,65"], ["K-fold (5)", "2,89 %", "22,20"], [B("Ordenada", G), B("2,85 %", G), B("22,41", G)]],
    side: ["Swap set: 887 clientes que solo aprueba el greedy tienen 12,7 % de malos", "Los 887 que entran con la ordenada tienen 5,9 %", "S/ 1,8 MM de diferencia en un año por la codificación de tres variables"],
    note: "Margen de un bueno 8,25 % del monto; pérdida de un malo 60 % (supuestos del Módulo 3)." });
  L.sTable(D, { title: "El paper: la TS ordenada gana en todos los datasets (tabla 4)", colW: [2.6, 2.4, 2.4, 2.6], rowH: 0.55, fsize: 15, w: 10.0,
    header: ["Dataset", "Greedy", "Holdout", "Leave-one-out"],
    rows: [["Adult", "+1,1 %", "+2,1 %", "+5,5 %"], ["Amazon", B("+40 %", R), "+8,3 %", "+4,5 %"], ["Click", "+13 %", "+1,5 %", "+2,7 %"], ["KDD Internet", "+33 %", "+2,6 %", B("+27 %", R)], ["KDD Upselling", B("+57 %", R), "+1,6 %", "+3,9 %"], ["Kick", "+22 %", "+1,3 %", "+3,7 %"]],
    note: "Aumento relativo del log-loss frente a la TS ordenada. Prokhorenkova et al. (2018), tabla 4 (extracto)." });

  // ======================= 4. PREDICTION SHIFT =======================
  D.sec("Prediction shift y ordered boosting");
  L.sSection(D, { num: 4, title: "Prediction shift y ordered boosting", sub: "La misma fuga, dentro del boosting" });
  L.sFlow(D, { title: "La misma fuga, ahora en los gradientes", steps: [
    { h: "Iteración t", t: ["El modelo Fᵗ⁻¹ se entrenó con todos los clientes", "Incluido el cliente k"] },
    { h: "Residuo de k", t: ["rₖ = yₖ − Fᵗ⁻¹(xₖ)", "Fᵗ⁻¹ ya \"conoce\" parte de yₖ"] },
    { h: "Gradiente encogido", t: ["rₖ es menor que en un cliente nuevo", "F(xₖ) | xₖ en entrenamiento ≠ F(x) | x nuevo"] },
    { h: "Árbol sesgado", t: ["El árbol t se ajusta a residuos que no representan producción", "El sesgo se acumula"] },
    { h: "Solución", t: ["Calcular rₖ con un modelo que no vio a k", "Ordered boosting"] },
  ], note: "es el mismo problema que la TS greedy: usar el target de k para construir algo que se aplica a k." });
  L.sImage(D, { title: "El prediction shift en la cartera", img: IMG + "c29_7.png",
    points: ["XGBoost de profundidad 6 con las 31 variables, sin early stopping", "Con 1 árbol, los malos de entrenamiento y los de 2024 tienen el mismo residuo (0,90)", "Con 200 árboles, el residuo de un malo visto cae a 0,54; el de un malo nuevo sigue en 0,81", "Los árboles siguientes se ajustan a residuos que no existen en producción"] });
  L.sTable(D, { title: "Los números del prediction shift", colW: [1.6, 2.6, 2.6, 2.6, 2.6], rowH: 0.5, fsize: 14, w: 12.0,
    header: ["Árboles", "Residuo malos: vistos", "Residuo malos: nuevos 2024", "PD malos: vistos", "PD malos: nuevos 2024"],
    rows: [["1", "0,895", "0,898", "10,5 %", "10,2 %"], ["10", "0,819", "0,853", "18,1 %", "14,7 %"], ["25", "0,755", "0,822", "24,5 %", "17,8 %"], ["50", "0,700", "0,805", "30,0 %", "19,5 %"],
      ["100", B("0,639", R), "0,800", B("36,1 %", R), "20,0 %"], ["200", B("0,538", R), "0,806", B("46,2 %", R), "19,4 %"], ["400", B("0,354", R), "0,823", B("64,6 %", R), "17,7 %"]],
    note: "No es solo sobreajuste al final: desde las primeras decenas de árboles, el gradiente de los clientes vistos ya está sesgado." });
  L.sFormula(D, { title: "Teorema 1: el boosting que reutiliza los datos está sesgado", formula: "E[F(x)] = f*(x) − c₂ (x² − ½) / (n − 1) + O(2⁻ⁿ)", tex: "E[F(x)] = f^{*}(x) - \\frac{c_2\\,(x^2 - \\frac12)}{n-1} + O(2^{-n})", fsize: 30,
    where: [["Modelo", "y = c₁x¹ + c₂x², con x¹, x² ~ Bernoulli(½); pérdida cuadrática; dos stumps"], ["Reutilizar", "El residuo de k se calcula con un modelo que vio a k: sesgo de orden 1/n"], ["Indep.", "Con muestras independientes: sesgo exponencialmente pequeño"], ["Prediction shift", "F^{t−1}(xₖ) | xₖ en entrenamiento ≠ F^{t−1}(x) | x en un cliente nuevo"]],
    example: { h: "Intuición", t: ["El primer stump separa por x¹", "Su residuo en la misma muestra ya contiene el ruido de esa muestra", "El segundo stump lo \"aprende\" como si fuera señal", "Con datos nuevos, ese ruido no existe"] } });
  L.sTable(D, { title: "Teorema 1 por simulación (n = 15, 40 000 réplicas)", colW: [2.0, 2.6, 2.8, 3.0], rowH: 0.6, fsize: 15, w: 10.4,
    header: ["x", "Misma muestra", "Muestras independientes", "Teorema 1: −c₂(x² − ½)/(n − 1)"],
    rows: [["(0, 0)", B("+0,0364", R), "+0,0011", "+0,0357"], ["(0, 1)", B("−0,0346", R), "+0,0008", "−0,0357"], ["(1, 0)", B("+0,0346", R), "−0,0006", "+0,0357"], ["(1, 1)", B("−0,0364", R), "−0,0009", "−0,0357"]],
    side: ["La simulación reproduce el teorema con 3 decimales", "Con muestras independientes el sesgo desaparece", "El signo depende de x²: el modelo subestima donde x² = 1 y sobreestima donde x² = 0"] });
  L.sImage(D, { title: "El sesgo crece como 1/(n − 1)", img: IMG + "c31_8.png",
    points: ["n = 5: sesgo 0,141 · n = 15: 0,036 · n = 50: 0,010 · n = 200: 0,0025", "Recta casi perfecta con la pendiente del teorema", "Importa en segmentos pequeños, productos nuevos y en las hojas chicas de cualquier árbol"] });
  L.sFlow(D, { title: "Algoritmo 1: ordered boosting", steps: [
    { h: "Permutación", t: ["Ordenar los clientes al azar: σ", "Define qué es \"el pasado\" de cada cliente"] },
    { h: "Modelos de soporte", t: ["Mᵢ se entrena solo con los primeros i clientes", "En teoría n modelos"] },
    { h: "Residuos honestos", t: ["rⱼ = yⱼ − M_{j−1}(xⱼ)", "Un modelo que nunca vio al cliente j"] },
    { h: "Ajustar y actualizar", t: ["Estructura del árbol con los residuos honestos", "Cada Mᵢ actualiza sus hojas con sus primeros i clientes"] },
    { h: "Versión práctica", t: ["Soporte en prefijos de tamaño 2ʲ: O(log n)", "Varias permutaciones", "La misma σ para TS y boosting"] },
  ], note: "en la librería, boosting_type=\"Ordered\"; \"Plain\" es el boosting estándar, pero con TS ordenadas para las categóricas." });
  L.sImage(D, { title: "La versión práctica: modelos de soporte en prefijos 2ʲ", img: IMG + "diag_ordered_boosting.png",
    points: ["Con n clientes bastan unos log₂(n) modelos de soporte: 15 para 30 000 clientes", "El residuo de cada cliente se calcula con el mayor prefijo que no lo contiene", "Costo: el modo Ordered tarda unas 2-3 veces más que Plain en la cartera"] });
  L.sCode(D, { title: "Ordered boosting desde cero (versión exacta, notebook 4.4)", left: { h: "Boosting clásico (plain)", size: 12, code:
`def boosting_plain(X, y, Xt, M=100, lr=0.1):
    F = np.zeros(len(y))
    for _ in range(M):
        h = Tree(max_depth=2).fit(X, y - F)
        F += lr * h.predict(X)   # residuo con un
        Ft += lr * h.predict(Xt) # modelo que ya vio x
    return F, Ft` },
    right: { h: "Ordered: n modelos de soporte", size: 11.5, code:
`S = np.zeros((n + 1, n))  # S[i,k] = M_i(x_k)
for _ in range(M):
    r = y - S[k, k]          # M_k no vio a k
    h = Tree(max_depth=2).fit(X, r)
    for hoja l:
        # M_i: promedio de y_j - M_i(x_j)
        # solo con j < i en la hoja l
        val[:, l] = ...
    S += lr * val[:, hoja]
# modelo final: M_n` },
    note: "con 60 observaciones la versión exacta es barata: 61 modelos que comparten la estructura de cada árbol." });
  L.sImage(D, { title: "Resultado: gradientes honestos y menor error", img: IMG + "c33_9.png",
    points: ["100 réplicas con n = 60 y y = sin(2πx) + ruido (varianza 0,25)", "Residuo² de entrenamiento del plain: 0,061, muy por debajo del ruido; en puntos nuevos: 0,357", "Residuo² usado por el ordered: 0,257 ≈ la varianza del ruido", "Error de prueba frente a f*: plain 0,107 vs. ordered 0,077 (ordered gana en el 92 % de las réplicas)"] });
  L.sImage(D, { title: "Plain vs. Ordered en la cartera según el tamaño de la muestra", img: IMG + "c35_10.png",
    points: ["3 submuestras por tamaño; mismo CatBoost, solo cambia boosting_type", "1 000 clientes: Ordered +0,64 puntos de AUC y gana en las 3", "2 000-5 000: ganancias pequeñas e irregulares", "15 000: prácticamente iguales; Ordered tarda casi el doble", "Paper (tabla 3): mayores ganancias en datasets pequeños"] });
  L.sCards(D, { title: "Plain u Ordered: regla práctica", cols: 3, cards: [
    { h: "Ordered", t: ["Segmentos o productos con pocos miles de casos", "Carteras nuevas, nichos, modelos por región", "Cuando el costo de entrenar no es restricción"] },
    { h: "Plain", t: ["Carteras grandes (decenas de miles o más)", "Mismo resultado, la mitad del tiempo", "Las categóricas siguen con TS ordenadas"] },
    { h: "En la cartera completa", t: ["Plain 0,795 en 29 s; Ordered 0,795 en 76 s", "Con 30 000 clientes, 1/n ya es pequeño", "Validar siempre ambos modos en muestras chicas"] },
  ] });

  // ======================= 5. CARTERA =======================
  D.sec("CatBoost en la cartera");
  L.sSection(D, { num: 5, title: "CatBoost en la cartera", sub: "Categóricas en bruto, sin preprocesamiento: cerrando el hilo" });
  L.sCode(D, { title: "CatBoost con las categóricas en bruto", left: { h: "Entrenamiento", size: 12, code:
`from catboost import CatBoostClassifier, Pool

tr_pool = Pool(tr[F], tr.TARGET, cat_features=CAT)
va_pool = Pool(va[F], va.TARGET, cat_features=CAT)

m = CatBoostClassifier(iterations=3000,
        learning_rate=0.05, depth=6,
        od_type="Iter", od_wait=150,
        boosting_type="Plain")
m.fit(tr_pool, eval_set=va_pool, use_best_model=True)
pd_2025 = m.predict_proba(te[F])[:, 1]` },
    right: { h: "Lo que CatBoost hizo por nosotros", size: 12, code:
`# Parámetros que eligió por defecto:
simple_ctr        Borders (priors 0; 0,5; 1)
                  Counter (frecuencia)
combinations_ctr  igual, para combinaciones
max_ctr_complexity  4
one_hot_max_size    2
permutation_count   4
# Sin one-hot, sin WoE, sin K-fold,
# sin tabla de TS que mantener.` },
    note: "CAT incluye las 14 categóricas como texto (las 11 de baja cardinalidad y las 3 de alta); los faltantes se codifican como \"Sin dato\"." });
  L.sCards(D, { title: "Qué hace CatBoost con cada categórica", cols: 2, cards: [
    { h: "CTR (counter / target statistics)", t: ["Borders: tasa de malos con varios priors (0; 0,5; 1)", "Counter: frecuencia del nivel", "Todas calculadas en forma ordenada"] },
    { h: "Combinaciones", t: ["Al crecer el árbol combina categóricas ya usadas con nuevas (agencia × canal)", "Cada combinación tiene su propia TS", "max_ctr_complexity = 4 por defecto"] },
    { h: "Varias permutaciones", t: ["Reducen la varianza de las TS de los primeros clientes", "permutation_count = 4 por defecto"] },
    { h: "One-hot solo si conviene", t: ["one_hot_max_size = 2: solo binarias van con one-hot", "El resto, con CTR"] },
  ] });
  L.sTable(D, { title: "Comparación 2025 con las 31 variables de M4 S4", colW: [5.0, 1.5, 1.7, 1.9, 1.6], rowH: 0.5, fsize: 14, w: 11.7,
    header: ["Modelo", "Árboles", "AUC 2025", "Log-loss 2025", "Segundos"],
    rows: [[B("CatBoost (Plain), categóricas en bruto", G), "464", B("0,795"), "0,191", "29"], ["CatBoost (Ordered)", "751", "0,795", "0,191", "76"], [B("XGBoost, categóricas nativas", R), "182", B("0,776", R), "0,195", "4"], ["XGBoost sin EMPLEADOR_ID", "250", "0,773", "0,197", "3"],
      ["XGBoost + TS ordenada (sección 3)", "314", "0,798", "0,190", "—"], ["Scorecard WoE estándar (M4 S4)", "—", "0,778", "0,196", "—"], [B("XGBoost + TS K-fold, ajustado y monotónico (M4 S4)"), "—", B("0,801"), "0,190", "—"]],
    note: "La ventaja no es magia del algoritmo: es un tratamiento correcto de las categóricas. CatBoost lo trae por defecto y sin riesgo de fuga; con otras librerías hay que programarlo (y es fácil hacerlo mal).",
    notes: "XGBoost con categóricas nativas no logra extraer la información de 2 881 empleadores: quitarlo solo le resta 0,3 puntos. Con una TS ordenada bien hecha, XGBoost alcanza a CatBoost; en M4 S4, con TS por K-fold y ajuste, llegó a 0,801." });
  L.sImage(D, { title: "Curva ROC y curva de aprobación en 2025", img: IMG + "c41_12.png",
    points: ["CatBoost y XGBoost + TS ordenada dominan a XGBoost nativo en toda la curva", "Al 80 % de aprobación: CatBoost 2,99 % de malos; XGBoost nativo 3,18 %", "Utilidad 2025: CatBoost S/ 21,7 MM vs. S/ 21,0 MM de XGBoost nativo"] });
  L.sTable(D, { title: "Dónde gana CatBoost: segmentos por tamaño del empleador", colW: [3.8, 2.4, 2.8, 2.8], rowH: 0.56, fsize: 15, w: 11.8,
    header: ["Clientes del empleador en entrenamiento", "CatBoost (Plain)", "XGBoost + TS ordenada", "XGBoost nativo"],
    rows: [["Nuevo (0)", "0,736", B("0,764", G), B("0,700", R)], ["1-3", B("0,762", G), "0,760", "0,748"], ["4-9", "0,800", B("0,801", G), B("0,767", R)], ["10-29", B("0,801", G), "0,800", "0,778"], ["30+", "0,801", B("0,806", G), "0,790"]],
    note: "AUC 2025 por segmento. La ventaja frente a XGBoost nativo aparece en todos los tamaños y es mayor en empleadores nuevos y de 4 a 9 clientes." });
  L.sTable(D, { title: "Niveles nuevos: un empleador que no existía en el entrenamiento", colW: [4.6, 2.8, 2.4], rowH: 0.6, fsize: 15, w: 9.8,
    header: ["EMPLEADOR_ID asignado al mismo cliente", "¿Visto en entrenamiento?", "PD CatBoost"],
    rows: [["EMP0976 (real, nuevo en 2025)", "No", "5,40 %"], ["EMPLEADOR_INEXISTENTE_123", "No", "5,40 %"], ["EMP2813 (el empleador más grande)", B("Sí"), B("1,71 %", G)]],
    side: ["154 clientes de 2025 (1,0 %) tienen un empleador nuevo", "CatBoost les asigna las CTR del prior: misma PD para cualquier nivel nuevo", "Sin reglas manuales; el scorecard y un pipeline propio de XGBoost necesitan una regla explícita"] });
  L.sImage(D, { title: "Importancia e interacciones en CatBoost", img: IMG + "c39_11.png",
    points: ["EMPLEADOR_ID pasa a ser la segunda variable más importante", "Interacciones más fuertes: EXT2 × EXT3, EXT2 × agencia, EXT2 × empleador", "Cuidado: la TS de un empleador cambia en el tiempo → recalcular y monitorear su PSI (Módulo 12)", "Revisar equidad: la agencia puede actuar como proxy geográfico"] });
  L.sTable(D, { title: "Fortalezas de CatBoost frente a los modelos anteriores", colW: [3.8, 3.4, 4.93], rowH: 0.8, fsize: 13,
    header: ["Debilidad de los modelos anteriores", "Qué hace CatBoost", "Evidencia en esta cartera"],
    rows: [[B("One-hot y particiones nativas sobreajustan"), "TS ordenadas (CTR) por categórica", "XGBoost nativo 0,776 vs. CatBoost 0,795"],
      [B("El scorecard agrupa en \"otros\""), "Usa todos los niveles, encogidos hacia el prior", "TS ordenada con EMPLEADOR_ID: mejor AUC 2025 sin brecha"],
      [B("WoE por nivel, Breiman y TS greedy filtran el target"), "Solo el pasado de una permutación", "Greedy: −2,8 puntos de AUC y S/ 1,8 MM menos de utilidad"],
      [B("Gradientes sesgados (prediction shift)"), "Ordered boosting", "Residuos honestos; +0,6 puntos con 1 000 clientes"],
      [B("Codificación manual que mantener"), "Categóricas en bruto; niveles nuevos al prior", "Igual que XGBoost + TS bien hecha, sin código"]],
    notes: "Cierre del hilo conductor: cada fila responde a una debilidad presentada en las secciones 0 y 1." });
  L.sQuestion(D, { q: "Un analista reporta que la tasa de malos por agencia, calculada con toda la base de desarrollo, eleva el AUC de entrenamiento de 0,78 a 0,86. ¿Qué le preguntarías antes de aprobar la variable?",
    hint: "¿cómo se calculó la tasa (greedy, K-fold, ordenada)?, ¿cuál es el AUC fuera de tiempo?, ¿qué pasa con las agencias nuevas o pequeñas?, ¿cómo se actualizará en producción?" });

  D.sec("Ejercicios y cierre");
  L.sLab(D, { notebook: "M05_S01_CatBoost_Target_Statistics_y_Ordered_Boosting.ipynb", data: ["hc_application_sintetico.csv", "Agencia, empleador y comercio aliado", "Train 2022-23 · valid 2024 · test 2025"], steps: [
    { h: "Modelos anteriores", t: "One-hot, WoE, CART y XGBoost nativo con EMPLEADOR_ID" },
    { h: "Target statistics", t: "Ejemplo a mano, cuatro TS, prior, P1 y comparación" },
    { h: "Efecto en la PD", t: "AUC, importancia, calibración, segmentos y negocio" },
    { h: "Prediction shift", t: "Datos reales, teorema 1 y sesgo según n" },
    { h: "Ordered boosting", t: "Versión exacta desde cero; Plain vs. Ordered por tamaño" },
    { h: "CatBoost en la cartera", t: "Comparación, niveles nuevos e interacciones" },
  ] });
  L.sTakeaways(D, { items: [
    "CatBoost (Yandex, 2017) nace para resolver lo que XGBoost deja al analista: las categóricas de alta cardinalidad y el sesgo de los gradientes.",
    "One-hot, WoE agrupado, CART y XGBoost nativo desperdician información, filtran el target o sobreajustan con miles de niveles.",
    "La TS ordenada usa solo \"el pasado\" de una permutación, con prior: todos los niveles, sin fuga y en una columna.",
    "El boosting clásico sufre la misma fuga (prediction shift, sesgo de orden 1/n); el ordered boosting la corrige, sobre todo en muestras chicas.",
    "La ventaja de CatBoost es el tratamiento correcto de las categóricas, por defecto: iguala a XGBoost con TS bien hecha, sin código ni fuga.",
  ], next: "Sesión 2 · Árboles simétricos, regularización, benchmarks e innovaciones (embeddings, texto, grafos)." });
  await L.save(D, OUT);
})();
