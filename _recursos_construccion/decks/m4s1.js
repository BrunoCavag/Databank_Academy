const L = require("./lib2");
const OUT = process.argv[2];
const IMG = "/home/claude/curso/img/m4s1/";
const B = (t, c) => ({ text: t, options: { bold: true, color: c || L.HEX.navy } });

(async () => {
  const D = L.newDeck({ title: "M4 S1 - Árboles de decisión: CART", footer: "DataBank Academy · Módulo 4 · Sesión 1 · Árboles de decisión y CART (Breiman et al., 1984)" });
  D.sec("Apertura");
  L.sTitle(D, { kicker: "MÓDULO 4 · SESIÓN 1 DE 4", title: "Árboles de decisión: el algoritmo CART",
    subtitle: "Por qué árboles, impureza y partición óptima, priors y costos, poda por costo-complejidad y surrogates", meta: "Programa Ejecutivo en Gestión Integral del Riesgo de Crédito Minorista · DataBank Academy · 2027",
    notes: "Referencia central: Breiman, Friedman, Olshen y Stone (1984), Classification and Regression Trees. Todo lo que veamos hoy se implementa desde cero en el notebook y se compara con scikit-learn." });
  L.sAgenda(D, { items: [
    { t: "Por qué árboles", d: "Características, ventajas, no linealidades e interacciones, historia", min: 20 },
    { t: "Impureza y partición óptima", d: "Gini, entropía, error; ΔI; cómo se encuentra el mejor corte; CART desde cero", min: 25 },
    { t: "Priors, costos y categóricas", d: "Matriz de costos, priors alterados, class_weight, teorema de orden", min: 15 },
    { t: "Sobreajuste y poda", d: "Árboles que memorizan, efecto horizonte, weakest link, CV y 1-SE", min: 25 },
    { t: "Surrogates y faltantes", d: "Particiones sustitutas, λ, comparación con otras estrategias", min: 20 },
    { t: "Laboratorio", d: "Notebook M04_S01 sobre la cartera de consumo", min: 15, lab: true },
  ] });
  L.sCards(D, { title: "Al terminar la sesión podrás", cols: 2, cards: [
    { h: "Explicar cuándo conviene un árbol", t: "Reconocer no linealidades e interacciones que una logística no captura, y los límites del árbol frente a un scorecard." },
    { h: "Encontrar la partición óptima", t: "Calcular a mano la reducción de impureza ΔI y explicar por qué Gini y entropía se prefieren a la tasa de error." },
    { h: "Incorporar costos y podar", t: "Traducir el costo de un mal aprobado en priors o pesos, y elegir el tamaño del árbol con validación cruzada y 1-SE." },
    { h: "Tratar valores faltantes", t: "Construir surrogates y compararlos con imputación, dirección mayoritaria y dirección aprendida." },
  ] });

  // ======================================================================= 1. POR QUÉ ÁRBOLES
  L.sSection(D, { num: 1, title: "Por qué árboles", sub: "La segmentación como modelo" });
  L.sImage(D, { title: "Anatomía de un árbol: una partición recursiva del espacio", img: IMG + "c04_0.png", wide: true,
    points: ["Raíz: EXT2 ≤ 0,372. Nodos internos: preguntas binarias. Hojas: segmentos con su PD (de 2,9 % a 37,4 %)", "Cada camino raíz → hoja es una regla: \"si EXT2 ≤ 0,372 y > 0,22 y EDAD ≤ 39,9 → PD 25,1 %\"", "Derecha: el mismo árbol divide el plano EXT2 × EDAD en 7 rectángulos; la edad solo importa dentro de ciertos tramos de EXT2"] });
  L.sCards(D, { title: "Características principales de un árbol", cols: 3, cards: [
    { h: "No paramétrico", t: ["No supone forma lineal, monótona ni logística", "La forma la deciden los datos"] },
    { h: "Partición binaria recursiva", t: ["Cada nodo se divide en dos", "Búsqueda codiciosa (greedy): la mejor pregunta en cada nodo, sin mirar adelante"] },
    { h: "Predicción por tramos", t: ["La PD es constante dentro de la hoja", "Pocas PD distintas: tantas como hojas"] },
    { h: "Invariante a transformaciones", t: ["Solo importa el orden de los valores", "Sin escalado, WoE ni tratamiento de extremos"] },
    { h: "Interacciones automáticas", t: ["Una partición dentro de otra es una interacción", "No hay que especificar términos producto"] },
    { h: "Datos mixtos y faltantes", t: ["Numéricas y categóricas sin dummies", "Faltantes con surrogates (CART)"] },
  ] });
  L.sTable(D, { title: "El árbol frente a otros modelos", colW: [2.9, 2.3, 2.3, 2.3, 2.33], rowH: 0.49, fsize: 12,
    header: ["Criterio", "Árbol (CART)", "Logística / scorecard", "Ensembles de árboles", "Redes neuronales"],
    rows: [[B("Interpretabilidad"), B("Reglas legibles", L.HEX.green), B("Puntos por atributo", L.HEX.green), "Requiere SHAP", "Requiere SHAP"],
      [B("No linealidades"), B("Automáticas", L.HEX.green), "Hay que especificarlas", B("Automáticas", L.HEX.green), B("Automáticas", L.HEX.green)],
      [B("Interacciones"), B("Automáticas", L.HEX.green), "Hay que especificarlas", B("Automáticas", L.HEX.green), B("Automáticas", L.HEX.green)],
      [B("Preparación de datos"), B("Mínima", L.HEX.green), "WoE, escalado, extremos", B("Mínima", L.HEX.green), "Escalado, codificación"],
      [B("Faltantes"), "Surrogates", "Imputar o tramo propio", "Dirección aprendida", "Imputar"],
      [B("Estabilidad"), B("Baja (alta varianza)", L.HEX.crimson), B("Alta", L.HEX.green), "Alta", "Media"],
      [B("Discriminación"), B("Modesta", L.HEX.crimson), "Buena", B("La mejor en tabulares", L.HEX.green), "Buena con muchos datos"],
      [B("PD suave y calibrada"), B("Escalonada", L.HEX.crimson), B("Suave", L.HEX.green), "Suave (requiere calibrar)", "Suave (requiere calibrar)"],
      [B("Uso regulatorio"), "Segmentación, políticas", B("Estándar", L.HEX.green), "Creciente (con explicabilidad)", "Limitado"]],
    note: "Un solo árbol rara vez es el modelo final de PD: es un excelente segmentador y el ladrillo de los ensembles (sesiones 2-4)." });
  L.sImage(D, { title: "Fortaleza 1: efectos no lineales (forma de U)", img: IMG + "c06_1.png", wide: true,
    points: ["Utilización de la línea: riesgo alto si es muy baja (inactivos) o muy alta (sobreendeudamiento), bajo en la zona media", "La logística con la variable lineal solo dibuja una curva monótona: AUC 0,520 (casi azar)", "El árbol encuentra los tramos sin que nadie le diga la forma: AUC 0,704 con 29 hojas (PD verdadera: 0,707)"] });
  L.sImage(D, { title: "Fortaleza 2: interacciones (una región de riesgo)", img: IMG + "c08_2.png", wide: true,
    points: ["El riesgo sube solo si el score es bajo y la RCI alta a la vez: una región rectangular", "La logística aditiva solo inclina un plano (curvas de nivel rectas paralelas): AUC 0,778", "El árbol encuentra la región con dos preguntas encadenadas: AUC 0,784 (PD verdadera: 0,792)"] });
  L.sTable(D, { title: "Fortaleza 3: invariancia a transformaciones y robustez a extremos", colW: [4.6, 2.0, 2.2], rowH: 0.7, fsize: 14, w: 8.8,
    header: ["Variables de entrada (6 variables)", "AUC 2025 árbol", "AUC 2025 logística"],
    rows: [["Originales", "0,7280", "0,7537"], [B("log(EXT2), RCI³, e^(EDAD/10) + 50 RCI × 1 000"), B("0,7280", L.HEX.green), B("0,7402", L.HEX.crimson)]],
    side: ["El árbol solo usa el orden de los valores: cualquier transformación monótona da exactamente el mismo árbol", "50 valores absurdos no lo afectan: caen en la hoja de los extremos", "La logística pierde 1,4 puntos de AUC: necesita WoE, recortes o transformaciones adecuadas", "Profundidad 4, 300 clientes mínimo por hoja"] });
  L.sImage(D, { title: "En la cartera real: cuándo el árbol no gana", img: IMG + "c12_3.png", wide: true,
    points: ["EXT2, RCI y edad tienen relaciones casi monótonas con la PD: logística y árbol de 8 hojas logran el mismo AUC univariado (EXT2 0,716 vs. 0,711; RCI 0,569 vs. 0,570; edad 0,614)", "El árbol no es mejor por sí solo: su ventaja aparece con formas no monótonas, interacciones, extremos o variables sin preparar"] });
  L.sTimeline(D, { title: "Historia de los árboles de decisión", events: [
    { y: "1963", h: "AID", t: "Morgan y Sonquist: primer árbol de regresión automático, para detectar interacciones en encuestas." },
    { y: "1972-1980", h: "THAID y CHAID", t: "Clasificación (Messenger y Mandell); CHAID (Kass) con χ²: estándar de segmentación en marketing y crédito." },
    { y: "1984", h: "CART", t: "Breiman, Friedman, Olshen y Stone: particiones binarias, Gini, costos, poda por costo-complejidad, surrogates." },
    { y: "1986-1993", h: "ID3 y C4.5", t: "Quinlan: ganancia de información (entropía) y poda pesimista; base del aprendizaje automático." },
    { y: "1996-2001", h: "Bagging y Random Forest", t: "Breiman: promediar muchos árboles para reducir la varianza (sesión 2)." },
    { y: "1999-2001", h: "Gradient boosting", t: "Friedman: sumar árboles pequeños que corrigen los errores de los anteriores (sesión 3)." },
    { y: "2006", h: "Árboles condicionales", t: "Hothorn et al.: particiones por pruebas de permutación, sin sesgo hacia variables con muchos cortes." },
    { y: "2014-2017", h: "XGBoost, LightGBM, CatBoost", t: "Boosting escalable de árboles: el estándar actual en datos tabulares (sesión 4 y Módulo 5)." },
  ], note: "CART resolvió los problemas de AID y CHAID (cuándo parar, sesgo de las reglas de parada) con una idea: crecer de más y podar con validación cruzada." });
  L.sTable(D, { title: "Qué aportó cada algoritmo", colW: [2.1, 2.3, 2.6, 2.6, 2.53], rowH: 0.62, fsize: 12,
    header: ["Algoritmo", "Particiones", "Criterio", "Tamaño del árbol", "Faltantes y categóricas"],
    rows: [[B("AID (1963)"), "Binarias", "Reducción de varianza", "Regla de parada", "—"], [B("CHAID (1980)"), "Múltiples", "Prueba χ² con Bonferroni", "Regla de parada (p-valor)", "Categoría propia para faltantes"],
      [B("CART (1984)", L.HEX.green), "Binarias", "Gini / entropía / twoing", B("Poda por costo-complejidad + CV"), "Surrogates; orden por tasa de malos"], [B("C4.5 (1993)"), "Múltiples (categóricas)", "Razón de ganancia", "Poda pesimista", "Reparto fraccional de casos"],
      [B("CTree (2006)"), "Binarias", "Pruebas de permutación", "Significancia estadística", "Surrogates"], [B("XGBoost (2016)"), "Binarias, histogramas", "Ganancia de 2.º orden + regularización", "Profundidad, γ, λ", "Dirección aprendida"]] });
  L.sCode(D, { title: "Un árbol en código: scikit-learn", left: { h: "Entrenar e inspeccionar", code: "from sklearn.tree import DecisionTreeClassifier, export_text\n\narbol = DecisionTreeClassifier(\n    criterion=\"gini\",        # o \"entropy\"\n    max_depth=3,              # profundidad máxima\n    min_samples_leaf=200,     # mínimo por hoja\n    class_weight={0: 1, 1: 7.27},  # costos\n    ccp_alpha=0.0,            # poda (sección 4)\n    random_state=0)\narbol.fit(X_dev, y_dev)\nprint(export_text(arbol, feature_names=FEATS))\npd_hoja = arbol.predict_proba(X_oot)[:, 1]" },
    right: { h: "Leer el árbol como segmentación", code: "hoja = arbol.apply(X_oot)          # id de la hoja\nseg = (pd.DataFrame({\"hoja\": hoja, \"y\": y_oot})\n       .groupby(\"hoja\")\n       .agg(clientes=(\"y\", \"size\"),\n            tasa_malos=(\"y\", \"mean\")))\n\narbol.get_n_leaves(), arbol.get_depth()\narbol.feature_importances_\n\nfrom sklearn.tree import plot_tree\nplot_tree(arbol, feature_names=FEATS,\n          filled=True, proportion=True)" },
    note: "scikit-learn implementa CART (particiones binarias, Gini, poda por costo-complejidad), pero no surrogates: los implementamos en el notebook." });
  L.sCards(D, { title: "Usos del árbol en riesgo de crédito", cols: 3, cards: [
    { h: "Segmentación", t: ["Definir segmentos antes de construir scorecards (nuevos vs. recurrentes, producto)", "Cada hoja: un segmento con su PD"] },
    { h: "Reglas de política", t: ["Filtros de originación legibles", "Zonas de revisión manual"] },
    { h: "Detección de interacciones", t: ["Encontrar pares de variables para la logística (Módulo 3)", "Árboles sobre los residuos"] },
    { h: "Cobranza", t: ["Estrategias por segmento de comportamiento", "Prioridad de gestión"] },
    { h: "Análisis exploratorio", t: ["Entender qué combina riesgo alto", "Validar hipótesis del negocio"] },
    { h: "Base de los ensembles", t: ["Bagging, random forest, boosting", "Sesiones 2 a 4 y Módulo 5"] },
  ] });

  // ======================================================================= 2. IMPUREZA
  L.sSection(D, { num: 2, title: "Impureza y partición óptima", sub: "¿Qué pregunta separa mejor a buenos y malos?" });
  L.sFormula(D, { title: "Impureza de un nodo y reducción por una partición", formula: "ΔI(s, t) = i(t) − p_L · i(t_L) − p_R · i(t_R)", tex: "\\Delta I(s, t) = i(t) - p_L\\, i(t_L) - p_R\\, i(t_R)", fsize: 30,
    where: [["Gini", "i(t) = 1 − Σⱼ p(j|t)² = 2p(1 − p) con dos clases"], ["Entropía", "i(t) = −Σⱼ p(j|t) log₂ p(j|t)"], ["Error", "i(t) = 1 − maxⱼ p(j|t) = mín(p, 1 − p)"], ["p_L, p_R", "Proporción de clientes del nodo que va a cada hijo"], ["s*", "Partición elegida: argmax ΔI(s, t) sobre variables y cortes"]],
    example: { h: "Propiedades (def. 2.5)", t: ["Máxima con clases mezcladas por igual", "Cero en un nodo puro", "Simétrica", "Estrictamente cóncava (Gini, entropía) → toda partición útil tiene ΔI > 0"] } });
  L.sTable(D, { title: "La impureza en cinco nodos", colW: [3.0, 1.2, 1.2, 1.3, 1.3, 1.4, 1.2], rowH: 0.6, fsize: 14, w: 10.6,
    header: ["Nodo", "Malos", "Buenos", "p(malo)", "Gini", "Entropía", "Error"],
    rows: [["Mezcla total", "500", "500", "50,0 %", B("0,500"), "1,000", "0,500"], ["Cartera (8,7 % de malos)", "87", "913", "8,7 %", "0,159", "0,426", "0,087"], ["Segmento riesgoso", "300", "700", "30,0 %", "0,420", "0,881", "0,300"], ["Segmento sano", "20", "980", "2,0 %", "0,039", "0,141", "0,020"], ["Puro", "0", "1 000", "0,0 %", B("0,000", L.HEX.green), "0,000", "0,000"]],
    note: "Gini = 2p(1 − p): para la cartera, 2 × 0,087 × 0,913 = 0,159. Un buen árbol produce hijos con impureza menor que la del padre." });
  L.sImage(D, { title: "ΔI es la distancia entre la curva y la cuerda", img: IMG + "c15_4.png", wide: true,
    points: ["La impureza ponderada de los hijos es un punto de la cuerda que une i(t_L) e i(t_R); ΔI es la distancia vertical a la curva en el padre", "Gini y entropía son estrictamente cóncavas: la curva siempre queda sobre la cuerda → ΔI > 0 en toda partición útil", "La tasa de error es lineal por tramos: si ambos hijos quedan del mismo lado de 50 %, la cuerda coincide con la curva y ΔI = 0"] });
  L.sTable(D, { title: "El ejemplo de Breiman et al. (sección 4.1)", colW: [3.6, 1.8, 1.8, 1.8], rowH: 0.7, fsize: 15, w: 9.0,
    header: ["Partición de un nodo (400 buenos, 400 malos)", "ΔI Gini", "ΔI entropía", "ΔI error"],
    rows: [["s₁ → (300 buenos, 100 malos) | (100, 300)", "0,1250", "0,1887", "0,2500"], [B("s₂ → (200, 400) | (200, 0) ← nodo puro", L.HEX.green), B("0,1667", L.HEX.green), B("0,3113", L.HEX.green), "0,2500"]],
    side: ["Con la tasa de error, ambas particiones valen lo mismo", "Gini y entropía prefieren s₂, que crea un nodo puro de 200 casos: un segmento terminado", "Cálculo Gini de s₂: 0,5 − ¾ × 2(⅔)(⅓) − ¼ × 0 = 0,1667", "En crédito: preferir segmentos con PD muy baja o muy alta"] });
  L.sSteps(D, { title: "Calculémoslo juntos: ΔI de la partición s₂",
    datos: { h: "Nodo de Breiman et al.", lines: ["400 buenos y 400 malos", "s₂ manda (200 buenos, 400 malos) a la izquierda y (200 buenos, 0 malos) a la derecha", "Criterio: Gini = 2p(1 − p)"] },
    steps: [
      { label: "Gini del padre", tex: "i(t) = 2 \\times 0{,}5 \\times 0{,}5 = 0{,}5" },
      { label: "Gini del hijo izquierdo (¾ de los casos)", tex: "i(t_L) = 2 \\times \\tfrac{2}{3} \\times \\tfrac{1}{3} = 0{,}444" },
      { label: "Gini del hijo derecho (puro, ¼ de los casos)", tex: "i(t_R) = 0" },
      { label: "Reducción de impureza", tex: "\\Delta I = 0{,}5 - \\tfrac34 \\times 0{,}444 - \\tfrac14 \\times 0 = 0{,}1667" } ],
    result: "s₁ da ΔI = 0,125: Gini prefiere s₂ porque crea un segmento terminado (nodo puro)." });
  L.sImage(D, { title: "Cómo se encuentra la partición óptima: 12 clientes", img: IMG + "c19_5.png", wide: true,
    points: ["Los cortes candidatos son los puntos medios entre valores ordenados: con 12 clientes, 11 cortes", "Para cada corte: contar buenos y malos a cada lado, calcular el Gini de cada hijo y ΔI", "Padre: 5 malos de 12 → Gini 0,486. Óptimo: EXT2 ≤ 0,41 → izquierda 4 malos de 5, derecha 1 de 7 → ΔI = 0,210"] });
  L.sTable(D, { title: "El cálculo detrás del gráfico", colW: [1.1, 1.0, 1.2, 1.0, 1.2, 1.3, 1.3, 1.2], rowH: 0.4, fsize: 12, w: 9.3,
    header: ["Corte", "n izq.", "Malos izq.", "n der.", "Malos der.", "Gini izq.", "Gini der.", "ΔI"],
    rows: [["0,150", "1", "1", "11", "4", "0,000", "0,463", "0,062"], ["0,215", "2", "2", "10", "3", "0,000", "0,420", "0,136"], ["0,280", "3", "2", "9", "3", "0,444", "0,444", "0,042"], ["0,345", "4", "3", "8", "2", "0,375", "0,375", "0,111"],
      [B("0,410", L.HEX.green), "5", "4", "7", "1", "0,320", "0,245", B("0,210", L.HEX.green)], ["0,480", "6", "4", "6", "1", "0,444", "0,278", "0,125"], ["0,550", "7", "4", "5", "1", "0,490", "0,320", "0,067"], ["0,605", "8", "4", "4", "1", "0,500", "0,375", "0,028"],
      ["0,670", "9", "5", "3", "0", "0,494", "0,000", "0,116"], ["0,745", "10", "5", "2", "0", "0,500", "0,000", "0,069"], ["0,815", "11", "5", "1", "0", "0,496", "0,000", "0,032"]],
    side: ["ΔI(0,41) = 0,486 − 5/12 × 0,320 − 7/12 × 0,245 = 0,210", "Cortes que aíslan a 1-2 clientes puros (0,15; 0,815) tienen ΔI bajo: pesan poco", "Con datos ordenados, los conteos se actualizan con una suma acumulada"] });
  L.sSteps(D, { title: "Calculémoslo juntos: ΔI del mejor corte",
    datos: { h: "12 clientes, corte EXT2 ≤ 0,41", lines: ["Padre: 5 malos de 12", "Izquierda: 5 clientes, 4 malos", "Derecha: 7 clientes, 1 malo"] },
    steps: [
      { label: "Gini del padre", tex: "i(t) = 2 \\times \\tfrac{5}{12} \\times \\tfrac{7}{12} = 0{,}486" },
      { label: "Gini de la izquierda", tex: "i(t_L) = 2 \\times 0{,}8 \\times 0{,}2 = 0{,}320" },
      { label: "Gini de la derecha", tex: "i(t_R) = 2 \\times \\tfrac{1}{7} \\times \\tfrac{6}{7} = 0{,}245" },
      { label: "Pondero y resto", tex: "\\Delta I = 0{,}486 - \\tfrac{5}{12}\\times 0{,}320 - \\tfrac{7}{12}\\times 0{,}245 = 0{,}210" } ],
    result: "Se repite para los 11 cortes y se elige el de mayor ΔI: EXT2 ≤ 0,41." });
  L.sImage(D, { title: "En la cartera: el perfil de ΔI de cada variable en la raíz", img: IMG + "c21_6.png", wide: true,
    points: ["Se evalúan todos los cortes de todas las variables: EXT2 ≤ 0,372 gana (ΔI 0,0062), seguida de EXT3 (0,0045), edad (0,0015) y RCI (0,0011)", "Cerca del óptimo hay una meseta: pequeños cambios en los datos pueden mover el corte o cambiar la variable ganadora (inestabilidad)"] });
  L.sCode(D, { title: "La búsqueda exhaustiva en código", left: { h: "Mejor corte de un nodo (O(p · n log n))", size: 11.5, code: "def mejor_corte(X, y, min_hoja=1, f=gini_p):\n    n, n1 = len(y), y.sum(); i_t = f(n1 / n)\n    mejor = (0.0, None, None)  # (ΔI, var, corte)\n    for j in range(X.shape[1]):\n        o = np.argsort(X[:, j])\n        xs, ys = X[o, j], y[o]\n        nL = np.arange(1, n)          # n a la izq.\n        n1L = np.cumsum(ys)[:-1]      # malos a la izq.\n        ok = (xs[1:] != xs[:-1]) & (nL >= min_hoja) \\\n             & (n - nL >= min_hoja)\n        dI = (i_t - nL/n * f(n1L/nL)\n              - (n-nL)/n * f((n1-n1L)/(n-nL)))\n        dI = np.where(ok, dI, -1); k = dI.argmax()\n        if dI[k] > mejor[0]:\n            mejor = (dI[k], j, (xs[k] + xs[k+1]) / 2)\n    return mejor" },
    right: { h: "Crecer el árbol recursivamente", size: 11.5, code: "def crecer(X, y, prof=0, max_prof=3,\n           min_hoja=200, f=gini_p):\n    nodo = {\"n\": len(y), \"p\": y.mean()}\n    if prof < max_prof and len(y) >= 2*min_hoja:\n        dI, j, c = mejor_corte(X, y, min_hoja, f)\n        if j is not None and dI > 0:\n            izq = X[:, j] <= c\n            nodo.update(var=j, corte=c, dI=dI,\n                L=crecer(X[izq], y[izq], prof+1,\n                         max_prof, min_hoja, f),\n                R=crecer(X[~izq], y[~izq], prof+1,\n                         max_prof, min_hoja, f))\n    return nodo\n\n# Verificación: mismas particiones y PD que\n# DecisionTreeClassifier (diferencia 0)" } });
  L.sTable(D, { title: "CART desde cero sobre la cartera de consumo", colW: [4.4, 1.6, 1.6, 1.8], rowH: 0.5, fsize: 14, w: 9.4,
    header: ["Nodo (profundidad 3)", "Clientes", "PD", "ΔI Gini"],
    rows: [["Raíz: EXT2 ≤ 0,372", "45 092", "8,7 %", "0,0062"], ["EXT2 ≤ 0,220", "5 800", "23,2 %", "0,0100"], ["  EXT3 ≤ 0,132 (hoja izquierda)", "234", B("55,6 %", L.HEX.crimson), "—"], ["  EDAD ≤ 39,9", "4 654", "19,7 %", "0,0049"],
      ["EXT2 ≤ 0,592", "39 292", "6,5 %", "0,0018"], ["  EXT3 ≤ 0,288", "14 735", "10,5 %", "0,0017"]],
    side: ["La implementación propia (≈ 40 líneas) reproduce exactamente las particiones de DecisionTreeClassifier", "Las PD de las hojas van de 2,5 % a 55,6 %: el árbol es un segmentador", "AUC 2025: 0,707"],
    note: "Desarrollo 2022-2024: 45 092 clientes, tasa de malos 8,69 %." });
  L.sTable(D, { title: "Gini, entropía y tasa de error en los datos", colW: [2.8, 3.0, 1.4, 1.6], rowH: 0.7, fsize: 15, w: 8.8,
    header: ["Criterio", "Partición de la raíz", "Hojas", "AUC 2025"],
    rows: [["Gini", "EXT2 ≤ 0,372", "8", "0,707"], ["Entropía", "EXT2 ≤ 0,372", "8", "0,722"], [B("Tasa de error", L.HEX.crimson), "EXT2 (corte extremo)", B("2", L.HEX.crimson), B("0,515", L.HEX.crimson)]],
    side: ["Gini y entropía eligen la misma raíz y difieren en niveles más profundos; la diferencia de AUC no es una regla general", "Con 8,7 % de malos, solo 247 de los 43 491 cortes de EXT2 tienen ΔI > 0 con la tasa de error: los que aíslan un grupo minúsculo con mayoría de malos", "El árbol de error hace una partición y se detiene: por eso CART crece con Gini o entropía"] });

  // ======================================================================= 3. PRIORS Y COSTOS
  L.sSection(D, { num: 3, title: "Priors, costos y variables categóricas", sub: "Aprobar a un mal pagador cuesta más que rechazar a un buen pagador" });
  L.sTable(D, { title: "La matriz de costos de mala clasificación", colW: [2.6, 3.1, 3.1], rowH: 0.9, fsize: 15, w: 8.8,
    header: ["Cliente real", "Se aprueba", "Se rechaza"],
    rows: [[B("Bueno"), B("Gana el margen: 8,25 % del monto", L.HEX.green), B("Costo de oportunidad: 8,25 %", L.HEX.gold)], [B("Malo"), B("Pérdida: 60 % del monto (EAD 80 % × LGD 75 %)", L.HEX.crimson), "0"]],
    side: ["Regla de mínimo costo esperado: rechazar una hoja si p · 0,60 > (1 − p) · 0,0825", "⟺ p(malo | hoja) > 0,0825 / 0,6825 = 12,1 %", "La regla de mayoría (p > 50 %) solo es correcta si ambos errores cuestan lo mismo", "Es la misma PD de equilibrio del Módulo 3"] });
  L.sFormula(D, { title: "Costos de mala clasificación como priors alterados", formula: "π′(j) = C(j) · π(j) / Σₖ C(k) · π(k)          C(j) = Σᵢ C(i | j)", tex: "\\pi'(j) = \\frac{C(j)\\,\\pi(j)}{\\sum_k C(k)\\,\\pi(k)} \\qquad\\qquad C(j) = \\sum_i C(i \\mid j)", fsize: 24,
    where: [["π(j)", "Prior de la clase j (proporción en la población)"], ["C(i | j)", "Costo de clasificar como i a un caso de clase j"], ["π′(j)", "Prior alterado: el árbol se construye como si los malos fueran más frecuentes"], ["class_weight", "En scikit-learn: pesos proporcionales a C(j), en la impureza y en la asignación de hojas"]],
    example: { h: "En el caso", t: ["Priors originales: 91,3 % / 8,7 %", "Peso L/m = 0,60 / 0,0825 = 7,3", "Priors alterados: 59,1 % / 40,9 %", "Breiman et al., sección 4.4"] } });
  L.sTable(D, { title: "Efecto del peso de un malo en el árbol (profundidad 4)", colW: [1.3, 1.5, 1.7, 1.3, 1.4, 1.5, 1.6, 1.8], rowH: 0.56, fsize: 12,
    header: ["Peso", "Prior malos", "Raíz", "Hojas rechazo", "Rechazo 2025", "% malos capturados", "Tasa malos aprob.", "Costo total S/ MM"],
    rows: [["1", "8,7 %", "EXT2 ≤ 0,372", "1 de 15", "0,4 %", "3,2 %", "5,69 %", B("18,98", L.HEX.crimson)], ["2", "16,0 %", "EXT2 ≤ 0,414", "3 de 15", "1,7 %", "7,9 %", "5,49 %", "18,21"],
      ["4", "27,6 %", "EXT2 ≤ 0,495", "5 de 16", "7,3 %", "26,3 %", "4,65 %", B("16,50", L.HEX.green)], [B("7,3 (L/m)"), "40,9 %", "EXT2 ≤ 0,495", "8 de 16", "19,7 %", "49,5 %", "3,69 %", "16,68"],
      ["12", "53,3 %", "EXT2 ≤ 0,580", "10 de 16", "42,4 %", "73,5 %", "2,69 %", "20,47"], ["20", "65,5 %", "EXT2 ≤ 0,587", "11 de 16", "59,3 %", "85,7 %", "2,06 %", B("24,20", L.HEX.crimson)]],
    note: "Costo = 60 % del monto de los malos aprobados + 8,25 % del monto de los buenos rechazados, sobre las solicitudes 2025. Los pesos cambian la asignación de las hojas y también las particiones (la raíz pasa de 0,372 a 0,495)." });
  L.sImage(D, { title: "El peso correcto sale de la economía, no de balancear las clases", img: IMG + "c26_7.png", wide: true,
    points: ["Sin pesos el árbol casi no rechaza (0,4 %) y aprueba casi todos los malos: S/ 19,0 MM de costo", "Con pesos entre 4 y 7,3 el costo cae a ~S/ 16,5 MM; en 2025 (año benigno) el mínimo está en un peso algo menor que L/m", "Árbol sin pesos + umbral de costo 12,1 % en la PD de la hoja: rechazo 17,2 % y costo S/ 16,55 MM, muy similar: los costos actúan sobre todo en la asignación"] });
  L.sStats(D, { title: "Variables categóricas: el teorema de orden (Breiman et al., teorema 4.5)", stats: [
    { v: "4 095", l: "Particiones binarias posibles de 13 categorías (2¹²−1)", color: L.HEX.crimson },
    { v: "12", l: "Particiones necesarias si se ordenan por tasa de malos", color: L.HEX.green },
    { v: "14,6 s → 0,03 s", l: "Tiempo: fuerza bruta vs. orden", color: L.HEX.navy, size: 34 },
    { v: "Idéntico", l: "Mismo subconjunto y misma ΔI = 0,001003", color: L.HEX.gold, size: 36 },
  ], points: ["Con dos clases, la partición óptima de una categórica separa las categorías ordenadas por p(malo | categoría): basta probar L − 1 cortes", "Es la misma idea que el WoE del Módulo 3 y la base del tratamiento categórico de XGBoost, LightGBM y CatBoost (Módulo 5)", "Riesgo: con muchas categorías (agencia, empleador) el orden por tasa observada sobreajusta → target statistics ordenados de CatBoost"] });

  // ======================================================================= 4. PODA
  L.sSection(D, { num: 4, title: "Sobreajuste y poda por costo-complejidad", sub: "Crecer de más y podar hacia atrás" });
  L.sTable(D, { title: "Un árbol sin límites memoriza los datos", colW: [1.5, 1.1, 1.4, 1.2, 1.3, 1.5], rowH: 0.5, fsize: 12, w: 8.0,
    header: ["Hojas", "Profundidad", "AUC desarrollo", "AUC 2025", "Log-loss 2025", "Hojas con 1 cliente"],
    rows: [["2", "1", "0,617", "0,605", "0,218", "0"], ["8", "4", "0,701", "0,698", "0,209", "0"], ["16", "5", "0,729", "0,730", "0,206", "0"], [B("64", L.HEX.green), "9", "0,745", B("0,736", L.HEX.green), "0,211", "0"],
      ["256", "17", "0,766", "0,719", "0,250", "26"], ["1 024", "27", "0,812", "0,650", "0,402", "292"], [B("4 861 (sin límite)", L.HEX.crimson), "48", B("1,000", L.HEX.crimson), B("0,547", L.HEX.crimson), B("1,187", L.HEX.crimson), "2 075"]],
    side: ["Sin límites, el árbol crece hasta que cada hoja es pura: AUC 1,000 en desarrollo", "Fuera de tiempo cae a 0,547: casi azar", "2 075 hojas tienen un solo cliente: PD de 0 % o 100 % → el log-loss se multiplica por 6", "El AUC fuera de tiempo es máximo entre 16 y 128 hojas"] });
  L.sImage(D, { title: "La curva del sobreajuste", img: IMG + "c30_8.png", wide: true,
    points: ["Izquierda: hasta ~30 hojas, desarrollo y 2025 suben juntos; desde ~100 hojas se separan: el árbol aprende ruido", "Derecha: las hojas puras dan PD extremas (0 % o 100 %), y el log-loss fuera de tiempo explota: un error con PD 0 % cuesta infinito"] });
  L.sImage(D, { title: "Árbol complejo vs. árbol legible", img: IMG + "c31_9.png", wide: true,
    points: ["Profundidad 7: hasta 128 hojas, reglas de 7 condiciones; imposible de explicar al comité o al cliente", "8 hojas: reglas de 3 condiciones, PD de 2,5 % a 55,6 %, y un AUC 2025 casi igual"] });
  L.sImage(D, { title: "Por qué no basta una regla de parada: el efecto horizonte", img: IMG + "c33_10.png", wide: true,
    points: ["XOR: 20 % de malos en los cuadrantes opuestos, 3 % en los demás. Ninguna variable sola informa", "En la raíz, el mejor ΔI es 0,00005 (un corte inútil en el borde): una regla de parada se detiene con AUC 0,500", "Si se deja crecer, los niveles 2-4 reducen la impureza 311 veces más y el árbol alcanza AUC 0,715 (PD verdadera: 0,712)"] });
  L.sFormula(D, { title: "Costo-complejidad y el eslabón más débil (cap. 3)", formula: "R_α(T) = R(T) + α · |T̃|          g(t) = [R(t) − R(T_t)] / (|T̃_t| − 1)", tex: "R_\\alpha(T) = R(T) + \\alpha\\,\\lvert\\tilde T\\rvert \\qquad\\qquad g(t) = \\frac{R(t) - R(T_t)}{\\lvert\\tilde T_t\\rvert - 1}", fsize: 24,
    where: [["R(T)", "Costo del árbol T (impureza ponderada de las hojas en scikit-learn)"], ["|T̃|", "Número de hojas: penalización por complejidad"], ["T_t", "Rama que cuelga del nodo t"], ["g(t)", "α al que conviene colapsar la rama T_t en la hoja t"], ["Weakest link", "Podar el nodo con menor g(t); repetir → secuencia anidada T₁ ⊃ T₂ ⊃ … ⊃ {raíz}"]],
    example: { h: "Resultado clave (teorema 3.10)", t: ["Para cada α existe un único subárbol mínimo que minimiza R_α", "Los subárboles óptimos son anidados", "Basta calcular una secuencia de árboles, no todos los subárboles posibles"] } });
  L.sTable(D, { title: "Weakest link a mano: un árbol de 6 hojas", colW: [0.9, 2.3, 1.2, 1.7, 1.7, 1.3, 1.5], rowH: 0.55, fsize: 13, w: 10.6,
    header: ["Nodo", "Pregunta", "Clientes", "R(t) como hoja", "R(T_t) rama", "Hojas rama", "g(t)"],
    rows: [[B("6", L.HEX.crimson), "EDAD ≤ 39,85", "4 654", "0,03260", "0,03210", "2", B("5,05·10⁻⁴", L.HEX.crimson)], ["3", "EXT3 ≤ 0,288", "14 735", "0,06117", "0,06062", "2", "5,48·10⁻⁴"], ["1", "EXT2 ≤ 0,220", "5 800", "0,04580", "0,04400", "3", "8,97·10⁻⁴"],
      ["2", "EXT2 ≤ 0,592", "39 292", "0,10665", "0,10451", "3", "1,07·10⁻³"], ["0", "EXT2 ≤ 0,372 (raíz)", "45 092", "0,15864", "0,14851", "6", "2,03·10⁻³"]],
    note: "g(6) = (0,03260 − 0,03210) / (2 − 1) = 5,05·10⁻⁴: es el primer α de scikit-learn. Se poda el nodo 6, se recalculan los g(t) y se repite: α = 5,05·10⁻⁴, 5,48·10⁻⁴, 1,29·10⁻³, 1,59·10⁻³, 6,19·10⁻³." });
  L.sSteps(D, { title: "Calculémoslo juntos: el primer eslabón más débil",
    datos: { h: "Nodo 6: EDAD ≤ 39,85", lines: ["Costo si el nodo fuera una hoja: R(t) = 0,03260", "Costo de su rama (2 hojas): R(T_t) = 0,03210", "Hojas de la rama: 2"] },
    steps: [
      { label: "Cuánto empeora al podar", tex: "R(t) - R(T_t) = 0{,}03260 - 0{,}03210 = 0{,}00050" },
      { label: "Cuántas hojas ahorro", tex: "|\\tilde T_t| - 1 = 2 - 1 = 1" },
      { label: "El α de este nodo", tex: "g(6) = \\frac{0{,}00050}{1} = 5{,}05 \\cdot 10^{-4}" },
      { label: "Comparo con los demás nodos", tex: "g(6) < g(3) = 5{,}48 \\cdot 10^{-4} < \\dots \\;\\Rightarrow\\; \\text{se poda el nodo 6}" } ],
    result: "5,05·10⁻⁴ es exactamente el primer α de cost_complexity_pruning_path de scikit-learn." });
  L.sImage(D, { title: "La secuencia de poda del árbol grande", img: IMG + "c36_11.png", wide: true,
    points: ["Árbol grande (min_samples_leaf = 50): 597 hojas. Primer weakest link calculado a mano: g = 1,162·10⁻⁷ = α₁ de scikit-learn", "A medida que α crece, el subárbol óptimo tiene menos hojas y la impureza de las hojas R(T) sube: la penalización cambia complejidad por ajuste"] });
  L.sImage(D, { title: "Elegir α: validación cruzada y regla de 1-SE", img: IMG + "c38_12.png",
    points: ["El error CV (log-loss, 5 folds) cae rápido y queda plano en un amplio rango de tamaños; sube con más de ~100 hojas", "Mínimo CV: 30 hojas", "Regla 1-SE: el árbol más pequeño con error ≤ mínimo + 1 SE → 21 hojas (α = 1,2·10⁻⁴)", "Podado: AUC 0,732 en desarrollo y 0,732 en 2025. Sin podar (597 hojas): 0,833 y 0,686"] });
  L.sImage(D, { title: "Las hojas del árbol podado como segmentos", img: IMG + "c39_13.png", wide: true,
    points: ["21 hojas ordenadas por PD de desarrollo; la tasa 2025 conserva el orden en general (correlación de rangos 0,83), con un nivel menor por el año benigno", "Las hojas pequeñas y riesgosas (H18-H21) son inestables: su tasa 2025 cae a la mitad o un tercio. Hojas pequeñas = PD poco confiables"] });
  L.sCode(D, { title: "La poda en código", left: { h: "Secuencia de poda", code: "grande = DecisionTreeClassifier(\n    min_samples_leaf=50, random_state=0)\ngrande.fit(X, y)\n\npath = grande.cost_complexity_pruning_path(X, y)\nalphas = path.ccp_alphas      # α₁ < α₂ < …\nimps = path.impurities        # R(T) de cada subárbol\n\n# cada α define un subárbol óptimo\nfor a in alphas[::10]:\n    t = DecisionTreeClassifier(\n        min_samples_leaf=50, ccp_alpha=a).fit(X, y)\n    print(a, t.get_n_leaves())" },
    right: { h: "Validación cruzada y regla 1-SE", code: "cv = StratifiedKFold(5, shuffle=True,\n                     random_state=0)\nres = []\nfor a in alphas[::max(1, len(alphas)//40)]:\n    s = cross_val_score(\n        DecisionTreeClassifier(\n            min_samples_leaf=50, ccp_alpha=a),\n        X, y, cv=cv, scoring=\"neg_log_loss\")\n    res.append((a, -s.mean(), s.std()/np.sqrt(5)))\nr = pd.DataFrame(res, columns=[\"a\", \"ll\", \"se\"])\nk = r.ll.idxmin()\na_1se = r[r.ll <= r.ll[k] + r.se[k]].a.max()\npodado = DecisionTreeClassifier(\n    min_samples_leaf=50, ccp_alpha=a_1se).fit(X, y)" },
    note: "la regla 1-SE elige el α más grande (árbol más simple) cuyo error CV no es estadísticamente peor que el mínimo." });

  // ======================================================================= 5. SURROGATES
  L.sSection(D, { num: 5, title: "Surrogates y valores faltantes", sub: "¿Qué hace el árbol cuando falta la variable de la pregunta?" });
  L.sTable(D, { title: "El problema: aplicar el árbol a un cliente con datos faltantes", colW: [2.8, 4.7, 4.63], rowH: 0.66, fsize: 13,
    header: ["Estrategia", "Idea", "Limitación"],
    rows: [[B("Descartar"), "No calificar al cliente", "Inaceptable en originación"], [B("Imputar (mediana)"), "Reemplazar el faltante por un valor fijo", "Ignora las otras variables del cliente; lo manda siempre al mismo lado"],
      [B("Dirección mayoritaria"), "Mandar el caso al hijo con más clientes", "Igual para todos los clientes"], [B("Surrogates (CART)", L.HEX.green), "Usar otra variable que imita la partición", "Ayuda solo si existe una variable parecida"],
      [B("Dirección aprendida"), "Aprender en el entrenamiento a qué lado van los faltantes (XGBoost, scikit-learn ≥ 1.3)", "Requiere faltantes en el entrenamiento con el mismo mecanismo"]],
    note: "Un surrogate es una partición sustituta: si falta EXT2 para la pregunta \"¿EXT2 ≤ 0,372?\", CART pregunta por otra variable que mande al cliente al mismo lado con la mayor probabilidad." });
  L.sFormula(D, { title: "Qué es un surrogate (Breiman et al., sección 5.3)", formula: "λ(s* | s̃ₘ) = [ mín(p_L, p_R) − (1 − p(s*, s̃ₘ)) ] / mín(p_L, p_R)", tex: "\\lambda(s^{*} \\mid \\tilde s_m) = \\frac{\\min(p_L, p_R) - \\big(1 - p(s^{*}, \\tilde s_m)\\big)}{\\min(p_L, p_R)}", fsize: 26,
    where: [["s*", "Partición principal del nodo (p. ej., EXT2 ≤ 0,372)"], ["s̃ₘ", "Mejor partición de otra variable xₘ para imitar a s*"], ["p(s*, s̃ₘ)", "P(ambas mandan el caso al mismo lado): % de acuerdo"], ["mín(p_L, p_R)", "Error de la regla de mayoría (mandar todo al hijo grande)"], ["λ", "1 = imita perfecto; ≤ 0 = no mejor que la mayoría → se descarta"]],
    example: { h: "Cómo se usa", t: ["Para cada nodo se guardan varios surrogates ordenados por λ", "Si falta la variable principal, se usa el primer surrogate disponible", "Si faltan todos, la regla de mayoría", "La importancia de Breiman suma también el ΔI de los surrogates"] } });
  L.sTable(D, { title: "Surrogates en la cartera: uno débil y uno fuerte", colW: [4.6, 1.8, 1.4], rowH: 0.46, fsize: 13, w: 7.8,
    header: ["Partición y surrogate", "% acuerdo", "λ"],
    rows: [[B("Principal: EXT2 ≤ 0,372 (mayoría 87,1 %)"), "", ""], ["EXT3 ≤ 0,187 → izquierda", "88,0 %", B("+0,07", L.HEX.gold)], ["PENSIONISTA", "87,1 %", "0,00"], ["AMT_REQ_CREDIT_BUREAU_YEAR > 6", "86,9 %", "−0,02"],
      [B("Principal: RCI ≤ 0,30 (mayoría 56,6 %)"), "", ""], ["AMT_ANNUITY ≤ 1 247 → izquierda", "82,1 %", B("+0,59", L.HEX.green)], ["LTI ≤ 0,62", "73,1 %", "+0,38"], ["AMT_CREDIT ≤ 30 000", "68,7 %", "+0,28"]],
    side: ["EXT2 es un score externo insustituible: el mejor surrogate apenas supera a la mayoría", "La RCI tiene un surrogate fuerte: la cuota, su numerador", "Los surrogates pueden ser variables que el árbol no usa en sus particiones (cuota, LTI, monto)"] });
  L.sImage(D, { title: "Cómo se ve el acuerdo entre la partición y su surrogate", img: IMG + "c42_14.png", wide: true,
    points: ["Verde: clientes que la partición principal y el surrogate mandan al mismo lado; rojo: desacuerdo", "Izquierda: EXT3 casi no reproduce el corte de EXT2 (λ = 0,07). Derecha: la cuota reproduce el corte de la RCI en el 82 % de los casos (λ = 0,59)"] });
  L.sCode(D, { title: "Surrogates en código (scikit-learn no los implementa)", left: { h: "Buscar los surrogates de una partición", size: 11.5, code: "def surrogates(D, izq, excluir, pool, nq=60):\n    pL = izq.mean(); m = min(pL, 1 - pL)\n    out = []\n    for v in pool:\n        if v == excluir: continue\n        x = D[v].values; mejor = (0, None, None)\n        for c in np.unique(np.quantile(\n                x, np.linspace(.01, .99, nq))):\n            a = ((x <= c) == izq).mean()\n            for acu, lado in [(a, \"≤\"), (1-a, \">\")]:\n                if acu > mejor[0]: mejor = (acu, c, lado)\n        lam = (m - (1 - mejor[0])) / m\n        out.append((v, *mejor, lam))\n    return sorted(out, key=lambda t: -t[1])" },
    right: { h: "Predecir con surrogates", size: 11.5, code: "def predecir(x, x_pool):\n    t = 0\n    while hijo_izq[t] != -1:\n        v = x[variable[t]]\n        if not np.isnan(v):\n            izq = v <= umbral[t]\n        else:\n            izq = mayoria_izq[t]      # por defecto\n            for j, c, lado in SUR[t]:\n                w = x_pool[j]\n                if not np.isnan(w):\n                    izq = (w <= c) if lado == \"≤\" \\\n                          else (w > c)\n                    break\n        t = hijo_izq[t] if izq else hijo_der[t]\n    return pd_hoja[t]" },
    note: "en el notebook se calculan los surrogates de los 20 nodos internos del árbol podado, cada uno con los clientes que llegan a ese nodo. En R, rpart los implementa de forma nativa." });
  L.sImage(D, { title: "Experimento: ¿qué estrategia funciona cuando faltan datos?", img: IMG + "c44_15.png", wide: true,
    points: ["Se borra EXT2 o la RCI en el 20 %, 50 % y 100 % de los clientes de 2025 y se mide el AUC del árbol podado (21 hojas)", "Falta EXT2: con 100 % de faltantes, mediana y dirección mayoritaria caen a 0,631; los surrogates de todos los nodos sostienen 0,677 y la dirección aprendida 0,694", "Falta la RCI: pesa poco en el árbol; los surrogates recuperan casi todo (0,730 vs. 0,732)"] });
  L.sTable(D, { title: "Resultados del experimento de faltantes (AUC 2025)", colW: [1.6, 1.5, 1.9, 2.0, 1.9, 2.2], rowH: 0.48, fsize: 13,
    header: ["Falta", "% faltante", "Imputar mediana", "Dirección mayoritaria", "Surrogates (CART)", "Dirección aprendida"],
    rows: [["EXT2", "0 %", "0,732", "0,732", "0,732", "0,723"], ["EXT2", "20 %", "0,714", "0,714", B("0,720", L.HEX.green), "0,712"], ["EXT2", "50 %", "0,680", "0,680", B("0,700", L.HEX.green), "0,696"], ["EXT2", "100 %", B("0,631", L.HEX.crimson), B("0,631", L.HEX.crimson), "0,677", B("0,694", L.HEX.green)],
      ["RCI", "20 %", "0,731", "0,731", B("0,732", L.HEX.green), "0,729"], ["RCI", "100 %", "0,728", "0,728", B("0,730", L.HEX.green), "0,728"]],
    note: "Imputar la mediana y la dirección mayoritaria coinciden aquí (la mediana de EXT2 cae del lado mayoritario). La dirección aprendida se entrena con faltantes en desarrollo: gana cuando los faltantes son masivos, pero pierde algo cuando no los hay (0,723)." });
  L.sCards(D, { title: "Surrogates: conclusiones prácticas", cols: 2, cards: [
    { h: "Cuándo ayudan", t: ["Cuando existen variables correlacionadas con la que falta (cuota ↔ RCI, ingreso declarado ↔ validado)", "Cuando los faltantes aparecen en producción y no en el desarrollo"] },
    { h: "Cuándo no", t: ["Si la variable es insustituible (score externo), ninguna estrategia recupera la información", "La pérdida es de información, no de método"] },
    { h: "Diagnóstico de negocio", t: ["λ mide cuán insustituible es una variable", "Útil para decidir qué fuentes de datos son críticas"] },
    { h: "En los ensembles", t: ["XGBoost y LightGBM usan la dirección aprendida", "Random forest en R (party, ranger) admite surrogates"] },
  ] });

  // ======================================================================= CIERRE
  L.sImage(D, { title: "Importancia de variables y el árbol como regla de negocio", img: IMG + "c46_16.png",
    points: ["Importancia = suma ponderada de ΔI en las particiones de cada variable (en Breiman, también en los surrogates)", "EXT2 domina; un árbol de profundidad 2 ya separa segmentos con PD de 4,2 % a 37,4 %", "La importancia por impureza sesga hacia variables continuas con muchos cortes: en la S2 la comparamos con la importancia por permutación"] });
  L.sCompare(D, { title: "El árbol frente al scorecard logístico", left: { h: "Fortalezas", icon: "+", items: ["Reglas legibles y segmentación directa", "Captura interacciones y no linealidades sin especificarlas", "Sin transformaciones previas; robusto a extremos", "Costos asimétricos explícitos; surrogates para faltantes"] },
    right: { h: "Debilidades", icon: "−", items: ["Alta varianza: otro período, otro árbol", "Predicción escalonada: pocas PD distintas", "AUC menor que el scorecard (0,73 vs. 0,77)", "Particiones greedy: puede omitir buenas combinaciones"] },
    verdict: "un solo árbol rara vez es el modelo final de PD; es un excelente segmentador y el ladrillo básico de bagging, random forest y boosting." });
  L.sQuestion(D, { q: "Si el comité quiere una política de 5 segmentos con PD claramente diferenciada, ¿usarías un árbol podado o bandas de un scorecard?",
    hint: "estabilidad entre períodos, monotonicidad de la PD por segmento, facilidad de explicar el rechazo, y cómo se monitorea cada alternativa." });

  D.sec("Laboratorio y cierre");
  L.sLab(D, { notebook: "M04_S01_Arboles_de_Decision_CART.ipynb", data: ["hc_application_sintetico.csv", "Desarrollo 2022-2024, fuera de tiempo 2025"], steps: [
    { h: "Por qué árboles", t: "Anatomía, efecto en U, interacción, invariancia, cartera real" },
    { h: "Impureza y partición óptima", t: "Curva y cuerda, Breiman, 12 clientes, perfiles de ΔI, CART desde cero" },
    { h: "Priors y costos", t: "Matriz de costos, barrido de pesos, umbral 12,1 %, categóricas" },
    { h: "Poda", t: "Sobreajuste, efecto horizonte, weakest link, CV y 1-SE, hojas como segmentos" },
    { h: "Surrogates", t: "λ, surrogate débil y fuerte, experimento con faltantes" },
  ] });
  L.sTakeaways(D, { items: [
    "El árbol divide el espacio con preguntas binarias: captura no linealidades e interacciones sin especificarlas y es invariante a transformaciones.",
    "La partición óptima maximiza ΔI; Gini y entropía (estrictamente cóncavas) premian los nodos puros, la tasa de error no.",
    "Los costos de un mal aprobado entran como priors alterados o pesos de clase; el peso sale de la economía (L/m).",
    "Se crece de más y se poda por costo-complejidad con CV y 1-SE: los árboles grandes memorizan y fallan fuera de tiempo.",
    "Los surrogates resuelven faltantes cuando hay variables sustitutas; su gran debilidad, la varianza, motiva los ensembles.",
  ], next: "Sesión 2 · Ensembles: bootstrap, bagging y random forest." });
  await L.save(D, OUT);
})();
