const L = require("./lib2");
const OUT = process.argv[2];
const IMG = "/home/claude/curso/img/m3s3/";
const B = (t, c) => ({ text: t, options: { bold: true, color: c || L.HEX.navy } });

(async () => {
  const D = L.newDeck({ title: "M3 S3 - WoE, IV, optbinning y fastwoe", footer: "DataBank Academy · Módulo 3 · Sesión 3 · WoE, IV y binning óptimo con optbinning y fastwoe" });
  D.sec("Apertura");
  L.sTitle(D, { kicker: "MÓDULO 3 · SESIÓN 3 DE 4", title: "Weight of Evidence, Information Value y binning óptimo",
    subtitle: "Teoría del WoE e IV; optbinning para diseñar tramos con restricciones; fastwoe para inferir sobre el WoE; benchmark fuera de tiempo", meta: "Programa Ejecutivo en Gestión Integral del Riesgo de Crédito Minorista · DataBank Academy · 2027" });
  L.sAgenda(D, { items: [
    { t: "WoE e IV", d: "Definición, Bayes, historia, cálculo, relación con la logística, diagnóstico del IV", min: 35 },
    { t: "optbinning", d: "Optimización con restricciones; binario, continuo, multiclase, piecewise, 2D, BinningProcess", min: 30 },
    { t: "fastwoe", d: "SE e IC del WoE, IV con test, WoE condicional, explicaciones, finetune, JointWoe", min: 30 },
    { t: "Benchmark", d: "Modelo sin WoE vs. optbinning vs. fastwoe en la predicción de default 2025", min: 15 },
    { t: "Laboratorio", d: "Notebook M03_S03 sobre el caso conductor", min: 10, lab: true },
  ] });
  L.sCards(D, { title: "Al terminar la sesión podrás", cols: 2, cards: [
    { h: "Calcular e interpretar WoE e IV", t: "Desde la tabla de buenos y malos, entender su significado bayesiano y su relación con la logística." },
    { h: "Diagnosticar el IV", t: "Reconocer cuándo un IV alto es fuga de información, sobreajuste o puro efecto del número de tramos." },
    { h: "Usar optbinning a fondo", t: "Diseñar tramos óptimos con restricciones de negocio para objetivos binarios, continuos y multiclase." },
    { h: "Usar fastwoe a fondo", t: "Medir la incertidumbre del WoE y del IV, evitar el doble conteo y explicar cada decisión." },
  ] });

  // ======================================================================= 1. WoE e IV
  L.sSection(D, { num: 1, title: "Weight of Evidence e Information Value", sub: "La escala de evidencia del scoring tradicional" });
  L.sFormula(D, { title: "¿Qué es el Weight of Evidence?", formula: "WoEᵢ = ln( gᵢ / bᵢ ) = ln( Gᵢ / Bᵢ ) − ln( G / B )", tex: "\\text{WoE}_i = \\ln\\frac{g_i}{b_i} = \\ln\\frac{G_i}{B_i} - \\ln\\frac{G}{B}", fsize: 32,
    where: [["gᵢ, bᵢ", "% de todos los buenos y % de todos los malos que caen en el tramo i"], ["Gᵢ / Bᵢ", "Odds bueno:malo del tramo"], ["G / B", "Odds bueno:malo de la cartera"], ["WoE > 0", "Menos riesgo que el promedio (convención clásica y de optbinning)"], ["WoE < 0", "Más riesgo que el promedio"]],
    example: { h: "Leerlo en una frase", t: ["El WoE es la diferencia de log-odds entre el tramo y la cartera", "WoE = 0: el tramo tiene el riesgo promedio", "WoE = +0,69: odds bueno:malo el doble que la cartera", "WoE = −0,69: la mitad"] } });
  L.sFormula(D, { title: "La interpretación bayesiana: el peso de la evidencia", formula: "ln O(bueno | i) = ln O(bueno) + ln[ P(i | bueno) / P(i | malo) ]", tex: "\\ln O(\\text{bueno} \\mid i) = \\ln O(\\text{bueno}) + \\ln\\frac{P(i \\mid \\text{bueno})}{P(i \\mid \\text{malo})}", fsize: 26,
    where: [["ln O(bueno | i)", "Log-odds posterior: lo que creemos después de ver el tramo"], ["ln O(bueno)", "Log-odds a priori: la cartera completa"], ["P(i|bueno)/P(i|malo)", "Razón de verosimilitud: el WoE del tramo"], ["Suma de WoE", "Si las variables fueran condicionalmente independientes, la evidencia se suma (naive Bayes)"]],
    example: { h: "La idea de Turing y Good", t: ["Cada pieza de evidencia mueve el log-odds en una cantidad: su peso", "Empezar en el prior y sumar pesos", "Es exactamente la lógica aditiva del scorecard", "El supuesto de independencia es el talón de Aquiles"] } });
  L.sTimeline(D, { title: "Historia del WoE y del IV en el riesgo de crédito", events: [
    { y: "1940-1945", h: "Turing y Good", t: "En Bletchley Park miden el \"peso de la evidencia\" en bans y decibans para descifrar Enigma (Banburismus)." },
    { y: "1950", h: "I. J. Good", t: "Probability and the Weighing of Evidence: formaliza el WoE como log de la razón de verosimilitud." },
    { y: "1951-1959", h: "Kullback y Leibler", t: "Divergencia de información (1951); Kullback (1959) define la divergencia J simétrica: el IV." },
    { y: "1956-1958", h: "Fair Isaac (FICO)", t: "Fundada en 1956; en 1958 vende el primer sistema de scoring de crédito." },
    { y: "1970-1990", h: "Scorecards de consumo", t: "Tramos, WoE y logística se vuelven estándar en tarjetas y consumo; el score FICO (1989)." },
    { y: "2002-2006", h: "Basilea II y los manuales", t: "IRB exige modelos documentados; Thomas, Edelman y Crook (2002) y Siddiqi (2006) fijan las prácticas y reglas del IV." },
    { y: "2019-2025", h: "Binning óptimo e inferencia", t: "optbinning (Navas-Palencia): programación matemática; fastwoe (xRiskLab): WoE con errores estándar." },
  ], note: "el WoE nació como una medida de evidencia en criptografía y estadística bayesiana, y se convirtió en el lenguaje del scorecard porque se suma y se explica." });
  L.sTable(D, { title: "Cálculo paso a paso: tipo de ingreso", tx: 0.3015, ty: 1.7048, w: 12.73, colW: [2.521, 1.26, 1.066, 1.26, 1.357, 1.357, 1.454, 1.163, 1.289], rowH: 0.56, fsize: 13,
    header: ["Tipo de ingreso", "Clientes", "Malos", "Buenos", "% buenos", "% malos", "Tasa malos", "WoE", "IV tramo"],
    rows: [["Working", "23 184", "2 512", "20 672", "50,2 %", "64,1 %", "10,84 %", B("−0,245", L.HEX.crimson), "0,0341"], ["Commercial associate", "10 594", "900", "9 694", "23,5 %", "23,0 %", "8,50 %", "+0,024", "0,0001"],
      ["State servant", "3 225", "192", "3 033", "7,4 %", "4,9 %", "5,95 %", "+0,407", "0,0100"], ["Unemployed", "25", "1", "24", "0,1 %", "0,0 %", "4,00 %", "+0,826", "0,0003"],
      ["Pensioner", "8 064", "312", "7 752", "18,8 %", "8,0 %", "3,87 %", B("+0,860", L.HEX.green), "0,0934"], [B("Total"), "45 092", "3 917", "41 175", "100 %", "100 %", "8,69 %", "", B("0,1380")]],
    note: "Pensioner: WoE = ln(18,8 % / 8,0 %) = +0,86; IV tramo = (18,8 % − 8,0 %) × 0,86 = 0,093. Desarrollo 2022-2024." });
  L.sSteps(D, { title: "Calculémoslo juntos: WoE e IV de Pensioner",
    datos: { h: "Datos del tramo Pensioner", lines: ["Buenos de la cartera que son pensionistas: 18,8 %", "Malos de la cartera que son pensionistas: 8,0 %", "Desarrollo 2022-2024"] },
    steps: [
      { label: "Comparo las dos distribuciones", tex: "\\frac{g_i}{b_i} = \\frac{18{,}8\\,\\%}{8{,}0\\,\\%} = 2{,}35" },
      { label: "Tomo logaritmo: el WoE", tex: "\\text{WoE} = \\ln 2{,}35 = +0{,}86" },
      { label: "Diferencia de distribuciones", tex: "g_i - b_i = 18{,}8\\,\\% - 8{,}0\\,\\% = 0{,}108" },
      { label: "Aporte del tramo al IV", tex: "\\text{IV}_i = 0{,}108 \\times 0{,}86 = 0{,}093" } ],
    result: "WoE positivo: menos riesgo que el promedio. Pensioner aporta 0,093 de los 0,138 del IV de la variable." });
  L.sImage(D, { title: "De la distribución de buenos y malos al WoE", img: IMG + "c04_0.png",
    points: ["1) Qué parte de los buenos y de los malos cae en cada tramo", "2) La tasa de malos de cada tramo (línea: promedio de la cartera, 8,7 %)", "3) El WoE: positivo donde hay proporcionalmente más buenos que malos", "Unemployed: WoE alto pero con solo 25 clientes y 1 malo: un WoE muy incierto (fastwoe lo cuantifica)"] });
  L.sTable(D, { title: "Verificación: log-odds del tramo = log-odds de la cartera + WoE", colW: [3.2, 1.8, 2.6, 1.6, 2.2], rowH: 0.56, fsize: 15, w: 11.4,
    header: ["Tipo de ingreso", "Tasa de malos", "log-odds bueno:malo", "WoE", "Prior + WoE"],
    rows: [["Working", "10,84 %", "+2,1077", "−0,2448", "+2,1077"], ["Commercial associate", "8,50 %", "+2,3769", "+0,0244", "+2,3769"], ["State servant", "5,95 %", "+2,7598", "+0,4073", "+2,7598"], ["Unemployed", "4,00 %", "+3,1781", "+0,8255", "+3,1781"], ["Pensioner", "3,87 %", "+3,2127", "+0,8602", "+3,2127"]],
    note: "Log-odds bueno:malo de la cartera (prior) = ln(41 175 / 3 917) = +2,3525. La identidad es exacta: el WoE es el desplazamiento del log-odds que produce el tramo." });
  L.sImage(D, { title: "Variables numéricas: tramos y WoE", img: IMG + "c06_1.png",
    points: ["EXT_SOURCE_2 en deciles: la tasa de malos cae de 25 % (D1) a 1,5 % (D10)", "El WoE sube de forma casi lineal con el score: cada decil aporta un \"salto\" de evidencia parecido", "Una variable con WoE lineal en su valor podría entrar cruda en la logística; el WoE es indispensable cuando la relación no es lineal o tiene especiales"] });
  L.sStats(D, { title: "WoE y regresión logística: el coeficiente −1", stats: [
    { v: "−0,9986", l: "Coeficiente de una sola variable WoE en la logística de P(malo)", color: L.HEX.navy, size: 40 },
    { v: "−2,3518", l: "Intercepto = log-odds malo:bueno de la cartera (−2,3525)", color: L.HEX.green, size: 40 },
    { v: "−0,48", l: "Coeficiente del WoE de ingreso en un modelo con edad y scores", color: L.HEX.crimson, size: 40 },
    { v: "0,60", l: "Correlación entre WoE de ingreso y WoE de edad", color: L.HEX.gold, size: 40 },
  ], points: ["Sola, la logística \"re-descubre\" la identidad bayesiana: coeficiente −1 (el signo menos porque modela P(malo))", "Con otras variables, el coeficiente se aleja de −1 en la medida en que su evidencia ya está en otras: los pensionistas son mayores", "Coeficiente cercano a −1: evidencia propia; cercano a 0: evidencia redundante. La logística corrige el doble conteo que haría la suma directa de WoE"] });
  L.sTable(D, { title: "Celdas sin malos: el WoE se va al infinito", colW: [2.7, 1.1, 1.0, 1.6, 1.5], rowH: 0.56, fsize: 14, w: 7.9,
    header: ["Ocupación (muestra de 400)", "Clientes", "Malos", "WoE sin suavizar", "WoE con +0,5"],
    rows: [["Cooking staff", "7", "0", B("+∞", L.HEX.crimson), "+0,737"], ["Medicine staff", "7", "0", B("+∞", L.HEX.crimson), "+0,737"], ["Security staff", "10", "0", B("+∞", L.HEX.crimson), "+1,073"], ["Accountants", "15", "1", "+0,548", "+0,298"], ["Low-skill Laborers", "7", "1", "−0,299", "−0,505"]],
    side: ["Soluciones:", "Suavizar: sumar 0,5 a buenos y malos (Haldane-Anscombe, como Firth en la sesión 1)", "Fusionar el tramo con su vecino", "Imponer un tamaño mínimo por tramo (optbinning, fastwoe)", "Medir el error estándar del WoE (fastwoe)"] });
  L.sFormula(D, { title: "¿Qué es el Information Value?", formula: "IV = Σᵢ (gᵢ − bᵢ) · ln(gᵢ / bᵢ) = D_KL(g ‖ b) + D_KL(b ‖ g)", tex: "\\text{IV} = \\sum_i (g_i - b_i)\\cdot\\ln\\frac{g_i}{b_i} = D_{KL}(g\\,\\Vert\\,b) + D_{KL}(b\\,\\Vert\\,g)", fsize: 26,
    where: [["Cada término", "(gᵢ − bᵢ) y ln(gᵢ/bᵢ) tienen el mismo signo: todos los tramos suman ≥ 0"], ["D_KL", "Divergencia de Kullback-Leibler entre distribuciones de buenos y malos"], ["IV", "Divergencia J simétrica (Kullback, 1959): cuánto se separan buenos y malos"], ["IV = 0", "La variable distribuye igual a buenos y malos: no discrimina"]],
    example: { h: "EXT_SOURCE_2 en 10 deciles", t: ["IV = 0,632", "= KL(g‖b) 0,323 + KL(b‖g) 0,309", "Tipo de ingreso: IV = 0,138", "Pensioner aporta 0,093 del 0,138"] } });
  L.sTable(D, { title: "Cómo interpretar el IV", colW: [2.2, 2.6, 4.0, 3.33], rowH: 0.62, fsize: 14,
    header: ["IV", "Poder predictivo", "En el caso (variable sola)", "Acción"],
    rows: [["< 0,02", "Ninguno", "Estado civil 0,0002; hijos 0,001", "Descartar"], ["0,02 – 0,10", "Débil", "RCI 0,078; educación 0,051; región 0,033", "Candidata si aporta algo propio"], ["0,10 – 0,30", "Medio", "Edad 0,165; tipo de ingreso 0,137; ocupación 0,106", "Buena candidata"],
      ["0,30 – 0,50", "Fuerte", "EXT_SOURCE_3 0,451", "Núcleo del modelo"], [B("> 0,50", L.HEX.crimson), B("Sospechoso", L.HEX.crimson), "EXT_SOURCE_2 0,621 (legítimo: score de buró)", "Revisar fuga o sobreajuste antes de usar"]],
    note: "Reglas prácticas de Siddiqi (2006). No son leyes: dependen del número de tramos, del tamaño de muestra y de la tasa de malos. Un score de buró puede superar 0,5 legítimamente." });
  L.sImage(D, { title: "Dónde se gana el IV y su relación con el Gini", img: IMG + "c12_2.png",
    points: ["Izquierda: en EXT_SOURCE_2, los deciles extremos (D1 y D10) aportan la mayor parte del IV", "Derecha: IV y Gini univariado ordenan las variables casi igual; el IV castiga más las diferencias en las colas", "Ambos son medidas univariadas: no dicen cuánto aporta una variable a un modelo con otras"] });
  L.sImage(D, { title: "El IV depende de cómo se discretiza", img: IMG + "c14_3.png",
    points: ["EXT_SOURCE_2: el IV pasa de 0,37 (2 tramos) a 0,71 (200 tramos)", "Una variable de puro ruido también gana IV con más tramos: 0,05 con 200 tramos", "Ese IV espurio sigue la fórmula (k − 1)/n_ef: crece con los tramos y baja con el número de malos", "Comparar IV solo entre variables discretizadas con criterios parecidos"] });
  L.sTable(D, { title: "IV sospechoso: fuga de información y sobreajuste", colW: [3.0, 3.1, 1.7, 2.0, 2.33], rowH: 0.62, fsize: 14,
    header: ["Variable", "Causa", "IV desarrollo", "IV 2025", "AUC 2025 con WoE de desarrollo"],
    rows: [["NAME_INCOME_TYPE", "Normal", "0,137", "0,109", "0,572"], ["AGENCIA_ID", "180 categorías", "0,174", "0,330", "0,604"], [B("EMPLEADOR_ID", L.HEX.gold), "~2 900 categorías", "0,698", "0,854", "0,605"], [B("ATRASO_POSTERIOR", L.HEX.crimson), "Fuga: dato posterior a la decisión", B("3,262", L.HEX.crimson), "3,199", "0,884"]],
    note: "Con ~2 900 categorías y ~3 900 malos, el IV esperado por puro azar es (k − 1)/n_ef ≈ 0,8: casi todo el IV del empleador es ruido. El atraso posterior \"funciona\" porque contiene el resultado: nunca está disponible al decidir." });
  L.sTable(D, { title: "Ventajas y desventajas del enfoque WoE", colW: [6.06, 6.07], rowH: 0.68, fsize: 14,
    header: ["Ventajas", "Desventajas"],
    rows: [["Escala de log-odds: compatible con la logística y con los puntos del scorecard", "Se pierde información dentro de cada tramo; saltos en los cortes"], ["Captura no linealidades con un modelo lineal", "El WoE se estima con error, mayor en tramos pequeños"],
      ["Faltantes y códigos especiales como tramos propios, sin imputar", "Supone efecto constante dentro del tramo"], ["Neutraliza outliers", "La suma directa de WoE cuenta dos veces la evidencia de variables correlacionadas"],
      ["Permite imponer monotonía (explicabilidad, regulación)", "Requiere recalibrar si cambia la población"], ["Categóricas sin dummies; IV para seleccionar", "El IV depende de la discretización y se infla con muchos tramos"]] });
  L.sCards(D, { title: "Usos del IV en la práctica", cols: 2, cards: [
    { h: "Selección inicial", t: ["Filtrar candidatas (IV < 0,02 fuera)", "Ordenar por poder antes de modelar", "Con test de significancia si hay alta cardinalidad (fastwoe)"] },
    { h: "Diseño de tramos", t: ["Comparar binnings alternativos de una variable", "Medir cuánto IV cuesta imponer la monotonía", "Es la función objetivo de optbinning"] },
    { h: "Monitoreo", t: ["IV de cada variable por cosecha", "Una caída fuerte indica deterioro o cambio de población", "Se complementa con PSI / CSI"] },
    { h: "Alarmas", t: ["IV > 0,5: buscar fuga de información", "IV alto con muchas categorías y pocos malos: sobreajuste", "IV que se desploma fuera de tiempo: inestabilidad"] },
  ] });

  // ======================================================================= 2. optbinning
  L.sSection(D, { num: 2, title: "optbinning", sub: "El binning como problema de optimización con restricciones" });
  L.sFlow(D, { title: "Cómo funciona optbinning", steps: [
    { h: "Pre-binning", t: ["CART (defecto), MDLP, cuantiles o uniforme", "Hasta max_n_prebins = 20 cortes candidatos"] },
    { h: "Formulación", t: ["Maximizar IV, JS, Hellinger o triangular", "Variables binarias: conservar o no cada corte"] },
    { h: "Restricciones", t: ["Tendencia (11 tipos), tamaño mínimo/máximo", "N.° de tramos, p-valor, diferencia mínima de tasas, gamma"] },
    { h: "Solver", t: ["CP (OR-Tools, defecto), MIP (bop/cbc) o LocalSolver", "Óptimo garantizado"] },
    { h: "Salida", t: ["Tabla de binning, WoE, gráficos", "Análisis de calidad, JSON"] },
  ], note: "Navas-Palencia (2020), \"Optimal binning: mathematical programming formulation\": a diferencia de un árbol o de cuantiles, el resultado es el mejor binning posible bajo las restricciones del negocio." });
  L.sTable(D, { title: "Qué permite hacer optbinning", colW: [3.9, 4.6, 3.63], rowH: 0.47, fsize: 12.5,
    header: ["Clase", "Para qué", "Ejemplo en riesgo"],
    rows: [[B("OptimalBinning"), "Objetivo binario", "PD de originación"], [B("ContinuousOptimalBinning"), "Objetivo continuo (diferencia de medias)", "LGD, EAD, ingreso"], [B("MulticlassOptimalBinning"), "Objetivo multiclase", "Bucket de atraso, estado"],
      [B("OptimalBinning2D (y continuo)"), "Dos variables a la vez", "Score × endeudamiento"], [B("OptimalPWBinning (y continuo)"), "Tramos lineales por partes", "Curvas de PD sin saltos"], [B("OptimalBinningSketch"), "Datos masivos o en flujo", "Millones de transacciones"],
      [B("SBOptimalBinning"), "Binning bajo incertidumbre (escenarios)", "Estrés macro"], [B("BinningProcess"), "Todas las variables con criterios de selección", "Desarrollo del scorecard"], [B("Scorecard / ScorecardMonitoring"), "Puntos y monitoreo (PSI, tests)", "Sesión 4"], [B("Contrafactuales"), "Qué debería cambiar para aprobar", "Comunicación del rechazo"]] });
  L.sImage(D, { title: "Del pre-binning a la solución óptima", img: IMG + "c19_4.png",
    points: ["EXT_SOURCE_2: 20 pre-tramos sin restricciones, IV 0,681", "Con monotonía descendente y 5 % mínimo por tramo: 9 tramos, IV 0,659", "Se pierde 3 % de IV y se gana un binning estable y explicable", "Cortes: 0,28 · 0,37 · 0,50 · 0,55 · 0,59 · 0,64 · 0,71 · 0,82", "El faltante queda en su propio tramo; information() reporta el solver (CP, óptimo, milisegundos)"] });
  L.sImage(D, { title: "Tendencias monotónicas: el negocio define la forma", img: IMG + "c21_5.png",
    points: ["Edad con monotonic_trend=\"descending\": 11 tramos, IV 0,174", "auto_asc_desc, peak y valley: misma solución (la curva ya es monótona)", "convex: 4 tramos, IV 0,158", "ascending (tendencia equivocada): 1 tramo, IV 0. El solver respeta incluso una restricción absurda", "Opciones: auto, auto_heuristic, auto_asc_desc, ascending, descending, concave, convex, peak, valley (y sus heurísticas)"] });
  L.sTable(D, { title: "Códigos especiales, faltantes y restricciones estadísticas", colW: [3.6, 1.6, 2.0, 1.5, 3.43], rowH: 0.58,
    header: ["Tramo de DAYS_EMPLOYED", "Clientes", "Tasa de malos", "WoE", "Comentario"],
    rows: [["Más de 12,4 años", "3 398", "4,6 %", "+0,69", "Antigüedad alta: bajo riesgo"], ["8,1 a 12,4 años", "5 664", "7,5 %", "+0,17", ""], ["3,6 a 8,1 años", "14 994", "10,0 %", "−0,16", ""], ["Menos de 3,6 años", "12 972", "11,8 %", "−0,34", "Antigüedad baja: más riesgo"],
      [B("Special (365243)", L.HEX.green), "8 064", "3,9 %", B("+0,86", L.HEX.green), "Pensionistas: tramo propio"]],
    note: "special_codes=[365243], min_bin_size=0,05, max_pvalue=0,05. Sin declarar el código, los pensionistas quedan mezclados en el último tramo. analysis(): Gini 0,203, IV 0,170, KS 0,109, quality score 0,61." });
  L.sTable(D, { title: "Categóricas y alta cardinalidad: cat_cutoff evita el sobreajuste", colW: [3.3, 1.0, 1.5, 1.6], rowH: 0.7, fsize: 14, w: 7.4,
    header: ["EMPLEADOR_ID (~2 900 empleadores)", "Tramos", "IV desarrollo", "AUC 2025 (sola)"],
    rows: [[B("Por defecto", L.HEX.crimson), "12", B("2,022", L.HEX.crimson), "0,593"], [B("cat_cutoff = 0,001 y máx. 6 tramos", L.HEX.green), "7", "0,203", "0,571"]],
    side: ["Las categorías se ordenan por tasa de malos y se agrupan óptimamente", "Por defecto, los empleadores pequeños se agrupan por su tasa observada: el IV de 2,02 es ruido aprendido", "Sola parece inofensiva, pero en el modelo multivariado arruina el desempeño (benchmark)", "OCCUPATION_TYPE: 13 ocupaciones → 7 tramos con MIP y cat_cutoff = 0,02"] });
  L.sImage(D, { title: "Objetivo continuo: LGD por tramos con ContinuousOptimalBinning", img: IMG + "c27_6.png",
    points: ["1 198 créditos castigados del panel; LGD = 1 − recuperos / castigo; media 78,3 %", "Por monto: solo los créditos de más de 50 000 (típicamente con garantía) tienen LGD claramente menor: 66,8 %", "Por producto: el solver agrupa vehicular, hipotecario y tarjeta (pocos castigos)", "En el binning continuo, \"WoE\" es la diferencia de medias: base de una tabla de LGD por segmentos (Módulo 9)"] });
  L.sImage(D, { title: "Objetivo multiclase: peor atraso a 12 meses", img: IMG + "c29_7.png",
    points: ["Clases: 0 al día (79 %), 1 atraso de 1 a 60 días (14,5 %), 2 más de 60 días (6,4 %)", "MulticlassOptimalBinning por tasa de interés: 7 tramos", "Tasa < 8 %: 0,4 % de atraso grave; tasa > 61 %: 22 %", "Útil para matrices de transición y roll rates (Módulo 9)"] });
  L.sImage(D, { title: "Tramos lineales por partes: OptimalPWBinning", img: IMG + "c31_8.png",
    points: ["En lugar de un escalón por tramo, una recta dentro de cada tramo (con continuidad)", "Mantiene la monotonía y elimina los saltos en los cortes", "Edad: AUC 2025 0,601 (escalones) vs. 0,603 (lineal por partes)", "Útil cuando un cliente cerca de un corte no debería cambiar mucho de PD"] });
  L.sCode(D, { title: "optbinning en código", left: { h: "Una variable", code: "from optbinning import OptimalBinning\n\nob = OptimalBinning(\n    name=\"DAYS_EMPLOYED\", dtype=\"numerical\",\n    solver=\"cp\", divergence=\"iv\",\n    monotonic_trend=\"auto_asc_desc\",\n    special_codes=[365243],\n    min_bin_size=0.05, max_pvalue=0.05,\n    user_splits=None, split_digits=2)\nob.fit(x, y)\nob.binning_table.build()      # tabla\nob.binning_table.plot(metric=\"woe\")\nob.binning_table.analysis()   # calidad\nwoe = ob.transform(x_new, metric=\"woe\")\nob.to_json(\"binning.json\")    # producción" },
    right: { h: "Todas las variables", code: "from optbinning import BinningProcess\n\nparams = {\n  \"EDAD\": {\"monotonic_trend\": \"descending\"},\n  \"DAYS_EMPLOYED\": {\"special_codes\": [365243]},\n  \"EMPLEADOR_ID\": {\"cat_cutoff\": 0.001,\n                   \"max_n_bins\": 6}}\nbp = BinningProcess(\n    variables, categorical_variables=cats,\n    binning_fit_params=params, min_bin_size=0.03,\n    selection_criteria={\n      \"iv\": {\"min\": 0.02, \"max\": 1.0},\n      \"quality_score\": {\"min\": 0.01}})\nbp.fit(X, y)\nbp.summary()                  # IV, JS, calidad\nX_woe = bp.transform(X_new, metric=\"woe\")" },
    note: "special_codes en BinningProcess aplica a todas las variables; para un código de una sola variable, usar binning_fit_params." });
  L.sCards(D, { title: "Más opciones y fortalezas de optbinning", cols: 3, cards: [
    { h: "Divergencias y solvers", t: ["IV, JS, Hellinger, triangular", "CP, MIP (bop, cbc), LocalSolver", "En la RCI, todas llegan a los mismos 9 tramos en 0,06 s"] },
    { h: "Control del negocio", t: ["user_splits y user_splits_fixed: partir de cortes de política", "split_digits: cortes redondos", "outlier_detector y class_weight"] },
    { h: "Producción y gobierno", t: ["to_json / read_json", "BinningProcess con selección automática (13 de 22 variables)", "Scorecard, monitoreo y contrafactuales"] },
  ] });

  // ======================================================================= 3. fastwoe
  L.sSection(D, { num: 3, title: "fastwoe", sub: "El WoE es una estimación: tiene error estándar" });
  L.sTable(D, { title: "Qué es fastwoe y qué permite hacer", colW: [3.2, 8.93], rowH: 0.5, fsize: 13,
    header: ["Componente", "Qué hace"],
    rows: [[B("FastWoe"), "Codificador WoE (sobre el TargetEncoder de scikit-learn); binning kbins, tree o faiss_kmeans; monotonic_cst; special_codes; unseen"], [B("Inferencia"), "SE e IC del WoE por tramo; IV con SE (método delta), IC y p-valor; salidas woe_norm y wald"],
      [B("conditional=True"), "WoE condicional con la regla de la cadena de Good: evita el doble conteo"], [B("WoePreprocessor"), "Reduce la cardinalidad: max_categories, top_p, min_count"],
      [B("predict_proba / predict_ci"), "PD (naive Bayes) con intervalo de confianza"], [B("WeightOfEvidence"), "Explicación por cliente: contribución de cada variable"], [B("finetune"), "Recalibra los WoE con datos nuevos, manteniendo los tramos"],
      [B("JointWoe / SoftmaxWoe"), "Pesos de tramos ajustados conjuntamente (logística L2); versión multiclase en cadena"], [B("metrics / plots"), "Somers' D, contribuciones al Gini, curvas CAP (plot_performance)"]],
    note: "xRiskLab, 2025 (versión 0.3.3 en este notebook). La API está en beta." });
  L.sFormula(D, { title: "El WoE con su incertidumbre", formula: "SE(WoEᵢ) = √( 1/malosᵢ + 1/buenosᵢ )        IC 95 % = WoEᵢ ± 1,96 · SE", tex: "\\text{SE}(\\text{WoE}_i) = \\sqrt{\\frac{1}{\\text{malos}_i} + \\frac{1}{\\text{buenos}_i}} \\qquad\\qquad \\text{IC 95\\,\\%} = \\text{WoE}_i \\pm 1{,}96\\cdot\\text{SE}", fsize: 24,
    where: [["Convención", "En fastwoe WoE > 0 = MÁS riesgo (log-odds de incumplir del tramo − cartera): al revés que optbinning"], ["SE", "Depende sobre todo del número de malos del tramo"], ["IV", "SE por método delta; n_ef · IV ~ χ²(k − 1) bajo \"sin poder\""], ["n_ef", "malos · buenos / (malos + buenos)"]],
    example: { h: "Ejemplos del caso", t: ["Laborers: 8 971 clientes, WoE +0,365, SE 0,032", "Cleaning staff: 698 clientes, WoE −0,011, SE 0,135: IC [−0,28; +0,25] cruza el cero", "Unemployed (25 clientes, 1 malo): SE > 1: sin evidencia real"] } });
  L.sTable(D, { title: "Métodos de binning de fastwoe", colW: [4.6, 1.8, 2.8, 2.6], rowH: 0.62, fsize: 15, w: 11.8,
    header: ["Configuración (6 variables)", "Segundos", "AUC 2025 (naive Bayes)", "IV EXT_SOURCE_2"],
    rows: [["kbins (cuantiles)", "0,26", "0,729", "0,566"], ["tree (árbol, min_samples_leaf = 1 000)", "0,42", "0,730", "0,631"], ["tree + monotonía + códigos especiales", "0,44", "0,729", "0,631"]],
    note: "get_binning_summary() muestra tramos, faltantes, especiales y restricción de cada variable (DAYS_EMPLOYED: 8 064 especiales). Con faiss_kmeans (extra opcional) el binning es por clustering." });
  L.sImage(D, { title: "WoE con intervalos de confianza", img: IMG + "c39_9.png",
    points: ["RCI con árbol y monotonía creciente: los intervalos no se solapan, los tramos están bien separados", "Ocupación: varios intervalos cruzan el cero (cleaning, cooking, core, low-skill): no hay evidencia de que difieran del promedio", "Tramos vecinos con intervalos muy solapados: candidatos a fusionarse"] });
  L.sImage(D, { title: "IV con test de significancia: detectar el ruido", img: IMG + "c43_10.png",
    points: ["Ruido con 3 000 categorías: IV 0,379 (¡\"fuerte\"!), p = 0,13: no significativo", "Ruido con 300 categorías: IV 0,087 (\"débil\"), p = 0,49", "AGENCIA_ID (180): IV 0,185, muy por encima de lo esperado por azar (0,05): significativa", "La regla \"IV > 0,02\" sin inferencia seleccionaría ruido puro"] });
  L.sCode(D, { title: "WoE condicional: no contar dos veces la misma evidencia", left: { h: "cond.export_text()", size: 10.5, code: "Conditioning order: pensionista → mayor_55\nprior log-odds -2.353\n\n                       W       n    event rate\nroot                       45,092    8.7%\n├── pensionista = no  +0.126 37,028    9.7%\n│   ├── mayor_55 = no +0.071 30,741   10.4%\n│   └── mayor_55 = si -0.420  6,287    6.6%\n└── pensionista = si  -0.860  8,064    3.9%\n    ├── mayor_55 = no  (fallback)  1\n    └── mayor_55 = si +0.000  8,063    3.9%\n\nIV marginal:    mayor_55 0.112  pensionista 0.107\nIV condicional: mayor_55 0.026  pensionista 0.107" },
    right: { h: "Cómo se usa", code: "fw = FastWoe(\n    conditional=True,\n    conditional_order=[\"pensionista\",\n                       \"mayor_55\"],\n    conditional_min_count=30)\nfw.fit(X, y)\nprint(fw.export_text())\nfw.get_iv_analysis()   # iv_conditional\n\n# Regla de la cadena de Good:\n# W(x1, x2) = W(x1) + W(x2 | x1)\n# los pesos condicionales suman\n# el score exacto" },
    note: "dado que el cliente es pensionista, \"mayor de 55\" aporta 0: su IV cae de 0,112 a 0,026. El orden cambia la atribución, no el score total; se fija con criterio de negocio." });
  L.sStats(D, { title: "Alta cardinalidad y categorías nuevas", stats: [
    { v: "2 962 → 52", l: "Empleadores tras WoePreprocessor(max_categories=40, min_count=100)", color: L.HEX.navy, size: 36 },
    { v: "0,144", l: "IV del empleador reducido, IC [0,119; 0,170]: significativo", color: L.HEX.green },
    { v: "0,551", l: "AUC 2025 solo con el empleador", color: L.HEX.gold },
    { v: "prior", l: "unseen=\"prior\": WoE 0 (odds de la cartera) para empleadores nuevos", color: L.HEX.crimson, size: 40 },
  ], points: ["El IV de 0,14 es realista: compárese con 0,70 (categorías crudas) o 2,02 (optbinning por defecto)", "En producción aparecen empleadores que no existían en desarrollo: unseen define qué hacer (warn, prior o raise)"] });
  L.sImage(D, { title: "Explicación por cliente e incertidumbre de la PD", img: IMG + "c49_11.png",
    points: ["WeightOfEvidence.explain(): PD 12,9 %, WoE total +0,44 (\"evidencia débil a favor del incumplimiento\")", "La suma de contribuciones por variable es el WoE total: base para razones de rechazo", "predict_ci(): PD con intervalo; clientes con intervalos anchos (tramos con poca historia) pueden ir a revisión humana"] });
  L.sTable(D, { title: "finetune: recalibrar los WoE con datos recientes", colW: [3.6, 1.8, 2.6, 1.5, 1.6], rowH: 0.62, fsize: 15, w: 11.1,
    header: ["Modelo (evaluado en 2S-2025)", "PD media", "Tasa observada", "AUC", "Log-loss"],
    rows: [["WoE de desarrollo", B("9,99 %", L.HEX.crimson), "5,91 %", "0,737", "0,222"], [B("finetune con 1S-2025", L.HEX.green), "7,10 %", "5,91 %", "0,735", B("0,214")]],
    note: "fw.finetune(X_nuevo, y_nuevo, update_prior=True) conserva los tramos y recalcula WoE y prior. El nivel de la PD se acerca al observado sin cambiar el orden: la misma idea de la recalibración de la sesión 4." });
  L.sImage(D, { title: "JointWoe y curvas CAP", img: IMG + "c53_12.png",
    points: ["JointWoe ajusta los pesos de todos los tramos a la vez (logística L2 sobre los tramos)", "Corrige el doble conteo del naive Bayes: AUC 2025 0,729 → 0,743 con 6 variables", "PD media: naive Bayes 10,1 %, JointWoe 8,1 % (observada 5,9 %)", "plot_performance dibuja curvas CAP con el Gini; FastWoe también acepta objetivos multiclase (uno contra el resto)"] });
  L.sCode(D, { title: "fastwoe en código", left: { h: "Ajuste e inferencia", code: "from fastwoe import FastWoe, WoePreprocessor\n\npre = WoePreprocessor(max_categories=40,\n                      min_count=100)\nX[alta] = pre.fit_transform(X[alta])\nfw = FastWoe(binning_method=\"tree\",\n    tree_kwargs={\"min_samples_leaf\": 800},\n    monotonic_cst={\"EDAD\": -1, \"RCI\": 1},\n    special_codes=[365243], unseen=\"prior\")\nfw.fit(X, y)\nfw.get_mapping(\"RCI\")     # WoE, SE, IC\nfw.get_iv_analysis()      # IV, IC, p-valor\nfw.transform(X, output=\"woe_norm\")" },
    right: { h: "Predicción, explicación y recalibración", code: "fw.predict_proba(X_new)        # naive Bayes\nfw.predict_ci(X_new, alpha=0.05)\n\nfrom fastwoe import WeightOfEvidence\nexp = WeightOfEvidence(fw, X, y)\nexp.explain(X_new.iloc[[0]])\n\nfw.finetune(X_recent, y_recent,\n            update_prior=True)\n\nfrom fastwoe import JointWoe\njw = JointWoe(C=1.0).fit(X, y)\njw.predict_proba(X_new)" } });
  L.sTable(D, { title: "optbinning vs. fastwoe", colW: [2.4, 4.9, 4.83], rowH: 0.52, fsize: 12.5,
    header: ["", "optbinning", "fastwoe"],
    rows: [[B("Filosofía"), "Diseñar los tramos óptimos bajo restricciones", "Estimar el WoE con su incertidumbre"], [B("Motor"), "Programación con restricciones / entera mixta (OR-Tools)", "TargetEncoder de scikit-learn + árbol / cuantiles"],
      [B("Convención WoE"), "ln(%buenos/%malos): + = menos riesgo", "+ = más riesgo"], [B("Restricciones"), "Monotonía (11 tipos), tamaño, p-valor, n.° de tramos, gamma", "Monotonía (−1/0/+1), tamaño de hoja"],
      [B("Objetivos"), "Binario, continuo, multiclase; 2D; piecewise", "Binario, multiclase"], [B("Inferencia"), "Tests entre tramos, quality score", "SE/IC del WoE, IV con IC y p-valor, IC de la PD"],
      [B("Dependencia"), "Se corrige con la logística", "WoE condicional (Good), JointWoe"], [B("Producción"), "BinningProcess, Scorecard, monitoreo, JSON, sketch", "Pipeline sklearn, finetune, explicador por cliente"]] });
  L.sCompare(D, { title: "Ventajas y desventajas de cada librería", left: { h: "optbinning", icon: "O", items: ["+ Control fino del negocio y óptimo garantizado", "+ Estándar de la industria; documentación regulatoria; scorecard integrado", "+ Objetivos continuos y multiclase, 2D, piecewise", "− Sin IC del WoE ni test del IV", "− Con alta cardinalidad sobreajusta si no se configura (cat_cutoff)", "− Más lento con muchas categorías"] },
    right: { h: "fastwoe", icon: "F", items: ["+ Inferencia: sabe cuándo un WoE o un IV es ruido", "+ Alta cardinalidad sin sobreajuste con muy poco ajuste", "+ WoE condicional, explicación por cliente, finetune, JointWoe", "− Menos restricciones de forma", "− Convención de signo distinta", "− API en beta; naive Bayes descalibrado sin logística o JointWoe"] },
    verdict: "se complementan: optbinning para construir y documentar el scorecard; fastwoe para validar, seleccionar sin ruido y explicar con incertidumbre." });

  // ======================================================================= 4. Benchmark
  L.sSection(D, { num: 4, title: "Benchmark", sub: "Predicción de default fuera de tiempo: sin WoE vs. optbinning vs. fastwoe" });
  L.sTable(D, { title: "Diseño del benchmark", colW: [3.6, 8.53], rowH: 0.62, fsize: 13,
    header: ["Modelo", "Tratamiento de las 22 variables candidatas"],
    rows: [[B("Benchmark sin WoE"), "Logística L2 sobre variables crudas transformadas: imputación, indicadores de faltante y pensionista, logaritmos, recorte de RCI, estandarización y one-hot de categóricas de baja cardinalidad (las de alta cardinalidad no se pueden usar)"],
      [B("optbinning por defecto"), "BinningProcess sin restricciones + logística"], [B("optbinning ajustado"), "Monotonía, códigos especiales, cat_cutoff, tamaño mínimo, selección por IV y quality score + logística"],
      [B("fastwoe naive Bayes"), "FastWoe (kbins) + WoePreprocessor; suma de WoE"], [B("fastwoe + logística"), "WoE de árbol con monotonía y especiales como variables de una logística (todas o solo IV significativo)"], [B("fastwoe JointWoe"), "Pesos de tramos ajustados conjuntamente"]],
    note: "Desarrollo 2022-2024 (45 092 solicitudes, 8,7 % de malos); prueba fuera de tiempo 2025 (14 908, 5,9 %)." });
  L.sTable(D, { title: "Resultados fuera de tiempo (2025)", colW: [3.9, 0.9, 1.0, 1.0, 0.9, 1.1, 1.2, 1.2, 0.93], rowH: 0.56, fsize: 12,
    header: ["Modelo", "Var.", "AUC 2025", "Gini", "KS", "Log-loss", "PD media", "AUC dev.", "PSI"],
    rows: [[B("Benchmark sin WoE", L.HEX.slate), "22", "0,770", "0,541", "0,407", "0,198", "8,06 %", "0,773", "0,007"], [B("optbinning por defecto", L.HEX.crimson), "22", B("0,717", L.HEX.crimson), "0,433", "0,372", "0,248", "7,43 %", B("0,881", L.HEX.crimson), "0,008"],
      ["optbinning ajustado + selección", B("13"), "0,783", "0,566", "0,430", "0,195", "7,92 %", "0,806", "0,007"], ["fastwoe naive Bayes (kbins)", "22", "0,778", "0,556", "0,423", B("0,228", L.HEX.crimson), B("11,01 %", L.HEX.crimson), "0,787", "0,006"],
      ["fastwoe (árbol + monotonía) + logística", "22", "0,784", "0,568", "0,427", "0,193", "7,94 %", "0,809", "0,007"], ["fastwoe IV significativo + logística", "20", "0,784", "0,568", "0,427", "0,193", "7,95 %", "0,809", "0,006"],
      [B("fastwoe JointWoe", L.HEX.green), "22", B("0,787", L.HEX.green), "0,574", "0,433", B("0,193", L.HEX.green), "8,02 %", "0,815", "0,005"]],
    note: "Tasa observada 2025: 5,86 %. Todos sobreestiman la PD de un año más benigno (recalibración, sesión 4). AUC dev. muy por encima del AUC 2025 = sobreajuste." });
  L.sImage(D, { title: "Incertidumbre y calibración", img: IMG + "c56_13.png",
    points: ["IC bootstrap (300 réplicas) del AUC 2025: los mejores modelos WoE superan al benchmark con probabilidad 99 %-100 % (Δ de +1,3 a +1,7 puntos)", "Entre los mejores modelos WoE las diferencias caben dentro del IC", "Calibración: los modelos con logística o JointWoe siguen la diagonal; el naive Bayes sobreestima la PD en los deciles altos (doble conteo)"] });
  L.sCards(D, { title: "Conclusiones del benchmark", cols: 2, cards: [
    { h: "El WoE bien hecho gana", t: ["+1,3 a +1,7 puntos de AUC sobre el modelo sin WoE", "Fuentes: no linealidades, faltantes y especiales como tramos, y sobre todo las categóricas de alta cardinalidad"] },
    { h: "Mal configurado, pierde", t: ["optbinning por defecto: AUC 0,881 en desarrollo y 0,717 en 2025", "El empleador sin cat_cutoff sobreajusta: las restricciones son lo que hace generalizar al binning"] },
    { h: "optbinning ajustado", t: ["Mismo nivel que los mejores con solo 13 variables", "Tramos monotónicos y documentables: listo para el scorecard (sesión 4)"] },
    { h: "fastwoe", t: ["Llega al mismo nivel con muy poco ajuste gracias a WoePreprocessor y al test de IV", "La suma de WoE ordena bien pero descalibra: usar logística o JointWoe"] },
  ] });

  D.sec("Laboratorio y cierre");
  L.sLab(D, { notebook: "M03_S03_WoE_IV_optbinning_y_fastwoe.ipynb", data: ["hc_application_sintetico.csv", "cartera_panel_mensual.csv.gz (LGD y multiclase)", "Desarrollo 2022-2024, prueba 2025"], steps: [
    { h: "WoE e IV desde cero", t: "Tablas, identidad bayesiana, coeficiente −1, suavizado, KL, IV vs. tramos, fuga y sobreajuste" },
    { h: "optbinning", t: "Pre-binning vs. óptimo, tendencias, especiales, categóricas, LGD, multiclase, piecewise, divergencias, JSON" },
    { h: "fastwoe", t: "Binning, IC, salidas, IV con test, condicional, alta cardinalidad, explicación, finetune, JointWoe, CAP" },
    { h: "Benchmark", t: "Sin WoE vs. optbinning vs. fastwoe: AUC, KS, log-loss, PSI, IC bootstrap y calibración" },
  ] });
  L.sTakeaways(D, { items: [
    "El WoE es el peso de la evidencia de un tramo: log-odds del tramo menos log-odds de la cartera. Se suma, se explica y entra con coeficiente −1 en la logística.",
    "El IV es una divergencia de Kullback-Leibler simétrica: útil para ordenar variables, pero depende de los tramos y se infla con muchas categorías o con fuga de información.",
    "optbinning diseña el mejor binning bajo restricciones de negocio, para PD, LGD y objetivos multiclase.",
    "fastwoe trata el WoE como una estimación: IC, IV con test, WoE condicional, explicación y recalibración.",
    "En la cartera, el WoE bien configurado supera al modelo sin WoE; mal configurado, sobreajusta.",
  ], next: "construcción del scorecard, calibración, puntos de corte y decisiones." });
  await L.save(D, OUT);
})();
