const L = require("./lib2");
const OUT = process.argv[2];
const IMG = "/home/claude/curso/img/m3s4/";
const B = (t, c) => ({ text: t, options: { bold: true, color: c || L.HEX.navy } });

(async () => {
  const D = L.newDeck({ title: "M3 S4 - Scorecard, discriminación, calibración y decisiones", footer: "DataBank Academy · Módulo 3 · Sesión 4 · Scorecard, discriminación, calibración y decisiones" });
  D.sec("Apertura");
  L.sTitle(D, { kicker: "MÓDULO 3 · SESIÓN 4 DE 4", title: "Construcción del scorecard, discriminación, calibración y decisiones",
    subtitle: "Del modelo logístico a una herramienta de decisión: puntos, AUC, PD calibrada, impacto en el negocio, puntos de corte y preaprobados", meta: "Programa Ejecutivo en Gestión Integral del Riesgo de Crédito Minorista · DataBank Academy · 2027" });
  L.sAgenda(D, { items: [
    { t: "Del modelo al scorecard", d: "PDO, tabla de puntos, cálculo de un cliente, escalas", min: 15 },
    { t: "Discriminación", d: "Construcción de la ROC, AUC, Gini, KS, CAP, ganancias, estabilidad", min: 20 },
    { t: "Calibración", d: "Brier, confiabilidad, pruebas, recalibración, bandas de Vasicek por cosecha", min: 25 },
    { t: "Análisis integrado", d: "Discriminación vs. calibración: impacto en riesgo y negocio", min: 20 },
    { t: "Puntos de corte y preaprobados", d: "Seis metodologías, sensibilidad, swap set, bandas, preaprobados", min: 30 },
    { t: "Laboratorio", d: "Notebook M03_S04", min: 10, lab: true },
  ] });
  L.sCards(D, { title: "Al terminar la sesión podrás", cols: 2, cards: [
    { h: "Construir y explicar un scorecard", t: "Escalar la logística en puntos, verificar la escala y calcular el score de un cliente variable por variable." },
    { h: "Evaluar discriminación y calibración", t: "Explicar el AUC desde su construcción, medir el nivel de la PD con Brier, Jeffreys y Vasicek, y recalibrar." },
    { h: "Traducir métricas a negocio", t: "Cuantificar qué pasa con la utilidad, las provisiones y el precio cuando un modelo no ordena o no calibra." },
    { h: "Fijar puntos de corte", t: "Comparar metodologías de corte, su sensibilidad e incertidumbre, y definir la población de preaprobados." },
  ] });

  // ======================================================================= 1. SCORECARD
  L.sSection(D, { num: 1, title: "Del modelo al scorecard", sub: "Puntos que duplican los odds" });
  L.sFormula(D, { title: "Escalamiento por PDO", formula: "Score = Offset + Factor · ln(odds)     Factor = PDO / ln 2     Offset = S₀ − Factor · ln(odds₀)", tex: "\\text{Score} = \\text{Offset} + \\text{Factor}\\cdot\\ln(\\text{odds}) \\qquad \\text{Factor} = \\frac{\\text{PDO}}{\\ln 2} \\qquad \\text{Offset} = S_0 - \\text{Factor}\\cdot\\ln(\\text{odds}_0)", fsize: 22,
    where: [["odds", "Odds buenos:malos = e^−(α + Σ βⱼ WoEⱼ)"], ["S₀, odds₀", "Punto de anclaje: 600 puntos ↔ 50:1"], ["PDO", "Puntos para duplicar los odds: 20"], ["Puntosᵢⱼ", "−(βⱼ · WoEᵢⱼ + α/k) · Factor + Offset/k"], ["k", "Número de variables (12): el intercepto se reparte entre ellas"]],
    example: { h: "En el caso", t: ["Factor = 20 / ln 2 = 28,85", "Offset = 600 − 28,85 · ln 50 = 487,1", "Offset / k = 40,6 puntos base por variable", "Suma de puntos = fórmula (diferencia 2·10⁻¹³)", "optbinning.Scorecard da el mismo score (correlación 1,000000)"] } });
  L.sImage(D, { title: "La escala se verifica con los datos", img: IMG + "c05_0.png", wide: true,
    points: ["Izquierda: los buenos se concentran en scores altos; la superposición es lo que el AUC resume", "Derecha: el ln(odds) observado en 20 tramos de score cae sobre la recta teórica: +20 puntos = odds × 2", "560 puntos ↔ 12,5:1 (PD 7,4 %), cerca del promedio de la cartera; 600 puntos ↔ 50:1 (PD 2,0 %)"] });
  L.sTable(D, { title: "Tabla de puntos: EXT_SOURCE_2", colW: [2.4, 1.4, 1.6, 1.3, 1.3], rowH: 0.46, fsize: 13, w: 8.0,
    header: ["Tramo", "Clientes", "Tasa de malos", "WoE", "Puntos"],
    rows: [["< 0,27", "2 257", "31,1 %", "−1,559", B("18,2", L.HEX.crimson)], ["0,27 – 0,37", "3 543", "18,1 %", "−0,842", "31,2"], ["0,37 – 0,49", "7 230", "12,2 %", "−0,376", "39,7"], ["0,49 – 0,59", "7 505", "8,8 %", "−0,013", "46,2"],
      ["0,59 – 0,64", "4 445", "6,7 %", "+0,273", "51,4"], ["0,64 – 0,71", "6 164", "5,3 %", "+0,526", "56,0"], ["0,71 – 0,82", "8 777", "3,7 %", "+0,909", "63,0"], ["≥ 0,82", "5 073", "1,5 %", "+1,820", B("79,5", L.HEX.green)], ["Faltante", "98", "4,1 %", "+0,804", "61,1"]],
    side: ["Coeficiente de EXT_SOURCE_2: −0,629", "Ejemplo, tramo ≥ 0,82:", "−(−0,629 × 1,820 + α/12) × 28,85 + 40,6 = 79,5", "Los puntos crecen con el WoE: monotonía heredada del binning", "El faltante tiene su propio puntaje (61,1), no se imputa", "Desarrollo 2022-2024"] });
  L.sSteps(D, { title: "Calculémoslo juntos: los puntos de un tramo",
    datos: { h: "Datos del scorecard", lines: ["Tramo de EXT_SOURCE_2 ≥ 0,82", "WoE del tramo: 1,820", "Coeficiente de EXT_SOURCE_2: −0,629", "Intercepto repartido: α/12 = −0,204", "Factor = 28,85; Offset/12 = 40,6"] },
    steps: [
      { label: "Coeficiente por WoE", tex: "\\beta \\cdot \\text{WoE} = -0{,}629 \\times 1{,}820 = -1{,}145" },
      { label: "Sumo la parte del intercepto", tex: "-1{,}145 + (-0{,}204) = -1{,}349" },
      { label: "Cambio de signo y escalo", tex: "-(-1{,}349) \\times 28{,}85 = 38{,}9" },
      { label: "Sumo los puntos base", tex: "38{,}9 + 40{,}6 = 79{,}5 \\text{ puntos}" } ],
    result: "Más WoE, más puntos: el mejor tramo de EXT_SOURCE_2 suma 79,5 puntos al score." });
  L.sImage(D, { title: "Peso de cada variable y el score de dos clientes", img: IMG + "c07_1.png", wide: true,
    points: ["El rango de puntos (máx. − mín.) es el peso efectivo: EXT_SOURCE_2 mueve 61 puntos, la agencia 48 y EXT_SOURCE_3 42; el género y el tipo de ingreso, menos de 10", "Cliente A: 604 puntos (odds 56,5:1, PD 1,7 %). Cliente B: 509 puntos (odds 2,1:1, PD 32 %)", "B pierde sobre todo en EXT_SOURCE_2 (18 vs. 51) y EXT_SOURCE_3: esas son sus razones de rechazo"] });
  L.sTable(D, { title: "Ejemplo de cálculo: el score es la suma de los puntos", colW: [2.8, 2.2, 1.1, 2.2, 1.1], rowH: 0.35, fsize: 11, w: 9.4,
    header: ["Variable", "Cliente A", "Puntos", "Cliente B", "Puntos"],
    rows: [["EXT_SOURCE_1", "0,46", "48,2", "0,38", "44,0"], ["EXT_SOURCE_2", "0,64", "51,4", "0,26", B("18,2", L.HEX.crimson)], ["EXT_SOURCE_3", "0,44", "47,9", "0,26", "35,6"], ["Edad", "61,6 años", "54,6", "33,0 años", "43,8"],
      ["RCI", "0,36", "48,3", "0,05", "53,9"], ["Antigüedad laboral", "12,0 años", "51,9", "1,4 años", "39,5"], ["Tipo de ingreso", "Commercial", "46,7", "Working", "44,4"], ["Educación", "Secundaria", "43,4", "Secundaria", "43,4"],
      ["Ocupación", "Laborers", "40,9", "Drivers", "41,4"], ["Género", "F", "49,7", "F", "49,7"], ["Región (rating)", "1", "55,5", "2", "47,5"], ["Agencia", "AG0114", "65,0", "AG0177", "47,2"],
      [B("Score"), "", B("604", L.HEX.green), "", B("509", L.HEX.crimson)]],
    side: ["Odds = e^((score − 487,1) / 28,85)", "A: e^(116,9/28,85) = 56,5:1 → PD 1,7 %", "B: e^(21,9/28,85) = 2,1:1 → PD 32 %", "La escala de desarrollo sobreestima la PD de 2025: se recalibra antes de usarla (sección 3)"] });
  L.sTable(D, { title: "La escala es una convención: no cambia el ordenamiento", colW: [3.4, 1.4, 1.5, 1.5, 1.5], rowH: 0.6, fsize: 14, w: 9.3,
    header: ["Escala", "Mínimo", "Mediana", "Máximo", "AUC 2025"],
    rows: [[B("600 ↔ 50:1, PDO 20 (caso)"), "446", "573", "696", "0,7716"], ["500 ↔ 20:1, PDO 40", "244", "498", "746", "0,7716"], ["700 ↔ 100:1, PDO 50", "264", "582", "891", "0,7716"], ["Min-max 0-1000", "0", "507", "1 000", "0,7716"]],
    side: ["Se elige una vez, se documenta y no se cambia (comparabilidad)", "optbinning.Scorecard:", "reverse_scorecard=False → más puntos = menos riesgo", "intercept_based=True → intercepto como constante aparte", "scaling_method=\"min_max\" → rango fijo", "Coeficientes ≠ −1: corrigen la evidencia compartida entre variables"] });

  // ======================================================================= 2. DISCRIMINACIÓN
  L.sSection(D, { num: 2, title: "Discriminación", sub: "¿El score ordena bien a buenos y malos?" });
  L.sTable(D, { title: "Las métricas de ordenamiento", colW: [3.0, 5.4, 3.73], rowH: 0.7, fsize: 13,
    header: ["Métrica", "Definición", "Relación y uso"],
    rows: [[B("AUC (ROC)"), "Área bajo la curva ROC = P(score de un bueno > score de un malo)", "Métrica central; no depende del corte ni de la tasa de malos"], [B("Gini / AR / Somers' D"), "2·AUC − 1; área entre la CAP y la diagonal, dividida por la del modelo perfecto", "Misma información que el AUC, escala 0-1; estándar en banca"],
      [B("KS"), "Máxima distancia entre las distribuciones acumuladas de buenos y malos", "Un solo punto de la curva; KS ≤ Gini; = índice de Youden"], [B("Lift y captura"), "Tasa de malos del peor decil ÷ promedio; % de malos en el peor X %", "Lectura de negocio y de cobranza"],
      [B("Divergencia"), "(μ_b − μ_m)² / ½(σ_b² + σ_m²)", "Supone normalidad; útil para comparar versiones"]] });
  L.sImage(D, { title: "Cómo se construye la curva ROC: 10 clientes", img: IMG + "c11_2.png", wide: true,
    points: ["Se recorre cada posible corte; en cada uno: % de buenos rechazados (eje x) y % de malos rechazados (eje y)", "Corte 583: se rechaza a J, I, H y G → 3 de 4 malos (75 %) y 1 de 6 buenos (17 %): el punto (0,17; 0,75)", "Unir los puntos de todos los cortes da la ROC; su área es el AUC = 0,792"] });
  L.sSteps(D, { title: "Calculémoslo juntos: la ROC y el AUC de 10 clientes",
    datos: { h: "10 clientes ordenados por score", lines: ["Buenos: A 652 · B 631 · D 604 · E 597 · F 585 · H 561", "Malos: C 618 · G 570 · I 548 · J 530", "6 buenos y 4 malos"] },
    steps: [
      { label: "Un corte: rechazo los scores ≤ 583", tex: "\\text{rechazo } G, H, I, J \\;\\Rightarrow\\; \\text{malos } \\tfrac{3}{4}=75\\,\\%,\\ \\text{buenos } \\tfrac{1}{6}=17\\,\\%" },
      { label: "Ese corte es un punto de la ROC", tex: "(x, y) = (0{,}17;\\ 0{,}75)" },
      { label: "Cuento todos los pares bueno-malo", tex: "6 \\times 4 = 24 \\text{ pares}" },
      { label: "¿Cuántos buenos superan a cada malo?", tex: "C{:}\\,2 \\quad G{:}\\,5 \\quad I{:}\\,6 \\quad J{:}\\,6 \\;\\Rightarrow\\; 19" },
      { label: "AUC y Gini", tex: "\\text{AUC} = \\tfrac{19}{24} = 0{,}792 \\qquad \\text{Gini} = 2 \\times 0{,}792 - 1 = 0{,}583" } ],
    result: "El AUC es la proporción de pares bueno-malo bien ordenados: 79 % en este ejemplo." });
  L.sFormula(D, { title: "El AUC es una probabilidad: el estadístico de Mann-Whitney", formula: "AUC = P( score_bueno > score_malo ) = (1 / n_b·n_m) · Σ_b Σ_m 1[ s_b > s_m ]", tex: "\\text{AUC} = P\\big(\\text{score}_{\\text{bueno}} > \\text{score}_{\\text{malo}}\\big) = \\frac{1}{n_b\\, n_m}\\sum_b\\sum_m \\mathbf{1}[s_b > s_m]", fsize: 21,
    where: [["n_b · n_m", "Número de pares bueno-malo"], ["1[s_b > s_m]", "1 si el bueno tiene más score (½ si empatan)"], ["AUC = 0,5", "Orden al azar"], ["AUC = 1", "Todos los buenos por encima de todos los malos"], ["Gini", "2·AUC − 1 (= Accuracy Ratio = Somers' D)"]],
    example: { h: "Los 10 clientes", t: ["6 buenos × 4 malos = 24 pares", "19 pares bien ordenados", "AUC = 19 / 24 = 0,792", "Gini = 0,583", "En el caso: AUC 2025 0,772 → 77 % de los pares bien ordenados"] } });
  L.sImage(D, { title: "El AUC mide cuánto se superponen buenos y malos", img: IMG + "c13_3.png", wide: true,
    points: ["Con distribuciones normales de igual varianza: AUC = Φ(d / √2), donde d es la separación en desviaciones estándar", "Separación 0,35: AUC 0,60 · separación 1,0: AUC 0,76 (nuestro caso) · separación 1,8: AUC 0,90", "Una separación perfecta es imposible en riesgo minorista: muchos malos lo son por eventos posteriores a la originación"] });
  L.sImage(D, { title: "ROC, CAP y KS en el caso", img: IMG + "c15_4.png", wide: true,
    points: ["Desarrollo: AUC 0,786 · Gini 0,571 · KS 0,424. Fuera de tiempo 2025: AUC 0,772 · Gini 0,543 · KS 0,412", "La CAP: rechazando el 10 % de menor score se captura el 37,5 % de los malos (lift 3,75)", "El KS máximo (0,412) ocurre en el score 552: es un candidato de corte estadístico, no económico"] });
  L.sTable(D, { title: "Tabla de ganancias (gains table) por deciles, 2025", colW: [0.9, 1.7, 1.3, 1.1, 1.5, 1.7, 1.8, 1.1, 1.03], rowH: 0.42, fsize: 12,
    header: ["Decil", "Score", "Clientes", "Malos", "Tasa de malos", "% malos acum.", "% buenos acum.", "KS", "Lift"],
    rows: [["D1", "446 – 529", "1 491", "327", B("21,9 %", L.HEX.crimson), "37,5 %", "8,3 %", "0,292", "3,75"], ["D2", "529 – 544", "1 491", "169", "11,3 %", "56,8 %", "17,7 %", "0,391", "1,94"], ["D3", "544 – 555", "1 491", "96", "6,4 %", "67,8 %", "27,7 %", B("0,402"), "1,10"],
      ["D4", "555 – 564", "1 490", "73", "4,9 %", "76,2 %", "37,7 %", "0,384", "0,84"], ["D5", "564 – 573", "1 491", "68", "4,6 %", "84,0 %", "47,9 %", "0,361", "0,78"], ["D6", "573 – 582", "1 491", "47", "3,2 %", "89,3 %", "58,2 %", "0,312", "0,54"],
      ["D7", "582 – 592", "1 490", "39", "2,6 %", "93,8 %", "68,5 %", "0,253", "0,45"], ["D8", "592 – 604", "1 491", "21", "1,4 %", "96,2 %", "79,0 %", "0,172", "0,24"], ["D9", "604 – 620", "1 491", "17", "1,1 %", "98,2 %", "89,5 %", "0,087", "0,19"], ["D10", "620 – 696", "1 491", "16", B("1,1 %", L.HEX.green), "100 %", "100 %", "0,000", "0,18"]],
    note: "La tasa de malos baja de 21,9 % a 1,1 %: 20 veces entre el peor y el mejor decil. Los dos peores deciles concentran el 57 % de los malos. Ordenamiento casi monótono: D9 y D10 empatan." });
  L.sImage(D, { title: "Interpretar el AUC: incertidumbre, estabilidad y población", img: IMG + "c18_5.png", wide: true,
    points: ["AUC 2025 = 0,772 con IC 95 % [0,756; 0,787] (bootstrap). Por trimestre oscila entre 0,745 y 0,808, siempre sobre 0,70", "Población truncada: en el 70 % de mayor score, el AUC cae a 0,659. El mismo modelo \"parece\" peor en una población más homogénea", "El AUC del score, de la PD y de la PD² es idéntico (0,7716): invariante a transformaciones monótonas, por eso no mide calibración"] });
  L.sCards(D, { title: "¿Por qué el AUC? Ventajas, referencias y cuidados", cols: 3, cards: [
    { h: "Por qué se usa", t: ["No depende del punto de corte", "No depende de la tasa de malos", "Interpretación probabilística directa", "Comparable entre modelos y períodos"] },
    { h: "Referencias (originación)", t: ["Gini < 0,40: débil", "0,40 – 0,60: bueno", "> 0,60: muy bueno; > 0,80: sospechar fuga", "Dependen del producto y de la información de buró"] },
    { h: "Cuidados", t: ["Comparar solo en la misma población y período", "Reportar el intervalo de confianza", "Población aprobada = AUC menor", "Un AUC alto no garantiza una buena PD"] },
  ] });

  // ======================================================================= 3. CALIBRACIÓN
  L.sSection(D, { num: 3, title: "Calibración", sub: "Un buen orden no garantiza una buena PD" });
  L.sCompare(D, { title: "Discriminación y calibración son preguntas distintas", left: { h: "Discriminación", icon: "D", items: ["¿Los malos tienen peor score que los buenos?", "Métricas: AUC, Gini, KS", "Invariante a cualquier transformación monótona", "Decide: a quién aprobar primero"] },
    right: { h: "Calibración", icon: "C", items: ["¿La PD de 5 % produce 5 malos de cada 100?", "Métricas: Brier, confiabilidad, Jeffreys, Hosmer-Lemeshow, Vasicek", "Cambia con el nivel del ciclo y la población", "Decide: provisiones, capital, precio, corte económico"] },
    verdict: "la escala de desarrollo da PD media 7,97 % en 2025, con tasa observada de 5,86 %: el orden se mantiene (AUC 0,772), el nivel no." });
  L.sFormula(D, { title: "El score de Brier y su descomposición", formula: "BS = (1/n) Σ (pᵢ − yᵢ)²  =  Confiabilidad − Resolución + Incertidumbre", tex: "\\text{BS} = \\frac{1}{n}\\sum_i (p_i - y_i)^2 = \\text{Confiabilidad} - \\text{Resolución} + \\text{Incertidumbre}", fsize: 26,
    where: [["Confiabilidad", "(1/n) Σ_k n_k (p̄_k − ȳ_k)²: error de calibración por tramo (menor es mejor)"], ["Resolución", "(1/n) Σ_k n_k (ȳ_k − ȳ)²: cuánto se separan las tasas de los tramos (discriminación)"], ["Incertidumbre", "ȳ(1 − ȳ): dificultad del problema, no depende del modelo"], ["BSS", "1 − BS / ȳ(1 − ȳ): mejora frente a dar la tasa promedio a todos"]],
    example: { h: "2S-2025, modelo original", t: ["BS = 0,05142", "Confiabilidad 0,00074", "Resolución 0,00437", "Incertidumbre 0,05562", "Recalibrado: confiabilidad 0,00007 (÷ 10)"] } });
  L.sTable(D, { title: "Métodos de recalibración: resultados (2S-2025)", tx: 0.2352, ty: 1.8293, w: 12.8625, colW: [2.841, 1.078, 1.078, 1.274, 1.371, 1.274, 0.98, 1.078, 0.98, 0.911], rowH: 0.58, fsize: 12,
    header: ["Método", "PD media", "Tasa obs.", "Brier", "Confiabilidad", "Resolución", "BSS", "HL p", "Spieg. p", "AUC"],
    rows: [[B("Original (desarrollo)", L.HEX.crimson), B("7,85 %", L.HEX.crimson), "5,91 %", "0,05142", B("0,00074", L.HEX.crimson), "0,00437", "0,076", "0,000", "0,000", "0,782"],
      [B("Intercepto", L.HEX.green), "5,61 %", "5,91 %", B("0,05071"), B("0,00007", L.HEX.green), "0,00437", B("0,088"), "0,016", "0,228", "0,782"], ["Platt (pendiente + intercepto)", "5,64 %", "5,91 %", "0,05081", "0,00018", "0,00437", "0,087", "0,015", "0,538", "0,782"],
      ["Isotónica", "5,60 %", "5,91 %", "0,05107", "0,00016", "0,00419", "0,082", "0,026", "0,189", "0,778"], ["Escala maestra (10 grados)", "5,64 %", "5,91 %", "0,05146", "0,00016", "0,00408", "0,075", "0,017", "0,502", "0,766"]],
    note: "Ajuste en el 1S-2025, evaluación en el 2S-2025. Intercepto: δ = −0,398 sobre el logit. Platt: a = −0,623, b = 0,884. La isotónica y la escala maestra pierden resolución (y AUC) por los escalones." });
  L.sImage(D, { title: "Diagramas de confiabilidad y funciones de recalibración", img: IMG + "c21_6.png", wide: true,
    points: ["Izquierda: el modelo original queda bajo la diagonal en los deciles altos (sobreestima); intercepto e isotónica la siguen, dentro de los intervalos", "Derecha: el intercepto y Platt son curvas suaves y monótonas; la isotónica y la escala maestra son escalones ajustados a los datos de calibración", "Regla práctica: intercepto para mantener el scorecard aprobado; Platt si también cambia la pendiente; isotónica solo con muchos datos"] });
  L.sTable(D, { title: "Métodos de calibración: cuándo usar cada uno", colW: [2.5, 4.4, 2.6, 2.63], rowH: 0.72, fsize: 12.5,
    header: ["Método", "Cómo funciona", "Ventajas", "Desventajas"],
    rows: [[B("Intercepto"), "logit(p*) = logit(p) + δ; δ tal que la PD media = tendencia central objetivo", "No cambia el orden ni los puntos relativos", "No corrige una pendiente errónea"],
      [B("Platt / logística"), "logit(p*) = a + b · logit(p); estima intercepto y pendiente", "Corrige sobre/infraconfianza (b ≠ 1)", "Supone forma logística"],
      [B("Isotónica"), "Función escalonada monótona que minimiza el error cuadrático (PAV)", "Flexible, sin supuestos de forma", "Sobreajusta con pocos datos; crea empates"],
      [B("Escala maestra"), "Grados de score con una PD asignada (tasa observada o TTC)", "Estándar regulatorio; fácil de gobernar", "Pierde resolución dentro del grado"],
      [B("Clases balanceadas"), "Corrección de prior: logit(p*) = logit(p) + ln(π/(1−π)) − ln(π_s/(1−π_s))", "Repara el sobremuestreo", "Si se olvida, la PD queda inflada (sección 4)"]] });
  L.sTable(D, { title: "Prueba de Jeffreys por grado: PD de desarrollo vs. 2025", colW: [1.7, 1.0, 1.0, 1.7, 1.7, 2.3, 2.73], rowH: 0.43, fsize: 12,
    header: ["Grado", "N", "Malos", "PD del grado", "Tasa 2025", "Intervalo de Jeffreys 95 %", "Resultado"],
    rows: [["G1 (peor)", "1 275", "294", "32,6 %", "23,1 %", "[20,8 %; 25,4 %]", B("Sobreestimada", L.HEX.gold)], ["G2", "1 306", "161", "16,6 %", "12,3 %", "[10,6 %; 14,2 %]", B("Sobreestimada", L.HEX.gold)], ["G3", "1 452", "117", "10,3 %", "8,1 %", "[6,7 %; 9,5 %]", B("Sobreestimada", L.HEX.gold)],
      ["G4", "1 461", "70", "8,0 %", "4,8 %", "[3,8 %; 6,0 %]", B("Sobreestimada", L.HEX.gold)], ["G5", "1 496", "74", "6,0 %", "4,9 %", "[3,9 %; 6,1 %]", B("Consistente", L.HEX.green)], ["G6", "1 494", "52", "4,9 %", "3,5 %", "[2,6 %; 4,5 %]", B("Sobreestimada", L.HEX.gold)],
      ["G7", "1 535", "38", "3,5 %", "2,5 %", "[1,8 %; 3,3 %]", B("Sobreestimada", L.HEX.gold)], ["G8", "1 546", "31", "2,6 %", "2,0 %", "[1,4 %; 2,8 %]", B("Consistente", L.HEX.green)], ["G9", "1 657", "17", "1,7 %", "1,0 %", "[0,6 %; 1,6 %]", B("Sobreestimada", L.HEX.gold)], ["G10 (mejor)", "1 686", "19", "0,7 %", "1,1 %", "[0,7 %; 1,7 %]", B("Consistente", L.HEX.green)]],
    note: "Jeffreys: DR ~ Beta(D + ½, N − D + ½), usada por el BCE en la validación IRB. Ningún grado está subestimado: la PD de desarrollo es conservadora para 2025. Aceptable para capital (TTC), no para provisiones (PIT)." });
  L.sFormula(D, { title: "Vasicek: la tasa de malos depende del ciclo", formula: "DR | Z = Φ( [ Φ⁻¹(PD) − √ρ · Z ] / √(1 − ρ) )      q_α(DR) = Φ( [ Φ⁻¹(PD) + √ρ · Φ⁻¹(α) ] / √(1 − ρ) )", tex: "\\text{DR} \\mid Z = \\Phi\\!\\left(\\frac{\\Phi^{-1}(\\text{PD}) - \\sqrt{\\rho}\\,Z}{\\sqrt{1-\\rho}}\\right) \\qquad\\qquad q_\\alpha(\\text{DR}) = \\Phi\\!\\left(\\frac{\\Phi^{-1}(\\text{PD}) + \\sqrt{\\rho}\\,\\Phi^{-1}(\\alpha)}{\\sqrt{1-\\rho}}\\right)", fsize: 19,
    where: [["Z", "Factor sistémico (el ciclo), normal estándar"], ["ρ", "Correlación de los clientes con el ciclo"], ["PD", "Probabilidad de incumplimiento media del modelo (TTC)"], ["Bandas", "Cuantiles de DR por Vasicek + ruido binomial de una cosecha finita (simulación)"]],
    example: { h: "En el caso", t: ["Var(Φ⁻¹(DR_t)) ≈ ρ / (1 − ρ)", "ρ estimado con 48 cosechas mensuales: 0,018", "Basilea (minorista \"otros\"): 0,03 a 0,16, más conservador", "Es el modelo detrás de la fórmula de capital IRB (Vasicek 2002, Gordy 2003)"] } });
  L.sImage(D, { title: "Cosechas: una base calibrada (TTC) con bandas de Vasicek", img: IMG + "c25_top.png", wide: true,
    points: ["La tasa observada sigue el ciclo (4 % → 12 % → 6 %); la PD del modelo es casi plana: así se ve una PD TTC", "Las 48 cosechas quedan dentro de la banda de Vasicek 99 % (ρ = 0,018, más ruido binomial de ~1 250 clientes por cosecha)", "La banda binomial (rojo punteado) supone independencia: rechazaría 12 de 48 cosechas de una PD correcta"] });
  L.sImage(D, { title: "Cosechas: una base mal calibrada (PD subestimada)", img: IMG + "c25_bot.png", wide: true,
    points: ["Misma PD con el logit desplazado −0,8: PD media entre 4 % y 5 % por cosecha", "18 cosechas (2022-2024, sobre todo 2023) quedan por encima de la banda 99 %: la señal de una PD subestimada", "Es el monitoreo clave para provisiones y capital: sobreestimar cuesta dinero; subestimar, solvencia"] });
  L.sTable(D, { title: "Cosechas anuales: binomial vs. Vasicek", colW: [1.4, 1.4, 1.3, 1.3, 2.1, 2.1, 2.53], rowH: 0.6, fsize: 14,
    header: ["Año", "Clientes", "PD", "Tasa observada", "Banda binomial 95 %", "Banda Vasicek 95 %", "Resultado"],
    rows: [["2022", "14 927", "8,56 %", "8,21 %", "[8,11 %; 9,01 %] ✓", "[5,00 %; 13,23 %] ✓", B("Consistente", L.HEX.green)], ["2023", "15 112", "9,18 %", "10,39 %", B("[8,72 %; 9,64 %] ✗", L.HEX.crimson), "[5,39 %; 14,05 %] ✓", B("Consistente", L.HEX.green)],
      ["2024", "15 053", "8,31 %", "7,45 %", B("[7,87 %; 8,75 %] ✗", L.HEX.crimson), "[4,80 %; 12,86 %] ✓", B("Consistente", L.HEX.green)], ["2025", "14 908", "7,97 %", "5,86 %", B("[7,54 %; 8,41 %] ✗", L.HEX.crimson), "[4,58 %; 12,37 %] ✓", B("Consistente", L.HEX.green)]],
    note: "Con 15 000 clientes, la banda binomial es de ±0,5 pp: cualquier movimiento del ciclo la rompe. Vasicek separa el error del modelo de la variación sistémica esperable. Para PD PIT (NIIF 9), las bandas se construyen con la PD condicionada al escenario." });
  L.sCompare(D, { title: "¿Hacia qué nivel calibrar? PIT vs. TTC", left: { h: "Point-in-time (PIT)", icon: "P", items: ["La PD sigue el entorno actual: debería acercarse a la tasa observada cada año", "Uso: provisiones NIIF 9, precio de corto plazo, cortes", "Recalibrar a la tasa reciente y a escenarios prospectivos (Módulo 9)"] },
    right: { h: "Through-the-cycle (TTC)", icon: "T", items: ["La PD refleja el promedio del ciclo: casi plana, con la tasa observada dentro de las bandas de Vasicek", "Uso: capital IRB, apetito, límites", "Recalibrar a la tendencia central de largo plazo"] },
    verdict: "un mismo scorecard puede tener dos calibraciones según su uso; documenta cuál se aplica en cada decisión." });

  // ======================================================================= 4. ANÁLISIS
  L.sSection(D, { num: 4, title: "Análisis: discriminación vs. calibración", sub: "¿Qué le pasa al negocio cuando un modelo no ordena o no calibra?" });
  L.sTable(D, { title: "Cuatro modelos para la misma cartera", colW: [3.3, 4.5, 4.33], rowH: 0.78, fsize: 13,
    header: ["Modelo", "Cómo se construye", "Qué representa"],
    rows: [[B("A1. Discrimina bien, sobreestima", L.HEX.gold), "Scorecard entrenado con class_weight=\"balanced\"", "Práctica frecuente (balancear clases) que infla la PD"], [B("A2. Discrimina bien, subestima", L.HEX.crimson), "Scorecard con el logit desplazado −0,9", "PD calibrada en una cartera más benigna"],
      [B("B. Calibra bien, discrimina mal", L.HEX.slate), "Logística con 4 variables débiles (tipo de ingreso, región, género, educación), intercepto recalibrado", "Modelo simple sin información de buró"], [B("C. Discrimina y calibra", L.HEX.green), "Scorecard con intercepto recalibrado", "Modelo objetivo"]],
    note: "Evaluación en el 2S-2025 (7 362 solicitudes); recalibraciones en el 1S-2025. Economía (Módulo 1): un bueno deja 8,25 % del monto; un malo cuesta 60 % (EAD 80 % × LGD 75 %). Política: aprobar si PD < m/(m + L) = 12,1 %." });
  L.sImage(D, { title: "Mismo orden, distinto nivel", img: IMG + "c28_8.png", wide: true,
    points: ["ROC: A1, A2 y C son prácticamente la misma curva (AUC 0,782-0,783): el desplazamiento del intercepto o el balanceo no cambian el orden. B: AUC 0,617", "Calibración: C y B siguen la diagonal; A1 está muy a la derecha (PD media 37,7 % vs. 5,9 % observada); A2 a la izquierda (PD media 3,6 %)"] });
  L.sTable(D, { title: "Métricas y resultados de la política de crédito (2S-2025)", colW: [2.9, 0.9, 1.1, 0.9, 1.2, 1.3, 1.3, 1.2, 1.33], rowH: 0.75, fsize: 12,
    header: ["Modelo", "AUC", "PD media", "Brier", "Aprobación", "Tasa malos aprob.", "Buenos rechazados", "Utilidad S/ MM", "Provisión / pérdida"],
    rows: [[B("A1. Discrimina, sobreestima", L.HEX.gold), "0,783", B("37,7 %", L.HEX.crimson), B("0,179", L.HEX.crimson), B("13,5 %", L.HEX.crimson), "1,2 %", B("5 940", L.HEX.crimson), "2,03", B("9,31", L.HEX.crimson)],
      [B("A2. Discrimina, subestima", L.HEX.crimson), "0,782", B("3,6 %", L.HEX.crimson), "0,052", "94,6 %", "4,6 %", "280", "9,73", B("0,54", L.HEX.crimson)],
      [B("B. Calibra, discrimina mal", L.HEX.slate), B("0,617", L.HEX.crimson), "5,8 %", "0,055", "97,8 %", B("5,8 %", L.HEX.crimson), "144", "7,68", "0,78"],
      [B("C. Discrimina y calibra", L.HEX.green), "0,782", "5,6 %", B("0,051", L.HEX.green), "88,6 %", "3,7 %", "648", B("10,60", L.HEX.green), B("0,90", L.HEX.green)]],
    note: "Tasa observada 5,91 %. Provisión / pérdida = pérdida esperada (PD × 60 % × monto) / pérdida real de los aprobados. El Brier penaliza tanto la mala calibración (A1) como la mala discriminación (B)." });
  L.sImage(D, { title: "El impacto en utilidad, volumen y provisiones", img: IMG + "c29_9.png", wide: true,
    points: ["A1: rechaza 5 940 buenos clientes, la utilidad cae a S/ 2,0 MM (−81 % vs. C) y la provisión es 9 veces la pérdida: capital y liquidez inmovilizados", "A2: aprueba al 95 %, gana volumen pero menos utilidad, y la provisión cubre solo el 54 % de la pérdida: la sorpresa llega cuando la cartera ya está colocada", "B: aprueba al 98 % con la tasa de malos más alta; la PD media es correcta, pero los clientes riesgosos reciben una PD cercana al promedio"] });
  L.sImage(D, { title: "Precio basado en riesgo y selección adversa", img: IMG + "c31_10.png", wide: true,
    points: ["Con B, la prima de riesgo es casi plana: los buenos (D1-D4) pagan de más y los riesgosos (D9-D10) de menos", "Si el competidor usa C, B gana solo el 31 % del mercado, con tasa de malos de 13,3 % (esperaba 6,0 %): resultado de riesgo −S/ 4,5 MM", "A2 gana el 100 % del mercado por ser el más barato y pierde S/ 4,1 MM: la \"maldición del ganador\""] });
  L.sCards(D, { title: "Conclusiones: dos métricas, dos riesgos de negocio", cols: 2, cards: [
    { h: "Mala discriminación", t: ["No se puede corregir recalibrando", "Aprueba malos y rechaza buenos a la vez", "Precio plano → selección adversa", "Solución: mejores variables o modelo"] },
    { h: "Mala calibración", t: ["Se corrige recalibrando (intercepto, Platt)", "Sobreestimar: menos mercado, provisiones excesivas", "Subestimar: pérdidas no provisionadas, precio corto", "Monitorear por cosecha (Vasicek)"] },
    { h: "Qué decisión usa qué", t: ["Ordenar y fijar cortes por percentil: discriminación", "Corte económico, precio, provisiones, capital: calibración", "La mayoría de las decisiones necesitan ambas"] },
    { h: "Lo que se reporta al comité", t: ["AUC / Gini con IC y por cosecha", "PD vs. tasa observada con bandas", "Impacto en utilidad y provisión de cada versión", "Nunca solo el AUC"] },
  ] });

  // ======================================================================= 5. PUNTOS DE CORTE
  L.sSection(D, { num: 5, title: "Puntos de corte y preaprobados", sub: "Del score a la política de crédito" });
  L.sTable(D, { title: "Metodologías para fijar el punto de corte", colW: [3.0, 5.1, 4.03], rowH: 0.62, fsize: 13,
    header: ["Metodología", "Criterio", "Cuándo se usa"],
    rows: [[B("1. Apetito de riesgo"), "El corte más bajo con tasa de malos de los aprobados ≤ límite", "Límite fijado por el directorio (Módulo 1)"], [B("2. Volumen"), "La aprobación que pide la meta comercial", "Lanzamientos, metas de colocación"],
      [B("3. KS / Youden"), "Máxima separación TPR − FPR", "Referencia estadística, sin economía"], [B("4. Equilibrio marginal"), "PD del cliente marginal = m / (m + L)", "Regla económica con PD calibrada"],
      [B("5. Máxima utilidad"), "Máximo de la curva de utilidad histórica", "Validación ex post de la regla 4"], [B("6. RAROC"), "RAROC del cliente marginal = tasa mínima", "Cuando el capital es escaso"],
      [B("Complementos"), "Swap set, bandas y zona gris, preaprobados", "Cambio de score, revisión humana, campañas"]] });
  L.sImage(D, { title: "Curva de estrategia y tasa de malos marginal", img: IMG + "c33_11.png", wide: true,
    points: ["Izquierda: cada corte es un punto de la frontera volumen-riesgo. Corte 540 → 84 % de aprobación con 3,4 % de malos; corte 580 → 42 % con 1,6 %", "Derecha: la tasa de malos promedio de los aprobados (verde) es mucho menor que la del cliente marginal (azul y oro)", "La decisión de mover el corte se toma con la tasa marginal: el equilibrio (PD 12,1 %) está en el score 533"] });
  L.sFormula(D, { title: "La regla económica: PD de equilibrio", formula: "Aprobar si  m·(1 − PD) > L·PD   ⟺   PD < m/(m + L)   ⟺   odds > L/m", tex: "\\text{Aprobar si}\\ \\ m\\,(1-\\text{PD}) > L\\cdot\\text{PD} \\quad\\Longleftrightarrow\\quad \\text{PD} < \\frac{m}{m+L} \\quad\\Longleftrightarrow\\quad \\text{odds} > \\frac{L}{m}", fsize: 24,
    where: [["m", "Ganancia neta de un bueno: 8,25 % del monto"], ["L", "Pérdida de un malo: 60 % del monto"], ["PD*", "8,25 / 68,25 = 12,1 %"], ["L / m", "7,3 : 1 → con la escala recalibrada, score ≈ 533"]],
    example: { h: "Por qué marginal", t: ["En el corte 533, la tasa de malos promedio de los aprobados es 3,8 %", "Pero el cliente en el corte tiene 12 %", "Aprobar el siguiente cliente con PD 15 % destruye valor aunque el promedio siga bajo", "Requiere PD calibrada: con la PD de A1 o A2 el corte sería erróneo"] } });
  L.sTable(D, { title: "Seis metodologías, seis cortes (2025)", colW: [3.8, 1.0, 1.4, 1.6, 1.5, 1.5, 1.33], rowH: 0.6, fsize: 13,
    header: ["Metodología", "Corte", "Aprobación", "Tasa malos aprob.", "Malos rechazados", "Buenos rechazados", "Utilidad S/ MM"],
    rows: [["1. Apetito: tasa de malos ≤ 4 %", "530", "89,4 %", "3,97 %", "39,4 %", "8,8 %", "21,21"], ["2. Volumen: aprobación del 80 %", "544", "80,3 %", "3,22 %", "55,8 %", "17,4 %", "21,37"],
      ["3. KS máximo (= Youden)", "552", "72,9 %", "2,77 %", "65,5 %", "24,7 %", B("20,20", L.HEX.crimson)], ["4. Equilibrio marginal (PD 12,1 %)", "533", "87,9 %", "3,84 %", "42,4 %", "10,2 %", "21,45"],
      [B("5. Máxima utilidad observada", L.HEX.green), B("537"), "85,7 %", "3,58 %", "47,7 %", "12,2 %", B("21,69", L.HEX.green)], ["6. RAROC marginal ≥ 15 %", "543", "81,1 %", "3,31 %", "54,2 %", "16,7 %", "21,23"]],
    note: "Los cortes van de 530 a 552. El equilibrio marginal (ex ante, con la PD) y la máxima utilidad (ex post, con datos) difieren en 4 puntos. El KS es el que más utilidad deja sobre la mesa: rechaza a 1 de cada 4 buenos." });
  L.sImage(D, { title: "Utilidad por corte y RAROC del cliente marginal", img: IMG + "c35_12.png", wide: true,
    points: ["La curva de utilidad es plana entre 530 y 545 (S/ 21,2-21,7 MM): varias metodologías caen en la meseta; el KS (552) ya está en la bajada", "RAROC = (m·(1 − PD) − L·PD − opex) / capital de Basilea. El cliente marginal alcanza el 15 % en el score 543: más exigente que el equilibrio contable porque además remunera el capital"] });
  L.sFormula(D, { title: "RAROC con capital regulatorio", formula: "RAROC = [ m·(1 − PD) − L·PD − opex ] / ( K(PD) · EAD )        K = LGD · [ Φ( (Φ⁻¹(PD) + √ρ·Φ⁻¹(0,999)) / √(1 − ρ) ) − PD ]", tex: "\\begin{gathered}\\text{RAROC} = \\frac{m\\,(1-\\text{PD}) - L\\cdot\\text{PD} - \\text{opex}}{K(\\text{PD})\\cdot\\text{EAD}} \\\\[6pt] K = \\text{LGD}\\cdot\\left[\\Phi\\!\\left(\\frac{\\Phi^{-1}(\\text{PD}) + \\sqrt{\\rho}\\,\\Phi^{-1}(0{,}999)}{\\sqrt{1-\\rho}}\\right) - \\text{PD}\\right]\\end{gathered}", fsize: 15,
    where: [["m, L", "8,25 % y 60 % del monto"], ["opex", "1 % del monto"], ["ρ(PD)", "Minorista \"otros\": de 0,16 (PD baja) a 0,03 (PD alta)"], ["Tasa mínima", "15 % (costo del capital)"]],
    example: { h: "Lectura", t: ["Con PD 1 %, el capital es bajo y el RAROC supera el 100 %", "Con PD alta, la pérdida esperada consume el margen y el RAROC se vuelve negativo", "Corte RAROC: 543, 6 puntos por encima del óptimo contable", "Conecta el corte con el capital y el pricing (Módulo 10)"] } });
  L.sImage(D, { title: "Sensibilidad e incertidumbre del corte", img: IMG + "c37_13.png", wide: true,
    points: ["Izquierda: la aprobación óptima va de 76 % (margen bajo, pérdida alta) a 96 % (margen alto, pérdida baja): los supuestos económicos pesan tanto como el modelo; se acuerdan con Finanzas", "Derecha: con 200 réplicas bootstrap, el corte óptimo varía entre 531 y 545 (IC 90 %): una diferencia de pocos puntos entre metodologías no es significativa"] });
  L.sTable(D, { title: "Swap set: el nuevo scorecard vs. la política anterior", colW: [2.6, 2.4, 1.4, 1.6], rowH: 0.7, fsize: 14, w: 8.0,
    header: ["Política anterior (buró)", "Nueva política", "Clientes", "Tasa de malos"],
    rows: [["Aprueba", "Aprueba", "12 048", "3,30 %"], [B("Aprueba", L.HEX.crimson), B("Rechaza (swap-out)", L.HEX.crimson), "873", B("16,72 %", L.HEX.crimson)], [B("Rechaza", L.HEX.green), B("Aprueba (swap-in)", L.HEX.green), "725", B("8,14 %", L.HEX.green)], ["Rechaza", "Rechaza", "1 262", "21,39 %"]],
    side: ["Ambas políticas aprueban el 85,7 %", "Tasa de malos de aprobados: anterior 4,21 % → nueva 3,58 %", "Salen 873 clientes con 16,7 % de malos; entran 725 con 8,1 %", "Es el análisis que pide el comité para cambiar un score", "En la práctica, los rechazados antes no tienen resultado: requiere inferencia de rechazados (Módulo 8)"] });
  L.sTable(D, { title: "Bandas de decisión y zona gris (corte 537)", tx: 0.3183, ty: 1.6254, w: 12.6964, colW: [3.809, 1.27, 1.27, 1.563, 1.758, 1.465, 1.563], rowH: 0.66, fsize: 13,
    header: ["Banda", "Score", "Clientes", "% clientes", "Tasa de malos", "PD recalibrada", "Monto S/ MM"],
    rows: [[B("A: aprobar + candidato a preaprobado", L.HEX.green), "≥ 577", "6 742", "45,2 %", "1,66 %", "1,39 %", "192,7"], [B("B: aprobar"), "557 – 577", "3 383", "22,7 %", "4,67 %", "4,11 %", "106,7"],
      [B("C: aprobar con monto reducido"), "537 – 557", "2 648", "17,8 %", "7,06 %", "7,73 %", "89,4"], [B("D: revisión (zona gris)", L.HEX.gold), "517 – 537", "1 378", "9,2 %", "14,73 %", "14,21 %", "53,3"], [B("E: rechazo", L.HEX.crimson), "< 517", "757", "5,1 %", "28,14 %", "28,79 %", "32,8"]],
    note: "La PD recalibrada coincide con la tasa observada en cada banda. La zona gris concentra la revisión humana donde la PD está cerca del equilibrio (12,1 %). Cada banda lleva una acción, un precio (Módulo 10) y un tratamiento de cobranza (Módulo 11)." });
  L.sTable(D, { title: "Tabla de odds: el idioma común entre riesgo y negocio", colW: [1.6, 2.4, 2.4, 2.6, 3.13], rowH: 0.46, fsize: 13,
    header: ["Score", "Odds buenos:malos", "PD de la escala", "PD recalibrada 2025", "Lectura"],
    rows: [["500", "1,6 : 1", "39,0 %", "30,1 %", "Rechazo"], ["520", "3,1 : 1", "24,2 %", "17,7 %", "Rechazo / revisión"], ["540", "6,3 : 1", "13,8 %", "9,7 %", "Cerca del corte"], ["560", "12,5 : 1", "7,4 %", "5,1 %", "Aprobar"],
      ["580", "25 : 1", "3,9 %", "2,6 %", "Candidato a preaprobado"], ["600", "50 : 1", "2,0 %", "1,3 %", "Punto de anclaje"], ["640", "200 : 1", "0,5 %", "0,3 %", "Riesgo muy bajo"], ["680", "800 : 1", "0,1 %", "0,1 %", "Preaprobado prioritario"]],
    note: "Cada 20 puntos se duplican los odds de la escala. La PD recalibrada aplica el desplazamiento del intercepto (δ = −0,398): misma escala de puntos, distinta PD según el período." });
  L.sFormula(D, { title: "Preaprobados: un corte más exigente", formula: "VE por oferta = r · M · [ m · (1 − PD_r) − L · PD_r ] − c        PD_r = 1,5 × PD", tex: "\\text{VE por oferta} = r\\cdot M\\cdot\\big[m\\,(1-\\text{PD}_r) - L\\cdot\\text{PD}_r\\big] - c \\qquad\\qquad \\text{PD}_r = 1{,}5\\times\\text{PD}", fsize: 22,
    where: [["r", "Tasa de respuesta a la campaña: 6 %"], ["M", "Monto ofrecido: cuota libre hasta RCI 35 %, 36 meses, TEA 25 %, tope S/ 60 000"], ["PD_r", "PD de los que responden: mayor (selección adversa en la respuesta)"], ["c", "Costo por oferta: S/ 5"]],
    example: { h: "Por qué más exigente", t: ["No hay revisión humana", "Responden los que más necesitan crédito", "El monto debe respetar la capacidad de pago", "Corte = máx.(corte económico, corte de apetito)", "Económico 548; apetito (malos ≤ 2 %) 570"] } });
  L.sImage(D, { title: "Embudo, valor esperado y montos de los preaprobados", img: IMG + "c43_14.png", wide: true,
    points: ["Embudo: de 14 908 a 4 978 preaprobados (33 % de la base); la tasa de malos baja de 5,9 % a 1,8 %. La regla de capacidad (RCI ≤ 35 %) elimina a 2 233 clientes de bajo riesgo", "El valor esperado de la oferta marginal se vuelve positivo en 548; el apetito del 2 % sube el corte a 570", "Monto medio ofrecido S/ 19 400; total S/ 96 MM; valor esperado de la campaña S/ 357 mil"] });
  L.sTable(D, { title: "Preaprobados por segmento", colW: [3.2, 1.6, 1.9, 1.9, 2.4], rowH: 0.62, fsize: 14, w: 11.0,
    header: ["Tipo de ingreso", "Base", "Preaprobados", "% preaprobado", "Tasa de malos preaprobados"],
    rows: [["Pensioner", "2 632", "1 367", B("51,9 %", L.HEX.green), "1,61 %"], ["State servant", "1 032", "368", "35,7 %", "1,09 %"], ["Commercial associate", "3 420", "1 093", "32,0 %", "2,38 %"], ["Working", "7 816", "2 146", "27,5 %", "1,72 %"],
      [B("Total"), "14 908", "4 978", "33,4 %", "1,81 %"]],
    note: "Los pensionistas concentran el 27 % de los preaprobados con la mitad de su base aprobada: ingresos estables y PD baja. Commercial associate supera el 2 % de malos: candidato a un corte por segmento más alto. Unemployed (8 clientes) no se muestra." });
  L.sCards(D, { title: "Después del corte: razones de rechazo y monitoreo", cols: 2, cards: [
    { h: "Razones de rechazo (reason codes)", t: ["Para cada rechazado: las variables donde perdió más puntos frente al máximo", "Ejemplo (score 446, corte 537): EXT_SOURCE_2 −48, agencia −48, EXT_SOURCE_3 −42", "Base de la comunicación al cliente y de la revisión humana"] },
    { h: "Monitoreo con ScorecardMonitoring", t: ["PSI del score 2025 vs. desarrollo: 0,007 (estable)", "PSI por variable: todas < 0,02", "AUC por cosecha con IC; PD vs. tasa observada con bandas de Vasicek", "Población estable y orden estable con nivel más bajo → recalibrar, no redesarrollar"] },
  ] });

  D.sec("Laboratorio y cierre");
  L.sLab(D, { notebook: "M03_S04_Scorecard_Calibracion_y_Decisiones.ipynb", data: ["hc_application_sintetico.csv", "12 variables, BinningProcess de optbinning", "Desarrollo 2022-2024, prueba 2025"], steps: [
    { h: "Scorecard", t: "PDO, tabla de puntos, verificación de la escala, cálculo de dos clientes, escalas alternativas" },
    { h: "Discriminación", t: "ROC de 10 clientes, Mann-Whitney, ROC/CAP/KS, gains table, AUC por trimestre" },
    { h: "Calibración", t: "Brier y Murphy, recalibraciones, Jeffreys, Vasicek por cosecha" },
    { h: "Análisis integrado", t: "Cuatro modelos: política, provisiones, precio y selección adversa" },
    { h: "Cortes y preaprobados", t: "Seis metodologías, sensibilidad, bootstrap, swap set, bandas, embudo de preaprobados" },
  ] });
  L.sTakeaways(D, { title: "Cierre del Módulo 3", items: [
    "El scorecard es la logística sobre WoE en una escala PDO: cada punto se explica y la suma reproduce el modelo.",
    "El AUC mide el orden (pares bien ordenados) y no dice nada del nivel; se reporta con IC, por cosecha y en la misma población.",
    "La calibración se mide con Brier, Jeffreys y bandas de Vasicek por cosecha, y se corrige recalibrando sin tocar el orden.",
    "Un modelo que no ordena no se arregla recalibrando; uno que no calibra destruye valor por provisiones, precio y cortes erróneos.",
    "El corte se fija con economía marginal (PD = m/(m+L)) o RAROC; los preaprobados exigen un corte más alto y capacidad de pago.",
  ], next: "Módulo 4 · Árboles, ensembles, gradient boosting y XGBoost." });
  await L.save(D, OUT);
})();
