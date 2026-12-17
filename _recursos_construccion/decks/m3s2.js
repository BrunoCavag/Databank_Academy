const L = require("./lib2");
const OUT = process.argv[2];
const IMG = "/home/claude/curso/img/m3s2/";
const B = (t, c) => ({ text: t, options: { bold: true, color: c || L.HEX.navy } });

(async () => {
  const D = L.newDeck({ title: "M3 S2 - Multicolinealidad, regularización y selección", footer: "DataBank Academy · Módulo 3 · Sesión 2 · Multicolinealidad, regularización y selección de variables" });
  D.sec("Apertura");
  L.sTitle(D, { kicker: "MÓDULO 3 · SESIÓN 2 DE 4", title: "Multicolinealidad, regularización, selección de variables y métodos avanzados",
    subtitle: "De 23 candidatas a un modelo estable, explicable y que generaliza", meta: "Programa Ejecutivo en Gestión Integral del Riesgo de Crédito Minorista · DataBank Academy · 2027" });
  L.sAgenda(D, { items: [
    { t: "Multicolinealidad", d: "Qué es, simulación, impacto en modelos lineales y logísticos, diagnóstico y remedios", min: 20 },
    { t: "Regularización: ridge, lasso y elastic net", d: "Historia, geometría, trayectorias, validación cruzada, ventajas y desventajas", min: 25 },
    { t: "Selección de variables", d: "Filtros, agrupamiento, stepwise y su inestabilidad, stability selection, permutación", min: 20 },
    { t: "Métodos avanzados", d: "Splines e interacciones: término producto, segmentación, árboles, WoE 2D, GAM", min: 25 },
    { t: "Laboratorio", d: "Notebook M03_S02: simulaciones, trayectorias, selección, splines y OptimalBinning2D", min: 30, lab: true },
  ] });
  L.sCards(D, { title: "Al terminar la sesión podrás", cols: 2, cards: [
    { h: "Diagnosticar la multicolinealidad", t: "Explicar por qué infla la varianza de los coeficientes, medirla con VIF y número de condición, y elegir un remedio." },
    { h: "Regularizar con criterio", t: "Elegir entre ridge, lasso y elastic net, estandarizar correctamente y fijar la penalización por validación cruzada." },
    { h: "Seleccionar variables de forma estable", t: "Combinar negocio, filtros y métodos estables, y evitar la fuga de información en la selección." },
    { h: "Ir más allá de lo lineal", t: "Usar splines para no linealidades y detectar o modelar interacciones con varias metodologías, incluido el WoE 2D." },
  ] });

  // ================================================================ 1. MULTICOLINEALIDAD
  L.sSection(D, { num: 1, title: "Multicolinealidad", sub: "No sesga las predicciones, pero destruye la interpretación" });
  L.sCards(D, { title: "¿Qué es la multicolinealidad?", cols: 2, lead: "Una variable explicativa se puede predecir (casi) exactamente a partir de las demás. Es una cuestión de grado: en el extremo, XᵀX es singular y los coeficientes no están identificados.", cards: [
    { h: "Variables que miden lo mismo", t: ["Monto del crédito, precio del bien y cuota", "Saldo y línea de una tarjeta", "Edad y antigüedad laboral"] },
    { h: "Ratios y construcciones", t: ["RCI = cuota / ingreso, LTI = crédito / ingreso, junto con sus componentes", "Promedios que incluyen sus partes: EXT_PROM contiene a EXT_SOURCE_2"] },
    { h: "Codificación", t: ["Todas las dummies de una categórica más el intercepto (trampa de las dummies)", "Tramos solapados de una misma variable"] },
    { h: "Qué hace y qué no hace", t: ["No sesga los coeficientes ni empeora las predicciones en desarrollo", "Sí infla su varianza: coeficientes inestables y signos absurdos"] },
  ] });
  L.sFormula(D, { title: "Por qué infla la varianza: el factor de inflación (VIF)", formula: "Var(β̂ⱼ) = σ² / (n · Var(xⱼ))  ×  1 / (1 − R²ⱼ)", tex: "\\text{Var}(\\hat\\beta_j) = \\frac{\\sigma^2}{n\\cdot\\text{Var}(x_j)} \\times \\frac{1}{1 - R_j^2}", fsize: 30,
    where: [["R²ⱼ", "R² de regresar xⱼ contra las demás variables explicativas"], ["1/(1 − R²ⱼ)", "VIF: cuántas veces se multiplica la varianza por la colinealidad"], ["Lineal", "Cov(β̂) = σ²(XᵀX)⁻¹"], ["Logística", "Cov(β̂) = (XᵀWX)⁻¹ con W = diag(pᵢ(1 − pᵢ)): la misma lógica, ponderada"]],
    example: { h: "Ejemplos del VIF", t: ["ρ = 0,5 entre dos variables: VIF = 1,3", "ρ = 0,9: VIF = 5,3 (SE × 2,3)", "ρ = 0,95: VIF = 10,3 (SE × 3,2)", "ρ = 0,99: VIF = 50 (SE × 7,1)", "La información se pierde en la diferencia entre las variables, no en su suma"] } });
  L.sImage(D, { title: "Simulación: dos variables correlacionadas", img: IMG + "c04_0.png",
    points: ["Modelo verdadero: η = −2,5 + 0,5 x₁ + 0,5 x₂; 300 muestras de 2 000 clientes", "Con ρ = 0,95 las estimaciones se alinean sobre una recta de pendiente negativa: si β̂₁ sale alto, β̂₂ sale bajo", "La varianza de β̂₁ crece exactamente como el VIF, en la lineal y en la logística", "La logística parte de una incertidumbre mayor: cada cliente aporta poca información (p(1 − p) ≈ 0,07)"] });
  L.sTable(D, { title: "La simulación en números", colW: [1.2, 1.7, 2.0, 2.2, 2.4, 2.2], rowH: 0.52, fsize: 15, w: 11.7,
    header: ["ρ", "VIF teórico", "sd β̂₁ lineal", "sd β̂₁ logística", "sd (β̂₁ + β̂₂) logística", "% β̂₁ < 0 (logística)"],
    rows: [["0", "1,0", "0,022", "0,081", "0,121", "0 %"], ["0,5", "1,3", "0,027", "0,089", "0,091", "0 %"], ["0,8", "2,8", "0,038", "0,126", "0,098", "0 %"], ["0,9", "5,3", "0,053", "0,176", "0,089", "1 %"], ["0,95", "10,3", "0,069", "0,249", "0,085", "2 %"], [B("0,99", L.HEX.crimson), B("50,3", L.HEX.crimson), "0,156", B("0,525", L.HEX.crimson), "0,088", B("16 %", L.HEX.crimson)]],
    note: "El verdadero β₁ es +0,5. Con ρ = 0,99, el 16 % de las muestras da un coeficiente negativo. La suma β₁ + β₂ se estima con la misma precisión para cualquier ρ: los datos saben cuánto pesan juntas, no cómo se reparten." });
  L.sCompare(D, { title: "Impacto en modelos lineales y en modelos logísticos", left: { h: "Regresión lineal (MCO)", icon: "L", items: ["Cov(β̂) = σ²(XᵀX)⁻¹: la colinealidad hace casi singular a XᵀX", "Coeficientes insesgados pero con varianza enorme", "t-tests no significativos aunque el F conjunto sí lo sea", "Predicción dentro del rango: estable"] },
    right: { h: "Regresión logística (MLE)", icon: "G", items: ["Cov(β̂) = (XᵀWX)⁻¹: el mismo problema, ponderado por p(1 − p)", "Con PD baja la información efectiva es menor: el problema aparece antes", "Newton-Raphson converge más lento; con colinealidad casi perfecta, falla (Hessiano singular)", "Signos absurdos en el scorecard: \"más monto, menos riesgo\""] },
    verdict: "en ambos casos el daño es en la interpretación y en la extrapolación; en crédito, donde cada coeficiente se explica al comité y al regulador, eso basta para rechazar el modelo." });
  L.sImage(D, { title: "Los coeficientes cambian, las predicciones no", img: IMG + "c06_1.png",
    points: ["ρ = 0,99, 200 muestras: el coeficiente varía un 106 % (coeficiente de variación)", "La PD de 500 clientes nuevos varía solo un 13 %, y la banda es estrecha", "El riesgo aparece si en producción cambia la correlación (p. ej., una política que desacopla monto y precio del bien): el modelo extrapola con coeficientes absurdos"] });
  L.sFormula(D, { title: "Diagnóstico de multicolinealidad", formula: "VIFⱼ = 1 / (1 − R²ⱼ)        κ = σ_max / σ_min", tex: "\\text{VIF}_j = \\frac{1}{1 - R_j^2} \\qquad\\qquad \\kappa = \\frac{\\sigma_{\\max}}{\\sigma_{\\min}}", fsize: 32,
    where: [["|ρ| > 0,7", "Alerta por pares (no detecta combinaciones de tres o más variables)"], ["VIF > 5-10", "Señal de colinealidad problemática"], ["κ (condición)", "Número de condición de X estandarizada; > 30 indica colinealidad severa"], ["Autovalores", "El autovector del autovalor más pequeño muestra qué combinación es casi constante"]],
    example: { h: "En el caso (11 numéricas)", t: ["log(bien) VIF 205 y log(crédito) VIF 205", "log(cuota) 9,0; LTI 8,4; RCI 5,7", "Número de condición: 40,9", "Autovalor mínimo 0,0025: log(crédito) − log(bien) ≈ constante (el crédito financia el bien)"] },
    notes: "Valores del notebook M03_S02, sección 1.3." });
  L.sImage(D, { title: "Diagnóstico en la cartera: correlaciones y VIF", img: IMG + "c08_2.png", wide: true,
    points: ["Bloque de montos: log(crédito), log(bien), log(cuota), RCI y LTI con correlaciones de 0,54 a 0,99", "Edad, pensionista y antigüedad forman otro grupo", "Rojo: VIF > 10; oro: VIF entre 5 y 10"] });
  L.sTable(D, { title: "Consecuencia en la cartera: coeficientes inestables", colW: [3.2, 2.2, 2.2, 2.3, 2.23], rowH: 0.62,
    header: ["Variable", "Media (con redundantes)", "Desv. (con redundantes)", "% bootstraps con signo negativo", "Desv. (sin redundantes)"],
    rows: [["log(crédito)", "+0,78", { text: "0,78", options: { color: L.HEX.crimson, bold: true } }, { text: "16 %", options: { color: L.HEX.crimson, bold: true } }, "0,07"],
      ["log(bien)", "−0,79", { text: "0,77", options: { color: L.HEX.crimson, bold: true } }, { text: "84 %", options: { color: L.HEX.crimson, bold: true } }, "—"],
      ["EXT_SOURCE_2", "−0,84", "0,53", "95 %", "—"], ["EXT_PROM", "−4,45", "0,63", "100 %", "0,27"], ["log(ingreso)", "−0,27", "0,10", "100 %", "0,10"]],
    note: "200 muestras bootstrap de 8 000 clientes. El modelo predice igual, pero ningún comité aprobaría un scorecard donde 'más monto' a veces suma y a veces resta riesgo." });
  L.sImage(D, { title: "Las gemelas se compensan", img: IMG + "c10_3.png",
    points: ["Izquierda: el coeficiente de log(crédito) cruza el cero con redundantes; sin ellas es estrecho y siempre positivo", "Derecha: los coeficientes de log(crédito) y log(bien) tienen correlación −0,99 entre bootstraps", "La PD predicha casi no cambia: desviación de 0,8 pp con redundantes vs. 0,6 pp sin ellas"] });
  L.sTable(D, { title: "Remedios para la multicolinealidad", colW: [3.0, 5.0, 4.13], rowH: 0.7, fsize: 15,
    header: ["Remedio", "Cómo", "Costo"],
    rows: [[B("Eliminar redundantes"), "Criterio de negocio + VIF + agrupamiento de variables (sección 3)", "Perder algo de información"], [B("Ratios o índices"), "RCI, LTI; componentes principales", "Interpretación (PCA)"], [B("Regularizar"), "Ridge o elastic net (sección 2)", "Coeficientes sesgados hacia 0"],
      [B("WoE y binning"), "Discretizar y elegir una variable por concepto (sesión 3)", "Pérdida de granularidad"], [B("Más datos"), "Aumenta la información total", "No siempre es posible"]] });

  // ================================================================ 2. REGULARIZACIÓN
  L.sSection(D, { num: 2, title: "Regularización", sub: "Ridge, lasso y elastic net" });
  L.sFormula(D, { title: "Verosimilitud penalizada", formula: "max  ℓ(β) − λ [ α‖β‖₁ + (1 − α)/2 · ‖β‖₂² ]        C = 1/λ", tex: "\\max_\\beta\\ \\ \\ell(\\beta) - \\lambda\\Big[\\alpha\\lVert\\beta\\rVert_1 + \\frac{1-\\alpha}{2}\\lVert\\beta\\rVert_2^2\\Big] \\qquad\\qquad C = \\frac{1}{\\lambda}", fsize: 28,
    where: [["Ridge (α = 0)", "Penaliza Σβⱼ²: encoge todos los coeficientes sin anularlos"], ["Lasso (α = 1)", "Penaliza Σ|βⱼ|: anula coeficientes, selecciona variables"], ["Elastic net", "0 < α < 1: selecciona y reparte el peso entre variables correlacionadas"], ["λ (o C)", "Intensidad: se elige por validación cruzada"], ["Estandarizar", "Indispensable: si no, la penalización depende de las unidades"]],
    example: { h: "Resultado en el caso", t: ["Validación cruzada (log-loss, 5 folds, 20 000 clientes)", "Mejor: ridge con C = 0,015", "Mantiene las 23 variables, con coeficientes estables", "AUC fuera de tiempo: 0,770"] }, notes: "Ridge alpha 2" });
  L.sTimeline(D, { title: "Historia de la regularización", events: [
    { y: "1943", h: "Andréi Tikhonov", t: "Regularización de problemas inversos mal condicionados: agregar ‖x‖² estabiliza la solución." },
    { y: "1970", h: "Hoerl y Kennard", t: "Ridge regression (Technometrics): (XᵀX + λI)⁻¹Xᵀy para regresiones con colinealidad." },
    { y: "1992", h: "le Cessie y van Houwelingen", t: "Ridge para la regresión logística: la llegada a los modelos de clasificación." },
    { y: "1996", h: "Robert Tibshirani", t: "Lasso (JRSS-B): la penalización L1 produce coeficientes exactamente cero." },
    { y: "2004", h: "Efron, Hastie, Johnstone y Tibshirani", t: "LARS: el camino completo del lasso al costo de un MCO." },
    { y: "2005", h: "Zou y Hastie", t: "Elastic net: combina L1 y L2 y agrupa variables correlacionadas." },
    { y: "2010", h: "Friedman, Hastie y Tibshirani", t: "glmnet: descenso coordinado para GLM, incluida la logística. Meinshausen y Bühlmann: stability selection." },
  ], note: "ridge nació para resolver la colinealidad; lasso, para seleccionar variables; elastic net, para hacer ambas cosas cuando las variables vienen en grupos.", notes: "Interpretación bayesiana: ridge es el estimador MAP con prior normal sobre β; lasso, con prior de Laplace (Módulo 6)." });
  L.sImage(D, { title: "Geometría: por qué el lasso produce ceros", img: IMG + "c13_4.png",
    points: ["Penalizar equivale a maximizar ℓ(β) dentro de una región: círculo (ridge) o rombo (lasso)", "Las curvas de nivel tocan el círculo en un punto con ambos β ≠ 0: (−0,29; −0,19)", "Con el mismo presupuesto, tocan el rombo en una esquina: (−0,35; 0,00), EXT_SOURCE_3 queda fuera", "Con más variables, el rombo tiene muchas esquinas y aristas: muchos ceros exactos"] });
  L.sImage(D, { title: "Variables gemelas: ridge reparte, lasso elige una, elastic net agrupa", img: IMG + "c15_5.png",
    points: ["Simulación: dos gemelas (ρ = 0,95) con efecto 0,4 cada una, una independiente con 0,5 y una de ruido", "Ridge mantiene a ambas gemelas en todo el camino", "Lasso deja entrar primero a una y retrasa a la otra: con penalización intermedia elige una (cuál, depende de la muestra)", "Elastic net las hace entrar juntas (grouping effect); ninguno incluye el ruido hasta penalizaciones muy pequeñas"] });
  L.sImage(D, { title: "Trayectorias en la cartera: 23 candidatas", img: IMG + "c17_6.png",
    points: ["Ridge: las 23 variables siempre presentes; las gemelas log(crédito) y log(bien) se mantienen cerca de cero hasta que la penalización se relaja", "Elastic net y lasso: con log10(C) = −2,8 entran 5 y 1 variables; con −2,1, 14 y 11", "Con poca penalización reaparece el patrón de la colinealidad: las gemelas se separan con signos opuestos"] });
  L.sImage(D, { title: "Elegir la penalización por validación cruzada", img: IMG + "c19_7.png",
    points: ["Mucha penalización: el log-loss se deteriora (sub-ajuste), sobre todo con lasso", "Poca penalización: la curva se aplana; con 20 000 clientes y 23 variables el óptimo es suave", "Regla de un error estándar: el modelo más penalizado dentro de 1 SE del mínimo; más simple y casi igual de bueno", "Aquí la regularización aporta más estabilidad que poder predictivo"] });
  L.sImage(D, { title: "Ridge estabiliza los coeficientes", img: IMG + "c21_8.png",
    points: ["Mismo bootstrap que en la sección 1, con las variables redundantes", "Desviación de log(crédito): 0,63 con MLE y 0,03 con ridge (C = 0,01)", "Coeficiente medio de las gemelas: +0,63 y −0,63 con MLE; +0,03 y +0,01 con ridge, con signos razonables", "A cambio, ridge encoge (sesga) los efectos hacia cero: el compromiso sesgo-varianza"] });
  L.sTable(D, { title: "La escala importa: sin estandarizar, el lasso elige por unidades", colW: [2.4, 1.8, 2.6, 2.6], rowH: 0.62, fsize: 15, w: 9.4,
    header: ["Variable", "Desv. estándar", "Lasso sin estandarizar", "Lasso estandarizado"],
    rows: [["EXT_SOURCE_2", "0,185", "0 (excluida)", B("−0,0001 (incluida)", L.HEX.green)], ["EXT_PROM", "0,169", "0 (excluida)", B("−0,545 (incluida)", L.HEX.green)], ["EDAD", "13,3", B("−0,027 (incluida)", L.HEX.crimson), "0 (excluida)"], ["ANTIG", "4,65", B("−0,014 (incluida)", L.HEX.crimson), "0 (excluida)"]],
    side: ["Mismo C = 0,002", "Sin estandarizar, las variables de gran dispersión (años) necesitan coeficientes pequeños y \"pagan\" poca penalización", "Los scores (entre 0 y 1) y las dummies quedan castigados", "StandardScaler dentro del pipeline, ajustado solo con desarrollo"] });
  L.sTable(D, { title: "Ridge, lasso y elastic net: ventajas, desventajas y usos", colW: [2.0, 3.4, 3.4, 3.33], rowH: 1.05, fsize: 13,
    header: ["", "Ridge (L2)", "Lasso (L1)", "Elastic net"],
    rows: [[B("Ventajas"), "Estable con colinealidad; solución única; siempre converge", "Modelos dispersos e interpretables; selección automática", "Combina ambos; agrupa correlacionadas; funciona con más variables que observaciones"],
      [B("Desventajas"), "No selecciona: todas las variables quedan; coeficientes sesgados", "Elige una al azar entre gemelas; inestable; como máximo n variables", "Dos hiperparámetros (α y λ) que ajustar"],
      [B("Usos en riesgo"), "Scorecards con variables correlacionadas; calibraciones estables", "Depurar cientos de variables de buró o transaccionales", "Datos alternativos y bloques de variables agrupadas"],
      [B("Interpretación bayesiana"), "Prior normal sobre β", "Prior de Laplace sobre β", "Mezcla de ambos priors"]] });

  // ================================================================ 3. SELECCIÓN
  L.sSection(D, { num: 3, title: "Selección de variables", sub: "Seis enfoques y una regla de oro" });
  L.sTable(D, { title: "Seis enfoques de selección", colW: [2.3, 3.4, 3.1, 3.33], rowH: 0.64, fsize: 13.5,
    header: ["Enfoque", "Ejemplo", "Ventaja", "Riesgo"],
    rows: [["Negocio", "Excluir variables no explicables o prohibidas", "Interpretabilidad, cumplimiento", "Sesgo del experto"], ["Filtro", "IV, Gini univariado, correlación", "Rápido y entendible", "Ignora redundancia"], ["Agrupamiento", "Clusters de variables correlacionadas; una por grupo", "Elimina redundancia con criterio", "Umbral arbitrario"],
      ["Wrapper", "Stepwise con AIC/BIC", "Considera el modelo conjunto", "Inestable, p-valores sesgados"], ["Embebido", "L1 / elastic net", "Selección y estimación a la vez", "Elige una al azar entre gemelas"],
      ["Estabilidad", "L1 en 60 submuestras (stability selection)", "Robusto ante el muestreo", "Costo computacional"]],
    note: "Regla de oro: toda selección se hace solo con datos de desarrollo; seleccionar con todos los datos y luego validar infla el desempeño." });
  L.sImage(D, { title: "Filtro y agrupamiento de variables correlacionadas", img: IMG + "c26_9.png",
    points: ["El filtro pone arriba a EXT_PROM y a los scores externos, que dicen casi lo mismo: un \"top 8 por Gini\" llena el modelo de redundancias", "El dendrograma (1 − |ρ| de Spearman) agrupa montos, scores y edad-pensionista-antigüedad", "Elegir un representante por grupo (el de mayor Gini o el más explicable) elimina la redundancia"] });
  L.sImage(D, { title: "Stepwise con AIC y BIC", img: IMG + "c28_10.png",
    points: ["Forward: en cada paso entra la variable que más reduce el criterio", "Las primeras 5-6 variables aportan casi todo el AUC fuera de tiempo; las siguientes mejoran el AIC dentro de la muestra, no en 2025", "BIC penaliza ln n por parámetro (vs. 2 del AIC) y se detiene en 11 variables"] });
  L.sImage(D, { title: "El stepwise es inestable", img: IMG + "c30_11.png",
    points: ["Stepwise BIC en 15 bootstraps de 10 000 clientes", "Un núcleo aparece siempre: EXT_PROM, edad, RCI, educación, género", "Antigüedad, pensionista y región rating entran en el 50 %-75 % de las muestras", "El tamaño del modelo va de 5 a 9 variables: una sola corrida es, en parte, producto del azar"] });
  L.sImage(D, { title: "Stability selection: lo que se elige casi siempre", img: IMG + "c32_12.png",
    points: ["L1 en 60 submuestras de la mitad de los datos, con tres niveles de penalización", "Las variables con señal real se eligen casi siempre, aun con mucha penalización", "Las redundantes o débiles solo aparecen con poca penalización", "Umbral del 80 % con C = 0,01: 11 variables estables (Meinshausen y Bühlmann, 2010)"] });
  L.sImage(D, { title: "Importancia por permutación y la trampa de la colinealidad", img: IMG + "c34_13.png",
    points: ["Con todas las candidatas, log(crédito) aparece como la más importante: al permutarla se rompe el equilibrio con su gemela log(bien)", "Al quitar las redundantes su importancia cae a casi cero: era un artefacto", "Calcular la importancia después de depurar la colinealidad, y en datos fuera de tiempo"] });
  L.sChart(D, { title: "Menos variables, el mismo desempeño fuera de tiempo", chart: { type: "bar", labels: ["Todas (23)", "Top 8 por Gini univariado", "Un representante por cluster (16)", "Stepwise AIC (15)", "Stepwise BIC (11)", "Stability selection (11)"],
      series: [{ name: "AUC fuera de tiempo (2025)", values: [0.7700, 0.7575, 0.7686, 0.7708, 0.7710, 0.7708] }],
      opts: { barDir: "bar", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", valAxisMinVal: 0.74, valAxisMaxVal: 0.775, chartColors: [L.HEX.navy] } },
    points: ["El top por Gini univariado elige variables redundantes (las EXT y su promedio)", "BIC y estabilidad: 11 variables con el AUC de 23", "Menos variables = más estabilidad, explicabilidad y menos costo de monitoreo"],
    source: "Logística estimada en 2022-2024 y evaluada en 2025. Notebook M03_S02, sección 3.6." });
  L.sImage(D, { title: "El sesgo de seleccionar con todos los datos", img: IMG + "c38_14.png",
    points: ["200 variables de puro ruido; se eligen las 10 más correlacionadas con el target", "Seleccionar con todos los datos y luego validar: AUC 0,656, una ilusión", "Seleccionar dentro de cada fold: AUC 0,505, lo que corresponde a un modelo sin información", "La selección es parte del modelo y se valida junto con él (ESL, sección 7.10.2)"] });

  // ================================================================ 4. MÉTODOS AVANZADOS
  L.sSection(D, { num: 4, title: "Métodos avanzados", sub: "Splines e interacciones" });
  L.sFormula(D, { title: "Splines: un log-odds de cualquier forma, sin dejar la logística", formula: "η = β₀ + Σₖ γₖ Bₖ(x) + β₂x₂ + …", tex: "\\eta = \\beta_0 + \\sum_k \\gamma_k B_k(x) + \\beta_2 x_2 + \\dots", fsize: 32,
    where: [["Bₖ(x)", "Funciones base: polinomios por tramos (B-splines) definidos entre nudos"], ["Grado 3", "Cúbico: continuidad de la función y de sus dos primeras derivadas en los nudos"], ["Nudos", "Controlan la flexibilidad: grados de libertad = nudos + grado − 1"], ["Extremos", "Splines naturales o extrapolación constante: el efecto no explota fuera del rango"]],
    example: { h: "Cómo se usan", t: ["scikit-learn: SplineTransformer dentro del pipeline", "statsmodels: bs(x, df=5) o cr(x) en la fórmula", "GAM (pygam, mgcv): eligen la suavidad con penalización", "El modelo sigue siendo lineal en los γₖ: se estima con la misma máxima verosimilitud"] } });
  L.sImage(D, { title: "Cómo se arma un spline", img: IMG + "c40_15.png",
    points: ["Izquierda: base cúbica con 6 nudos → 8 funciones, cada una distinta de cero solo en un tramo", "Derecha: cada base multiplicada por su coeficiente (gris); la suma es el log-odds (rojo)", "La curva sigue al logit empírico de EXT_SOURCE_2, incluida la aceleración en los extremos"] });
  L.sImage(D, { title: "Splines en la cartera: dónde ayudan y cuántos nudos usar", img: IMG + "c42_16.png",
    points: ["EXT_SOURCE_2 con spline: AUC 0,755 → 0,756 y log-loss 0,2013 → 0,2010 fuera de tiempo", "RCI y edad con spline: no mejoran (0,2015 y 0,2013)", "Más nudos: el log-loss de desarrollo siempre baja, el de fuera de tiempo sube: sobreajuste", "Agregar flexibilidad solo donde la evidencia fuera de tiempo lo justifica"] });
  L.sTable(D, { title: "Interacciones: metodologías para detectarlas y modelarlas", colW: [2.7, 3.5, 2.9, 3.03], rowH: 0.74, fsize: 12.5,
    header: ["Método", "Idea", "Pros", "Contras"],
    rows: [[B("Término producto + test LR"), "Agregar x₁·x₂ y contrastar con razón de verosimilitud", "Simple, inferencia clara", "Solo lineal × lineal; multiplicidad de tests"], [B("Modelos segmentados"), "Un modelo por segmento (pensionistas / no)", "Interacción con todas las variables a la vez", "Menos datos por modelo"],
      [B("Árboles sobre residuos"), "Árbol poco profundo sobre y − p̂ de la logística", "Descubre lo que el modelo no capta", "Exploratorio; validar"], [B("WoE 2D (OptimalBinning2D)"), "Binning óptimo conjunto de dos variables → una variable WoE", "Captura regiones de riesgo; se lee como tabla", "Más bins, menos datos por celda"],
      [B("Splines bivariados / GAM"), "Superficie suave f(x₁, x₂) con productos tensoriales", "Flexible", "Muchos parámetros; difícil de explicar"], [B("Estadístico H / SHAP"), "Medir interacciones en un modelo de boosting (Módulos 4 y 7)", "Usa modelos potentes", "Requiere un modelo de caja negra"]] });
  L.sTable(D, { title: "En la cartera: cribado de pares, segmentación y árbol sobre residuos", colW: [3.9, 1.4, 1.5, 1.9], rowH: 0.5, fsize: 14, w: 8.7,
    header: ["Par (término producto)", "LR", "p-valor", "p Bonferroni"],
    rows: [["EXT_SOURCE_3 × antigüedad", "8,87", "0,003", "0,078"], ["EXT_SOURCE_3 × edad", "7,57", "0,006", "0,160"], ["EXT_SOURCE_3 × pensionista", "4,38", "0,036", "0,981"], ["Pensionista × digital", "3,50", "0,062", "1,000"], ["Edad × hombre", "2,66", "0,103", "1,000"]],
    side: ["27 pares probados: ninguno sobrevive a Bonferroni (umbral 0,0019)", "Segmentar pensionistas: EXT_SOURCE_3 difiere (z = 2,6) pero el AUC no mejora (0,753 vs. 0,753)", "Árbol sobre residuos: solo parte por EXT_SOURCE_2 (±2-3 pp de PD): es no linealidad, no interacción", "Conclusión: en esta cartera los efectos son esencialmente aditivos"] });
  L.sImage(D, { title: "WoE 2D con OptimalBinning2D: score externo × endeudamiento", img: IMG + "c50_17.png",
    points: ["Binning óptimo conjunto de EXT_SOURCE_2 y RCI, con monotonía descendente en el score y ascendente en la RCI", "13 celdas; el mapa muestra la tasa de malos por combinación", "IV 2D = 0,660 vs. IV de EXT_SOURCE_2 sola = 0,665: la combinación no agrega información", "AUC fuera de tiempo: WoE 2D sola 0,721; dos WoE 1D 0,729; ambas 0,729"],
    notes: "OptimalBinning2D(name_x, name_y, dtype_x='numerical', dtype_y='numerical', min_bin_size=0.03, monotonic_trend_x='descending', monotonic_trend_y='ascending'). transform(x, y, metric='woe') devuelve una sola variable." });
  L.sImage(D, { title: "Caso simulado con interacción real: el WoE 2D la encuentra", img: IMG + "c53_18.png",
    points: ["Verdad: el riesgo se dispara solo si score < 0,35 y RCI > 0,7", "El mapa de OptimalBinning2D muestra exactamente esa región (abajo a la izquierda, en rojo)", "IV 2D = 1,48", "Se lee y se explica como una tabla de scorecard"] });
  L.sTable(D, { title: "Caso simulado: seis formas de modelar la interacción", colW: [5.4, 2.2], rowH: 0.55, fsize: 15, w: 7.6,
    header: ["Modelo", "AUC en prueba"],
    rows: [["Aditivo (s, r)", "0,749"], ["Término producto s × r", "0,756"], ["Splines bivariados (producto tensorial)", "0,752"], ["WoE 1D aditivo", "0,759"], ["Segmentado (score < 0,35)", "0,761"], [B("WoE 2D (OptimalBinning2D)", L.HEX.green), B("0,762", L.HEX.green)], [B("Modelo verdadero"), B("0,764")]],
    side: ["La interacción real es una región, no un producto: el término producto recupera poco", "El WoE 2D casi alcanza al modelo verdadero sin conocer el umbral", "El segmentado funciona porque le dimos el umbral correcto; en la práctica hay que encontrarlo", "Los splines bivariados necesitan más datos para estimar la superficie"] });
  L.sTable(D, { title: "Panorama de métodos avanzados para modelos logísticos", colW: [3.0, 4.6, 4.53], rowH: 0.62,
    header: ["Método", "Idea", "Cuándo usarlo"],
    rows: [["Firth (sesión 1)", "Verosimilitud penalizada con prior de Jeffreys", "Eventos raros, separación"], ["Modelos segmentados", "Un scorecard por población", "Nuevos vs. recurrentes, productos distintos"],
      ["GAM / splines", "Log-odds aditivo y no lineal", "No linealidades fuertes con interpretabilidad"], ["WoE + logística (sesión 3)", "Discretización óptima con monotonicidad", "Estándar de la industria"],
      ["Logística bayesiana (Módulo 6)", "Priors sobre los coeficientes", "Poca data, conocimiento experto"], ["Restricciones de signo", "Coeficientes con el signo esperado", "Requisito regulatorio o de negocio"], ["Reject inference", "Incorporar a los rechazados", "Sesgo de selección en originación"]] });

  D.sec("Laboratorio y cierre");
  L.sLab(D, { notebook: "M03_S02_Multicolinealidad_Regularizacion_y_Seleccion.ipynb", data: ["hc_application_sintetico.csv", "23 variables candidatas", "Desarrollo 2022-2024, fuera de tiempo 2025", "Casos simulados"], steps: [
    { h: "Multicolinealidad", t: "Simulación con ρ variable, VIF, autovalores, bootstrap de coeficientes" },
    { h: "Regularización", t: "Geometría, gemelas, trayectorias, validación cruzada, estabilidad, escala" },
    { h: "Selección", t: "Filtro y clusters, stepwise y su inestabilidad, stability selection, permutación, fuga" },
    { h: "Splines", t: "Bases B-spline, efectos no lineales y número de nudos" },
    { h: "Interacciones", t: "Cribado LR, segmentación, árbol sobre residuos, OptimalBinning2D, caso simulado" },
  ] });
  L.sTakeaways(D, { items: [
    "La multicolinealidad no daña la predicción, pero infla la varianza de los coeficientes (VIF) y vuelve inestables sus signos, en lineales y logísticas.",
    "Ridge estabiliza, lasso selecciona y elastic net agrupa; siempre con variables estandarizadas y penalización elegida por validación cruzada.",
    "Selecciona solo con desarrollo; prefiere métodos estables (agrupamiento, BIC, stability selection) y valida fuera de tiempo.",
    "Splines e interacciones solo cuando la evidencia fuera de tiempo lo justifica; el WoE 2D captura regiones de riesgo en formato de scorecard.",
  ], next: "WoE, IV y binning óptimo con optbinning y fastwoe." });
  await L.save(D, OUT);
})();
