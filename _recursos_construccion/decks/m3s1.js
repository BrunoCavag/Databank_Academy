const L = require("./lib2");
const J = require("../chart_data_m3.json");
const OUT = process.argv[2];
const IMG = "/home/claude/curso/img/m3s1/";
const B = (t, c) => ({ text: t, options: { bold: true, color: c || L.HEX.navy } });

(async () => {
  const D = L.newDeck({ title: "M3 S1 - Regresión logística: odds, MLE y Newton-Raphson", footer: "DataBank Academy · Módulo 3 · Sesión 1 · De la Bernoulli a la regresión logística" });
  D.sec("Apertura");
  L.sTitle(D, { kicker: "MÓDULO 3 · SESIÓN 1 DE 4", title: "De la Bernoulli a la regresión logística: odds, verosimilitud y Newton-Raphson",
    subtitle: "La formulación probabilística del modelo de PD más usado en la banca", meta: "Programa Ejecutivo en Gestión Integral del Riesgo de Crédito Minorista · DataBank Academy · 2027",
    notes: "El Módulo 2 dejó listo el lenguaje: Bernoulli, verosimilitud, Fisher. Hoy construimos la logística paso a paso e implementamos su estimación desde cero." });
  L.sAgenda(D, { items: [
    { t: "Odds, log-odds y por qué no una regresión lineal", d: "Tres escalas para la misma probabilidad; modelo de probabilidad lineal vs. logística", min: 20 },
    { t: "La función logística y sus coeficientes", d: "Forma de la curva, odds ratios, efectos marginales y un cliente paso a paso", min: 20 },
    { t: "Verosimilitud, gradiente, Hessiano y Newton-Raphson", d: "Derivación, historia del método, geometría e implementación IRLS", min: 30 },
    { t: "statsmodels vs. scikit-learn", d: "Dos librerías, dos objetivos distintos", min: 10 },
    { t: "Separación perfecta y Firth", d: "Cuando el MLE no existe: eventos raros y segmentos nuevos", min: 15 },
    { t: "Laboratorio", d: "Logit empírico, IRLS, Newton vs. gradiente, sklearn vs. statsmodels, Firth", min: 25, lab: true },
  ] });
  L.sCards(D, { title: "Al terminar la sesión podrás", cols: 2, cards: [
    { h: "Pensar en odds y log-odds", t: "Pasar entre probabilidad, odds y log-odds, explicar por qué una recta no sirve para modelar una PD y verificar la linealidad con el logit empírico." },
    { h: "Interpretar coeficientes", t: "Traducir β y eᵝ en lenguaje de riesgo: multiplicadores de odds y efectos sobre la PD que dependen del nivel de riesgo." },
    { h: "Estimar desde cero", t: "Entender verosimilitud, gradiente y Hessiano, e implementar Newton-Raphson (IRLS) con convergencia cuadrática." },
    { h: "Elegir herramienta y resolver la separación", t: "Saber cuándo usar statsmodels o scikit-learn, reconocer cuándo el MLE no existe y aplicar Firth." },
  ] });

  // ------------------------------------------------------------------ 1. odds y log-odds
  L.sSection(D, { num: 1, title: "Odds, log-odds y logit empírico", sub: "Tres escalas para la misma información" });
  L.sTable(D, { title: "Probabilidad, odds y log-odds", colW: [2.6, 3.2, 2.4, 3.93], rowH: 0.7,
    header: ["Escala", "Fórmula", "Rango", "Cartera del caso (p = 7,98 %)"],
    rows: [["Probabilidad", "p", "[0, 1]", "0,080"], ["Odds de malo", "p / (1 − p)", "[0, ∞)", "0,087"], ["Odds buenos:malos", "(1 − p) / p", "[0, ∞)", "11,5 : 1"], ["Log-odds (logit)", "ln(p / (1 − p))", "(−∞, ∞)", "−2,445"]],
    note: "El log-odds es la escala natural: no tiene límites, es simétrica y en ella los efectos de las variables se suman.",
    notes: "En scoring se usan los odds buenos:malos. Un PDO de 20 significa que cada 20 puntos esos odds se duplican (sesión 4)." });
  L.sImage(D, { title: "Las tres escalas en un gráfico", img: IMG + "f1_escalas.png",
    points: ["Probabilidad: acotada; una recta en esta escala tarde o temprano sale de [0, 1]", "Odds: sin techo pero asimétrica: p = 50 % da odds 1, p = 95 % da odds 19", "Log-odds: toma cualquier valor real y es simétrica alrededor de p = 50 % (log-odds 0): es donde un modelo lineal tiene sentido", "La cartera (p = 7,98 %) vive en la zona de log-odds negativos, cerca de −2,4"] });
  L.sTable(D, { title: "Tabla de conversión: log-odds ↔ odds ↔ probabilidad", colW: [2.2, 2.4, 2.4, 2.2], rowH: 0.5, fsize: 15, w: 9.2,
    header: ["Log-odds η", "Odds = eᶯ", "PD = 1/(1 + e⁻ᶯ)", "Lectura"],
    rows: [["−4", "0,018", "1,8 %", "Riesgo muy bajo"], ["−3", "0,050", "4,7 %", "Bajo"], [B("−2,445", L.HEX.crimson), "0,087", B("7,98 %", L.HEX.crimson), "Cartera del caso"], ["−2", "0,135", "11,9 %", "Medio"], ["−1", "0,368", "26,9 %", "Alto"], ["0", "1,000", "50,0 %", "Indiferencia"], ["+1", "2,718", "73,1 %", "Muy alto"], ["+2", "7,389", "88,1 %", "Casi seguro"]],
    side: ["Sumar 1 al log-odds multiplica los odds por e ≈ 2,72", "Sumar ln 2 ≈ 0,693 duplica los odds: la base del PDO del scorecard (sesión 4)", "Con PD baja, odds ≈ PD: 0,018 vs. 1,8 %", "Pero sumar 1 al log-odds no suma una cantidad fija de PD: de 1,8 % a 4,7 % (+2,9 pp) o de 26,9 % a 50 % (+23 pp)"] });
  L.sTable(D, { title: "Ejemplo: odds y odds ratio por tipo de ingreso", colW: [3.4, 1.8, 2.0, 2.0, 2.93], rowH: 0.62,
    header: ["Tipo de ingreso", "Clientes", "Tasa de malos", "Odds de malo", "Odds ratio vs. Working"],
    rows: [["Working", "31 000", "9,88 %", "0,110", "1,00"], ["Commercial associate", "14 014", "7,85 %", "0,085", "0,78"], ["State servant", "4 257", "5,71 %", "0,061", "0,55"], ["Pensioner", "10 696", "3,57 %", "0,037", { text: "0,34", options: { bold: true, color: L.HEX.green } }]],
    note: "Un pensionista tiene un tercio de los odds de incumplir de un trabajador dependiente. Fuente: notebook M03_S01, sección 1." });
  L.sFormula(D, { title: "¿Por qué no una regresión lineal? El modelo de probabilidad lineal", formula: "MPL:  yᵢ = β₀ + β₁xᵢ + εᵢ   ⇒   E[yᵢ | xᵢ] = pᵢ = β₀ + β₁xᵢ", tex: "\\text{MPL:}\\ \\ y_i = \\beta_0 + \\beta_1 x_i + \\varepsilon_i \\quad\\Rightarrow\\quad E[y_i \\mid x_i] = p_i = \\beta_0 + \\beta_1 x_i", fsize: 26,
    where: [["Rango", "β₀ + β₁x no está acotado: predice PD negativas o mayores a 100 %"], ["Error", "εᵢ solo toma dos valores: 1 − pᵢ (si y = 1) o −pᵢ (si y = 0); no es normal"], ["Varianza", "Var(εᵢ | xᵢ) = pᵢ(1 − pᵢ): cambia con x (heterocedasticidad), los SE de MCO son incorrectos"], ["Efecto", "β₁ supone que +1 en x mueve la PD lo mismo con PD de 1 % que de 50 %"], ["Solución", "Modelar lineal el log-odds: ln(p/(1 − p)) = β₀ + β₁x"]],
    example: { h: "La idea de la logística", t: ["Mantener lo lineal (fácil de interpretar)", "…pero en la escala de log-odds, que no tiene límites", "Volver a probabilidad con la inversa: p = 1/(1 + e^−(β₀ + β₁x))", "Estimar por máxima verosimilitud Bernoulli, no por MCO"] },
    notes: "El MPL se usa en econometría por su simplicidad, pero para una PD que alimenta provisiones o precios es inadmisible: puede dar valores imposibles." });
  L.sImage(D, { title: "Regresión lineal vs. logística sobre la cartera", img: IMG + "f2_mpl_vs_logit.png",
    points: ["La recta (MPL) predice PD negativa para el 8,6 % de los clientes (mínimo −4,5 %)", "Con EXT_SOURCE_2 en el percentil 99: MPL −2,7 % vs. logística 1,6 %; en el percentil 1: 22,4 % vs. 31,0 %", "Ambas ordenan igual (AUC 0,719 con una sola variable): la diferencia está en la probabilidad, que es lo que usan provisiones y precios", "A la derecha: en log-odds, los datos observados sí caen sobre una recta"] });
  L.sTable(D, { title: "Regresión lineal frente a regresión logística", colW: [2.6, 4.6, 4.93], rowH: 0.56, fsize: 13.5,
    header: ["Aspecto", "Regresión lineal (MCO)", "Regresión logística"],
    rows: [["Variable respuesta", "Continua (monto, ingreso, LGD)", "Binaria: default sí/no"], ["Qué es lineal", "E[y | x]", "El log-odds: ln(p/(1 − p))"], ["Rango de la predicción", "(−∞, ∞)", "(0, 1)"], ["Distribución", "Normal con varianza constante", "Bernoulli con varianza p(1 − p)"],
      ["Estimación", "MCO: fórmula cerrada (XᵀX)⁻¹Xᵀy", "Máxima verosimilitud: iterativa (Newton-Raphson)"], ["Interpretación de β", "+1 en x suma β a y", "+1 en x multiplica los odds por eᵝ"], ["Bondad de ajuste", "R², RMSE", "Log-verosimilitud, AIC, AUC, calibración"], ["Uso en riesgo", "LGD, EAD, ingresos (con cuidado)", "PD de originación y comportamiento"]] });
  const le = J.m3s1_logit_EXT2;
  L.sChart(D, { title: "Logit empírico: ¿la variable entra lineal?", chart: { type: "line", labels: le.labels, series: [{ name: "log-odds observado por tramo de EXT_SOURCE_2", values: le.values }],
      opts: { lineSize: 3, lineDataSymbol: "circle", lineDataSymbolSize: 7, chartColors: [L.HEX.navy], catAxisTitle: "EXT_SOURCE_2 (promedio del tramo)", showCatAxisTitle: true, valAxisTitle: "log-odds", showValAxisTitle: true } },
    points: ["Agrupar en tramos y graficar el log-odds observado de cada tramo", "EXT_SOURCE_2: casi lineal, puede entrar tal cual", "RCI: plana hasta ~0,35 y luego creciente; requiere transformación (WoE o spline)"],
    notes: "El logit empírico es el diagnóstico más simple y poderoso antes de estimar una logística. Lo retomamos con splines (sesión 2) y WoE (sesión 3)." });
  L.sChart(D, { title: "Contraejemplo: la RCI no entra lineal", chart: { type: "line", labels: J.m3s1_logit_RCI.labels, series: [{ name: "log-odds observado por tramo de RCI", values: J.m3s1_logit_RCI.values }],
      opts: { lineSize: 3, lineDataSymbol: "circle", lineDataSymbolSize: 7, chartColors: [L.HEX.crimson], catAxisTitle: "RCI (promedio del tramo)", showCatAxisTitle: true, valAxisTitle: "log-odds", showValAxisTitle: true } },
    points: ["Plana y ruidosa hasta ~0,35", "Creciente después: el riesgo se acelera con el sobreendeudamiento", "Metida cruda, la logística promedia ambos tramos", "Soluciones: tramos con WoE (sesión 3) o splines (sesión 2)"] });

  // ------------------------------------------------------------------ 2. función logística
  L.sSection(D, { num: 2, title: "La función logística", sub: "De log-odds lineales a probabilidades entre 0 y 1" });
  L.sFormula(D, { title: "El modelo logístico", formula: "p(x) = 1 / (1 + e^−(β₀ + βᵀx))   ⇔   ln(p / (1 − p)) = β₀ + βᵀx", tex: "p(x) = \\frac{1}{1 + e^{-(\\beta_0 + \\beta^\\top x)}} \\quad\\Longleftrightarrow\\quad \\ln\\frac{p}{1-p} = \\beta_0 + \\beta^\\top x", fsize: 28,
    where: [["βⱼ", "Cambio en el log-odds por una unidad de xⱼ, lo demás constante"], ["e^βⱼ", "Odds ratio: multiplicador de los odds"], ["∂p/∂xⱼ", "= βⱼ · p(1 − p): el efecto en la PD depende del nivel de riesgo"], ["p(1 − p)", "Máximo en p = 0,5; pequeño en carteras de baja PD"]],
    example: { h: "En el caso", t: ["+0,1 en EXT_SOURCE_2: odds × 0,655 (−34,5 %)", "+10 años de edad: odds × 0,798 (−20,2 %)", "Efecto marginal promedio de EXT_SOURCE_2: −2,9 pp de PD por cada 0,1", "Interpretar en odds, comunicar en PD"] },
    notes: "Valores del notebook M03_S01, sección 2." });
  L.sImage(D, { title: "La forma de la curva: qué hacen β₀ y β₁", img: IMG + "f4_familia_sigmoide.png",
    points: ["β₁ grande en valor absoluto: la PD pasa de baja a alta en un rango estrecho de x (variable muy discriminante)", "β₁ negativo: la curva baja (más score externo, menos riesgo)", "β₀ desplaza la curva: fija el nivel de riesgo cuando x = 0", "La curva es simétrica: la pendiente máxima está en p = 50 %, donde η = 0"] });
  L.sImage(D, { title: "Odds ratio constante, efecto en PD variable", img: IMG + "f5_odds_ratio_constante.png",
    points: ["Modelo con EXT_SOURCE_2 y edad (edad promedio)", "En log-odds, cada +0,1 en EXT_SOURCE_2 resta siempre 0,423: odds × 0,655", "En PD, el mismo +0,1 baja 8,9 pp si el cliente parte de 34,9 %, 3,5 pp si parte de 10,9 % y solo 0,9 pp si parte de 2,7 %", "Para el comité: el multiplicador de odds es estable; el efecto en PD depende de dónde está el cliente"] });
  L.sImage(D, { title: "Efecto marginal: ∂p/∂x = β · p(1 − p)", img: IMG + "f6_efecto_marginal.png",
    points: ["La sensibilidad p(1 − p) es máxima en 50 % (0,25) y vale solo 0,073 en la PD de la cartera", "Mismo coeficiente, efectos muy distintos: −0,3 pp para un cliente de 1 % y −10,4 pp para uno de 50 %", "Por eso se reporta el efecto marginal promedio (−2,9 pp por 0,1 de EXT_SOURCE_2) o efectos en perfiles concretos", "En segmentos de baja PD los cambios de score mueven poco la PD absoluta, pero mucho los odds relativos"] });
  L.sImage(D, { title: "Un cliente, paso a paso: de las variables a la PD", img: IMG + "f7_waterfall.png",
    points: ["Modelo del notebook: intercepto 0,549; EXT2 (décimas) −0,414; edad −0,023; RCI +0,594", "Cliente: EXT_SOURCE_2 = 0,35, 28 años, RCI = 0,60", "1) η = 0,55 − 1,45 − 0,65 + 0,36 = −1,19", "2) odds = e⁻¹·¹⁹ = 0,304 (unos 3,3 buenos por cada malo)", "3) PD = 0,304 / 1,304 = 23,3 %"],
    notes: "Hacer el cálculo en la pizarra. Mostrar que si EXT_SOURCE_2 subiera a 0,45, η bajaría 0,414 y la PD caería a 16,7 %." });

  // ------------------------------------------------------------------ 3. verosimilitud y Newton
  L.sSteps(D, { title: "Calculémoslo juntos: la PD de un cliente",
    datos: { h: "Datos del modelo y del cliente", lines: ["Intercepto: 0,549", "EXT2 en décimas: −0,414", "Edad: −0,023 por año", "RCI: +0,594", "Cliente: EXT_SOURCE_2 = 0,35 (3,5 décimas), 28 años, RCI = 0,60"] },
    steps: [
      { label: "Sustituyo en el log-odds", tex: "\\eta = 0{,}549 - 0{,}414 \\cdot 3{,}5 - 0{,}023 \\cdot 28 + 0{,}594 \\cdot 0{,}60" },
      { label: "Sumo los aportes", tex: "\\eta = 0{,}549 - 1{,}449 - 0{,}644 + 0{,}356 = -1{,}19" },
      { label: "Paso a odds (≈ 3,3 buenos por cada malo)", tex: "\\text{odds} = e^{-1{,}19} = 0{,}304" },
      { label: "Paso a probabilidad", tex: "\\text{PD} = \\frac{0{,}304}{1 + 0{,}304} = 23{,}3\\,\\%" },
      { label: "¿Y si EXT_SOURCE_2 sube a 0,45?", tex: "\\eta = -1{,}19 - 0{,}414 = -1{,}60 \\;\\Rightarrow\\; \\text{PD} = 16{,}7\\,\\%" } ],
    result: "+1 décima de score externo resta 0,414 al log-odds siempre; en este cliente la PD baja 6,6 puntos." });
  L.sSection(D, { num: 3, title: "Verosimilitud y Newton-Raphson", sub: "Cómo se estiman los coeficientes" });
  L.sFormula(D, { title: "1. Máxima verosimilitud: los β que hacen más probable lo observado", formula: "L(β) = Πᵢ pᵢ^yᵢ (1 − pᵢ)^(1−yᵢ)     ℓ(β) = ln L(β) = Σᵢ [yᵢ ηᵢ − ln(1 + e^ηᵢ)],  ηᵢ = xᵢᵀβ", tex: "L(\\beta) = \\prod_i p_i^{y_i}(1-p_i)^{1-y_i} \\qquad \\ell(\\beta) = \\ln L(\\beta) = \\sum_i \\big[y_i\\eta_i - \\ln(1 + e^{\\eta_i})\\big],\\ \\ \\eta_i = x_i^\\top\\beta", fsize: 21,
    where: [["L(β)", "Probabilidad de observar exactamente los defaults y no defaults de la muestra, si los coeficientes fueran β"], ["ℓ(β)", "Se usa el logaritmo: convierte productos en sumas y evita números diminutos"], ["β̂ (MLE)", "El β que maximiza ℓ(β): el más compatible con los datos"], ["Propiedades", "Consistente, asintóticamente normal y eficiente (Módulo 2)"]],
    example: { h: "Ejemplo de juguete", t: ["10 clientes, 2 malos, misma PD p para todos", "L(p) = p²(1 − p)⁸", "dℓ/dp = 2/p − 8/(1 − p) = 0", "⇒ p̂ = 2/10 = 20 %: la tasa observada", "La logística generaliza esto: cada cliente tiene su propia pᵢ = σ(xᵢᵀβ)"] } });
  L.sSteps(D, { title: "Calculémoslo juntos: el MLE con 10 clientes",
    datos: { h: "Ejemplo de juguete", lines: ["10 clientes", "2 incumplen y 8 pagan", "Todos tienen la misma PD p", "Pregunta: ¿qué p hace más probable lo observado?"] },
    steps: [
      { label: "La verosimilitud", tex: "L(p) = p^{2}\\,(1-p)^{8}" },
      { label: "Tomo logaritmos", tex: "\\ell(p) = 2\\ln p + 8\\ln(1-p)" },
      { label: "Derivo e igualo a cero", tex: "\\frac{d\\ell}{dp} = \\frac{2}{p} - \\frac{8}{1-p} = 0" },
      { label: "Despejo", tex: "2(1-p) = 8p \\;\\Rightarrow\\; \\hat p = \\frac{2}{10} = 20\\,\\%" } ],
    result: "El MLE es la tasa observada. La logística hace lo mismo, pero con una p distinta por cliente: pᵢ = σ(xᵢᵀβ)." });
  L.sImage(D, { title: "La verosimilitud en un gráfico", img: IMG + "f8_verosimilitud.png",
    points: ["Cartera con solo intercepto: ℓ(p) es máxima en p̂ = 7,98 %, la tasa observada", "ℓ(7,98 %) = −16 702 vs. ℓ(4 %) = −17 672 y ℓ(15 %) = −18 060: valores de p alejados hacen los datos mucho menos probables", "Con variables, ℓ depende de un vector β: la superficie tiene tantas dimensiones como coeficientes", "En la logística ℓ(β) es cóncava: tiene un único máximo (si no hay separación)"] });
  L.sFormula(D, { title: "2. El gradiente: hacia dónde subir", formula: "∇ℓ(β) = ∂ℓ/∂β = Σᵢ (yᵢ − pᵢ) xᵢ = Xᵀ(y − p)", tex: "\\nabla\\ell(\\beta) = \\frac{\\partial\\ell}{\\partial\\beta} = \\sum_i (y_i - p_i)\\,x_i = X^\\top(y - p)", fsize: 30,
    where: [["yᵢ − pᵢ", "Residuo de cada cliente: positivo si incumplió y el modelo le daba PD baja"], ["xᵢ", "Pondera el residuo por las variables del cliente"], ["∇ℓ", "Vector de pendientes: indica la dirección en la que ℓ aumenta más rápido"], ["∇ℓ = 0", "Condición de máximo: residuos ortogonales a cada variable"]],
    example: { h: "Consecuencia de ∇ℓ = 0", t: ["Con intercepto: Σ yᵢ = Σ p̂ᵢ", "La PD media predicha = tasa observada en desarrollo", "Por eso la logística está calibrada \"en promedio\" en la muestra de desarrollo", "No necesariamente fuera de tiempo (sesión 4)"] } });
  L.sImage(D, { title: "El gradiente en la superficie de verosimilitud", img: IMG + "f9_gradiente.png",
    points: ["Curvas de nivel de ℓ(β₀, β₁) para el modelo con intercepto y EXT_SOURCE_2", "Cada flecha es el gradiente en ese punto: perpendicular a las curvas de nivel, apunta hacia la cima", "La estrella es el MLE: ahí el gradiente vale cero", "Las curvas son elipses alargadas: el gradiente no apunta directo al máximo, y por eso subir solo con él es lento"] });
  L.sFormula(D, { title: "3. El Hessiano: la curvatura de la superficie", formula: "H(β) = ∂²ℓ/∂β∂βᵀ = −Σᵢ pᵢ(1 − pᵢ) xᵢxᵢᵀ = −XᵀWX", tex: "H(\\beta) = \\frac{\\partial^2\\ell}{\\partial\\beta\\,\\partial\\beta^\\top} = -\\sum_i p_i(1-p_i)\\,x_i x_i^\\top = -X^\\top W X", fsize: 28,
    where: [["W", "diag(pᵢ(1 − pᵢ)): clientes con PD cercana a 0 o 1 aportan poca curvatura"], ["H negativa definida", "ℓ es cóncava: un único máximo"], ["−H = I(β)", "Información de Fisher: cuánta información tienen los datos sobre β"], ["(XᵀWX)⁻¹", "Matriz de covarianzas del estimador: SE = √diag((XᵀWX)⁻¹)"]],
    example: { h: "Curvatura y precisión", t: ["Más datos o más variación en x → más curvatura → SE más chicos", "β de EXT_SOURCE_2 (estandarizada): SE 0,016 con 60 000 clientes", "SE 0,084 con 2 000 clientes (≈ √30 veces mayor)", "El Hessiano estima y, a la vez, mide la incertidumbre"] } });
  L.sImage(D, { title: "El Hessiano en un gráfico", img: IMG + "f10_hessiano.png",
    points: ["Izquierda: perfil de ℓ alrededor del óptimo. La curva estrecha (60 000 clientes) indica un β muy bien determinado; la ancha (2 000), uno incierto", "Derecha: el peso de cada cliente en la curvatura es pᵢ(1 − pᵢ)", "En una cartera de PD baja cada cliente aporta poca información: hacen falta muestras grandes", "Esto conecta con el tamaño de muestra del Módulo 2 y con el número de malos por variable"] });
  L.sFlow(D, { title: "Cómo encajan las piezas", steps: [
    { h: "Objetivo ℓ(β)", t: ["Log-verosimilitud Bernoulli", "Cóncava en β"] },
    { h: "Condición ∇ℓ = 0", t: ["Xᵀ(y − p) = 0", "Sistema no lineal en β: no hay fórmula cerrada"] },
    { h: "Curvatura H", t: ["−XᵀWX", "Dice cuánto cambia el gradiente"] },
    { h: "Paso de Newton", t: ["β ← β − H⁻¹∇ℓ", "Resolver ∇ℓ = 0 por aproximaciones lineales"] },
    { h: "Al converger", t: ["β̂ = MLE", "SE = √diag((XᵀWX)⁻¹)", "Tests de Wald y LR"] },
  ], note: "gradiente y Hessiano se usan dos veces: para llegar al máximo y para medir la incertidumbre del resultado." });
  L.sTable(D, { title: "Derivación del gradiente, paso a paso", colW: [0.8, 6.2, 5.13], rowH: 0.72, fsize: 15,
    header: ["Paso", "Expresión", "Comentario"],
    rows: [["1", "ℓᵢ = yᵢ ln pᵢ + (1 − yᵢ) ln(1 − pᵢ)", "Log-verosimilitud Bernoulli de un cliente"],
      ["2", "ℓᵢ = yᵢ ηᵢ − ln(1 + e^ηᵢ),  ηᵢ = xᵢᵀβ", "Sustituir pᵢ = σ(ηᵢ) y simplificar"],
      ["3", "∂ℓᵢ/∂ηᵢ = yᵢ − σ(ηᵢ) = yᵢ − pᵢ", "Porque d ln(1 + e^η)/dη = σ(η)"],
      ["4", "∂ℓ/∂β = Σ (yᵢ − pᵢ) xᵢ = Xᵀ(y − p)", "Regla de la cadena: ∂ηᵢ/∂β = xᵢ"],
      ["5", "∂²ℓ/∂β∂βᵀ = −Σ pᵢ(1 − pᵢ) xᵢxᵢᵀ = −XᵀWX", "Porque σ'(η) = σ(η)(1 − σ(η))"]],
    note: "La simplicidad de este gradiente es la razón por la que la logística es el modelo lineal generalizado 'canónico' para datos binarios." });
  L.sTimeline(D, { title: "Historia del método de Newton-Raphson", events: [
    { y: "≈ 1800 a.C.", h: "Babilonia; Herón (s. I)", t: "Raíz cuadrada con x ← (x + a/x)/2: es Newton aplicado a x² − a = 0, sin saberlo." },
    { y: "1669", h: "Isaac Newton", t: "En De analysi (publicado en 1711) resuelve y³ − 2y − 5 = 0 con correcciones sucesivas sobre el polinomio." },
    { y: "1690", h: "Joseph Raphson", t: "Analysis aequationum universalis: versión iterativa más simple, que corrige siempre la x original." },
    { y: "1740", h: "Thomas Simpson", t: "La formula con derivadas (fluxiones), la extiende a sistemas de ecuaciones y a maximizar funciones (∇f = 0)." },
    { y: "1818-1829", h: "Fourier y Cauchy", t: "Condiciones de convergencia; muestran que el error se eleva al cuadrado en cada paso." },
    { y: "1925-1972", h: "Fisher; Nelder y Wedderburn", t: "Método de scoring (1925) y los GLM con IRLS (1972): Newton pasa a ser el estimador estándar de la logística." },
    { y: "1970-hoy", h: "Cuasi-Newton y boosting", t: "BFGS (1970), L-BFGS (1989) para millones de variables; XGBoost usa la expansión de 2.º orden (Módulo 4)." },
  ], note: "Newton y Raphson buscaban raíces de polinomios; la estadística usa la misma idea para encontrar el β donde el gradiente de la verosimilitud vale cero.", notes: "Kantorovich (1948) dio el teorema moderno de convergencia en espacios de Banach. El nombre 'Newton-Raphson' reconoce que Raphson publicó primero la versión iterativa que usamos hoy." });
  L.sImage(D, { title: "La geometría de Newton-Raphson", img: IMG + "f11_newton_1d.png",
    points: ["Raíz: en xₜ se traza la tangente y se salta a donde corta el eje: xₜ₊₁ = xₜ − f(xₜ)/f'(xₜ)", "√2 desde x₀ = 3: 1,8333 → 1,4621 → 1,41500 → 1,4142138 → 1,41421356237: los dígitos correctos se duplican", "Máximo: se aproxima ℓ con una parábola (Taylor de 2.º orden) y se salta a su cima: β ← β − ℓ'(β)/ℓ''(β)", "Con solo intercepto: 0 → −1,68 → −2,26 → −2,43 ≈ log-odds de la cartera (−2,445)"] });
  L.sTable(D, { title: "Newton-Raphson en la cartera: iteración a iteración", colW: [1.2, 2.6, 2.4, 2.2, 2.6], rowH: 0.48, fsize: 14, w: 11.0,
    header: ["Iteración", "log-verosimilitud", "‖∇ℓ‖", "Máximo paso", "β EXT2 (décimas)"],
    rows: [["0", "−41 588,83", "1,2 · 10⁶", "0,745", "−0,1220"], ["1", "−17 518,05", "2,3 · 10⁵", "0,521", "−0,2704"], ["2", "−15 276,20", "5,8 · 10⁴", "0,595", "−0,3818"], ["3", "−14 950,92", "1,1 · 10⁴", "0,168", "−0,4120"],
      ["4", "−14 935,996", "595", "9,7 · 10⁻³", "−0,41368"], ["5", "−14 935,95055", "1,96", "3,1 · 10⁻⁵", "−0,4136873"], [B("6"), "−14 935,950550", "2,1 · 10⁻⁵", "3,3 · 10⁻¹⁰", B("−0,4136873221")], ["7", "−14 935,950550", "6,7 · 10⁻¹²", "4,3 · 10⁻¹⁶", "−0,4136873221"]],
    note: "Modelo con intercepto, EXT_SOURCE_2 (décimas), edad y RCI; 60 000 clientes. La norma del gradiente pasa de 595 a 1,96 a 0,00002: convergencia cuadrática. Fuente: notebook M03_S01, sección 3." });
  L.sFlow(D, { title: "Newton-Raphson como mínimos cuadrados iterados (IRLS)", steps: [
    { h: "Inicio", t: ["β⁽⁰⁾ = 0 (todos con PD 50 %)"] },
    { h: "PD y pesos", t: ["p = σ(Xβ)", "W = diag(p(1 − p))"] },
    { h: "Paso de Newton", t: ["β ← β + (XᵀWX)⁻¹Xᵀ(y − p)"] },
    { h: "Equivalente IRLS", t: ["Respuesta de trabajo z = Xβ + W⁻¹(y − p)", "Regresión ponderada de z sobre X"] },
    { h: "Parar", t: ["Cuando el paso es menor a 10⁻¹⁰", "SE = √diag((XᵀWX)⁻¹)"] },
  ], note: "nuestra implementación de 15 líneas reproduce a statsmodels hasta el sexto decimal, en coeficientes y en errores estándar." });
  L.sImage(D, { title: "Newton vs. gradiente sobre la superficie de verosimilitud", img: IMG + "f13_trayectorias.png",
    points: ["Ambos parten de β = (0, 0) en el modelo con intercepto y EXT_SOURCE_2", "Newton usa la curvatura: corrige la dirección y llega al máximo en 6 pasos (exacto a máquina)", "El gradiente sube en la dirección más empinada, se pasa, y luego avanza lento por el valle alargado: tras 300 pasos aún le faltan 7,8 unidades de ℓ", "El valle alargado viene de la correlación entre intercepto y coeficiente; estandarizar ayuda al gradiente, no a Newton"] });
  L.sChart(D, { title: "Convergencia: Newton en 6 iteraciones, gradiente en cientos", chart: { type: "line", labels: J.m3s1_gd.labels,
      series: [{ name: "Descenso de gradiente (variables estandarizadas)", values: J.m3s1_gd.gap }, { name: "Newton-Raphson", values: J.m3s1_gd.labels.map(l => { const i = parseInt(l) - 1; return i < J.m3s1_nr.gap.length ? J.m3s1_nr.gap[i] : null; }) }],
      opts: { showLegend: true, lineSize: 3, lineDataSymbol: "circle", lineDataSymbolSize: 6, chartColors: [L.HEX.crimson, L.HEX.navy], valAxisLogScaleBase: 10, valAxisMinVal: 1e-6, catAxisTitle: "Iteración", showCatAxisTitle: true, valAxisTitle: "ℓ(β̂) − ℓ(βₜ)  (escala log)", showValAxisTitle: true, displayBlanksAs: "gap" } },
    points: ["Newton usa la curvatura (Hessiano): convergencia cuadrática, los dígitos correctos se duplican por iteración", "El gradiente es más barato por paso, pero lento y sensible a la escala", "Con millones de filas y miles de variables se usan variantes estocásticas o cuasi-Newton (L-BFGS)"],
    source: "Notebook M03_S01, sección 4." });
  L.sCards(D, { title: "Newton-Raphson hoy: dónde aparece", cols: 3, cards: [
    { h: "Estadística", t: ["Logística, Poisson y demás GLM (IRLS)", "Modelos de supervivencia de Cox", "statsmodels Logit usa method=\"newton\" por defecto"] },
    { h: "Machine learning", t: ["XGBoost y LightGBM: gradiente y Hessiano en cada árbol (Módulo 4)", "L-BFGS, el solver por defecto de scikit-learn", "Newton-CG y Newton-Cholesky en scikit-learn"] },
    { h: "Finanzas y riesgo", t: ["TIR y TCEA de un crédito", "Rendimiento de un bono y volatilidad implícita", "Calibrar el intercepto para que la PD media iguale una tendencia central (sesión 4)"] },
  ] });

  // ------------------------------------------------------------------ 4. librerías
  L.sSection(D, { num: 4, title: "statsmodels vs. scikit-learn", sub: "Dos librerías, dos objetivos" });
  L.sCompare(D, { title: "Cuidado: scikit-learn regulariza por defecto", left: { h: "statsmodels Logit", icon: "S", items: ["Máxima verosimilitud pura", "Errores estándar, p-valores, IC, LLR", "Para inferencia y documentación del modelo"] },
    right: { h: "scikit-learn LogisticRegression", icon: "K", items: ["Penalización L2 con C = 1 por defecto", "Sin errores estándar", "Para predicción y pipelines; desde la versión 1.8 la penalización se controla con C y l1_ratio"] },
    verdict: "con muchos datos la diferencia es mínima; con pocos datos o variables en escalas grandes puede cambiar coeficientes y conclusiones." });
  L.sTable(D, { title: "Las diferencias en detalle", colW: [2.5, 4.7, 4.93], rowH: 0.5, fsize: 12.5,
    header: ["Aspecto", "statsmodels (Logit / smf.logit)", "scikit-learn (LogisticRegression)"],
    rows: [["Objetivo", "Máxima verosimilitud pura", "Log-loss + penalización (L2 con C = 1 por defecto)"], ["Intercepto", "Hay que agregarlo: sm.add_constant(X) o fórmula \"y ~ x\"", "fit_intercept=True; no se penaliza (salvo con liblinear)"],
      ["Optimizador", "Newton por defecto; también bfgs, lbfgs, ncg", "lbfgs por defecto; newton-cg, newton-cholesky, liblinear, sag, saga"], ["Salida", "summary(): coeficientes, SE, z, p-valor, IC, pseudo-R², LLR", "coef_ e intercept_; sin errores estándar"],
      ["Inferencia", "Tests de Wald y LR, efectos marginales (get_margeff)", "No incluida"], ["Predicción", "predict() devuelve la probabilidad", "predict_proba()[:, 1]; predict() devuelve la clase con umbral 0,5"],
      ["Desbalance y pesos", "Pesos vía GLM (freq_weights, var_weights)", "class_weight y sample_weight"], ["Separación", "Advierte o falla: el MLE no existe", "La penalización mantiene β finitos"],
      ["Ecosistema", "Econometría, reportes regulatorios, documentación", "Pipelines, validación cruzada, GridSearchCV, producción"]] });
  L.sImage(D, { title: "¿Cuánto difieren? Depende del tamaño de muestra", img: IMG + "f14_sklearn_vs_sm.png",
    points: ["Con 60 000 clientes: β de EXT2 −0,41369 (statsmodels) vs. −0,41366 (sklearn por defecto): diferencia despreciable", "Con 100 clientes, sklearn por defecto encoge el coeficiente un 5,8 % (mediana de 30 muestras); con 500, un 0,7 %; con 10 000, un 0,03 %", "La penalización también depende de la escala: una variable en soles (ingreso) se encoge más que una en décimas", "Para obtener el MLE en sklearn: C muy grande (1e12) o sin penalización"] });
  L.sCode(D, { title: "El mismo modelo en las dos librerías", left: { h: "statsmodels: inferencia", code: "import statsmodels.api as sm\nimport statsmodels.formula.api as smf\n\nX = sm.add_constant(df[[\"EXT2\", \"EDAD\", \"RCI\"]])\nm = sm.Logit(df.TARGET, X).fit()   # Newton\nprint(m.summary())                 # SE, z, p, IC\nm.get_margeff().summary()          # efectos en PD\npd_hat = m.predict(X)\n\n# con fórmula\nm2 = smf.logit(\"TARGET ~ EXT2 + EDAD + RCI\", df).fit()" },
    right: { h: "scikit-learn: predicción", code: "from sklearn.linear_model import LogisticRegression\n\nX = df[[\"EXT2\", \"EDAD\", \"RCI\"]]\nlr = LogisticRegression(max_iter=5000)        # L2, C=1\nmle = LogisticRegression(C=1e12, max_iter=5000)  # ≈ MLE\nmle.fit(X, df.TARGET)\nmle.coef_, mle.intercept_      # sin SE\npd_hat = mle.predict_proba(X)[:, 1]\n\n# no usar predict(): umbral 0,5 → casi todos \"bueno\"" },
    note: "en el laboratorio comparamos las tres versiones (statsmodels, sklearn por defecto y sklearn sin penalización) sobre la cartera completa." });

  // ------------------------------------------------------------------ 5. separación y Firth
  L.sSection(D, { num: 5, title: "Separación perfecta y Firth", sub: "Cuando el MLE no existe" });
  L.sCards(D, { title: "¿Qué es la separación?", cols: 3, cards: [
    { h: "Separación completa", t: ["Existe un corte (o combinación de variables) que separa a todos los buenos de todos los malos", "Ej.: en un segmento, ningún cliente sin historial negativo incumplió"] },
    { h: "Cuasi-completa", t: ["La separación es perfecta salvo en la frontera", "Ej.: una categoría con 0 malos y el resto mezclado: es la forma más común en crédito"] },
    { h: "Superposición", t: ["Buenos y malos se mezclan en todos los valores", "El MLE existe y es único: el caso habitual en carteras grandes"] },
  ], lead: "Si un β más grande siempre mejora el ajuste, la verosimilitud crece sin límite y el MLE se va al infinito (Albert y Anderson, 1984)." });
  L.sStats(D, { title: "Separación: el MLE se va al infinito", stats: [
    { v: "0 / 21", l: "malos sin historial negativo", color: L.HEX.green },
    { v: "7 / 19", l: "malos con historial negativo", color: L.HEX.crimson },
    { v: "β = 25,5", l: "MLE: SE = 98 356 (no converge)", size: 36, color: L.HEX.crimson },
    { v: "β = 3,25", l: "Firth: SE = 1,54, odds ratio 25,8", size: 36, color: L.HEX.green },
  ], points: ["Ocurre con muestras pequeñas, eventos raros o celdas sin malos (segmentos nuevos)", "Firth penaliza con el prior de Jeffreys: ℓ*(β) = ℓ(β) + ½ ln|I(β)|; coeficientes finitos y menos sesgo"],
    notes: "Score modificado de Firth: U* = Xᵀ(y − p + h ⊙ (½ − p)), con h los leverages. En el notebook se implementa en 12 líneas. Alternativas: agrupar categorías (WoE), regularización L2 o priors bayesianos (Módulo 6)." });
  L.sTable(D, { title: "Qué ve Newton-Raphson cuando hay separación", colW: [1.6, 2.4, 2.6, 2.6], rowH: 0.47, fsize: 14, w: 9.2,
    header: ["Iteración", "β (historial negativo)", "Error estándar", "log-verosimilitud"],
    rows: [["0", "0,00", "0,63", "−27,73"], ["1", "1,47", "0,82", "−15,17"], ["2", "2,60", "1,19", "−13,40"], ["3", "3,64", "1,85", "−12,82"], ["5", "5,66", "4,88", "−12,547"], ["10", "10,66", "59", "−12,5044"], ["15", "15,66", "720", "−12,50409"], ["20", "20,66", "8 771", "−12,504090"], [B("25", L.HEX.crimson), B("25,66", L.HEX.crimson), B("106 851", L.HEX.crimson), "−12,504090"]],
    side: ["β sube aproximadamente 1 por iteración, sin detenerse", "El error estándar se multiplica por ~1,65 en cada paso", "La log-verosimilitud se acerca a un techo (−12,504) que nunca alcanza", "Señales de alarma en un reporte: coeficientes > 10, SE gigantes, odds ratios absurdos, advertencias de convergencia"],
    note: "Segmento nuevo del notebook (40 clientes). statsmodels se detiene en β ≈ 25,5 por su criterio de parada: el número es arbitrario." });
  L.sImage(D, { title: "La verosimilitud sin máximo y la solución de Firth", img: IMG + "f15_separacion.png",
    points: ["Izquierda: con separación completa, una curva más empinada (β → ∞) siempre ajusta mejor", "Derecha: en el segmento del caso, ℓ(β) sube sin máximo; la penalización ½ ln|I(β)| se hunde cuando las PD se acercan a 0 o 1", "La suma ℓ*(β) tiene un máximo finito: β = 3,25 (odds ratio 25,8)", "Firth no inventa información: impide que el modelo prometa certeza donde solo hay pocos datos"] });
  L.sFormula(D, { title: "Regresión logística de Firth (1993)", formula: "ℓ*(β) = ℓ(β) + ½ ln|I(β)|     U*(β) = Xᵀ(y − p + h ⊙ (½ − p)) = 0", tex: "\\ell^{*}(\\beta) = \\ell(\\beta) + \\tfrac12\\ln\\lvert I(\\beta)\\rvert \\qquad\\qquad U^{*}(\\beta) = X^\\top\\big(y - p + h\\odot(\\tfrac12 - p)\\big) = 0", fsize: 24,
    where: [["½ ln|I(β)|", "Prior de Jeffreys: penaliza las zonas donde la información de Fisher colapsa (PD → 0 o 1)"], ["hᵢ", "Leverage del cliente i: diagonal de W½X(XᵀWX)⁻¹XᵀW½"], ["U*", "Score modificado: cada cliente aporta como si hubiera hᵢ/2 observaciones extra, mitad buenas y mitad malas"], ["Objetivo original", "Reducir el sesgo O(1/n) del MLE en muestras pequeñas; la finitud con separación es un efecto colateral"]],
    example: { h: "En una tabla 2×2 es sumar ½", t: ["Sumar 0,5 a cada celda: (0,5 / 21,5) y (7,5 / 12,5)", "OR = (7,5/12,5) / (0,5/21,5) = 25,8", "β = ln 25,8 = 3,25: idéntico al algoritmo general", "Intercepto −3,76: PD de 2,3 % para quien no tiene historial negativo, no 0 %"] },
    notes: "Firth, D. (1993), 'Bias reduction of maximum likelihood estimates', Biometrika 80(1). Heinze y Schemper (2002) la popularizaron como solución a la separación." });
  L.sImage(D, { title: "Firth también corrige el sesgo en muestras pequeñas", img: IMG + "f16_sesgo_firth.png",
    points: ["Simulación: β verdadero = 1, PD base ≈ 10 %, 300 muestras por tamaño", "Con n = 50 el MLE sobreestima β en 28 % en promedio; Firth en 6 %", "Con n = 100: +6,6 % vs. −0,4 %; con n = 500 ambos son prácticamente insesgados", "El MLE exagera los efectos en muestras chicas: justo el caso de segmentos nuevos o low default portfolios"] });
  L.sCards(D, { title: "Dónde aparece en riesgo de crédito", cols: 2, cards: [
    { h: "Low default portfolios", t: ["Corporativos grandes, hipotecas de bajo LTV, convenios con el Estado", "Pocos malos: alto riesgo de separación y de sesgo"] },
    { h: "Segmentos y productos nuevos", t: ["Un canal digital recién lanzado o un convenio con pocos meses de historia", "Categorías sin malos todavía"] },
    { h: "Muchas variables para pocos malos", t: ["Regla práctica: al menos 10-20 malos por variable (EPV)", "Variables categóricas con muchos niveles (tramos finos, dummies)"] },
    { h: "Variables casi deterministas", t: ["Reglas de política que ya rechazan a los peores (\"en lista negra\")", "Solo sobreviven los buenos: separación inducida por la política"] },
  ] });
  L.sTable(D, { title: "Alternativas frente a la separación", colW: [2.8, 4.4, 4.93], rowH: 0.6, fsize: 13,
    header: ["Alternativa", "Cómo funciona", "Cuándo usarla"],
    rows: [[B("Firth"), "Penalización de Jeffreys; β finitos y menos sesgo", "Muestras pequeñas, celdas con 0 malos; mantiene la inferencia (IC por verosimilitud perfilada)"], ["Agrupar categorías / WoE", "Unir niveles hasta que todos tengan buenos y malos", "Scorecards: es lo estándar (sesión 3)"],
      ["Regularización L2 (ridge)", "Penaliza β²; β finitos pero sesgados hacia 0", "Predicción con muchas variables; sin necesidad de SE (sesión 2)"], ["Prior bayesiano", "Prior informativo sobre β (p. ej., de una cartera similar)", "Segmentos nuevos con experiencia externa (Módulo 6)"],
      ["Logística exacta", "Distribución condicional exacta de los estadísticos", "Muestras muy pequeñas; computacionalmente costosa"], ["Eliminar la variable", "Sacar el predictor que separa", "Nunca por defecto: suele ser la variable más informativa"]],
    note: "En Python: el paquete firthlogist o la implementación de 12 líneas del notebook; en R, logistf." });

  // ------------------------------------------------------------------ cierre
  D.sec("Laboratorio y cierre");
  L.sLab(D, { notebook: "M03_S01_Logistica_Odds_MLE_y_Newton_Raphson.ipynb", data: ["hc_application_sintetico.csv", "60 000 solicitudes (sin duplicados)"], steps: [
    { h: "Odds y logit empírico", t: "Odds ratios por segmento y diagnóstico de linealidad" },
    { h: "Interpretación", t: "Odds ratios y efectos marginales promedio" },
    { h: "Newton-Raphson desde cero", t: "IRLS, tabla de convergencia, comparación con statsmodels" },
    { h: "Newton vs. gradiente; statsmodels vs. sklearn", t: "Velocidad de convergencia y regularización por defecto" },
    { h: "Separación y Firth", t: "Segmento pequeño con separación; implementación de Firth" },
  ] });
  L.sTakeaways(D, { items: [
    "La logística modela el log-odds como lineal; una recta sobre la probabilidad da PD imposibles. Verifica la linealidad con el logit empírico.",
    "eᵝ es un multiplicador de odds; el efecto en la PD depende del nivel de riesgo: β·p(1 − p).",
    "El MLE se calcula con Newton-Raphson (IRLS): gradiente Xᵀ(y − p), Hessiano −XᵀWX, convergencia cuadrática; el Hessiano también da los errores estándar.",
    "scikit-learn regulariza por defecto; para inferencia, statsmodels.",
    "Con separación o eventos raros el MLE no existe o está sesgado: Firth da estimaciones finitas y menos sesgadas.",
  ], next: "multicolinealidad, regularización, selección de variables y métodos avanzados." });
  await L.save(D, OUT);
})();
