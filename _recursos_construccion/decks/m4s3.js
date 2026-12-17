const L = require("./lib2");
const OUT = process.argv[2];
const IMG = "/home/claude/curso/img/m4s3/";
const B = (t, c) => ({ text: t, options: { bold: true, color: c || L.HEX.navy } });
const R = (t) => ({ text: t, options: { bold: true, color: L.HEX.crimson } });
const G = (t) => ({ text: t, options: { bold: true, color: L.HEX.green } });

(async () => {
  const D = L.newDeck({ title: "M4 S3 - Del AdaBoost al gradient boosting (Friedman, 2001)", footer: "DataBank Academy · Módulo 4 · Sesión 3 · Gradient boosting: Friedman (2001), Annals of Statistics 29(5)" });
  D.sec("Apertura");
  L.sTitle(D, { kicker: "MÓDULO 4 · SESIÓN 3 DE 4", title: "Del AdaBoost al gradient boosting: descenso de gradiente en el espacio de funciones",
    subtitle: "Friedman (2001), \"Greedy Function Approximation: A Gradient Boosting Machine\"", meta: "Programa Ejecutivo en Gestión Integral del Riesgo de Crédito Minorista · DataBank Academy · 2027",
    notes: "Hoy pasamos de promediar árboles (sesión 2) a sumarlos en secuencia. Empezamos con AdaBoost, mostramos que es descenso de gradiente en el espacio de funciones con pérdida exponencial y generalizamos al gradient boosting de Friedman, el algoritmo que está detrás de XGBoost, LightGBM y CatBoost." });
  L.sAgenda(D, { items: [
    { t: "Del bagging al boosting: AdaBoost", d: "Promediar en paralelo vs. corregir en secuencia", min: 20 },
    { t: "Optimización en el espacio de funciones", d: "Del gradiente en parámetros al gradiente en funciones; AdaBoost como caso particular", min: 15 },
    { t: "Funciones de pérdida", d: "Qué son, cómo se optimizan, ejemplos para PD, LGD e ingresos", min: 10 },
    { t: "El gradient boosting en la práctica", d: "Código y resultados frente a la logística y el random forest", min: 20 },
    { t: "L2_TreeBoost", d: "Derivación para PD, implementación desde cero y paso de Newton por hoja", min: 20 },
    { t: "Regularización", d: "Shrinkage, número de iteraciones y submuestreo", min: 10 },
    { t: "Interpretación", d: "Influencia relativa, dependencia parcial, ICE e interacciones", min: 15 },
    { t: "Ejercicios", d: "Notebook M04_S03", min: 10, lab: true },
  ] });

  // ======================= 1. ADABOOST =======================
  L.sSection(D, { num: 1, title: "Del bagging al boosting: AdaBoost", sub: "De promediar en paralelo a corregir en secuencia" });
  L.sTimeline(D, { title: "Breve historia del boosting", events: [
    { y: "1988-90", h: "La pregunta y la prueba", t: "Kearns y Valiant: ¿se pueden combinar aprendices \"débiles\" en uno fuerte? Schapire (1990): sí." },
    { y: "1997", h: "AdaBoost", t: "Freund y Schapire: la primera versión práctica. Premio Gödel 2003." },
    { y: "1996-98", h: "\"El mejor clasificador\"", t: "Breiman llama a AdaBoost con árboles el mejor clasificador listo para usar." },
    { y: "2000", h: "Por qué funciona", t: "Friedman, Hastie y Tibshirani: AdaBoost minimiza la pérdida exponencial por etapas." },
    { y: "2001-02", h: "Gradient boosting", t: "Friedman: cualquier pérdida diferenciable; luego el boosting estocástico." },
    { y: "2016-18", h: "La era industrial", t: "XGBoost (2016), LightGBM (2017), CatBoost (2018): sesiones 4 y Módulo 5." },
  ], note: "el boosting nació en la teoría del aprendizaje (¿un modelo débil puede volverse fuerte?) y se volvió estadística cuando se entendió como optimización de una pérdida." });
  L.sCompare(D, { title: "Dos formas de combinar árboles", left: { h: "Promediar en paralelo (sesión 2)", icon: "∥", items: ["Árboles profundos: bajo sesgo, alta varianza", "Cada árbol se entrena sin mirar a los demás", "El promedio cancela errores: reduce la varianza", "Agregar árboles nunca empeora: el error converge", "Ejemplos: bagging, random forest"] },
    right: { h: "Corregir en secuencia (hoy)", icon: "→", items: ["Árboles pequeños (tocones): alto sesgo, baja varianza", "Cada árbol se entrena sobre lo que los anteriores no resolvieron", "La suma construye la forma: reduce el sesgo", "Demasiados árboles sobreajustan: hay que detenerse", "Ejemplos: AdaBoost, gradient boosting, XGBoost"] },
    verdict: "el boosting no promedia modelos iguales: construye un modelo aditivo por etapas, F(x) = Σₘ αₘ hₘ(x)." });
  L.sFlow(D, { title: "AdaBoost (Freund y Schapire, 1997)", steps: [
    { h: "1. Pesos iguales", t: ["Cada cliente empieza con peso wᵢ = 1/n"] },
    { h: "2. Modelo débil", t: ["Un tocón hₘ(x) ∈ {−1, 1} ajustado con los pesos actuales"] },
    { h: "3. Error ponderado", t: ["εₘ = peso de los mal clasificados", "αₘ = ½ log[(1 − εₘ)/εₘ]: menos error, más voto"] },
    { h: "4. Repesar", t: ["wᵢ ← wᵢ · e^(−αₘ yᵢ hₘ(xᵢ))", "Mal clasificados × e^αₘ; bien clasificados × e^(−αₘ)"] },
    { h: "5. Combinar", t: ["F(x) = Σₘ αₘ hₘ(x)", "Clase = signo de F", "PD ≈ 1/(1 + e^(−2F))"] },
  ], note: "con el factor ½ en αₘ, F(x) estima la mitad del log-odds (Friedman, Hastie y Tibshirani, 2000): por eso se puede convertir en probabilidad." });
  L.sCode(D, { title: "AdaBoost desde cero", left: { h: "El algoritmo completo en 12 líneas", size: 11.5, code: "def adaboost(X, y, M, nu=1.0):          # y en {-1, 1}\n    n = len(y); w = np.full(n, 1 / n)\n    F = np.zeros(n); tocones, alphas = [], []\n    for m in range(M):\n        h = DecisionTreeClassifier(max_depth=1)\n        h.fit(X, y, sample_weight=w)       # modelo débil\n        pred = h.predict(X)\n        eps = w[pred != y].sum() / w.sum()  # error ponderado\n        a = nu * 0.5 * np.log((1 - eps) / eps)\n        w = w * np.exp(-a * y * pred)       # repesar\n        w /= w.sum()\n        F += a * pred; tocones.append(h); alphas.append(a)\n    return tocones, alphas, F" },
    right: { h: "Uso y probabilidad", size: 11.5, code: "tocones, alphas, F = adaboost(X, 2*y - 1, M=200,\n                              nu=0.5)\n\n# predicción para clientes nuevos\nF_new = sum(a * h.predict(X_new)\n            for h, a in zip(tocones, alphas))\n\nclase = np.sign(F_new)              # -1 bueno, 1 malo\npd_ab = 1 / (1 + np.exp(-2 * F_new))  # enlace FHT\n\n# scikit-learn:\nAdaBoostClassifier(\n    DecisionTreeClassifier(max_depth=1),\n    n_estimators=200, learning_rate=0.5)" },
    note: "scikit-learn devuelve en predict_proba un promedio normalizado de votos, no esta PD: la diferencia se verá en la tabla de resultados." });
  L.sImage(D, { title: "Cómo AdaBoost repesa los casos", img: IMG + "c04_0.png", wide: true,
    points: ["Ronda 1: todos pesan igual y el tocón hace el mejor corte vertical posible (ε = 0,30)", "Los mal clasificados crecen; el tocón de la ronda 2 se ve obligado a atenderlos, y así sucesivamente", "Tras 20 rondas el peso se concentra en los casos difíciles, cerca de la frontera de la elipse: el 10 % más pesado acumula 26 % del peso"] });
  L.sImage(D, { title: "Sumar modelos débiles construye la forma", img: IMG + "c06_1.png", wide: true,
    points: ["Un tocón solo corta el plano con una recta: alto sesgo (error 30 %)", "10 tocones ya dibujan un rectángulo (error 4,3 %); con 30 y 300 la frontera se redondea hacia la elipse. Con 300, el error de entrenamiento llega a 0 %: memoriza la muestra", "El random forest llega a una frontera parecida por el camino contrario: promedia árboles profundos para bajar su varianza", "En 20 000 casos nuevos: AdaBoost 96,9 % de exactitud, random forest 96,3 %"] });
  L.sFormula(D, { title: "¿Por qué funciona? La pérdida exponencial", formula: "L(y, F) = e^(−yF(x))          wᵢ⁽ᵐ⁾ ∝ e^(−yᵢ Fₘ₋₁(xᵢ))", tex: "L(y, F) = e^{-y F(x)} \\qquad\\qquad w_i^{(m)} \\propto e^{-y_i F_{m-1}(x_i)}", fsize: 26,
    where: [["yF", "Margen: positivo si el caso está bien clasificado; grande si lo está con holgura"], ["e^(−yF)", "Castiga exponencialmente los márgenes negativos"], ["wᵢ", "El peso de AdaBoost es exactamente |∂L/∂F|: la magnitud del gradiente (sección 2)"], ["F*", "Minimizador poblacional: ½ log[P(y=1|x)/P(y=−1|x)]"]],
    example: { h: "Friedman, Hastie y Tibshirani (2000)", t: ["AdaBoost = modelo aditivo ajustado por etapas", "Cada ronda minimiza la pérdida exponencial dado lo anterior", "Consecuencia: un caso muy mal clasificado (p. ej. una etiqueta errada) puede acaparar el peso"] } });
  L.sImage(D, { title: "El costo de la pérdida exponencial: ruido en la etiqueta", img: IMG + "c08_2.png", wide: true,
    points: ["Volteamos el 10 % de las etiquetas en 2 000 casos: terminan con cerca de un tercio del peso, y los 100 casos más pesados son todos etiquetas erradas", "Exactitud en datos limpios nuevos (5 repeticiones): AdaBoost 98,1 % sin ruido → 95,9 % con ruido; gradient boosting logístico 96,1 %; random forest 97,9 %", "El default es ruidoso: promediar en paralelo es más robusto (Dietterich, 2000); el boosting necesita regularización y validación"] });
  L.sImage(D, { title: "Paralelo vs. secuencia en sesgo y varianza", img: IMG + "c10_3.png", wide: true,
    points: [[B("Secuencia: "), { text: "tocón con sesgo² 61,3 y varianza 4,4; la suma de 200 tocones baja el sesgo a 3,7 a cambio de una varianza de 8,5 (total 12,2 ×10⁻⁴)" }], [B("Paralelo: "), { text: "árbol profundo con sesgo² 1,9 y varianza 92,3; promediar 100 árboles baja la varianza a 41,8 sin tocar el sesgo (total 42,8)" }], "Mismo destino, caminos opuestos: el boosting reduce sesgo y el random forest reduce varianza"] });
  L.sImage(D, { title: "En la cartera: ¿qué pasa al agregar modelos?", img: IMG + "c12_4.png", wide: true,
    points: [[B("Random forest: "), { text: "con unos 20 árboles está cerca de su techo (0,751) y agregar más no lo empeora; su brecha desarrollo − 2025 es grande (≈ 0,10) pero estable" }], [B("AdaBoost: "), { text: "con tocones sube lentamente hasta 0,746, con una brecha muy pequeña: poco sobreajuste, algo de sesgo remanente" }], [B("Gradient boosting: "), { text: "sube corrigiendo, toca su máximo (0,752 con unos 100 árboles) y luego cae mientras su brecha crece sin parar: hay que detenerse (sección 6)" }]] });
  L.sTable(D, { title: "Del árbol al boosting en la cartera (2025)", colW: [5.0, 1.8, 1.7, 1.9, 1.6], rowH: 0.56, fsize: 14, w: 12.0,
    header: ["Modelo (10 variables)", "AUC 2025", "PD media", "Tasa observada", "Log-loss"],
    rows: [["Árbol podado (1 árbol)", "0,718", "7,98 %", "5,86 %", "0,209"], ["Bagging (100 árboles)", "0,747", "8,01 %", "5,86 %", "0,203"], [G("Random forest (300 árboles)"), B("0,751"), "8,01 %", "5,86 %", "0,202"],
      ["AdaBoost de scikit-learn (200 tocones)", "0,746", R("28,71 %"), "5,86 %", R("0,382")], ["AdaBoost propio (200 tocones), p = 1/(1 + e^(−2F))", "0,746", G("7,84 %"), "5,86 %", G("0,203")]],
    note: "Con tocones, AdaBoost discrimina casi como los ensembles de árboles profundos. La PD de scikit-learn (un promedio normalizado de votos) no es una PD; con el enlace de Friedman, Hastie y Tibshirani la escala se corrige: el problema era cómo se traducía F en probabilidad." });
  L.sTable(D, { title: "¿Cuándo promediar y cuándo corregir?", colW: [3.0, 4.6, 4.6], rowH: 0.52, fsize: 13.5,
    header: ["", "Promediar en paralelo (bagging, random forest)", "Corregir en secuencia (boosting)"],
    rows: [["Modelos base", "Árboles profundos (bajo sesgo)", "Árboles pequeños (alto sesgo)"], ["Entrenamiento", "Independiente: se paraleliza", "Secuencial: cada árbol depende del anterior"], ["Reduce", "Varianza", "Sesgo (y algo de varianza con shrinkage)"],
      ["Al agregar modelos", "Converge: no sobreajusta", "Mejora y luego sobreajusta"], ["Validación", "OOB gratis", "Requiere validación o early stopping"], ["Hiperparámetros", "Pocos, robustos de fábrica", "Varios y sensibles: ν, M, J, submuestreo"],
      ["Ruido en la etiqueta", "Robusto", "Más sensible (persigue los casos difíciles)"], ["Techo en datos tabulares", "Alto", "Generalmente el más alto, bien ajustado"]],
    note: "Regla práctica: el random forest es un excelente modelo de referencia sin ajuste; el boosting es el que gana competencias cuando se regulariza y se valida bien." });

  // ======================= 2. ESPACIO DE FUNCIONES =======================
  L.sSection(D, { num: 2, title: "Optimización en el espacio de funciones", sub: "El hilo que une AdaBoost con el gradient boosting" });
  L.sCards(D, { title: "La idea en tres pasos", cols: 3, cards: [
    { h: "1. El objetivo", t: ["Buscamos F*(x) = argmin E[L(y, F(x))]", "En PD: F es el log-odds y L la log-verosimilitud binomial (Módulo 3)"] },
    { h: "2. El cambio de mirada", t: ["La logística optimiza 2 o 20 parámetros β", "Friedman optimiza la función misma: F(x₁), …, F(xₙ) es un vector de n \"parámetros\""] },
    { h: "3. La consecuencia", t: ["El descenso de gradiente se aplica a ese vector", "Cada paso es una función (un árbol)", "La solución es la suma de los pasos: un modelo aditivo de árboles"] },
  ] });
  L.sImage(D, { title: "Recordatorio: descenso en el espacio de parámetros", img: IMG + "c17_5.png",
    points: ["Logística con EXT2: la log-loss es una superficie en (β₀, β₁)", "Gradiente: Pₘ = Pₘ₋₁ − ρ gₘ; 40 pasos de tamaño fijo", "Newton-Raphson (Módulo 3) usa además la curvatura: 6 pasos", "Ambos llegan a β = (−2,616; −0,802)", "La solución es la suma de los pasos: P* = P₀ + Σₘ (−ρₘ gₘ)"] });
  L.sCompare(D, { title: "De parámetros a funciones (Friedman, secciones 2-3)", left: { h: "Espacio de parámetros", icon: "P", items: ["Buscamos P* = argmin Φ(P)", "Gradiente gₘ = ∂Φ/∂P en Pₘ₋₁", "Paso: Pₘ = Pₘ₋₁ − ρₘ gₘ", "Solución: P* = Σₘ pasos", "Forma de F fijada de antemano (lineal en log-odds)"] },
    right: { h: "Espacio de funciones", icon: "F", items: ["Buscamos F* = argmin E[L(y, F(x))]", "Gradiente en cada punto: ∂L(yᵢ, F(xᵢ))/∂F(xᵢ)", "Pseudo-residuos ỹᵢ = −gradiente; en PD: ỹᵢ = yᵢ − pᵢ", "Un árbol aproxima −g por mínimos cuadrados para generalizar a cualquier x", "Solución: F(x) = F₀ + Σₘ ρₘ hₘ(x); la forma la descubren los datos"] },
    verdict: "cada árbol es un paso de descenso de gradiente; el modelo final es la suma de los pasos." });
  L.sFormula(D, { title: "El gradiente en el espacio de funciones", formula: "ỹᵢₘ = −[ ∂L(yᵢ, F(xᵢ)) / ∂F(xᵢ) ] evaluado en F = Fₘ₋₁", tex: "\\tilde y_{im} = -\\left[\\frac{\\partial L(y_i, F(x_i))}{\\partial F(x_i)}\\right]_{F = F_{m-1}}", fsize: 24,
    where: [["Problema 1", "El gradiente solo existe en los n puntos de entrenamiento"], ["Problema 2", "Avanzar libremente en esos n puntos = memorizar la muestra"], ["Solución", "Ajustar un árbol h(x; a) a los ỹᵢ (ec. 11): la \"proyección\" del gradiente sobre funciones simples"], ["Paso", "ρₘ = argmin Σ L(yᵢ, Fₘ₋₁ + ρ h(xᵢ)) con la pérdida original (ec. 12)"], ["En PD", "L = log(1 + e^F) − yF  ⇒  ỹ = y − p: observado menos PD predicha"]],
    example: { h: "Intuición", t: ["El pseudo-residuo dice dónde y cuánto se equivoca el modelo", "El árbol agrupa clientes parecidos y promedia sus residuos", "Clientes parecidos se mueven juntos: eso es lo que generaliza"] } });
  L.sImage(D, { title: "El descenso, paso a paso (simulación con PD conocida)", img: IMG + "c19_6.png", wide: true,
    points: ["Arriba: residuo medio por tramo (gris) y el árbol de 4 hojas que lo resume (dorado). Abajo: la PD antes (gris) y después del paso (rojo)", "Iteración 1: el modelo es una constante y los residuos señalan el pico y el escalón. Iteración 5: la curva ya sigue el pico. Iteración 50: los residuos son casi ruido, pero el modelo sigue ajustándolo y en x > 0,7 empieza a perseguirlo"], psize: 14 });
  L.sImage(D, { title: "El gradiente solo existe en los datos; el árbol lo generaliza", img: IMG + "c21_7.png", wide: true,
    points: ["Izquierda: el −gradiente crudo de 3 000 clientes solo toma dos valores por punto (−p o 1 − p): avanzar en él sería memorizar quién cayó en default", "Derecha: la pérdida de entrenamiento baja en cada paso; la de una muestra nueva baja, toca su mínimo (0,349 en la iteración 10, cerca del 0,346 de la PD verdadera; 0,359 con 300 árboles) y luego sube lentamente: el sobreajuste que se controla con M"] });
  L.sFlow(D, { title: "Algoritmo 1: Gradient_Boost", steps: [
    { h: "1. Inicio", t: ["F₀(x) = argmin_ρ Σᵢ L(yᵢ, ρ)", "En PD: el log-odds de la tasa de malos"] },
    { h: "2. Pseudo-residuos", t: ["ỹᵢ = −∂L(yᵢ, F(xᵢ))/∂F(xᵢ) evaluado en Fₘ₋₁", "Dirección de máxima mejora en cada cliente"] },
    { h: "3. Ajustar el árbol", t: ["aₘ = argmin Σᵢ [ỹᵢ − β h(xᵢ; a)]²", "Siempre mínimos cuadrados, sea cual sea L"] },
    { h: "4. Búsqueda lineal", t: ["ρₘ = argmin Σᵢ L(yᵢ, Fₘ₋₁ + ρ h(xᵢ; aₘ))", "TreeBoost: un ρ por hoja (γⱼₘ)"] },
    { h: "5. Actualizar", t: ["Fₘ = Fₘ₋₁ + ν · ρₘ h(x; aₘ)", "Repetir M veces"] },
  ], note: "el árbol solo aporta la dirección (las regiones); el tamaño del paso se optimiza con la pérdida original." });
  L.sTable(D, { title: "El hilo conductor: AdaBoost es descenso de gradiente", colW: [3.4, 4.3, 4.43], rowH: 0.55, fsize: 14, w: 12.13,
    header: ["", "AdaBoost", "Gradient boosting (L2_TreeBoost)"],
    rows: [["Pérdida", "Exponencial e^(−yF)", "Binomial log(1 + e^(−2yF))"], ["Gradiente en cada caso", "−y e^(−yF): el peso wᵢ", "−2y/(1 + e^(2yF)): el pseudo-residuo"], ["Cómo sigue al gradiente", "Repesa los casos", "Ajusta un árbol a los pseudo-residuos"],
      ["Influencia de un caso mal clasificado", R("Crece sin cota"), G("Acotada (|ỹ| ≤ 2)")], ["Probabilidad", "Requiere enlace o calibración", "PD de máxima verosimilitud"]],
    note: "Verificación en el notebook: los pesos del AdaBoost propio y |∂L/∂F| normalizado coinciden en las rondas 1, 5, 20 y 100 hasta el error de redondeo (diferencia máxima 2 × 10⁻¹⁷)." });

  // ======================= 3. PÉRDIDAS =======================
  L.sSection(D, { num: 3, title: "Funciones de pérdida", sub: "Un mismo algoritmo, distintos problemas" });
  L.sCards(D, { title: "¿Qué es una función de pérdida y qué hace en el boosting?", cols: 3, cards: [
    { h: "Mide el costo de equivocarse", t: ["L(y, F): cuánto cuesta predecir F si el valor real es y", "El modelo minimiza el riesgo empírico (1/n) Σ L(yᵢ, F(xᵢ))"] },
    { h: "Define qué se estima", t: ["Cuadrática → la media", "Absoluta → la mediana", "Pinball τ → el cuantil τ", "Binomial → el log-odds de la PD"] },
    { h: "Entra dos veces", t: ["Su gradiente define el pseudo-residuo: la dirección del árbol", "Su minimización en cada hoja define el tamaño del paso γⱼₘ"] },
  ] });
  L.sImage(D, { title: "Pérdidas y sus pseudo-residuos", img: IMG + "c26_8.png", wide: true,
    points: [[B("Regresión: "), { text: "la cuadrática da a un residuo grande una influencia proporcional a su tamaño; la absoluta y Huber la acotan: son robustas a valores extremos." }],
      [B("Clasificación: "), { text: "en función del margen yF, la exponencial explota con márgenes negativos y la binomial crece linealmente; su pseudo-residuo (la influencia de cada caso) está acotado por 2." }]] });
  L.sTable(D, { title: "Cómo se optimiza el paso en cada hoja", colW: [3.6, 1.9, 1.9, 4.6], rowH: 0.56, fsize: 14, w: 12.0,
    lead: "El árbol (por mínimos cuadrados) solo define las regiones; en cada una se resuelve γ = argmin Σ L(yᵢ, Fₘ₋₁(xᵢ) + γ), un problema de una dimensión.",
    header: ["Pérdida · grupo con EXT2 < 0,3", "γ numérico", "γ fórmula", "Fórmula"],
    rows: [["Cuadrática · log(ingreso)", "−0,0031", "−0,0031", "Media de los residuos (exacta)"], ["Absoluta · log(ingreso)", "−0,0046", "−0,0046", "Mediana de los residuos (exacta)"], ["Huber (δ = 0,5) · log(ingreso)", "−0,0036", "—", "M-estimador: sin forma cerrada"],
      [B("Binomial · default (log-odds)"), "+1,414", R("+2,451"), "Un paso de Newton: Σ(y − p) / Σ p(1 − p)"]],
    note: "El grupo tiene 28,1 % de malos frente a 8,7 % global. El paso de Newton se pasa (2,45 frente a 1,41) porque la curvatura se evalúa en la PD inicial: por eso L2_TreeBoost avanza con un ν pequeño." });
  L.sTable(D, { title: "Ejemplo: la pérdida importa con datos contaminados", colW: [4.6, 1.6, 1.6, 1.8, 2.4], rowH: 0.55, fsize: 14, w: 12.0,
    lead: "Objetivo log(ingreso); 5 % del entrenamiento multiplicado por 20 (error de digitación); evaluación en 10 000 clientes limpios de 2025.",
    header: ["Pérdida · datos de entrenamiento", "MAE", "RMSE", "Sesgo medio", "Ingreso predicho / real"],
    rows: [["Cuadrática · limpios (referencia)", "0,304", "0,382", "+0,006", "0,93"], [R("Cuadrática · 5 % contaminado"), R("0,338"), R("0,423"), R("+0,163"), R("1,10")], [G("Absoluta · 5 % contaminado"), "0,306", "0,384", "+0,030", "0,95"], [G("Huber · 5 % contaminado"), "0,308", "0,387", "+0,049", "0,98"]],
    note: "Con la cuadrática, 5 % de errores arrastra toda la predicción hacia arriba; la absoluta y Huber casi no se enteran. Aplicación: LGD y recuperaciones con atípicos, ingresos declarados, EAD." });
  L.sImage(D, { title: "Otra pérdida, otro objetivo: cuantiles", img: IMG + "c30_9.png", wide: true,
    points: ["La pérdida pinball con τ = 0,1 y τ = 0,9 estima el intervalo 10 %-90 % del ingreso de cada cliente", "Cobertura real en 2025: 79,9 % (objetivo 80 %)", "Usos: estrés de capacidad de pago (ingreso del percentil 10), LGD por escenarios, límites de exposición. Mismo algoritmo, solo cambia la pérdida"] });
  L.sTable(D, { title: "Resumen: la pérdida define el algoritmo", colW: [2.2, 3.0, 2.4, 2.4, 2.13], rowH: 0.54, fsize: 13,
    header: ["Algoritmo", "Pérdida L(y, F)", "Pseudo-residuo ỹ", "Valor de la hoja", "Uso en riesgo"],
    rows: [["LS_Boost", "½ (y − F)²", "y − F", "Media", "EAD, ingreso"], ["LAD_TreeBoost", "|y − F|", "sign(y − F)", "Mediana", "Recuperaciones"], ["M_TreeBoost", "Huber", "Residuo truncado en δ", "M-estimador", "Datos con errores"],
      ["Cuantil", "Pinball τ", "τ o τ − 1", "Cuantil τ", "Intervalos, estrés"], ["AdaBoost", "e^(−yF)", "y e^(−yF)", "½ log-odds ponderado", "Clasificación"], [R("L2_TreeBoost"), "log(1 + e^(−2yF))", "2y / (1 + e^(2yF))", "Un paso de Newton", B("PD")]],
    note: "XGBoost generaliza esta tabla: acepta cualquier pérdida con gradiente y hessiano, incluidas las de supervivencia y ranking (sesión 4)." });

  // ======================= 4. GB EN LA PRÁCTICA =======================
  L.sSection(D, { num: 4, title: "El gradient boosting en la práctica", sub: "Qué es, cómo se usa y cómo se compara" });
  L.sFormula(D, { title: "¿Qué es un modelo de gradient boosting para PD?", formula: "F_M(x) = F₀ + ν Σₘ hₘ(x)          PD(x) = 1 / (1 + e^(−F_M(x)))", tex: "F_M(x) = F_0 + \\nu\\sum_m h_m(x) \\qquad\\qquad \\text{PD}(x) = \\frac{1}{1 + e^{-F_M(x)}}", fsize: 24,
    where: [["F₀", "Log-odds de la tasa de malos: el \"intercepto\""], ["hₘ(x)", "Árbol pequeño (p. ej. 8 hojas) ajustado a los residuos y − p que dejaron los anteriores"], ["ν", "Tasa de aprendizaje: cuánto se avanza en cada paso"], ["M", "Número de árboles: cuántos pasos se dan"]],
    example: { h: "Frente a la logística", t: ["Ambos viven en la escala log-odds", "Logística: cada término es βⱼxⱼ, lineal y aditivo", "Boosting: cada término es un árbol que captura no linealidades e interacciones", "Con J = 2 (tocones) el boosting es un modelo aditivo, como un scorecard"] } });
  L.sCode(D, { title: "Mismo código, tres modelos", left: { h: "Logística y random forest", size: 11.5, code: "from sklearn.linear_model import LogisticRegression\nfrom sklearn.ensemble import RandomForestClassifier\n\nlr = make_pipeline(StandardScaler(),\n                   LogisticRegression(max_iter=2000))\n\nrf = RandomForestClassifier(\n    n_estimators=300,      # árboles en paralelo\n    max_features=3,        # sorteo de variables\n    min_samples_leaf=50,   # árboles profundos\n    n_jobs=-1)\n\nfor m in (lr, rf):\n    m.fit(X, y)\n    pd_2025 = m.predict_proba(X_oot)[:, 1]" },
    right: { h: "Gradient boosting", size: 11.5, code: "from sklearn.ensemble import GradientBoostingClassifier\n\ngb = GradientBoostingClassifier(\n    n_estimators=150,      # M: árboles en secuencia\n    learning_rate=0.1,     # ν: tamaño del paso\n    max_leaf_nodes=8,      # J: árboles pequeños\n    max_depth=None,\n    subsample=1.0)         # < 1: boosting estocástico\ngb.fit(X, y)\npd_2025 = gb.predict_proba(X_oot)[:, 1]\n\n# F_m(x) árbol a árbol:\nfor F_m in gb.staged_decision_function(X_oot): ..." },
    note: "la interfaz es idéntica; lo que cambia es qué hiperparámetros importan. En la logística casi ninguno; en el random forest pocos; en el boosting, ν, M y J deciden el resultado." });
  L.sTable(D, { title: "Resultados en 2025: mismas 10 variables, misma partición", colW: [3.2, 1.25, 1.05, 1.05, 1.15, 1.25, 1.25, 1.3, 1.63], rowH: 0.62, fsize: 13,
    header: ["Modelo", "AUC", "Gini", "KS", "Brier", "Log-loss", "PD media", "Segundos", "Parámetros / hojas"],
    rows: [["Regresión logística", "0,731", "0,461", "0,348", "0,0542", "0,210", "8,18 %", "0,0", "11"], [G("Random forest"), B("0,751"), "0,501", B("0,381"), B("0,0521"), B("0,202"), "8,01 %", "12,9", R("117 815")], [G("Gradient boosting"), B("0,752"), B("0,503"), "0,377", "0,0525", B("0,202"), "7,98 %", "21,7", G("1 200")]],
    note: "Tasa observada 2025: 5,86 %. Con hiperparámetros por defecto, el boosting empata con el random forest con 1 % de sus hojas; ambos superan a la logística con variables crudas (el scorecard final del Módulo 3 llega a 0,772 con su propia selección de variables). En la sesión 4, con las mismas 31 variables para todos, la comparación es directa: scorecard WoE 0,778, XGBoost 0,801." });
  L.sImage(D, { title: "¿Qué forma aprende cada modelo? (PD verdadera conocida)", img: IMG + "c35_10.png", wide: true,
    points: ["Logística: no puede ver el pico ni el escalón (sesgo² 74,5; varianza 0,7). Random forest: sesgo² 1,4; varianza 40,6. Gradient boosting: sesgo² 2,4; varianza 34,0, más suave en el centro pero inestable en los bordes, donde hay pocos datos (×10⁻⁴)"] });
  L.sImage(D, { title: "Superficie de PD con dos variables: EXT2 y edad", img: IMG + "c36_11.png", wide: true,
    points: ["Con dos variables, la logística gana: AUC 0,731 frente a 0,727 del boosting y 0,716 del random forest. La relación EXT2-edad-riesgo es casi monótona y aditiva, y la flexibilidad de los árboles solo agrega ruido: granulado en el random forest y franjas espurias en el boosting, aun con la grilla limitada a la zona con datos y hojas de 200 clientes o más", [B("Lección: "), { text: "la flexibilidad no es gratis. El boosting gana cuando hay forma o interacciones que la logística no puede ver; si no las hay, un modelo simple es igual o mejor" }]] });
  L.sImage(D, { title: "Anatomía de una predicción", img: IMG + "c38_12.png", wide: true,
    points: ["Toda PD parte de la tasa de malos del desarrollo (F₀ = −2,35, PD 8,7 %) y cada árbol suma o resta un poco de log-odds", "Cliente del percentil 99: los primeros 20 árboles suben su PD a ~40 %; los siguientes solo la afinan (PD final 43,6 %). Los aportes decrecen porque los residuos que quedan son cada vez más pequeños", "Esta descomposición árbol a árbol es la base de las explicaciones por cliente (SHAP para árboles, Módulo 7)"] });
  L.sImage(D, { title: "Calibración y distribución de la PD", img: IMG + "c39_13.png", wide: true,
    points: ["Los tres modelos ordenan bien y sobreestiman la PD de 2025 (año más benigno), sobre todo en el decil de mayor riesgo: el boosting predice 28 % donde se observa 20 %. Se corrige con recalibración (Módulo 3)", "La logística concentra más la distribución; los ensembles separan más los extremos (más clientes con PD muy baja y muy alta), que es de donde sale su mayor KS"] });
  L.sTable(D, { title: "Lo que el negocio necesita ver: el swap set", colW: [2.6, 2.6, 2.0, 2.2], rowH: 0.58, fsize: 15, w: 9.4,
    lead: "Misma tasa de aprobación (80 % de menor PD en 2025); ¿qué clientes cambian de decisión?",
    header: ["Logística", "Gradient boosting", "Clientes", "Tasa de malos"],
    rows: [["Aprueba", "Aprueba", "11 311", "3,26 %"], ["Aprueba", R("Rechaza"), "615", R("11,71 %")], [R("Rechaza"), G("Aprueba"), "615", G("5,85 %")], ["Rechaza", "Rechaza", "2 367", "16,73 %"]],
    side: ["615 clientes que la logística aprobaría y el boosting rechaza tienen 11,7 % de malos", "Entran a cambio 615 con 5,9 %: la mitad", "Tasa de malos de los aprobados: 3,70 % → 3,40 % (−8,2 %)", "Spearman entre PD: 0,89 logística vs. boosting; 0,95 random forest vs. boosting", "Así se comunica el valor de un modelo nuevo: no \"sube el AUC\", sino \"a igual volumen, cambia esta población por esta otra\""] });
  L.sTable(D, { title: "Los hiperparámetros del gradient boosting", colW: [2.6, 2.9, 3.0, 3.63], rowH: 0.62, fsize: 13.5,
    header: ["Hiperparámetro", "scikit-learn", "Controla", "Efecto típico"],
    rows: [["Número de árboles M", "n_estimators", "Cuántos pasos se dan", "Pocos: sesgo; demasiados: sobreajuste"], ["Tasa de aprendizaje ν", "learning_rate", "Tamaño de cada paso", "Menor ν: más árboles y mejor generalización"], ["Tamaño del árbol J", "max_leaf_nodes / max_depth", "Orden de las interacciones", "J = 2: aditivo; J grande: interacciones altas"],
      ["Submuestreo", "subsample", "Fracción de casos por árbol", "< 1: menos varianza y menos tiempo"], ["Tamaño mínimo de hoja", "min_samples_leaf", "Estabilidad de cada γ", "Evita hojas con pocos malos"], ["Variables por partición", "max_features", "Aleatoriedad tipo random forest", "Decorrelaciona los árboles"]],
    note: "ν y M se eligen juntos (sección 6); en la sesión 4, XGBoost agrega regularización explícita (λ, α, γ) y early stopping." });
  L.sCompare(D, { title: "¿Logística, random forest o gradient boosting?", left: { h: "Logística / scorecard", icon: "β", items: ["Relación casi monótona y aditiva (como EXT2 × edad)", "Se requiere una tabla de puntos auditable", "Pocos datos o mucha supervisión regulatoria", "Base de comparación obligatoria"] },
    right: { h: "Ensembles de árboles", icon: "Á", items: ["Random forest: buen modelo sin ajuste, robusto al ruido, OOB gratis", "Gradient boosting: el techo más alto cuando se regulariza y valida bien", "Ambos: no linealidades, interacciones y faltantes sin transformar variables", "Ambos requieren herramientas de explicabilidad (sección 7, Módulo 7)"] },
    verdict: "en riesgo de crédito, el boosting suele ser el modelo retador y la logística el campeón regulatorio; el swap set y la interpretación deciden si el retador entra en producción." });

  // ======================= 5. L2_TREEBOOST =======================
  L.sSection(D, { num: 5, title: "L2_TreeBoost", sub: "Gradient boosting para probabilidad de default (algoritmo 5)" });
  L.sCards(D, { title: "¿Qué es L2_TreeBoost y por qué importa?", cols: 3, cards: [
    { h: "L2: la pérdida binomial", t: ["La log-verosimilitud del Módulo 3, escrita con y ∈ {−1, 1}", "Su minimizador es ½ log-odds: la misma escala que AdaBoost"] },
    { h: "TreeBoost: un paso por hoja", t: ["El algoritmo 1 usa un solo ρ para todo el árbol", "TreeBoost optimiza un γ por región: J pasos por iteración"] },
    { h: "Newton en cada hoja", t: ["Sin forma cerrada para la binomial: Friedman usa un paso de Newton-Raphson", "Gradiente / curvatura, igual que IRLS en la logística"] },
  ], notes: "Es el algoritmo que implementa GradientBoostingClassifier y el antecedente directo de XGBoost, que generaliza la idea de usar gradiente y curvatura en cada hoja." });
  L.sFormula(D, { title: "Derivación para clasificación binaria", formula: "F*(x) = ½ log[ P(y=1|x) / P(y=−1|x) ]          γⱼₘ = Σ ỹᵢ / Σ |ỹᵢ| (2 − |ỹᵢ|)", tex: "F^{*}(x) = \\frac12\\log\\frac{P(y=1\\mid x)}{P(y=-1\\mid x)} \\qquad\\qquad \\gamma_{jm} = \\frac{\\sum_{x_i\\in R_{jm}} \\tilde y_i}{\\sum_{x_i\\in R_{jm}} \\lvert\\tilde y_i\\rvert\\,(2 - \\lvert\\tilde y_i\\rvert)}", fsize: 22,
    where: [["Pérdida", "Deviance binomial L = log(1 + e^(−2yF)) con y ∈ {−1, 1}"], ["F₀", "½ log[(1 + ȳ)/(1 − ȳ)]: la mitad del log-odds"], ["ỹᵢ", "2yᵢ / (1 + exp(2yᵢFₘ₋₁(xᵢ)))"], ["γⱼₘ", "Paso de Newton en cada hoja (ec. 23): gradiente / curvatura, con |ỹ|(2 − |ỹ|) = 4p(1 − p)"], ["PD", "p(x) = 1 / (1 + e^(−2F(x)))"]],
    example: { h: "En el caso (iteración 1)", t: ["F₀ = −1,1763 = ½ · log-odds de 8,69 %", "ỹ de los buenos = −0,174; de los malos = +1,826", "150 árboles de 8 hojas desde cero: 24 s", "AUC 2025: propio 0,7515 = scikit-learn 0,7515"] },
    notes: "scikit-learn parametriza con y ∈ {0,1} y F igual al log-odds completo; las diferencias de escala se compensan exactamente." });
  L.sCode(D, { title: "L2_TreeBoost desde cero", left: { h: "Algoritmo 5 (Friedman, 2001)", size: 11, code: "def l2_treeboost(X, y01, M=100, J=8, nu=0.1):\n    yy = 2 * y01 - 1                       # y en {-1, 1}\n    F0 = 0.5 * np.log((1 + yy.mean()) / (1 - yy.mean()))\n    F = np.full(len(yy), F0); arboles = []\n    for m in range(M):\n        ytil = 2 * yy / (1 + np.exp(2 * yy * F))  # ỹ\n        arbol = DecisionTreeRegressor(max_leaf_nodes=J)\n        arbol.fit(X, ytil)                 # regiones por MCO\n        hojas = arbol.apply(X)\n        gam = {h: ytil[hojas == h].sum() /   # Newton por hoja\n                  np.sum(np.abs(ytil[hojas == h])\n                         * (2 - np.abs(ytil[hojas == h])))\n               for h in np.unique(hojas)}\n        F += nu * np.vectorize(gam.get)(hojas)\n        arboles.append((arbol, gam))\n    return F0, arboles" },
    right: { h: "Predicción", size: 11, code: "def predecir(F0, arboles, X_new, nu=0.1):\n    F = np.full(len(X_new), F0)\n    for arbol, gam in arboles:\n        F += nu * np.vectorize(gam.get)(\n            arbol.apply(X_new))\n    return 1 / (1 + np.exp(-2 * F))   # PD\n\n# Verificación:\n# primeras particiones idénticas a scikit-learn\n# EXT2 ≤ 0,3718 → EXT2 ≤ 0,2345 → EXT2 ≤ 0,5915\n# AUC 2025: 0,7515 en ambos" },
    note: "el árbol de regresión solo encuentra las regiones; el valor de cada hoja sale de la pérdida binomial. Es la separación que hace funcionar al boosting con cualquier pérdida." });
  L.sImage(D, { title: "Verificación contra scikit-learn", img: IMG + "c43_14.png",
    points: ["Primeras particiones idénticas y AUC 2025 igual (0,7515)", "Diferencia media de PD: 0,0001; correlación: 0,997. scikit-learn usa y ∈ {0, 1} y el log-odds completo; la escala se compensa exactamente", "Las diferencias individuales vienen de casi-empates en particiones profundas: un desempate distinto cambia un árbol y el cambio se propaga. Es la inestabilidad de los árboles de la sesión 2"] });
  L.sTable(D, { title: "Un paso de Newton por hoja: el primer árbol", colW: [1.0, 1.35, 1.45, 1.35, 1.35, 1.6, 1.6], rowH: 0.46, fsize: 13, w: 9.7,
    header: ["Hoja", "Clientes", "Tasa de malos", "Σ ỹ", "γ (Newton)", "PD tras el paso (ν = 1)", "PD con ν = 0,1"],
    rows: [["4", "24 459", "4,2 %", "−2 191", "−0,282", "5,1 %", "8,3 %"], ["12", "6 897", "7,9 %", "−114", "−0,052", "7,9 %", "8,6 %"], ["13", "6 543", "11,5 %", "+361", "+0,174", "11,9 %", "9,0 %"], ["8", "2 387", "14,6 %", "+283", "+0,374", "16,7 %", "9,3 %"], ["14", "1 295", "19,2 %", "+273", "+0,665", "26,4 %", "9,8 %"], ["7", "1 988", "24,7 %", "+637", "+1,009", "41,7 %", "10,4 %"], [R("9"), "1 070", "38,5 %", "+638", "+1,880", R("80,3 %"), "12,2 %"]],
    side: ["Cerca del promedio, un paso de Newton lleva la PD casi exactamente a la tasa observada", "En hojas extremas se pasa: 38,5 % → 80 %, porque la curvatura se evalúa en la PD inicial (8,7 %)", "Con ν = 0,1 cada hoja avanza un 10 % y los árboles siguientes corrigen"],
    note: "Fuente: notebook M04_S03, sección 5. El γ calculado a mano coincide con el del árbol en todas las hojas (se omite la hoja 10, con 453 clientes)." });
  L.sImage(D, { title: "El paso de Newton, visto hoja por hoja", img: IMG + "c45_15.png", wide: true,
    points: ["Gris: tasa de malos observada en cada hoja. Rojo: PD tras un paso completo. Azul: PD con ν = 0,1", "El paso completo acierta cerca del promedio y exagera en las hojas de mayor riesgo; el shrinkage convierte cada paso en un avance prudente"] });
  L.sImage(D, { title: "¿Cuánto aporta el paso por hoja?", img: IMG + "c47_16.png", wide: true,
    points: ["Mismos árboles, tres formas de dar el paso (ν = 0,1, J = 8): promedio de pseudo-residuos 0,2031; un ρ por árbol 0,2032 (mín. 0,2027); Newton por hoja 0,2022 (mín. 0,2019)", "Con Newton por hoja la log-loss baja mucho más rápido: a los 20 árboles ya está donde las otras llegan con 60 o más. Es la idea que XGBoost lleva al límite con su aproximación de segundo orden (sesión 4)"] });

  // ======================= 6. REGULARIZACIÓN =======================
  L.sSection(D, { num: 6, title: "Regularización", sub: "Shrinkage, iteraciones y submuestreo" });
  L.sFormula(D, { title: "Shrinkage (sección 5) y boosting estocástico (Friedman, 2002)", formula: "Fₘ(x) = Fₘ₋₁(x) + ν · Σⱼ γⱼₘ 1(x ∈ Rⱼₘ),     0 < ν ≤ 1", tex: "F_m(x) = F_{m-1}(x) + \\nu\\cdot\\sum_j \\gamma_{jm}\\,\\mathbf{1}(x \\in R_{jm}), \\qquad 0 < \\nu \\le 1", fsize: 26,
    where: [["ν", "Tasa de aprendizaje: cuánto se avanza en cada paso"], ["M", "Número de árboles: se elige junto con ν"], ["J", "Hojas por árbol: controla el orden de las interacciones (sección 7)"], ["Submuestreo", "Cada árbol con una submuestra sin reposición (≈ 50 %): menos varianza y menos tiempo"]],
    example: { h: "Hallazgo de Friedman", t: ["ν pequeño (≤ 0,1) mejora mucho el error de prueba", "A cambio requiere más iteraciones", "En la práctica: fijar ν y elegir M con early stopping (S4)"] } });
  L.sImage(D, { title: "Shrinkage en la cartera: el patrón que reporta Friedman", img: IMG + "c50_17.png",
    points: ["ν = 1: mínimo 0,2071 en M = 8 y luego sobreajuste rápido", "ν = 0,3: mínimo 0,2039 en M = 15", "ν = 0,1: mínimo 0,2019 en M = 97, curva plana", "ν = 0,1 + submuestreo 50 %: 0,2026 en M = 52, con la mitad del cómputo por árbol", "Con ν pequeño el número exacto de árboles importa menos: el modelo es más robusto"] });

  // ======================= 7. INTERPRETACIÓN =======================
  L.sSection(D, { num: 7, title: "Interpretación", sub: "Abrir la caja (Friedman, sección 8)" });
  L.sTable(D, { title: "Cinco preguntas, cinco herramientas", colW: [3.1, 3.0, 6.03], rowH: 0.66, fsize: 13,
    header: ["Pregunta", "Herramienta", "Definición"],
    rows: [["¿Qué variables usa el modelo?", "Influencia relativa (Friedman, ec. 43-44)", "Mejora de la pérdida en las particiones que usan xⱼ, promediada en los árboles (en el desarrollo)"], ["¿Cuáles importan fuera de muestra?", "Importancia por permutación (Breiman, 2001)", "Caída del AUC en 2025 al desordenar xⱼ"],
      ["¿Qué forma tiene el efecto?", "Dependencia parcial (Friedman, sección 8.2)", "F̄_S(x_S) = (1/n) Σᵢ F(x_S, x_{i,C}): efecto promedio de x_S integrando las demás"], ["¿Es igual para todos los clientes?", "ICE (Goldstein et al., 2015)", "Una curva por cliente; su promedio es la dependencia parcial"],
      ["¿Hay interacciones?", "Estadístico H (Friedman y Popescu, 2008)", "Fracción de la dependencia parcial conjunta que no explica la suma de las individuales"]],
    note: "Un scorecard responde todas con su tabla de puntos; un modelo de 150 árboles necesita estas herramientas. Son la base del Módulo 7 (SHAP, PDP e ICE)." });
  L.sCode(D, { title: "Dependencia parcial e ICE desde cero", left: { h: "Dependencia parcial + ICE", size: 12, code: "def pdp_ice(model, Xs, j, grid):\n    # copia la muestra una vez por valor de la grilla\n    Z = np.repeat(Xs[None], len(grid), 0)\n    Z[:, :, j] = grid[:, None]     # fija x_j = g\n    F = model.decision_function(\n            Z.reshape(-1, Xs.shape[1]))\n    ice = F.reshape(len(grid), len(Xs))\n    return ice.mean(1), ice   # PDP = promedio ICE\n\ngrid = np.linspace(0.15, 0.9, 30)\npdp, ice = pdp_ice(gb, X_muestra, j=1, grid=grid)" },
    right: { h: "Estadístico H de un par (j, k)", size: 12, code: "# f_jk, f_j, f_k: dependencias parciales\n# centradas, evaluadas en los puntos de la muestra\nH2 = np.sum((f_jk - f_j - f_k) ** 2) \\\n     / np.sum(f_jk ** 2)\n\n# H2 = 0: el efecto conjunto es la suma\n#         de los efectos individuales\n# H2 = 1: todo el efecto conjunto es interacción\n\n# scikit-learn:\nfrom sklearn.inspection import (\n    PartialDependenceDisplay)" },
    note: "la dependencia parcial pregunta \"¿qué pasa con la PD promedio si todos tuvieran x_j = g?\"; con variables muy correlacionadas puede evaluar combinaciones que no existen en la cartera." });
  L.sImage(D, { title: "Influencia relativa vs. importancia por permutación", img: IMG + "c53_18.png", wide: true,
    points: ["Ambas ordenan casi igual: EXT2 domina (47 % de la influencia; −0,092 de AUC al permutarla), seguida de EXT3, RCI, EDAD y ANTIG", "La permutación en 2025 agrega lo que la influencia no dice: buró, ingreso, monto y región aportan menos de 0,003 de AUC fuera de tiempo. Candidatas a salir del modelo de producción: menos deriva y más fácil de explicar"] });
  L.sImage(D, { title: "Dependencia parcial e ICE", img: IMG + "c55_19.png", wide: true,
    points: [[B("EXT2 y EXT3: "), { text: "decrecientes y casi lineales en log-odds, con escalones. Un cliente sin EXT3 (20 %) recibe el riesgo de un EXT3 ≈ 0,37 (línea dorada)" }], [B("EDAD y RCI: "), { text: "el riesgo baja con la edad (con escalones poco intuitivos, p. ej. cerca de 58 años) y la RCI es plana hasta ≈ 0,5 y luego creciente: la forma del logit empírico del Módulo 3, sin especificarla" }], [B("ICE: "), { text: "curvas casi paralelas a la dependencia parcial: el efecto es parecido para todos los clientes; si se cruzaran, habría interacciones que el promedio esconde" }]], psize: 14 });
  L.sImage(D, { title: "Interacciones: dependencia parcial conjunta y estadístico H", img: IMG + "c57_20.png",
    points: ["H² con árboles de 8 hojas: EDAD × ANTIG 0,030; RCI × ingreso 0,030; EXT2 × EXT3 0,010; EXT2 × EDAD 0,007; EXT1 × EXT2 0,000", "Con tocones (J = 2) H² = 0 en todos los pares: el modelo es aditivo, como predice la teoría (Friedman, sección 7)", "En log-odds, las curvas por edad son aproximadamente paralelas, pero la brecha entre 22 y 65 años va de 0,55 a 1,16: la edad pesa menos cuando EXT2 es alto (interacción moderada)", "Interacciones pequeñas ⇒ un scorecard bien construido captura casi todo lo que el boosting aprende con estas variables"] });
  L.sCompare(D, { title: "Gradient boosting frente al scorecard", left: { h: "Lo que gana", icon: "+", items: ["Descubre formas funcionales e interacciones", "Cualquier pérdida diferenciable: PD, LGD, cuantiles", "Árboles: sin transformaciones, robusto a extremos y faltantes", "Mejor discriminación cuando hay estructura no aditiva"] },
    right: { h: "Lo que cuesta", icon: "−", items: ["Ya no es una tabla de puntos: necesita PDP, SHAP, reason codes", "Hiperparámetros a gobernar: ν, M, J, submuestreo", "Puede violar la monotonicidad esperada (ver los escalones de las curvas)", "Riesgo de sobreajuste sin validación fuera de tiempo"] },
    verdict: "XGBoost (sesión 4) responde a varias de estas limitaciones: regularización explícita, restricciones monotónicas y escalabilidad." });
  L.sQuestion(D, { q: "Si el estadístico H muestra que el modelo casi no usa interacciones, ¿qué le dirías al comité que debe decidir entre el boosting y el scorecard?",
    hint: "un modelo aditivo bien construido (WoE, logit empírico, Módulo 3) puede capturar casi todo lo que el boosting aprende; la ganancia del retador debe medirse en el swap set y pesarse frente a su costo de gobierno." });

  D.sec("Ejercicios y cierre");
  L.sLab(D, { notebook: "M04_S03_Gradient_Boosting_Friedman.ipynb", data: ["hc_application_sintetico.csv", "Desarrollo 2022-2024, fuera de tiempo 2025", "Simulaciones con PD verdadera conocida"], steps: [
    { h: "AdaBoost", t: "Desde cero; repeso, fronteras, ruido en la etiqueta, sesgo/varianza, curvas por número de modelos" },
    { h: "Espacio de funciones", t: "Descenso en parámetros vs. en funciones; verificación AdaBoost = gradiente" },
    { h: "Funciones de pérdida", t: "Pseudo-residuos, valor óptimo por hoja, datos contaminados, cuantiles" },
    { h: "En la práctica", t: "Logística, random forest y boosting: métricas, superficies, calibración, swap set" },
    { h: "L2_TreeBoost y regularización", t: "Desde cero, paso de Newton, shrinkage y submuestreo" },
    { h: "Interpretación y ejercicios", t: "Influencia, permutación, PDP, ICE, H; seis ejercicios" },
  ] });
  L.sTakeaways(D, { items: [
    "El boosting corrige en secuencia (reduce sesgo); el random forest promedia en paralelo (reduce varianza).",
    "AdaBoost es descenso de gradiente con pérdida exponencial: sus pesos son el gradiente.",
    "Gradient boosting = descenso de gradiente en el espacio de funciones; cada árbol es un paso.",
    "La pérdida define el algoritmo: binomial para PD, Huber o LAD con atípicos, pinball para cuantiles.",
    "L2_TreeBoost: árboles para las regiones, un paso de Newton por hoja, ν pequeño y M validado.",
    "Influencia, permutación, PDP, ICE y H explican qué aprendió el modelo y si vale su complejidad.",
  ], next: "Sesión 4 · XGBoost: derivación, aplicación e innovaciones recientes." });
  await L.save(D, OUT);
})();
