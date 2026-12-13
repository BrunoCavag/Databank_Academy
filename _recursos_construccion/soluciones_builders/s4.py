CELLS = [
("md", """
---
# Soluciones

### Ejercicio 1. Escala 500 puntos ↔ odds 20:1 y PDO = 40
"""),
("code", """
PDO2, S02, ODDS02 = 40, 500, 20
factor2 = PDO2 / np.log(2); offset2 = S02 - factor2 * np.log(ODDS02)
tabla2 = tabla.assign(Puntos_nueva=lambda d: -(beta[d.Variable].values * d.WoE + alpha / k) * factor2 + offset2 / k)
s_oot2 = offset2 + factor2 * (-(alpha + W_oot.values @ beta.values))
print(f"Escala original: factor {factor:.2f}, offset {offset:.2f} | nueva: factor {factor2:.2f}, offset {offset2:.2f}")
print(f"AUC 2025: original {roc_auc_score(y_o, -s_oot):.6f} | nueva {roc_auc_score(y_o, -s_oot2):.6f}")
print(f"Relación exacta entre scores: nuevo = {np.polyfit(s_oot, s_oot2, 1)[1]:.2f} + {np.polyfit(s_oot, s_oot2, 1)[0]:.4f} × original")
r_ = tabla2.groupby("Variable").agg(rango_original=("Puntos", lambda x: x.max() - x.min()), rango_nuevo=("Puntos_nueva", lambda x: x.max() - x.min()))
print(r_.assign(cociente=r_.rango_nuevo / r_.rango_original).round(2).sort_values("rango_original", ascending=False).head(4).to_string())
tabla2[tabla2.Variable == "EXT_SOURCE_2"][["Tramo", "WoE", "Puntos", "Puntos_nueva"]].style.format({"WoE": "{:+.3f}", "Puntos": "{:.1f}", "Puntos_nueva": "{:.1f}"}).hide(axis="index")
"""),
("md", """
**Respuesta (ejercicio 1).** **El AUC no cambia** (0,771636 en ambas escalas): la nueva escala es una transformación lineal creciente de la original, exactamente nuevo = −647,12 + 2 × original. Lo que cambia:
- El **factor** se duplica (de 28,85 a 57,71 puntos por unidad de log-odds, porque PDO pasa de 20 a 40) y el **offset** baja de 487,12 a 327,12.
- El **rango de puntos de cada variable se duplica** (EXT_SOURCE_2: de 61 a 123 puntos), pero el peso relativo entre variables es el mismo.
- Los puntos de cada tramo cambian de nivel; con esta escala el peor tramo de EXT_SOURCE_2 recibe **puntos negativos** (−17,6). No es un error, pero es incómodo de comunicar; se evita repartiendo el offset de otra forma (p. ej., sumando una constante a cada variable y restándola del total) o eligiendo un anclaje más alto.
- Las reglas de corte expresadas en puntos deben traducirse a la nueva escala (corte 537 → 427).
"""),
("md", """
### Ejercicio 2. AUC de los 10 clientes si C fuera bueno y G malo
En el ejemplo, G **ya es malo**; el cambio efectivo es que C pasa a bueno. Mostramos también la variante en que, además, H (hoy bueno) fuera malo.
"""),
("code", """
def auc_pares(df):
    b_, m_ = df.score[df.malo == 0].values, df.score[df.malo == 1].values
    pares = [(x > z) + .5 * (x == z) for x in b_ for z in m_]
    return len(b_), len(m_), len(pares), sum(pares), np.mean(pares)
for nombre, cambios in [("Original", {}), ("C bueno (G sigue malo)", {"C": 0}), ("C bueno y H malo", {"C": 0, "H": 1})]:
    t_ = toy.copy()
    for cli, v in cambios.items(): t_.loc[t_.cliente == cli, "malo"] = v
    nb_, nm_, np_, conc, auc_ = auc_pares(t_)
    print(f"{nombre:25s}: {nb_} buenos × {nm_} malos = {np_} pares | concordantes {conc:.0f} | AUC = {conc:.0f}/{np_} = {auc_:.3f} | sklearn {roc_auc_score(t_.malo, -t_.score):.3f} | Gini {2 * auc_ - 1:.3f}")
"""),
("md", """
**Respuesta (ejercicio 2).** Con C bueno quedan 7 buenos (A, B, C, D, E, F, H) y 3 malos (G, I, J): 21 pares. El único par mal ordenado es (H 561, G 570): AUC = 20/21 = **0,952** (Gini 0,905). Si además H fuera malo, todos los buenos (A-F) tienen mayor score que todos los malos (G-J): AUC = 24/24 = **1,000**. El cálculo muestra que el AUC solo depende del **orden** de los scores, no de su valor: mover a C (un malo con score alto) es lo que más mejora el AUC, porque estaba por encima de 4 de los 6 buenos.

### Ejercicio 3. Recalibración TTC (tasa de todo 2022-2025) y prueba de Jeffreys por grado
"""),
("code", """
tc = app.TARGET.mean()
delta_ttc = brentq(lambda d: sigm(logit(app.PD.values) + d).mean() - tc, -3, 3)
app["PD_TTC"] = sigm(logit(app.PD.values) + delta_ttc)
g_all = np.digitize(app.SCORE.values, grados)
pd_ttc_grado = pd.Series(app.PD_TTC.values).groupby(g_all).mean()
print(f"Tendencia central 2022-2025: {tc:.2%} | δ TTC = {delta_ttc:+.3f} | PD TTC media 2025: {app.PD_TTC[app.FECHA_SOLICITUD >= '2025-01'].mean():.2%} vs. observada {y_o.mean():.2%}")
filas = []
for gk in range(10):
    m = g_oot == gk; N, D = m.sum(), y_o[m].sum(); lo, hi = stats.beta.ppf([.025, .975], D + .5, N - D + .5)
    for nombre, PDg in [("desarrollo", pd_dev_grado[gk]), ("TTC 2022-2025", pd_ttc_grado[gk])]:
        filas.append({"grado": f"G{gk + 1}", "calibración": nombre, "PD del grado": PDg, "tasa 2025": D / N, "Jeffreys 2,5 %": lo, "Jeffreys 97,5 %": hi,
                      "resultado": "subestimada" if PDg < lo else ("sobreestimada" if PDg > hi else "consistente")})
jt = pd.DataFrame(filas)
print(jt.groupby("calibración").resultado.value_counts().unstack(fill_value=0).to_string())
jt.pivot(index="grado", columns="calibración", values=["PD del grado", "resultado"]).reindex([f"G{i}" for i in range(1, 11)]).style.format(lambda v: f"{v:.2%}" if isinstance(v, float) else v)
"""),
("md", """
**Respuesta (ejercicio 3).** La tasa de malos de todo 2022-2025 es 7,98 %; recalibrar a ese nivel desplaza el logit en δ = −0,078, y la PD media de 2025 queda en 7,48 % (observada 5,86 %): la PD TTC sigue por encima de la de 2025, como corresponde a un año benigno del ciclo. Con la prueba de Jeffreys:
- **PD de desarrollo** (2022-2024): 3 grados consistentes y 7 sobreestimados.
- **PD TTC** (2022-2025): 5 consistentes, 4 sobreestimados (los grados de mayor riesgo, G1-G4) y **1 subestimado**: G10, el mejor grado, con PD 0,63 % y tasa 2025 de 1,13 % (intervalo [0,70 %; 1,72 %]).
- Lectura: bajar el nivel global mejora la consistencia en los grados medios, pero no corrige la forma. En 2025 los grados malos mejoraron más que el promedio y el mejor grado empeoró un poco: el scorecard está **más "aplanado"** en 2025. Eso no se arregla con un intercepto; requiere una recalibración con pendiente (Platt) o una escala maestra.
- Para capital (TTC), una sobreestimación es aceptable (conservadora); la subestimación de G10, aunque pequeña en valor absoluto, debería documentarse y monitorearse.
"""),
("md", """
### Ejercicio 4. Bandas de Vasicek con ρ = 0,10
"""),
("code", """
filas = []
for rho_ in [RHO, 0.03, 0.10]:
    b_cal = bandas_vasicek(coh.PD.values, coh.n.values, rho_); b_sub = bandas_vasicek(coh.PD_sub.values, coh.n.values, rho_)
    fuera_cal = ((coh.RD < b_cal[:, 0]) | (coh.RD > b_cal[:, 3])).sum(); fuera_sub = ((coh.RD < b_sub[:, 0]) | (coh.RD > b_sub[:, 3])).sum()
    filas.append({"ρ": rho_, "ancho medio banda 99 % (calibrada)": (b_cal[:, 3] - b_cal[:, 0]).mean(), "cosechas fuera (calibrada)": fuera_cal, "cosechas fuera (subestimada)": fuera_sub})
display(pd.DataFrame(filas).set_index("ρ").style.format({"ancho medio banda 99 % (calibrada)": "{:.1%}"}))
b10 = bandas_vasicek(coh.PD_sub.values, coh.n.values, 0.10); x = np.arange(len(coh))
plt.figure(figsize=(13, 3.8)); plt.fill_between(x, b10[:, 0], b10[:, 3], color=AZUL, alpha=.15, label="banda Vasicek 99 % (ρ = 0,10)")
plt.plot(x, coh.PD_sub, color=AZUL, lw=2, label="PD subestimada"); plt.plot(x, coh.RD, "o-", color=ORO, ms=4, label="tasa observada")
plt.xticks(x[::3], coh.MES[::3], rotation=45); plt.legend(); plt.title("Ejercicio 4: con ρ = 0,10 la banda es tan ancha que no detecta la subestimación"); plt.tight_layout(); plt.show()
"""),
("md", """
**Respuesta (ejercicio 4).** Con ρ = 0,10, la banda de 99 % tiene un ancho medio de ~28 puntos porcentuales (contra 12 con ρ = 0,018 y 15 con ρ = 0,03), y **ninguna de las 48 cosechas queda fuera, ni siquiera con la PD subestimada** (con ρ estimado eran 18 y con ρ = 0,03, 2). Una correlación demasiado alta hace que la prueba **no tenga poder**: cualquier PD pasa. Por eso, para el backtesting:
- ρ debe ser coherente con la variabilidad observada de la cartera (estimado con las cosechas, como aquí).
- Los ρ regulatorios (0,03-0,16 en minorista "otros") están pensados para el capital y son deliberadamente conservadores; usarlos para validar la calibración puede ocultar una PD subestimada.
- Se reportan las dos cosas: la banda con ρ estimado (para detectar errores) y el resultado con ρ regulatorio (como referencia).
"""),
("md", """
### Ejercicio 5. Recalibrar el modelo A1 con Platt en el 1S-2025
"""),
("code", """
platt_A1 = LogisticRegression(C=1e6).fit(logit(p_A1[cal]).reshape(-1, 1), y_cal)
p_A1p = platt_A1.predict_proba(logit(p_A1).reshape(-1, 1))[:, 1]
print(f"Platt sobre A1: a = {platt_A1.intercept_[0]:+.3f}, b = {platt_A1.coef_[0][0]:.3f}")
r5 = pd.DataFrame({"A1 original": kpis(p_A1), "A1 recalibrado (Platt)": kpis(p_A1p), "C. Discrimina y calibra": kpis(p_C)}).T
r5[["AUC", "PD media", "Brier", "aprobación", "tasa de malos aprobados", "buenos rechazados", "utilidad realizada (S/ MM)", "cobertura EL/pérdida"]].style.format(
    {"AUC": "{:.3f}", "PD media": "{:.2%}", "Brier": "{:.4f}", "aprobación": "{:.1%}", "tasa de malos aprobados": "{:.2%}", "buenos rechazados": "{:,.0f}",
     "utilidad realizada (S/ MM)": "{:.2f}", "cobertura EL/pérdida": "{:.2f}"})
"""),
("md", """
**Respuesta (ejercicio 5).** Platt corrige casi por completo el problema del modelo A1: con a = −2,703 y b = 0,898, la PD media pasa de 37,7 % a 5,6 % (observada 5,9 %), el Brier de 0,179 a 0,051, la aprobación de 13,5 % a 89,3 % y la **utilidad de S/ 2,03 MM a S/ 10,50 MM** (+S/ 8,5 MM), prácticamente la del modelo C (S/ 10,60 MM). La provisión queda en 95 % de la pérdida real. El AUC no cambia (0,783): el modelo siempre ordenó bien. Moraleja: entrenar con clases balanceadas no es un error si **se recalibra antes de usar la PD** para decidir; el error es usar la PD balanceada directamente.
"""),
("md", """
### Ejercicio 6. Preaprobados con tasa de respuesta 4 % y costo por oferta S/ 6
"""),
("code", """
def campaña(resp, costo):
    ve_ = resp * monto_of * (MARGEN * (1 - AS * p_C) - PERDIDA * AS * p_C) - costo
    vm_ = np.array([ve_[(np.abs(s_oot - c) <= 5) & (monto_of > 0)].mean() for c in cortes_pre])
    c_ve_ = cortes_pre[np.argmax(vm_ > 0)]; c_pre_ = max(c_ve_, c_ap)
    pre_ = (s_oot >= c_pre_) & ((oot.DAYS_EMPLOYED.values <= -365) | (oot.DAYS_EMPLOYED.values == 365243)) & (oot.RCI.values <= .35) & (monto_of >= 3000)
    return {"respuesta": resp, "costo por oferta": costo, "corte económico": c_ve_, "corte de apetito": c_ap, "corte final": c_pre_, "preaprobados": pre_.sum(),
            "tasa de malos": y_o[pre_].mean(), "VE de la campaña (S/ mil)": ve_[pre_].sum() / 1e3, "VE por oferta (S/)": ve_[pre_].mean()}, vm_
base6, vm_base = campaña(0.06, 5.0); nuevo6, vm_nuevo = campaña(0.04, 6.0)
display(pd.DataFrame([base6, nuevo6]).set_index(["respuesta", "costo por oferta"]).style.format(
    {"tasa de malos": "{:.2%}", "VE de la campaña (S/ mil)": "{:,.0f}", "VE por oferta (S/)": "{:.1f}", "preaprobados": "{:,.0f}"}))
plt.figure(figsize=(10, 4)); plt.plot(cortes_pre, vm_base, color=VERDE, lw=2, label="respuesta 6 %, costo S/ 5"); plt.plot(cortes_pre, vm_nuevo, color=ROJO, lw=2, label="respuesta 4 %, costo S/ 6")
plt.axhline(0, color="k", lw=.8); plt.axvline(c_ap, color=GRIS, ls=":", label=f"corte de apetito {c_ap:.0f}"); plt.xlabel("score"); plt.ylabel("VE de la oferta marginal (S/)"); plt.legend()
plt.title("Ejercicio 6: sensibilidad del corte económico de preaprobados"); plt.show()
"""),
("md", """
**Respuesta (ejercicio 6).** Con respuesta 4 % y costo S/ 6 por oferta, cada oferta rinde menos y cuesta más, así que el **corte económico sube** de 548 a 550. Pero el corte final **no cambia** (570), porque manda el corte de apetito (malos de preaprobados ≤ 2 %), que no depende de la respuesta ni del costo: se mantienen 4 978 preaprobados con 1,8 % de malos. Lo que sí cambia es el **valor de la campaña**: el valor esperado cae de S/ 357 mil a S/ 225 mil (−37 %) y el VE por oferta de S/ 71,7 a S/ 45,1. Si la respuesta o el costo empeoraran más, el corte económico superaría al de apetito y pasaría a ser el que limita la campaña (ver el gráfico: la curva roja se desplaza a la derecha).
"""),
]
