CELLS = [
("md", """
---
# Soluciones

### Ejercicio 1. Eliminar las variables con VIF > 10 y repetir el bootstrap
Eliminamos de forma **iterativa** la variable con mayor VIF mientras supere 10 (quitar todas a la vez eliminaría también variables que dejan de ser colineales al salir su "gemela").
"""),
("code", """
def vif_tabla(cols):
    Xv_ = sm.add_constant(StandardScaler().fit_transform(dev[cols]))
    return pd.Series([variance_inflation_factor(Xv_, i) for i in range(1, Xv_.shape[1])], index=cols)
quedan, eliminadas = list(num), []
while True:
    v_ = vif_tabla(quedan)
    if v_.max() <= 10: break
    eliminadas.append((v_.idxmax(), round(v_.max(), 1))); quedan.remove(v_.idxmax())
print("Eliminadas (en orden, con su VIF):", eliminadas)
print("Quedan:", quedan); print("VIF final:"); print(vif_tabla(quedan).round(2).sort_values(ascending=False).to_string())
rng = np.random.default_rng(0)
b_todas, pr_todas = boot_coefs(num, B=100)
b_vif, pr_vif = boot_coefs(quedan, B=100)
comp = pd.DataFrame({"desv. β (todas)": b_todas.std(), "% signo cambia (todas)": b_todas.apply(lambda c: min((c < 0).mean(), (c > 0).mean())),
                     "desv. β (VIF ≤ 10)": b_vif.std(), "% signo cambia (VIF ≤ 10)": b_vif.apply(lambda c: min((c < 0).mean(), (c > 0).mean()))})
print(f"\\nDesv. media de la PD predicha: todas {pr_todas.std(0).mean():.4f} | VIF ≤ 10 {pr_vif.std(0).mean():.4f}")
comp.style.format({c: "{:.3f}" if "desv" in c else "{:.0%}" for c in comp.columns}, na_rep="eliminada")
"""),
("md", """
**Respuesta (ejercicio 1).** Solo dos variables superan VIF 10: LOG_BIEN (VIF 205) y, después de quitarla, LOG_CREDITO (15,1). Con las nueve restantes (VIF máximo 5,9), los signos **no se estabilizan del todo**:
- Mejoran las variables que estaban "pegadas" a las eliminadas: la desviación del coeficiente de LTI baja de 0,32 a 0,11 y la de LOG_INGRESO de 0,19 a 0,12.
- Pero LOG_CUOTA sigue cambiando de signo en ~40 % de los bootstraps, LTI en 18 % y LOG_INGRESO en 12 %: LOG_CUOTA, LTI y LOG_INGRESO siguen formando una combinación casi lineal (cuota ≈ crédito / plazo, y LTI = crédito / ingreso), con VIF entre 2 y 6. EXT_SOURCE_2 y EXT_PROM siguen siendo "gemelas" (VIF ~4,9 cada una).
- La PD predicha casi no cambia (desviación media 0,0104 → 0,0089): **la multicolinealidad afecta a los coeficientes, no a las predicciones**.
- Conclusión: el umbral VIF > 10 es demasiado permisivo para un scorecard que se interpreta. Conviene usar VIF > 5, agrupar variables por correlación y quedarse con un representante (sección 3.1), o regularizar.

### Ejercicio 2. Simulación de la sección 1.1 con n = 500 y n = 20 000 (ρ = 0,95)
"""),
("code", """
rng = np.random.default_rng(7)
filas = []
for n_ in [500, 2000, 20000]:
    lin_, log_ = simular(0.95, n=n_, R=200 if n_ < 20000 else 100)
    filas.append({"n": n_, "sd β̂₁ lineal": lin_[:, 0].std(), "sd β̂₁ logística": log_[:, 0].std(), "% β̂₁ < 0 (logística)": (log_[:, 0] < 0).mean(),
                  "sd β̂₁ × √n (logística)": log_[:, 0].std() * np.sqrt(n_)})
pd.DataFrame(filas).set_index("n").style.format({"sd β̂₁ lineal": "{:.3f}", "sd β̂₁ logística": "{:.3f}", "% β̂₁ < 0 (logística)": "{:.0%}", "sd β̂₁ × √n (logística)": "{:.2f}"})
"""),
("md", """
**Respuesta (ejercicio 2).** La desviación de β̂₁ cae como $1/\\sqrt{n}$: la columna sd × √n es casi constante (~11 en la logística). Para la logística con ρ = 0,95, la desviación es 0,50 con n = 500, 0,25 con n = 2 000 y 0,08 con n = 20 000; con n = 500, β̂₁ sale **negativo en el 15 % de las muestras** (el verdadero es +0,5), y con 2 000 o 20 000 nunca. **Más datos compensan la multicolinealidad**, porque el VIF multiplica la varianza pero $n$ la divide: la colinealidad es mucho más grave en segmentos pequeños o en carteras de bajo incumplimiento que en una cartera masiva.

### Ejercicio 3. Stability selection con umbral 60 % y 90 %
"""),
("code", """
filas, conjuntos = [], {}
for u in [0.6, 0.8, 0.9]:
    sel_u = estab[estab >= u].index.tolist(); conjuntos[u] = sel_u
    filas.append(evaluar(sel_u, f"Estables ≥ {u:.0%}"))
for u, s_ in conjuntos.items(): print(f"Umbral {u:.0%} ({len(s_)} variables): {s_}")
pd.DataFrame(filas).set_index("modelo").style.format({"AIC_dev": "{:,.1f}", "AUC_oot": "{:.4f}", "logloss_oot": "{:.5f}"})
"""),
("md", """
**Respuesta (ejercicio 3).** Los umbrales de 60 % y 80 % dan **el mismo conjunto** de 11 variables: la frecuencia de selección es bimodal (las variables o se eligen casi siempre o casi nunca), así que el umbral importa poco en ese rango. Con 90 % sale EXT_SOURCE_3_F (que compite con EXT_PROM, que la contiene) y quedan 10. El AUC fuera de tiempo prácticamente no cambia (0,7708 vs. 0,7707) y el log-loss es idéntico: la variable que se pierde aporta información redundante. El umbral se elige por **parsimonia y estabilidad**; Meinshausen y Bühlmann (2010) sugieren entre 60 % y 90 %.

### Ejercicio 4. Spline en `EDAD` con 4 y 10 nudos
"""),
("code", """
filas = []
for nombre, v_, k_ in [("Todo lineal", None, 6), ("Spline EDAD, 4 nudos", "EDAD", 4), ("Spline EDAD, 6 nudos", "EDAD", 6), ("Spline EDAD, 10 nudos", "EDAD", 10)]:
    m_ = modelo(v_, n_knots=k_)
    filas.append({"modelo": nombre, "log-loss desarrollo": log_loss(dev_c.TARGET, m_.predict_proba(dev_c)[:, 1]),
                  "log-loss 2025": log_loss(oot_c.TARGET, m_.predict_proba(oot_c)[:, 1]), "AUC 2025": roc_auc_score(oot_c.TARGET, m_.predict_proba(oot_c)[:, 1])})
t4 = pd.DataFrame(filas).set_index("modelo"); t4["Δ log-loss 2025 vs. lineal (× 10⁻⁴)"] = (t4["log-loss 2025"] - t4.loc["Todo lineal", "log-loss 2025"]) * 1e4
display(t4.style.format({"log-loss desarrollo": "{:.5f}", "log-loss 2025": "{:.5f}", "AUC 2025": "{:.4f}", "Δ log-loss 2025 vs. lineal (× 10⁻⁴)": "{:+.1f}"}))
grid_v = np.linspace(20, 70, 100); perfil = pd.DataFrame({c: [dev_c[c].median()] * 100 for c in base}).assign(EDAD=grid_v)
plt.figure(figsize=(10, 4))
for nombre, v_, k_, col in [("lineal", None, 6, GRIS), ("4 nudos", "EDAD", 4, AZUL), ("10 nudos", "EDAD", 10, ROJO)]:
    pp = modelo(v_, n_knots=k_).predict_proba(perfil)[:, 1]; plt.plot(grid_v, np.log(pp / (1 - pp)), lw=2.5, color=col, label=nombre)
plt.xlabel("EDAD"); plt.ylabel("log-odds (resto en la mediana)"); plt.legend(); plt.title("Ejercicio 4: efecto de la edad con splines"); plt.show()
"""),
("md", """
**Respuesta (ejercicio 4).** **No mejora.** El log-loss fuera de tiempo cambia en menos de 0,5 × 10⁻⁴ con 4, 6 o 10 nudos (0,20131-0,20135 vs. 0,20133 del modelo lineal) y el AUC incluso baja levemente (0,7546 con 4 nudos y 0,7544 con 10, contra 0,7550). En desarrollo el log-loss baja un poco más con cada nudo: es sobreajuste. La edad tiene una relación **casi lineal** con el log-odds en este caso, así que el spline solo agrega ondulaciones en los extremos. Regla práctica: agregar flexibilidad solo donde el logit empírico muestra curvatura (como EXT_SOURCE_2 o la RCI) y validarla siempre fuera de tiempo.

### Ejercicio 5. `OptimalBinning2D` para `EDAD × EXT_SOURCE_3`
"""),
("code", """
x_a, x_3 = dev.EDAD.values, dev.EXT_SOURCE_3_F.values
ob2b = OptimalBinning2D(name_x="EDAD", name_y="EXT_SOURCE_3", dtype_x="numerical", dtype_y="numerical", min_bin_size=0.03, monotonic_trend_x="descending", monotonic_trend_y="descending")
ob2b.fit(x_a, x_3, yb)
ob_a = OptimalBinning(name="EDAD", monotonic_trend="descending").fit(x_a, yb); ob_3 = OptimalBinning(name="EXT3", monotonic_trend="descending").fit(x_3, yb)
t2b = ob2b.binning_table.build()
print(f"Estado: {ob2b.status} | bins 2D: {len(t2b) - 3} | IV 2D = {t2b.loc['Totals', 'IV']:.3f} | IV EDAD = {ob_a.binning_table.build().loc['Totals', 'IV']:.3f} | IV EXT3 = {ob_3.binning_table.build().loc['Totals', 'IV']:.3f}")
o_a, o_3 = oot.EDAD.values, oot.EXT_SOURCE_3_F.values
wa_d, wa_o = ob_a.transform(x_a, metric="woe"), ob_a.transform(o_a, metric="woe")
w3_d, w3_o = ob_3.transform(x_3, metric="woe"), ob_3.transform(o_3, metric="woe")
wb_d, wb_o = ob2b.transform(x_a, x_3, metric="woe"), ob2b.transform(o_a, o_3, metric="woe")
r1 = auc_woe([wa_d, w3_d], [wa_o, w3_o]); r2 = auc_woe([wb_d], [wb_o]); r3 = auc_woe([wa_d, w3_d, wb_d], [wa_o, w3_o, wb_o])
LR5 = 2 * (r3[1] - r1[1])
print(f"Test LR de agregar el WoE 2D a las dos WoE univariadas: LR = {LR5:.1f}, p = {stats.chi2.sf(LR5, 1):.4f}")
display(pd.DataFrame({"AUC fuera de tiempo": [r1[0], r2[0], r3[0]], "log-verosimilitud dev": [r1[1], r2[1], r3[1]]},
             index=["WoE EDAD + WoE EXT3 (aditivo)", "WoE 2D (EDAD × EXT3)", "WoE 1D + WoE 2D"]).style.format({"AUC fuera de tiempo": "{:.4f}", "log-verosimilitud dev": "{:,.1f}"}))
ob2b.binning_table.plot(metric="event_rate")
"""),
("md", """
**Respuesta (ejercicio 5).** **No aporta.** El WoE 2D de EDAD × EXT_SOURCE_3 (15 celdas, IV 0,530) tiene un IV apenas mayor que el de EXT_SOURCE_3 sola (0,484), y agregarlo a las dos WoE univariadas mejora la log-verosimilitud en solo 0,2 (LR = 0,5, p = 0,46). El AUC fuera de tiempo pasa de 0,7023 a 0,7026; el WoE 2D solo (0,694) es incluso peor que las dos WoE aditivas. La interacción que detectó el cribado de la sección 4.2 se debía a la forma lineal de las variables crudas; una vez que cada variable entra por su WoE (que ya captura su no linealidad), no queda interacción. Contrasta con EXT_SOURCE_2 × RCI, donde sí había una región de riesgo.

### Ejercicio 6. Caso simulado con la región de interacción en score < 0,6
"""),
("code", """
rng = np.random.default_rng(3); n_s = 30000
s_ = rng.uniform(0, 1, n_s); r_ = rng.gamma(2, 0.3, n_s).clip(max=2.5)
UMBRAL = 0.6
eta6 = -3.0 - 1.0 * s_ + 0.3 * r_ + 2.2 * ((s_ < UMBRAL) & (r_ > 0.7)); y6 = (rng.random(n_s) < 1 / (1 + np.exp(-eta6))).astype(int)
tr_i, te_i = np.arange(n_s) < 20000, np.arange(n_s) >= 20000
res6 = {}
def ajustar6(nombre, Xtr, Xte):
    m = sm.Logit(y6[tr_i], sm.add_constant(Xtr)).fit(disp=0); res6[nombre] = roc_auc_score(y6[te_i], m.predict(sm.add_constant(Xte)))
SR = np.column_stack([s_, r_])
ajustar6("aditivo (s, r)", SR[tr_i], SR[te_i])
ajustar6("término producto s × r", np.column_stack([s_, r_, s_ * r_])[tr_i], np.column_stack([s_, r_, s_ * r_])[te_i])
o1 = OptimalBinning(monotonic_trend="descending").fit(s_[tr_i], y6[tr_i]); o2 = OptimalBinning(monotonic_trend="auto").fit(r_[tr_i], y6[tr_i])
W1_6 = lambda m: np.column_stack([o1.transform(s_[m], metric="woe"), o2.transform(r_[m], metric="woe")])
ajustar6("WoE 1D aditivo (s, r)", W1_6(tr_i), W1_6(te_i))
ob6 = OptimalBinning2D(name_x="score", name_y="RCI").fit(s_[tr_i], r_[tr_i], y6[tr_i])
ajustar6("WoE 2D (OptimalBinning2D)", ob6.transform(s_[tr_i], r_[tr_i], metric="woe"), ob6.transform(s_[te_i], r_[te_i], metric="woe"))
Ztr6 = spl2.fit_transform(SR[tr_i]); Zte6 = spl2.transform(SR[te_i])
res6["splines bivariados (producto tensorial)"] = roc_auc_score(y6[te_i], logit_pen(C=1.0).fit(Ztr6, y6[tr_i]).predict_proba(Zte6)[:, 1])
seg6 = {k: sm.Logit(y6[tr_i & msk], sm.add_constant(SR[tr_i & msk])).fit(disp=0) for k, msk in [("bajo", s_ < UMBRAL), ("alto", s_ >= UMBRAL)]}
res6[f"segmentado (score < {UMBRAL})"] = roc_auc_score(y6[te_i], np.where(s_[te_i] < UMBRAL, seg6["bajo"].predict(sm.add_constant(SR[te_i])), seg6["alto"].predict(sm.add_constant(SR[te_i]))))
res6["verdadero (modelo generador)"] = roc_auc_score(y6[te_i], eta6[te_i])
comp6 = pd.DataFrame({"AUC umbral 0,35 (original)": pd.Series(res_i).rename({"segmentado (score < 0,35)": "segmentado"}),
                      "AUC umbral 0,6": pd.Series(res6).rename({f"segmentado (score < {UMBRAL})": "segmentado"})})
comp6["brecha al verdadero (0,6)"] = comp6.loc["verdadero (modelo generador)", "AUC umbral 0,6"] - comp6["AUC umbral 0,6"]
display(comp6.style.format("{:.4f}"))
print(f"IV 2D = {ob6.binning_table.build().loc['Totals', 'IV']:.3f} | malos en la región de interacción: {y6[(s_ < UMBRAL) & (r_ > 0.7)].mean():.1%} vs. {y6[~((s_ < UMBRAL) & (r_ > 0.7))].mean():.1%} fuera")
ob6.binning_table.plot(metric="event_rate")
"""),
("md", """
**Respuesta (ejercicio 6).** Con el umbral en 0,6, la región de riesgo (score bajo **y** RCI > 0,7) es mucho más grande: tiene 32 % de malos contra 3 % fuera. La interacción pesa más y todos los AUC suben (el verdadero pasa de 0,764 a 0,795). Brechas frente al modelo verdadero:
- El **aditivo** lineal es el que más pierde (−0,031) y el **término producto** recupera solo una parte (−0,018): la interacción real es una región rectangular, no un producto lineal.
- **WoE 2D** es el más cercano (−0,003), seguido del **WoE 1D aditivo** (−0,005), los **splines bivariados** (−0,007) y el **segmentado** (−0,007).
- Con una región tan amplia, buena parte del efecto se ve también en cada variable por separado (los clientes de score bajo tienen, en promedio, mucho más riesgo), y por eso el WoE 1D se acerca. El 2D sigue siendo el mejor porque captura la forma exacta de la región.
- El segmentado funciona porque usamos el umbral verdadero (0,6); en la práctica habría que descubrirlo, que es lo que hacen el `OptimalBinning2D` o un árbol sobre los residuos.
"""),
]
