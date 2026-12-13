CELLS = [
("md", """
---
# Soluciones

### Ejercicio 1. Benchmark sin las variables de alta cardinalidad
El modelo crudo ya no las usaba (no se pueden meter directamente en una logística), así que su AUC no cambia. Repetimos los modelos WoE sin `AGENCIA_ID`, `EMPLEADOR_ID` ni `COMERCIO_ALIADO`.
"""),
("code", """
VARS_S = [v for v in VARS if v not in ALTA]; CATS_S = [c for c in CATS if c not in ALTA]
PARAMS_S = {k: v for k, v in PARAMS.items() if k in VARS_S}
RES_S = {}
def reg_s(nombre, p_d, p_o, nv):
    RES_S[nombre] = {"variables": nv, "AUC 2025": roc_auc_score(y_oot, p_o), "log-loss 2025": log_loss(y_oot, p_o), "AUC desarrollo": roc_auc_score(y_dev, p_d)}
reg_s("Benchmark sin WoE (crudas transformadas)", raw.predict_proba(Xr_d)[:, 1], raw.predict_proba(Xr_o)[:, 1], len(nums) + len(BAJA))
bp_s = BinningProcess(VARS_S, categorical_variables=CATS_S, binning_fit_params=PARAMS_S, min_bin_size=0.03,
                      selection_criteria={"iv": {"min": 0.02, "max": 1.0}, "quality_score": {"min": 0.01}}).fit(dev[VARS_S], y_dev)
Wsd, Wso = bp_s.transform(dev[VARS_S], metric="woe"), bp_s.transform(oot[VARS_S], metric="woe"); lr_s1 = LogisticRegression(C=1e6, max_iter=3000).fit(Wsd, y_dev)
reg_s("optbinning ajustado + selección + logística", lr_s1.predict_proba(Wsd)[:, 1], lr_s1.predict_proba(Wso)[:, 1], len(bp_s.get_support(names=True)))
ft_s = FastWoe(binning_method="tree", tree_kwargs={"min_samples_leaf": 800}, unseen="prior", special_codes=[365243], random_state=0,
               monotonic_cst={"EXT_SOURCE_1": -1, "EXT_SOURCE_2": -1, "EXT_SOURCE_3": -1, "EDAD": -1, "RCI": 1}).fit(dev[VARS_S], y_dev)
Tsd, Tso = ft_s.transform(dev[VARS_S]), ft_s.transform(oot[VARS_S]); lr_s2 = LogisticRegression(C=1e6, max_iter=3000).fit(Tsd, y_dev)
reg_s("fastwoe (árbol + monotonía) + logística", lr_s2.predict_proba(Tsd)[:, 1], lr_s2.predict_proba(Tso)[:, 1], len(VARS_S))
jw_s = JointWoe(C=1.0).fit(dev[VARS_S], y_dev)
reg_s("fastwoe JointWoe", jw_s.predict_proba(dev[VARS_S])[:, 1], jw_s.predict_proba(oot[VARS_S])[:, 1], len(VARS_S))
sin_alta = pd.DataFrame(RES_S).T
con_alta = bench.loc[sin_alta.index, ["AUC 2025"]].rename(columns={"AUC 2025": "AUC 2025 con alta card."})
t1 = con_alta.join(sin_alta[["variables", "AUC 2025", "log-loss 2025"]].rename(columns={"AUC 2025": "AUC 2025 sin alta card."}))
base_c, base_s = t1.iloc[0, 0], t1.iloc[0, 2]
t1["ventaja vs. crudo (con)"] = t1["AUC 2025 con alta card."] - base_c; t1["ventaja vs. crudo (sin)"] = t1["AUC 2025 sin alta card."] - base_s
t1["% de la ventaja explicada por alta card."] = 1 - t1["ventaja vs. crudo (sin)"] / t1["ventaja vs. crudo (con)"]
t1.style.format({"AUC 2025 con alta card.": "{:.4f}", "AUC 2025 sin alta card.": "{:.4f}", "log-loss 2025": "{:.4f}", "variables": "{:.0f}",
                 "ventaja vs. crudo (con)": "{:+.4f}", "ventaja vs. crudo (sin)": "{:+.4f}", "% de la ventaja explicada por alta card.": "{:.0%}"}, na_rep="—")
"""),
("md", """
**Respuesta (ejercicio 1).** Sin las variables de alta cardinalidad, **los modelos WoE quedan por debajo del modelo crudo**: optbinning ajustado 0,7633, fastwoe + logística 0,7636 y JointWoe 0,7639, contra 0,7704 del benchmark (que no cambia porque nunca las usó). Es decir, **más del 100 % de la ventaja del WoE se explica por agencia, empleador y comercio**: sin ellas, el WoE pierde ~0,7 puntos de AUC frente a una logística con buenas transformaciones (logaritmos, indicadores de faltante y de pensionista, recorte de la RCI). La razón: en este caso las relaciones de las variables numéricas son casi monótonas y suaves, y la discretización pierde información dentro de cada tramo. Lección: el WoE no es "mejor" por sí mismo; su ventaja aparece con **categóricas de alta cardinalidad, faltantes informativos, códigos especiales y no linealidades fuertes**. Con variables bien transformadas, una logística continua puede igualarlo o superarlo.
"""),
("md", """
### Ejercicio 2. `divergence="js"` en el `BinningProcess` ajustado
`BinningProcess` no tiene un parámetro global de divergencia: se pasa a cada variable mediante `binning_fit_params`.
"""),
("code", """
PARAMS_JS = {v: {**PARAMS.get(v, {}), "divergence": "js"} for v in VARS}
bp_js = BinningProcess(VARS, categorical_variables=CATS, binning_fit_params=PARAMS_JS, min_bin_size=0.03,
                       selection_criteria={"iv": {"min": 0.02, "max": 1.0}, "quality_score": {"min": 0.01}}).fit(dev[VARS], y_dev)
filas = []
for v in VARS:
    a_, b_ = bp_b.get_binned_variable(v), bp_js.get_binned_variable(v)
    sa, sb = a_.splits, b_.splits
    iguales = (len(sa) == len(sb)) and all(np.array_equal(np.atleast_1d(x), np.atleast_1d(y_)) for x, y_ in zip(sa, sb))
    filas.append({"variable": v, "tramos IV": len(a_.binning_table.build()) - 3, "tramos JS": len(b_.binning_table.build()) - 3, "mismos cortes": iguales})
tj = pd.DataFrame(filas).set_index("variable")
print(f"Variables con cortes distintos: {(~tj['mismos cortes']).sum()} de {len(tj)}")
display(tj[~tj["mismos cortes"]])
sel_iv, sel_js = set(bp_b.get_support(names=True)), set(bp_js.get_support(names=True))
Wjd, Wjo = bp_js.transform(dev[VARS], metric="woe"), bp_js.transform(oot[VARS], metric="woe"); lr_js = LogisticRegression(C=1e6, max_iter=3000).fit(Wjd, y_dev)
print(f"Seleccionadas: IV {len(sel_iv)} | JS {len(sel_js)} | diferencia: {sel_iv ^ sel_js or 'ninguna'}")
print(f"AUC 2025: divergencia IV {roc_auc_score(y_oot, lr1.predict_proba(W1o)[:, 1]):.4f} | divergencia JS {roc_auc_score(y_oot, lr_js.predict_proba(Wjo)[:, 1]):.4f}")
"""),
("md", """
**Respuesta (ejercicio 2).** Casi nada cambia: con `divergence="js"` solo 2 de las 22 variables tienen cortes distintos (NAME_FAMILY_STATUS pasa de 5 a 4 tramos; AGENCIA_ID agrupa distinto sus 7 tramos), las 13 variables seleccionadas son las mismas y el AUC 2025 pasa de 0,7828 a 0,7830. Es lo esperable: con restricciones de monotonía y tamaño mínimo, el espacio de soluciones factibles es pequeño y todas las divergencias (IV, JS, Hellinger, triangular) eligen prácticamente el mismo binning, como vimos con la RCI en la sección 2.8. La divergencia importa más en variables sin restricciones y con muchos pre-tramos.
"""),
("md", """
### Ejercicio 3. fastwoe `kbins` vs. `tree` en el modelo con logística: estabilidad (PSI)
"""),
("code", """
fk2 = FastWoe(binning_method="kbins", unseen="prior", special_codes=[365243], random_state=0).fit(Fd, y_dev)
Kd, Ko = fk2.transform(Fd), fk2.transform(Fo); lr_k = LogisticRegression(C=1e6, max_iter=3000).fit(Kd, y_dev)
pk_d, pk_o = lr_k.predict_proba(Kd)[:, 1], lr_k.predict_proba(Ko)[:, 1]; pt_d, pt_o = lr2.predict_proba(Td)[:, 1], lr2.predict_proba(To)[:, 1]
def psi_var(a, b):
    ca, cb = pd.Series(a).round(6).value_counts(normalize=True), pd.Series(b).round(6).value_counts(normalize=True)
    idx = ca.index.union(cb.index); e = ca.reindex(idx).fillna(1e-6).clip(lower=1e-6); o = cb.reindex(idx).fillna(1e-6).clip(lower=1e-6)
    return float(((o - e) * np.log(o / e)).sum())
num_v = [v for v in VARS if v not in CATS]
csi = pd.DataFrame({"tramos kbins": [Kd[v].nunique() for v in num_v], "PSI kbins": [psi_var(Kd[v], Ko[v]) for v in num_v],
                    "tramos tree": [Td[v].nunique() for v in num_v], "PSI tree": [psi_var(Td[v], To[v]) for v in num_v]}, index=num_v)
print(f"kbins + logística: AUC 2025 {roc_auc_score(y_oot, pk_o):.4f} | PSI del score {psi(pk_d, pk_o):.4f} | AUC dev − AUC 2025 {roc_auc_score(y_dev, pk_d) - roc_auc_score(y_oot, pk_o):.4f}")
print(f"tree  + logística: AUC 2025 {roc_auc_score(y_oot, pt_o):.4f} | PSI del score {psi(pt_d, pt_o):.4f} | AUC dev − AUC 2025 {roc_auc_score(y_dev, pt_d) - roc_auc_score(y_oot, pt_o):.4f}")
csi.loc["Promedio"] = csi.mean()
csi.style.format({"tramos kbins": "{:.0f}", "tramos tree": "{:.0f}", "PSI kbins": "{:.4f}", "PSI tree": "{:.4f}"})
"""),
("md", """
**Respuesta (ejercicio 3).** `kbins` resulta **algo más estable** y, en este caso, incluso un poco mejor fuera de tiempo: PSI del score 0,0054 vs. 0,0066 de `tree`; AUC 2025 0,7846 vs. 0,7838; y la caída de desarrollo a 2025 es menor (0,015 vs. 0,025 puntos de AUC). Por variable, ambos métodos tienen PSI muy bajos (< 0,015, población estable); `tree` genera más tramos (7 en promedio contra 6) y su PSI medio es levemente mayor. Interpretación: los cuantiles fijan tramos con la misma proporción de clientes, que se mantienen estables si la población no cambia; el árbol elige cortes que maximizan la separación en desarrollo y por eso se ajusta un poco más a esa muestra. La diferencia es pequeña; ambos son estables (PSI < 0,10).
"""),
("md", """
### Ejercicio 4. `finetune` del modelo `ft` con el 1S-2025, evaluado en el 2S-2025
"""),
("code", """
ft_ft = copy.deepcopy(ft); ft_ft.finetune(Fo[s1], y_oot[s1], update_prior=True)
y2 = y_oot[~s1]; filas = []
for nombre, p_ in [("ft naive Bayes original", ft.predict_proba(Fo[~s1])[:, 1]), ("ft naive Bayes + finetune", ft_ft.predict_proba(Fo[~s1])[:, 1]),
                   ("ft + logística (WoE original)", lr2.predict_proba(To[~s1])[:, 1]), ("ft + logística (WoE con finetune)", lr2.predict_proba(ft_ft.transform(Fo[~s1]))[:, 1])]:
    filas.append({"modelo": nombre, "PD media": p_.mean(), "tasa observada": y2.mean(), "Brier": brier_score_loss(y2, p_), "log-loss": log_loss(y2, p_), "AUC": roc_auc_score(y2, p_)})
pd.DataFrame(filas).set_index("modelo").style.format({"PD media": "{:.2%}", "tasa observada": "{:.2%}", "Brier": "{:.5f}", "log-loss": "{:.4f}", "AUC": "{:.4f}"})
"""),
("code", """
from scipy.optimize import brentq
lg = lambda p: np.log(p / (1 - p))
p_lr2 = lr2.predict_proba(To)[:, 1]
d_ = brentq(lambda d: expit(lg(p_lr2[s1]) + d).mean() - y_oot[s1].mean(), -3, 3)
p_rec = expit(lg(p_lr2[~s1]) + d_)
print(f"ft + logística con recalibración de intercepto (δ = {d_:+.3f}, ajustado en 1S-2025), evaluado en 2S-2025:")
print(f"PD media {p_rec.mean():.2%} vs. observada {y2.mean():.2%} | Brier {brier_score_loss(y2, p_rec):.5f} | log-loss {log_loss(y2, p_rec):.4f} | AUC {roc_auc_score(y2, p_rec):.4f}")
"""),
("md", """
**Respuesta (ejercicio 4).** El resultado es mixto y es una buena advertencia:
- El **nivel** mejora: la PD media del naive Bayes baja de 10,63 % a 7,78 % (observada 5,91 %) y el Brier mejora de 0,0626 a 0,0593.
- Pero el **log-loss empeora mucho** (0,229 → 0,376) y el **AUC cae** de 0,782 a 0,741. Con las mismas 22 variables y solo ~7 500 solicitudes (~440 malos) del 1S-2025, `finetune` reestima el WoE de cada tramo con muy pocos eventos: aparecen tramos con WoE extremos (algunos sin malos) que producen probabilidades cercanas a 0 o 1. La logística sobre los WoE "afinados" hereda el mismo problema.
- En la sección 3.6, con 6 variables, `finetune` sí funcionó porque había más eventos por tramo.
- Con poca data reciente, lo correcto es recalibrar solo el **nivel** (intercepto, celda siguiente), sin tocar los WoE: corrige la PD sin perder ordenamiento. `finetune` se reserva para cuando la muestra nueva es grande o para pocas variables.
"""),
("md", """
### Ejercicio 5. Tabla de LGD por plazo con `ContinuousOptimalBinning`
"""),
("code", """
print(lgd.groupby("plazo").LGD.agg(["size", "mean"]).round(3).T.to_string())
cob_pl = ContinuousOptimalBinning(name="plazo", dtype="numerical", monotonic_trend="auto", min_bin_size=0.05).fit(lgd.plazo.values, lgd.LGD.values)
tpl = cob_pl.binning_table.build(); display(tpl)
cob_pl2 = ContinuousOptimalBinning(name="plazo", dtype="numerical", monotonic_trend="ascending", min_bin_size=0.05).fit(lgd.plazo.values, lgd.LGD.values)
print(f"Con tendencia ascendente forzada: {len(cob_pl2.binning_table.build()) - 3} tramos | IV {cob_pl2.binning_table.build().loc['Totals', 'IV']:.4f} vs. IV con 'auto' {tpl.loc['Totals', 'IV']:.4f}")
print("LGD media por producto y plazo:"); print(lgd.pivot_table(index="producto", columns="plazo", values="LGD", aggfunc="mean").round(3).to_string())
cob_pl.binning_table.plot(metric="mean")
"""),
("md", """
**Respuesta (ejercicio 5).** La tendencia es **decreciente** con el plazo: LGD de 79,7 % hasta 15 meses, ~78,6 % entre 15 y 42 meses y 74,9 % desde 42 meses (con `monotonic_trend="ascending"` forzado, el solver deja un único tramo). Pero la tabla por producto muestra que el efecto **no es del plazo, sino de la garantía**: los plazos largos corresponden a créditos hipotecarios (LGD 63-67 %) y vehiculares (51-69 %), que tienen colateral; dentro de consumo, microempresa y tarjeta (sin garantía) la LGD es ~77-81 % en todos los plazos. Tiene sentido de negocio, pero la variable correcta para segmentar la LGD es **el producto / tipo de garantía** (y el LTV), no el plazo; el plazo es un proxy. Una tabla de LGD por plazo sin controlar por producto confundiría el efecto (Módulo 9).
"""),
]
