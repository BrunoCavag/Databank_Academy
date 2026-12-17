import numpy as np, pandas as pd, matplotlib, json, warnings
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")
OUT="/home/claude/curso/img/m3s1/"; S={}
# Paleta del Temario (verde/rojo = bueno/malo)
AZUL,ROJO,VERDE,GRIS,ORO="#6F2C91","#C8102E","#2E8B57","#706475","#F39A3F"
from matplotlib import font_manager as _fm
for _f in ["lmsans10-regular", "lmsans10-bold", "lmsans10-oblique"]: _fm.fontManager.addfont(f"/usr/share/texmf/fonts/opentype/public/lm/{_f}.otf")

plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.3,"font.size":13,"axes.titlesize":14,"axes.titleweight":"bold","axes.titlecolor":"#281030","font.family":["Latin Modern Sans","DejaVu Sans"],"savefig.dpi":200,"savefig.bbox":"tight"})
app=pd.read_csv("/mnt/user-data/outputs/Databank_Academy/Modulo_03_Regresion_Logistica_y_Scorecards/datos/hc_application_sintetico.csv").drop_duplicates()
app["EDAD"]=-app.DAYS_BIRTH/365.25; app["RCI"]=app.AMT_ANNUITY/(app.AMT_INCOME_TOTAL/12); app["EXT2"]=app.EXT_SOURCE_2.fillna(app.EXT_SOURCE_2.median())
y=app.TARGET.values; p0=y.mean(); S["p"]=p0; S["n"]=len(y)
def save(n): plt.savefig(OUT+n); plt.close()
# f1 escalas
p=np.linspace(0.005,0.995,400)
fig,ax=plt.subplots(1,3,figsize=(16,4.3))
ax[0].plot(p,p,color=AZUL,lw=2.5); ax[0].set_title("Probabilidad: acotada en [0, 1]"); ax[0].set_xlabel("p"); ax[0].set_ylabel("p")
ax[1].plot(p,p/(1-p),color=ORO,lw=2.5); ax[1].set_ylim(0,20); ax[1].set_title("Odds = p/(1−p): [0, ∞), asimétrica"); ax[1].set_xlabel("p")
ax[2].plot(p,logit(p),color=ROJO,lw=2.5); ax[2].set_title("Log-odds = ln(p/(1−p)): (−∞, ∞), simétrica"); ax[2].set_xlabel("p"); ax[2].axhline(0,color=GRIS,lw=1)
for a,f in zip(ax,[lambda q:q,lambda q:q/(1-q),logit]):
    a.plot([p0],[f(p0)],"o",color=AZUL if a is not ax[0] else ROJO,ms=9); a.axvline(p0,color=GRIS,ls="--",lw=1)
ax[2].annotate(f"cartera: p = {p0:.1%}\nlog-odds = {logit(p0):.2f}",(p0,logit(p0)),(0.3,-3.5),arrowprops=dict(arrowstyle="->",color=GRIS))
save("f1_escalas.png")
# f1b tabla de conversión visual: log-odds -> p
z=np.array([-6,-4,-3,-2.445,-2,-1,0,1,2,4]); S["conv"]=[(float(a),float(expit(a)),float(np.exp(a))) for a in z]
# f2 LPM vs logit
b=pd.qcut(app.EXT2,20); g=app.groupby(b,observed=True).agg(x=("EXT2","mean"),p=("TARGET","mean"),n=("TARGET","size"))
ols=sm.OLS(y,sm.add_constant(app.EXT2)).fit(); lg=sm.Logit(y,sm.add_constant(app.EXT2)).fit(disp=0)
xs=np.linspace(-0.2,1.2,300)
pl=ols.params.iloc[0]+ols.params.iloc[1]*xs; plg=expit(lg.params.iloc[0]+lg.params.iloc[1]*xs)
fig,ax=plt.subplots(1,2,figsize=(15,4.8))
ax[0].scatter(g.x,g.p,s=60,color=AZUL,zorder=3,label="tasa de malos observada (20 tramos)")
ax[0].plot(xs,pl,color=ORO,lw=2.5,label="Regresión lineal (MPL)"); ax[0].plot(xs,plg,color=ROJO,lw=2.5,label="Regresión logística")
ax[0].axhline(0,color="k",lw=1); ax[0].axhspan(-0.1,0,color=ROJO,alpha=.07); ax[0].set_ylim(-0.08,0.42); ax[0].axvspan(0,1,color=GRIS,alpha=.06)
ax[0].set_xlabel("EXT_SOURCE_2"); ax[0].set_ylabel("probabilidad de default"); ax[0].legend(fontsize=11); ax[0].set_title("Probabilidad: la recta cruza el cero")
ax[1].scatter(g.x,logit(g.p),s=60,color=AZUL,zorder=3,label="log-odds observado")
ax[1].plot(xs,lg.params.iloc[0]+lg.params.iloc[1]*xs,color=ROJO,lw=2.5,label="logística: recta en log-odds")
ax[1].set_xlabel("EXT_SOURCE_2"); ax[1].set_ylabel("log-odds"); ax[1].legend(fontsize=11); ax[1].set_title("Log-odds: la logística es lineal aquí")
save("f2_mpl_vs_logit.png")
pr=ols.fittedvalues; S["mpl_neg"]=float((pr<0).mean()); S["mpl_min"]=float(pr.min()); S["mpl_b"]=ols.params.tolist(); S["lg_b"]=lg.params.tolist()
S["mpl_pd_hi"]=float(ols.params.iloc[0]+ols.params.iloc[1]*app.EXT2.quantile(.99)); S["mpl_pd_lo"]=float(ols.params.iloc[0]+ols.params.iloc[1]*app.EXT2.quantile(.01))
S["lg_pd_hi"]=float(expit(lg.params.iloc[0]+lg.params.iloc[1]*app.EXT2.quantile(.99))); S["lg_pd_lo"]=float(expit(lg.params.iloc[0]+lg.params.iloc[1]*app.EXT2.quantile(.01)))
S["q01"]=float(app.EXT2.quantile(.01)); S["q99"]=float(app.EXT2.quantile(.99))
from sklearn.metrics import roc_auc_score, log_loss
S["auc_ols"]=roc_auc_score(y,pr); S["auc_lg"]=roc_auc_score(y,lg.predict()); S["ll_lg"]=log_loss(y,lg.predict())
# heteroskedasticity
# f4 familia sigmoide
xx=np.linspace(-6,6,300); fig,ax=plt.subplots(1,2,figsize=(15,4.3))
for b1,c in [(0.5,GRIS),(1,AZUL),(2,ROJO),(-1,ORO)]: ax[0].plot(xx,expit(b1*xx),color=c,lw=2.5,label=f"β₁ = {b1}")
ax[0].set_title("β₁ controla la pendiente (y el signo)"); ax[0].set_xlabel("x"); ax[0].set_ylabel("p(x)"); ax[0].legend()
for b0,c in [(-3,ROJO),(0,AZUL),(2,VERDE)]: ax[1].plot(xx,expit(b0+xx),color=c,lw=2.5,label=f"β₀ = {b0}")
ax[1].axhline(.5,color=GRIS,ls=":"); ax[1].set_title("β₀ desplaza la curva (nivel de riesgo base)"); ax[1].set_xlabel("x"); ax[1].legend()
save("f4_familia_sigmoide.png")
# modelo EXT2(décimas)+EDAD
X=sm.add_constant(app[["EXT2","EDAD"]].assign(EXT2=lambda d:d.EXT2*10)); m=sm.Logit(y,X).fit(disp=0); S["m2"]=m.params.tolist()
b0,be,ba=m.params; edad=app.EDAD.mean(); S["edad_mean"]=edad
e=np.linspace(0,1,200); eta=b0+be*10*e+ba*edad
fig,ax=plt.subplots(1,2,figsize=(15,4.6))
ax[1].plot(e,expit(eta),color=AZUL,lw=2.5); ax[0].plot(e,eta,color=ROJO,lw=2.5)
pts=[]
for a0 in [0.1,0.45,0.8]:
    e0,e1=a0,a0+0.1; p_a,p_b=expit(b0+be*10*e0+ba*edad),expit(b0+be*10*e1+ba*edad); pts.append((a0,p_a,p_b))
    ax[1].annotate("",(e1,p_b),(e0,p_a),arrowprops=dict(arrowstyle="->",color=ROJO,lw=2.5)); ax[1].text(e1+0.01,(p_a+p_b)/2,f"{p_a:.1%} → {p_b:.1%}\n(−{(p_a-p_b)*100:.1f} pp)",fontsize=11,color=ROJO)
    ax[0].annotate("",(e1,b0+be*10*e1+ba*edad),(e0,b0+be*10*e0+ba*edad),arrowprops=dict(arrowstyle="->",color=AZUL,lw=2.5))
ax[0].set_title(f"Log-odds: cada +0,1 resta {abs(be):.3f} (odds × {np.exp(be):.3f})"); ax[0].set_xlabel("EXT_SOURCE_2"); ax[0].set_ylabel("log-odds")
ax[1].set_title("PD: el mismo +0,1 mueve distinto según el nivel"); ax[1].set_xlabel("EXT_SOURCE_2"); ax[1].set_ylabel("PD (edad promedio)")
save("f5_odds_ratio_constante.png"); S["pts"]=pts
# f6 efecto marginal
pp=np.linspace(0.001,0.999,300); fig,ax=plt.subplots(1,2,figsize=(15,4.3))
ax[0].plot(pp,pp*(1-pp),color=ORO,lw=2.5); ax[0].set_title("Sensibilidad ∂p/∂η = p(1 − p)"); ax[0].set_xlabel("PD de partida"); ax[0].axvline(p0,color=ROJO,ls="--"); ax[0].text(p0+0.02,0.03,f"cartera\n{p0:.1%}",color=ROJO)
pb=np.array([0.01,0.02,0.05,0.08,0.15,0.3,0.5]); new=expit(logit(pb)+be); 
ax[1].bar([f"{q:.0%}" for q in pb],(pb-new)*100,color=AZUL); ax[1].set_title("Caída de PD (pp) por +0,1 en EXT_SOURCE_2"); ax[1].set_xlabel("PD de partida"); ax[1].set_ylabel("pp")
for i,v in enumerate((pb-new)*100): ax[1].text(i,v+0.1,f"{v:.1f}",ha="center",fontsize=11)
save("f6_efecto_marginal.png"); S["me"]=list(zip(pb.tolist(),new.tolist()))
# f7 waterfall cliente con modelo Xm
Xm=np.column_stack([np.ones(len(app)),app.EXT2*10,app.EDAD,app.RCI]); ref=sm.Logit(y,Xm).fit(disp=0); B=ref.params; S["Xm_b"]=B.tolist(); S["Xm_se"]=ref.bse.tolist()
cli=dict(EXT2=0.35,EDAD=28,RCI=0.6)
contrib=[("intercepto",B[0]),("EXT2 = 0,35",B[1]*3.5),("EDAD = 28",B[2]*28),("RCI = 0,60",B[3]*0.6)]
eta_c=sum(c for _,c in contrib); S["cli"]=dict(contrib=contrib,eta=eta_c,odds=float(np.exp(eta_c)),p=float(expit(eta_c)))
fig,ax=plt.subplots(figsize=(11,4.6)); acc=0
for i,(nm,c) in enumerate(contrib):
    ax.bar(i,c,bottom=acc if i else 0,color=(AZUL if i==0 else (ROJO if c>0 else VERDE))); ax.text(i,(acc+c/2) if i else c/2,f"{c:+.2f}",ha="center",va="center",color="white",fontweight="bold")
    acc=acc+c if i else c
ax.bar(len(contrib),eta_c,color=ORO); ax.text(len(contrib),eta_c/2,f"η = {eta_c:.2f}",ha="center",va="center",fontweight="bold")
ax.set_xticks(range(len(contrib)+1),[n for n,_ in contrib]+["log-odds total"]); ax.axhline(0,color="k",lw=1)
ax.set_title(f"Los efectos se suman en log-odds → odds = e^η = {np.exp(eta_c):.3f} → PD = {expit(eta_c):.1%}"); ax.set_ylabel("log-odds")
save("f7_waterfall.png")
# f8 verosimilitud intercepto
pp=np.linspace(0.02,0.2,300); n=len(y); k=y.sum(); ll=k*np.log(pp)+(n-k)*np.log(1-pp)
fig,ax=plt.subplots(1,2,figsize=(15,4.4))
ax[0].plot(pp,ll,color=AZUL,lw=2.5); ax[0].axvline(p0,color=ROJO,ls="--"); ax[0].set_title(f"ℓ(p) de la cartera: máximo en p̂ = {p0:.2%}"); ax[0].set_xlabel("p candidato"); ax[0].set_ylabel("log-verosimilitud")
for q,c in [(0.04,GRIS),(0.15,GRIS)]: ax[0].plot([q],[k*np.log(q)+(n-k)*np.log(1-q)],"o",color=c,ms=8)
# toy 10 clients
yy=np.array([0,0,1,0,0,0,0,1,0,0]); qq=np.linspace(0.01,0.8,300)
L=np.array([np.prod(np.where(yy==1,q,1-q)) for q in qq]); ax[1].plot(qq,L,color=ROJO,lw=2.5); ax[1].axvline(0.2,color=AZUL,ls="--")
ax[1].set_title("Juguete: 10 clientes, 2 malos → L(p) = p²(1−p)⁸"); ax[1].set_xlabel("p candidato"); ax[1].set_ylabel("verosimilitud"); ax[1].text(0.22,L.max()*0.9,"máximo en p̂ = 2/10",color=AZUL)
save("f8_verosimilitud.png"); S["llmax"]=float(k*np.log(p0)+(n-k)*np.log(1-p0)); S["ll04"]=float(k*np.log(.04)+(n-k)*np.log(.96)); S["ll15"]=float(k*np.log(.15)+(n-k)*np.log(.85))
# contorno 2D modelo con EXT2 estandarizada
xz=app.EXT2.values; X2=np.column_stack([np.ones(n),xz])
def LL(b): e=X2@b; return np.sum(y*e-np.logaddexp(0,e))
def grad(b): return X2.T@(y-expit(X2@b))
def hess(b): pz=expit(X2@b); return X2.T@(X2*(pz*(1-pz))[:,None])
bh=sm.Logit(y,X2).fit(disp=0).params
g0=np.linspace(-1.5,1.6,90); g1=np.linspace(-7.5,1.0,90); Z=np.array([[LL(np.array([a,c])) for a in g0] for c in g1])
def paths():
    b=np.zeros(2); nr=[b.copy()]
    for _ in range(6): b=b+np.linalg.solve(hess(b),grad(b)); nr.append(b.copy())
    b=np.zeros(2); gd=[b.copy()]
    for _ in range(300): b=b+4*grad(b)/n; gd.append(b.copy())
    return np.array(nr),np.array(gd)
nr,gd=paths(); S["nr_path"]=nr.tolist(); S["bh2"]=bh.tolist()
lev=np.sort(LL(bh)-np.array([5,30,150,600,2000,5000,10000,20000]))
def contour(ax): 
    cs=ax.contour(g0,g1,Z,levels=lev,colors=GRIS,linewidths=1); ax.plot(*bh,"*",color=ROJO,ms=16,zorder=5); ax.set_xlabel("β₀ (intercepto)"); ax.set_ylabel("β₁ (EXT_SOURCE_2)")
fig,ax=plt.subplots(figsize=(8.5,5.6)); contour(ax)
for b in [np.array([1.2,-6.5]),np.array([-1.2,0.5]),np.array([0,0]),np.array([1.0,-2.0]),np.array([-1.3,-5.5])]:
    gr=grad(b); gr=gr/np.linalg.norm(gr)*0.6; ax.annotate("",b+gr,b,arrowprops=dict(arrowstyle="->",color=AZUL,lw=2.2)); ax.plot(*b,"o",color=AZUL)
ax.set_title("El gradiente apunta hacia donde ℓ sube más rápido"); save("f9_gradiente.png")
fig,ax=plt.subplots(figsize=(9.5,5.8)); contour(ax)
ax.plot(gd[:,0],gd[:,1],"-",color=ORO,lw=2,label="descenso de gradiente (300 pasos)"); ax.plot(gd[::10,0],gd[::10,1],"o",color=ORO,ms=4)
ax.plot(nr[:,0],nr[:,1],"o-",color=AZUL,lw=2.5,ms=8,label="Newton-Raphson"); 
for i,pt in enumerate(nr[:4]): ax.text(pt[0]+0.06,pt[1]+0.05,str(i),color=AZUL,fontweight="bold")
ax.legend(loc="lower right"); ax.set_title("Trayectorias desde β = (0, 0)"); save("f13_trayectorias.png")
S["gd_final_gap"]=float(LL(bh)-LL(gd[-1])); S["nr_gap"]=[float(LL(bh)-LL(b)) for b in nr]
xz=(app.EXT2-app.EXT2.mean())/app.EXT2.std(); X2=np.column_stack([np.ones(n),xz])
# f10 hessiano: perfil de beta1 con n grande vs chico
idx=np.random.default_rng(0).choice(n,2000,replace=False)
fig,ax=plt.subplots(1,2,figsize=(15,4.4))
for (nm,ii,c) in [("cartera completa (n = 60 000)",np.arange(n),AZUL),("muestra de 2 000",idx,ROJO)]:
    Xi,yi=X2[ii],y[ii]; r=sm.Logit(yi,Xi).fit(disp=0); bb=np.linspace(r.params[1]-0.35,r.params[1]+0.35,200)
    prof=[]
    for v in bb:
        b0_=r.params[0]
        for _ in range(8):
            pz=expit(b0_+v*Xi[:,1]); b0_+= (yi-pz).sum()/(pz*(1-pz)).sum()
        e_=b0_+v*Xi[:,1]; prof.append(np.sum(yi*e_-np.logaddexp(0,e_)))
    prof=np.array(prof)-max(prof); ax[0].plot(bb-r.params[1],prof,color=c,lw=2.5,label=f"{nm}: SE = {r.bse[1]:.3f}")
    S["se_"+str(len(ii))]=float(r.bse[1])
ax[0].set_ylim(-12,0.5); ax[0].set_xlabel("β₁ − β̂₁"); ax[0].set_ylabel("ℓ(β₁) − ℓ(β̂₁) (perfil)"); ax[0].legend(fontsize=11); ax[0].set_title("Más curvatura = estimación más precisa")
pz=np.linspace(0.001,0.5,200); ax[1].plot(pz,pz*(1-pz),color=ORO,lw=2.5); ax[1].set_title("Peso de cada cliente en el Hessiano: wᵢ = pᵢ(1 − pᵢ)"); ax[1].set_xlabel("PD del cliente pᵢ"); ax[1].set_ylabel("wᵢ")
ax[1].axvline(p0,color=ROJO,ls="--"); ax[1].text(p0+0.01,0.2,f"cartera {p0:.1%}\nw = {p0*(1-p0):.3f}",color=ROJO)
save("f10_hessiano.png")
# f11 newton raíz x^2-2
f=lambda x:x**2-2; fp=lambda x:2*x; x=3.0; it=[x]
for _ in range(5): x=x-f(x)/fp(x); it.append(x)
S["sqrt2"]=it
xs=np.linspace(0.8,3.2,200); fig,ax=plt.subplots(1,2,figsize=(15,4.6))
ax[0].plot(xs,f(xs),color=AZUL,lw=2.5); ax[0].axhline(0,color="k",lw=1)
for i in range(3):
    x0=it[i]; ax[0].plot([x0,x0],[0,f(x0)],":",color=GRIS); t=np.linspace(it[i+1]-0.2,x0+0.1,10); ax[0].plot(t,f(x0)+fp(x0)*(t-x0),color=ROJO,lw=1.8); ax[0].plot([x0],[f(x0)],"o",color=ROJO); ax[0].text(x0,-0.9,f"x{i}",ha="center",color=ROJO,fontweight="bold")
ax[0].set_ylim(-1.5,7.5); ax[0].set_title("Raíz de f(x) = x² − 2: seguir la tangente hasta el eje"); ax[0].set_xlabel("x")
# maximización 1D intercepto
s=k; ell=lambda b_: s*b_-n*np.log1p(np.exp(b_)); d1=lambda b_: s-n*expit(b_); d2=lambda b_: -n*expit(b_)*(1-expit(b_))
bb=np.linspace(-4,1,300); ax[1].plot(bb,ell(bb)/1000,color=AZUL,lw=2.5,label="ℓ(β₀)  (miles)")
b_=0.0; its=[b_]
for i,c in enumerate([ROJO,ORO,VERDE]):
    q=ell(b_)+d1(b_)*(bb-b_)+0.5*d2(b_)*(bb-b_)**2; ax[1].plot(bb,q/1000,"--",color=c,lw=1.6,label=f"aprox. cuadrática en β₀ = {b_:.2f}")
    b_=b_-d1(b_)/d2(b_); its.append(b_); ax[1].plot([b_],[ell(b_)/1000],"o",color=c,ms=8)
ax[1].set_ylim(ell(np.array([-4]))[0]/1000*1.05,ell(logit(p0))/1000*0.9); ax[1].set_title("Maximizar ℓ: saltar al máximo de la parábola local"); ax[1].set_xlabel("β₀ (modelo solo intercepto)"); ax[1].legend(fontsize=10,loc="lower right")
save("f11_newton_1d.png"); S["its_b0"]=its
# convergence table for Xm model
beta=np.zeros(4); tab=[]
for t in range(8):
    e_=Xm@beta; pz=expit(e_); ll_=np.sum(y*e_-np.logaddexp(0,e_)); g_=Xm.T@(y-pz); H=Xm.T@(Xm*(pz*(1-pz))[:,None]); st=np.linalg.solve(H,g_); beta=beta+st
    tab.append((t,float(ll_),float(np.linalg.norm(g_)),float(np.abs(st).max()),float(beta[1])))
    if np.abs(st).max()<1e-12: break
S["nr_tab"]=tab
# f14 sklearn vs statsmodels
sk_def=LogisticRegression(max_iter=5000).fit(Xm[:,1:],y); sk_none=LogisticRegression(C=1e12,max_iter=5000).fit(Xm[:,1:],y)
S["coef_cmp"]=dict(sm=ref.params[1:].tolist(),skdef=sk_def.coef_[0].tolist(),sknone=sk_none.coef_[0].tolist(),int=[ref.params[0],float(sk_def.intercept_[0]),float(sk_none.intercept_[0])])
rng=np.random.default_rng(1); res=[]
for ns in [100,200,500,1000,3000,10000,30000]:
    d=[]
    for r_ in range(30):
        ii=rng.choice(n,ns,replace=False)
        if y[ii].sum()<3: continue
        try: mm=sm.Logit(y[ii],Xm[ii]).fit(disp=0,maxiter=200); 
        except Exception: continue
        s1=LogisticRegression(max_iter=5000).fit(Xm[ii,1:],y[ii])
        d.append(abs(s1.coef_[0][0]-mm.params[1])/abs(mm.params[1]))
    res.append((ns,float(np.median(d))))
S["shrink"]=res
fig,ax=plt.subplots(1,2,figsize=(15,4.4)); lab=["EXT2 (décimas)","EDAD","RCI"]; w=0.27; xi=np.arange(3)
for j,(nm,v,c) in enumerate([("statsmodels (MLE)",ref.params[1:],AZUL),("sklearn por defecto (L2, C = 1)",sk_def.coef_[0],ORO),("sklearn C → ∞",sk_none.coef_[0],VERDE)]):
    ax[0].bar(xi+(j-1)*w,v,w,color=c,label=nm)
ax[0].set_xticks(xi,lab); ax[0].axhline(0,color="k",lw=1); ax[0].legend(fontsize=10); ax[0].set_title("Cartera completa (60 000): casi idénticos")
ax[1].plot([r[0] for r in res],[r[1]*100 for r in res],"o-",color=ROJO,lw=2.5); ax[1].set_xscale("log"); ax[1].set_xlabel("tamaño de muestra (escala log)"); ax[1].set_ylabel("% de encogimiento de β(EXT2)")
ax[1].set_title("Con muestras pequeñas, sklearn encoge los coeficientes"); 
for a_,b_ in res: ax[1].text(a_,b_*100+0.6,f"{b_*100:.1f} %",ha="center",fontsize=10)
save("f14_sklearn_vs_sm.png")
# separación: datos notebook
rng=np.random.default_rng(3); ns=40; hn=rng.integers(0,2,ns); ys=np.where(hn==1,(rng.random(ns)<0.45).astype(int),0)
ct=pd.crosstab(hn,ys); S["ct"]=ct.values.tolist()
n0=(hn==0).sum(); n1=(hn==1).sum(); k1=ys[hn==1].sum()
t=np.linspace(0,14,300); b0p=-t; b1p=logit(k1/n1)+t
ll_path=n0*np.log(1-expit(b0p))+k1*np.log(expit(b0p+b1p))+(n1-k1)*np.log(1-expit(b0p+b1p))
def pen(b0_,b1_):
    q0,q1=expit(b0_),expit(b0_+b1_); return 0.5*np.log(n0*q0*(1-q0)*n1*q1*(1-q1))
llf=ll_path+pen(b0p,b1p)
# Firth optimum (2x2): add 0.5
bf1=np.log(((k1+.5)/(n1-k1+.5))/(0.5/(n0+.5))); bf0=np.log(0.5/(n0+.5)); S["firth"]=[float(bf0),float(bf1)]
fig,ax=plt.subplots(1,2,figsize=(15,4.5))
rs=np.random.default_rng(0)
x1=np.r_[rs.normal(-1.2,0.5,15)]; x2=np.r_[rs.normal(1.2,0.5,15)]
ax[0].scatter(x1,np.zeros_like(x1),s=70,color=VERDE,label="buenos (y = 0)"); ax[0].scatter(x2,np.ones_like(x2),s=70,color=ROJO,label="malos (y = 1)")
xx=np.linspace(-3,3,300)
for bb_,c in [(1,GRIS),(3,AZUL),(15,ROJO)]: ax[0].plot(xx,expit(bb_*xx),color=c,lw=2,label=f"β = {bb_}")
ax[0].axvline(0,color="k",ls=":"); ax[0].set_title("Separación completa: un corte separa todo"); ax[0].legend(fontsize=10,loc="center left"); ax[0].set_xlabel("x")
ax[1].plot(b1p,ll_path,color=ROJO,lw=2.5,label="ℓ(β): crece sin máximo (MLE no existe)"); ax[1].plot(b1p,llf,color=VERDE,lw=2.5,label="ℓ*(β) = ℓ + ½ ln|I|: máximo finito (Firth)")
ax[1].axhline(ll_path.max(),color=GRIS,ls=":"); ax[1].set_xlabel("β₁ (historial negativo) a lo largo de la trayectoria"); ax[1].set_ylabel("log-verosimilitud"); ax[1].legend(fontsize=10,loc="lower right"); ax[1].set_title("El segmento nuevo del caso (40 clientes)")
ax[1].set_ylim(ll_path.max()-12,ll_path.max()+1.5)
save("f15_separacion.png")
# NR iterations on separated data
Xs=np.column_stack([np.ones(ns),hn]); b=np.zeros(2); sep=[]
for i in range(26):
    pz=expit(Xs@b); W=pz*(1-pz); H=Xs.T@(Xs*W[:,None]); g_=Xs.T@(ys-pz)
    se=np.sqrt(np.diag(np.linalg.inv(H))); ll_=np.sum(ys*(Xs@b)-np.logaddexp(0,Xs@b))
    sep.append((i,float(b[1]),float(se[1]),float(ll_))); b=b+np.linalg.solve(H,g_)
S["sep_iter"]=sep
# firth via the general algorithm to check
def firth(X,yv):
    b=np.zeros(X.shape[1])
    for _ in range(200):
        pz=expit(X@b); W=pz*(1-pz); I=X.T@(X*W[:,None]); Ii=np.linalg.inv(I); A=X*np.sqrt(W)[:,None]; h=np.einsum("ij,jk,ik->i",A,Ii,A)
        st=Ii@(X.T@(yv-pz+h*(0.5-pz))); b=b+st
        if np.abs(st).max()<1e-10: break
    return b,np.sqrt(np.diag(Ii))
fb,fse=firth(Xs,ys); S["firth_alg"]=[fb.tolist(),fse.tolist()]
# small-sample bias simulation: true beta, n small
rng=np.random.default_rng(7); bt=np.array([-2.5,1.0]); bias=[]
for nn in [50,100,200,500]:
    mle,fi=[],[]
    for r_ in range(300):
        xv=rng.normal(size=nn); Xv=np.column_stack([np.ones(nn),xv]); yv=(rng.random(nn)<expit(Xv@bt)).astype(int)
        if yv.sum()<2: continue
        try:
            mm=sm.Logit(yv,Xv).fit(disp=0,maxiter=100)
            if abs(mm.params[1])>20: continue
            mle.append(mm.params[1]); fi.append(firth(Xv,yv)[0][1])
        except Exception: pass
    bias.append((nn,float(np.mean(mle)-1),float(np.mean(fi)-1),len(mle)))
S["bias"]=bias
fig,ax=plt.subplots(figsize=(9,4.4)); xi=np.arange(len(bias))
ax.bar(xi-0.2,[b_[1] for b_ in bias],0.4,color=ROJO,label="MLE"); ax.bar(xi+0.2,[b_[2] for b_ in bias],0.4,color=VERDE,label="Firth")
ax.set_xticks(xi,[f"n = {b_[0]}" for b_ in bias]); ax.axhline(0,color="k",lw=1); ax.set_ylabel("sesgo medio de β̂₁ (β verdadero = 1)"); ax.legend(); ax.set_title("Sesgo en muestras pequeñas (PD ≈ 10 %, 300 simulaciones)")
save("f16_sesgo_firth.png")
json.dump(S,open(OUT+"stats.json","w"),indent=1,default=float)
print(json.dumps({k:S[k] for k in ["p","mpl_neg","mpl_min","mpl_pd_lo","mpl_pd_hi","lg_pd_lo","lg_pd_hi","q01","q99","auc_ols","auc_lg","m2","pts","me","cli","llmax","ll04","ll15","se_60000" if "se_60000" in S else "p","nr_path","nr_gap","gd_final_gap","sqrt2","its_b0","nr_tab","coef_cmp","shrink","ct","firth","firth_alg","sep_iter","bias"] if k in S},default=float))
print([k for k in S if k.startswith("se_")], [S[k] for k in S if k.startswith("se_")])
