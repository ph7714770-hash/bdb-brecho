"""python filme.py <pasta dos passes; fogo.npz dentro dela> <saida.mp4 | folha.png t1,t2,... [largura]>: compoe bonecos 2D, fogo, cinza, fumaca e letras no mundo 3D."""
import sys, os, math, random, subprocess
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import numpy as np, skia, cv2
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter as gf, zoom as zm, shift, map_coordinates as mc
import cena as C
import fogo as FO
from cena import ss, E, CHAO, MURO, FPS, DUR, T_FOGO, T_APAGA, T_CINZA
P, OUT = sys.argv[1], sys.argv[2]; W, H, SUB = 1080, 1920, 6
A_ = os.path.join(AQUI, "..", "duas-dores", "assets"); U_ = A_+"/fontes-usuario/"; LG = A_+"/fontes/LeagueGothic-Regular.ttf"
IMP, BAS = [p if os.path.exists(p) else LG for p in (U_+"Coolvetica Hv Comp.otf", U_+"CreatoDisplay-Medium.otf")]
G = {}; TR = C.TRACO*E; B8 = skia.kRGBA_8888_ColorType
def ruido(n, seed, oit=4):                                 # textura fractal que se repete
    r = np.random.default_rng(seed); o = 0
    for k in range(oit): a = gf(r.normal(0, 1, (n, n)), n/10/2**k, mode="wrap"); o = o+a/a.std()*.55**k
    return (o/o.std()*.5).astype(np.float32)
def tira_lampada(a, k):
    """a lampada que faz a luz da chama aparece como um ponto claro na parede: apaga e emenda com o que esta em volta"""
    h, w = a.shape[:2]; x0, y0 = int((MURO+40)*k), int(700*k); m = a[y0:int(1150*k), x0:].sum(-1); d = m-np.median(m, 1, keepdims=True); y, cx = np.unravel_index(d.argmax(), d.shape)
    if d.max() < .5*np.median(m): return
    y += y0; cx += x0; yy, xx = np.mgrid[0:h, 0:w]; r = np.hypot(yy-y, xx-cx)/k; dentro = xx > (MURO+8)*k; fora = ((r > 165) & (r < 330) & (xx > (MURO+14)*k) & (yy < 1240*k)).astype(np.float32); bl = lambda q: cv2.GaussianBlur(q, (0, 0), 75*k); p = np.maximum(bl(fora), 1e-6)
    s = np.clip((170-r)/50, 0, 1); s = (s*s*(3-2*s)*dentro)[..., None]; q = np.stack([bl((a[..., c]*fora).astype(np.float32))/p for c in range(3)], -1); a[:] = np.minimum(a, a*(1-s)+q*s); return y/k, cx/k
def carrega():
    if G: return
    for n in ("base", "fogo1", "fogo2", "fogo3", "velho"): G[n] = np.load(f"{P}/{n}.npy").astype(np.float32)
    h, w = G["base"].shape[:2]
    for n in ("fogo1", "fogo2", "fogo3"):                 # luz difusa: pode vir em meia resolucao
        if G[n].shape[0] != h: G[n] = np.stack([zm(G[n][..., c], (h/G[n].shape[0], w/G[n].shape[1]), order=1) for c in range(3)], -1); c = int(MURO*h/H); G[n][:, c+3:c+8] = G[n][:, c+8:c+9]
        G[n][:, :int(536*h/H)] *= .25
        tira_lampada(G[n], h/H)
    G["base"][:, :int(536*h/H)] *= 1+.45*np.clip((np.arange(h)/h*H-1230)/60, 0, 1)[:, None, None]
    h, w = G["base"].shape[:2]; G["k"] = h/H; G["y"], G["x"] = np.mgrid[0:h, 0:w].astype(np.float32)/G["k"]
    G["n1"], G["n2"], G["n3"] = ruido(512, 1), ruido(512, 2, 5), ruido(512, 3, 6)
    v = G["velho"]; G["v_lf"] = np.stack([cv2.GaussianBlur(v[..., c], (0, 0), 26*G["k"]) for c in range(3)], -1); G["v_det"] = np.clip(v/np.maximum(G["v_lf"], 1e-4), 0, 5); abre_fogo()
    G["vin"] = (1-.42*np.clip((np.hypot(G["x"]/W-.5, (G["y"]/H-.52)*1.02)-.32)/.42, 0, 1)**1.6)[..., None]
M1 = np.array([[.842479, .0784336, .0792237], [.0423283, .878469, .0791661], [.0423757, .0784336, .879142]], np.float32); M2 = np.linalg.inv(M1).astype(np.float32)
def agx(x, e=1.):
    x = np.maximum(x*2**e, 0) @ M1.T; x = np.clip((np.log2(np.maximum(x, 1e-10))+12.47393)/16.499999, 0, 1); x2 = x*x; x4 = x2*x2
    x = np.maximum(15.5*x4*x2-40.14*x4*x+31.96*x4-6.868*x2*x+.4298*x2+.1191*x-.00232, 0)**1.28; l = (x @ np.array([.2126, .7152, .0722], np.float32))[..., None]; return np.clip((l+(x-l)*1.25) @ M2.T, 0, 1)
def leve(a, s, q=4): return zm(gf(a[::q, ::q], s/q), q, order=1)[:a.shape[0], :a.shape[1]]
def leve3(a, s, q=4): return np.stack([leve(a[..., c], s, q) for c in range(3)], -1)
def camada(t, fn, sub=SUB, ab=.5):
    h, w = G["base"].shape[:2]; ac = np.zeros((h, w, 4), np.float32)
    for i in range(sub):
        sf = skia.Surface(w, h); cv = sf.getCanvas(); cv.clear(0); cv.scale(w/W, h/H); fn(cv, t+i/sub*ab/FPS); q = sf.makeImageSnapshot().toarray(colorType=B8).astype(np.float32); q[..., :3] *= q[..., 3:]/255; ac += q
    return ac/(255*sub)
# ---------- bonecos ----------
def linha(cv, p, cor, w=TR):
    a = skia.Path(); a.moveTo(*p[0]); [a.lineTo(*q) for q in p[1:]]
    cv.drawPath(a, skia.Paint(AntiAlias=True, Color=cor, Style=skia.Paint.kStroke_Style, StrokeWidth=w, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, PathEffect=skia.CornerPathEffect.Make(16*E)))
def boneco(q):
    def fn(cv, t):
        j = C.juntas(q, t); f = abs(j["c"]); tr = tuple(int(255+(v-255)*f) for v in (208, 192, 193)); T, B = skia.Color(*tr), 0xFFFFFFFF
        linha(cv, j["bl"], T); linha(cv, j["pl"], T); linha(cv, [j["ombro"], j["pesc"]], T, 23*E)
        cv.drawCircle(*j["cab"], (C.CAB_R-C.ANEL/2)*E, skia.Paint(AntiAlias=True, Color=B, Style=skia.Paint.kStroke_Style, StrokeWidth=C.ANEL*E))
        a = skia.Path(); a.moveTo(*j["quadril"]); a.quadTo(*j["meio"], *j["ombro"]); cv.drawPath(a, skia.Paint(AntiAlias=True, Color=B, Style=skia.Paint.kStroke_Style, StrokeWidth=TR, StrokeCap=skia.Paint.kRound_Cap))
        linha(cv, j["pp"], B); linha(cv, j["bp"], B)
    return fn
# ---------- fogo simulado (fogo.py) ----------
def abre_fogo():
    d = np.load(f"{P}/fogo.npz"); G["T"], G["FG"] = d["T"], d["F"]; T = G["T"].astype(np.float32)/255; m = int((MURO-FO.X0)/FO.PX); y = int((1230-FO.Y0)/FO.PX)
    a = []
    for n_, q in enumerate(T):                             # calor da cabeca do 2026 (que anda rente ao chao), do 2027 e dos pes
        ax_ = C.cab("a", n_/FPS-C.INI)[0]; c_ = int((ax_-105-FO.X0)/FO.PX); a.append([q[:, max(0, c_):m].sum(), q[:, m:].sum(), q[y:, :max(1, c_)].sum()])
    a = np.array(a); a[:, 0] /= np.median(a[int((2.0+C.INI)*FPS):int((3.0+C.INI)*FPS), 0]); a[:, 1] /= np.median(a[int((8+C.INI)*FPS):int((10+C.INI)*FPS), 1]); a[:, 2] /= np.median(a[int((2.0+C.INI)*FPS):int((3.0+C.INI)*FPS), 2])+1e-3
    G["LZ"] = gf(np.minimum(a, 1.5), (.8, 0))
def calor(q):
    """temperatura simulada ampliada para o tamanho do quadro"""
    k = G["k"]; h, w = G["base"].shape[:2]; T = cv2.GaussianBlur(G["T"][min(q, len(G["T"])-1)].astype(np.float32)/255*1.15, (0, 0), .7); e = FO.PX*k
    return np.clip(cv2.warpAffine(T, np.float32([[e, 0, FO.X0*k+e/2], [0, e, FO.Y0*k+e/2]]), (w, h), flags=cv2.INTER_CUBIC), 0, 1.15)
# ---------- cinza ----------
rg = np.random.default_rng(12); HX, HL = 338, 98; GR = 1500.
def cai(y): return T_CINZA+.10+.62*(y-1010)/360                 # de cima pra baixo o corpo se desfaz
def _cinzas():
    o = []; segs = [("cab", 9), ("tr", 7), ("bp", 7), ("bl", 5), ("pp", 9), ("pl", 7)]; pr = np.array([s[1] for s in segs], float)
    for _ in range(3400):
        n = segs[rg.choice(len(segs), p=pr/pr.sum())][0]; u, off, an = rg.random(), rg.normal(0, .28), rg.random()*6.283; tb = T_CINZA+.3
        for _ in range(3):
            j = C.juntas("a", tb)
            if n == "cab": r = (C.CAB_R-C.ANEL/2+off*C.ANEL)*E; x, y = j["cab"][0]+math.cos(an)*r, j["cab"][1]+math.sin(an)*r
            else:
                p = [j["quadril"], j["ombro"]] if n == "tr" else j[n]; i = min(len(p)-2, int(u*(len(p)-1))); f = u*(len(p)-1)-i; x, y = [p[i][c]+(p[i+1][c]-p[i][c])*f+off*TR for c in (0, 1)]
            tb = cai(y)
        tb += rg.normal(0, .045); xf = HX+rg.normal(0, 1)*HL*.52; xf = .35*(x-HX)*.5+xf; alto = 50*math.exp(-((xf-HX)/(HL*.62))**2)*rg.random()**.6; yf = CHAO+rg.uniform(-9, 9)-alto
        o.append((tb, x, y, xf, yf, rg.uniform(0, 60), math.sqrt(2*max(4, yf-y)/GR)*rg.uniform(1, 1.5), rg.uniform(1.5, 5.2)*(1.35 if alto > 12 else 1), int(rg.choice([22, 34, 48, 66, 92, 128], p=[.24, .26, .22, .15, .09, .04])), rg.random()*6.28, rg.random() < .016))
    return sorted(o, key=lambda q: q[4])
CZ = _cinzas()
def cinza(cv, t):
    for tb, x, y, xf, yf, dr, vd, r, g, a, br in CZ:
        u = (t-tb)/vd
        if u <= 0: continue
        if u >= 1: X, Y, an = xf, yf, a
        else: X, Y, an = x+(xf-x)*u**1.4+math.sin(u*7+a)*dr*.16*(1-u), y+(yf-y)*u*u, a+u*5
        c, s = math.cos(an)*r, math.sin(an)*r; p = skia.Path(); p.moveTo(X+c, Y+s*.8); p.lineTo(X-s*.8, Y+c*.7); p.lineTo(X-c*.9, Y-s*.5); p.lineTo(X+s*.6, Y-c*.75); p.close()
        cv.drawPath(p, skia.Paint(AntiAlias=True, Color=skia.Color(g, int(g*.97), int(g*.96))))
def brasa(cv, t):                                           # brasas vivas no monte, vao morrendo
    for tb, x, y, xf, yf, dr, vd, r, g, a, br in CZ:
        if br and t > tb:
            u = min(1, (t-tb)/vd); f = max(0, 1-(t-tb)/(2.2+dr*.045))*(.6+.4*math.sin(t*9+a*3))
            if f > 0: cv.drawCircle(x+(xf-x)*u**1.4, y+(yf-y)*u*u, r*.75, skia.Paint(AntiAlias=True, Color=skia.Color(255, int(70+90*f), 20, int(255*f))))
# ---------- flechas: madeira velha, penas queimadas; quando o corpo se desfaz elas caem no monte ----------
FQ = []
for n_ in range(len(C.FLE)):
    tb = T_CINZA+.3
    for _ in range(3): q_ = C.flechas(tb)[n_]; tb = cai(q_[1])
    xf, an, fund = [(268, -2.30, 10), (352, -1.42, 16), (438, -.62, 12), (392, .12, -1), (238, -2.96, 2), (414, -2.86, 5)][n_]; FQ.append((tb+.03*n_, q_, xf, an, fund))
def flecha(cv, x, y, dx, dy, c, penas):
    nx, ny = -dy, dx; P = lambda u, l: (x+dx*u+nx*l, y+dy*u+ny*l); L_ = lambda a, b, w, cor: cv.drawLine(*a, *b, skia.Paint(AntiAlias=True, Color=cor, StrokeWidth=w, StrokeCap=skia.Paint.kRound_Cap))
    L_(P(0, 0), P(c, 0), 7.5, skia.Color(74, 58, 46)); L_(P(4, -1.6), P(c-2, -1.6), 2.6, skia.Color(196, 164, 126))
    if not penas: L_(P(c, 0), P(c+8, 5), 3, skia.Color(170, 140, 105)); L_(P(c, 0), P(c+5, -5), 2.5, skia.Color(170, 140, 105)); return
    for l, cor in ((-1, (168, 48, 38)), (1, (104, 28, 26))):
        p = skia.Path(); p.moveTo(*P(c-38, 0)); p.lineTo(*P(c-29, 12*l)); p.lineTo(*P(c-19, 11*l)); p.lineTo(*P(c-17, 7*l)); p.lineTo(*P(c-13, 12*l)); p.lineTo(*P(c+3, 12.5*l)); p.lineTo(*P(c-5, 0)); p.close(); cv.drawPath(p, skia.Paint(AntiAlias=True, Color=skia.Color(*cor)))
    L_(P(c-3, 0), P(c+4, 0), 7, skia.Color(222, 210, 190))
def flechas(cv, t):
    viva = C.flechas(min(t, T_CINZA+1.2)) if t < T_CINZA+1.2 else None
    for n_, (tb, q_, xf, an, fund) in enumerate(FQ):
        if t < tb: flecha(cv, *viva[n_]); continue
        x, y, dx, dy, c, pn = q_; a0 = math.atan2(dy, dx); d_ = (an-a0+math.pi) % (2*math.pi)-math.pi; yf = CHAO+4-fund; dur = math.sqrt(2*max(10, yf-y)/1500)*1.15; u = min(1, (t-tb)/dur); a = a0+d_*u**1.3
        if u >= 1: v = t-tb-dur; a += .10*math.exp(-v*7)*math.sin(v*38)
        flecha(cv, x+(xf-x)*u, y+(yf-y)*u*u, math.cos(a), math.sin(a), c, pn)
# ---------- fagulhas: levadas pelo vento da simulacao ----------
r2 = random.Random(5)
def fagulha(cv, t):
    q = int(round((t+C.INI)*FPS-.01)); F = G["FG"]
    for _, x, y, vx, vy, u, vd, e in F[np.searchsorted(F[:, 0], q):np.searchsorted(F[:, 0], q+1)]:
        k = 1-u/vd; d = .020; cv.drawLine(float(x), float(y), float(x-vx*d), float(y-vy*d), skia.Paint(AntiAlias=True, StrokeWidth=float(e*(.45+.6*k)), StrokeCap=skia.Paint.kRound_Cap, Color=skia.Color(255, int(120+110*k), int(35+120*k*k), int(255*min(1, k*2)))))
# ---------- fumaca: fios que saem da fonte, sobem e se enrolam ----------
def fumaca(t):
    h, w = G["base"].shape[:2]; tot = np.zeros((h//2, w//2), np.float32)
    for fonte, t0, t1, forca in (("cab", T_APAGA-.08, T_CINZA+.35, 1.), ("monte", T_CINZA+.75, DUR+1, .62)):
        if t < t0: continue
        sf = skia.Surface(w//2, h//2); cv = sf.getCanvas(); cv.clear(0); cv.scale(w/W/2, h/H/2)
        for m in range(26):
            ant = None; g = m/25
            for i in range(62):
                a = i*.058; tn = t-a
                if tn < t0 or tn > t1: ant = None; continue
                if fonte == "cab": x, y, *_ = C.cab("a", tn); y -= 78
                else: x, y = HX+4, CHAO-48
                lar = 3+30*a**1.25; dob = lar*math.sin(g*2.9+a*1.9-tn*.9)+.42*lar*math.sin(g*6.1-a*2.7+tn*1.3)      # o lencol dobra sobre si
                X = x+dob+a**1.3*(24*math.sin(tn*1.9+a)+11*math.sin(tn*3.9+1))-7*a*a; Y = y-185*a+13*a*a+a*6*math.sin(g*5+tn*2)
                al = min(1, a*6)*max(0, 1-a/(2.5 if fonte == 'cab' else 3.5))**1.4*min(1, (tn-t0)*4)*forca*min(1, (t1-tn)*4)
                if ant and al > .004 and X < MURO-4: cv.drawLine(*ant, X, Y, skia.Paint(AntiAlias=True, Color=skia.Color(255, 255, 255, int(46*al)), StrokeWidth=3+4*a, StrokeCap=skia.Paint.kRound_Cap))
                ant = (X, Y)
        q = sf.makeImageSnapshot().toarray(colorType=B8)[..., 3].astype(np.float32)/255; tot += .62*gf(q, 1.7*G["k"])+.5*gf(q, 9*G["k"])
    q = np.zeros((h, w), np.float32); z = zm(tot, 2, order=1); q[:z.shape[0], :z.shape[1]] = z[:h, :w]; return q
PO = [(r2.uniform(0, W), r2.uniform(0, H), r2.uniform(-9, 9), r2.uniform(-14, 5), r2.uniform(.7, 1.9) if r2.random() < .9 else r2.uniform(3, 6), r2.uniform(0, 6.28)) for _ in range(260)]
def poeira(cv, t):
    for x, y, vx, vy, r, f in PO:
        X, Y = (x+vx*t+9*math.sin(t*.5+f)) % W, (y+vy*t+6*math.cos(t*.4+f)) % H; p = skia.Paint(AntiAlias=True, Color=skia.Color(255, 255, 255, int(220*(.55+.45*math.sin(t*1.1+f))*(1 if r < 2.5 else .2))))
        if r > 2.5: p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, r*.35))
        cv.drawCircle(X, Y, r, p)
def transf(al, m):
    """mascara redesenhada com matriz afim (sombra e reflexo)"""
    h, w = al.shape; k = G["k"]; a, b, c, d, e, f = m; yy, xx = G["y"], G["x"]; return mc(al, [(d*xx+e*yy+f)*k, (a*xx+b*yy+c)*k], order=1, cval=0)
def tremula(t, s): return 1+.05*math.sin(t*17+s)+.04*math.sin(t*29.3+s*2)+.03*math.sin(t*43+s*3)
def ss_(x, a, b): u = np.clip((x-a)/(b-a), 0, 1); return u*u*(3-2*u)
def quadro(f):
    carrega(); t = f/FPS-C.INI; k = G["k"]; h, w = G["base"].shape[:2]; X, Y = G["x"], G["y"]; col = lambda a: np.array(a, np.float32)
    ax, ay, adx, _ = C.cab("a", t); bx, by, bdx, _ = C.cab("b", t); fA, fB, fP = (float(v) for v in G["LZ"][min(f, len(G["LZ"])-1)])
    pes_ = 1-ss(t, 6.0, 7.4); clar = math.exp(-(t-T_FOGO)*5.5) if t >= T_FOGO else 0
    # ---- cenario
    L = G["base"]*1.0
    if fB > 0:
        pos = (640, 840, 1060); q = np.interp(bx, pos, (0, 1, 2)); i = min(1, int(q)); u = q-i; L = L+(G[f"fogo{i+1}"]*(1-u)+G[f"fogo{i+2}"]*u)*1.15*(fB*max(.0, 1-max(0, bx-1080)/420)+clar*.9)
    jA = C.juntas("a", t); pxa = .5*ax+.5*(jA["quadril"][0]+60)-60; V = G["v_lf"]
    if abs(pxa-C.XA) > 3: V = cv2.warpAffine(V, np.float32([[1, 0, (pxa-C.XA)*k], [0, 1, 0]]), (w, h), borderMode=cv2.BORDER_CONSTANT)*(X < MURO-4)[..., None]
    L = L+V*G["v_det"]*(.55*fA+.45*fP)
    dirt = X > MURO+4; esq = X < MURO-4
    # ---- bonecos
    vivoA = t < T_CINZA+1.3; ca = camada(t, boneco("a"))[..., 3] if vivoA else np.zeros((h, w), np.float32); cb = camada(t, boneco("b")); ab = cb[..., 3]
    if vivoA:
        ca = ca*esq
        if t > T_CINZA:
            n = mc(G["n2"], [(Y*.9) % 512, (X*.9) % 512], order=1, mode="wrap"); lim = 1010+360*(t-T_CINZA-.10)/.62; ca = ca*np.clip((Y+n*34-lim)/5+.5, 0, 1)
    # sombra e reflexo do 2027 no piso
    ref = transf(ab, (1, 0, 0, 0, -1, 2*CHAO+2)); dy = np.clip((Y-CHAO)/420, 0, 1); ref = (leve(ref, 4*k, 2)*(1-dy)+leve(ref, 20*k)*dy)*(Y > CHAO-4)*dirt*np.clip(1-dy*1.05, 0, 1)*.42
    som = transf(ab, (1, -4.2, 4.2*CHAO, 0, -9., 10.*CHAO+0)); som = leve(som, 9*k)*(Y <= CHAO+10)*dirt
    quente = min(1, fB); L = L*(1-.50*(1-.75*quente)*np.clip(som*1.2, 0, 1)[..., None])
    j = C.juntas("b", t); pex = (j["pp"][2][0]+j["pl"][2][0])/2; la = 74+abs(j["pp"][2][0]-j["pl"][2][0])*.6; cont = np.exp(-((X-pex)/la)**2-((Y-CHAO)/11)**2)*dirt; L = L*(1-.62*cont[..., None])
    if t < T_CINZA+.9: 
        baixo = [jA[n_][i_] for n_ in ("pp", "pl", "bp", "bl") for i_ in (1, 2)]+[jA["quadril"], jA["ombro"]]; so = 0
        for x_, y_ in baixo: d_ = CHAO-y_; so = so+np.exp(-((X-x_)/(46+d_*.35))**2-((Y-CHAO+1)/(9+d_*.05))**2)*math.exp(-d_/60)
        L = L*(1-.72*(np.clip(so, 0, 1)*esq*(1-ss(t, 7.9, 8.6)))[..., None])
    else: pass
    corB = col((.95, .98, 1.06))*(1-.55*quente)+col((1.18, .92, .70))*.55*quente
    L = L*(1-.55*ref[..., None])+ref[..., None]*corB*.55
    if fB > 0: rx = bx+6*math.sin(t*9); L = L+((np.exp(-((X-rx)/(62+(1920-Y)*.12))**2)*ss_(Y, 1500, 1960)*.95+np.exp(-((X-rx)/210)**2)*ss_(Y, 1400, 1900)*.16)*dirt*fB)[..., None]*col((1.25, .62, .20))
    # brilho do ar em volta das chamas
    fu_, an = C.furo(t), C.anel(t); yc = min(ay, by)-76; Tq = calor(f)
    if fu_ > .01:                                          # a labareda derrete um rasgo na parede de luz
        dist = np.abs(Y-yc)/(96*fu_+1)+.10*mc(G["n1"], [(Y*2) % 512, (X*2+t*60) % 512], order=1, mode="wrap"); lin = np.abs(X-MURO) < 9; m = np.clip((1-dist)*5, 0, 1)*lin*ss(fu_, .03, .25); e = int(16*k); L = L*(1-m[..., None])+np.roll(L, -e, 1)*m[..., None]*.8
        bo = np.exp(-((dist-1)/.10)**2)*np.exp(-((X-MURO)/11)**2)*min(1, fu_*1.5)*ss(fu_, .03, .3); L = L+bo[..., None]*col((5, 1.5, .25)); L = L+(np.exp(-((dist-1)/.30)**2)*np.exp(-((X-MURO)/34)**2)*fu_)[..., None]*col((.9, .28, .05))
    # calor distorce o ar acima das chamas
    q4 = cv2.resize(Tq, (w//4, h//4), interpolation=cv2.INTER_AREA); hz = np.roll(cv2.GaussianBlur(q4, (0, 0), sigmaX=9*k, sigmaY=22*k), -int(22*k), 0); hz = np.clip(cv2.resize(hz, (w, h))*3.0, 0, 1)
    if hz.max() > .02:
        nx = mc(G["n1"], [(Y*1.5+t*330) % 512, (X*1.3) % 512], order=1, mode="wrap"); mx, my = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)); L = cv2.remap(L.astype(np.float32), mx+nx*hz*6.5*k, my+nx*hz*3*k, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    fogo = FO.cor(Tq)
    halo = (leve3(fogo, 26*k)*.30+leve3(fogo, 90*k, 8)*.55)*(1+.0)
    halo[:, :int(MURO*k)] *= .55 if fB > 0 else 1
    L = L.astype(np.float32)+halo
    if clar > .01: d2 = np.hypot(X-600, Y-900); L += (np.exp(-(d2/230)**2)*1.5*clar*np.where(X < MURO, .35, 1))[..., None]*col((1, .62, .28))
    fu = fumaca(t) if t > T_APAGA-.1 else None
    if fu is not None: L = L*(1-.35*np.clip(fu, 0, 1)[..., None])+fu[..., None]*(col((.30, .35, .43))+col((.10, .05, .02))*quente)*.75
    fagu = camada(t, fagulha, 3); L += leve(fagu[..., 3], 16*k)[..., None]*col((1, .42, .10))*1.3
    # luz ondula no muro onde as maos tocam
    for q, tm in (("a", .40), ("b", 2.05), ("b", T_FOGO), ("b", 7.40)):
        u = t-tm
        if 0 < u < 1.1: r = 900*u; L += (np.exp(-((np.abs(Y-1085)-r)/70)**2)*np.exp(-(X-MURO)**2/90)*(1-u/1.1)*(3 if tm == T_FOGO else 1.2))[..., None]*col((.8, .9, 1))
    # ---- 2026: carvao
    n = mc(G["n3"], [((Y-ay)*1.9) % 512, ((X-ax)*1.9) % 512], order=1, mode="wrap") if vivoA else 0
    antes = L; Lc = L
    # chama atras do corpo
    Lc = Lc*(1-.75*np.clip(np.clip(Tq*2.2, 0, 1), 0, 1)[..., None])+fogo*1.0
    def poe_flechas(Lc, forca=1.):
        fl = camada(t, flechas, 3); m_ = fl[..., 3:]*esq[..., None]; d_ = np.hypot(X-ax, Y-ay); so_ = np.clip(fl[..., 3]-shift(gf(fl[..., 3], 1.5*k), (3*k, 2*k), order=1), 0, 1)[..., None]
        lz = (col((.62, .72, .90))*.42)[None, None]+(np.exp(-(d_/250)**2)*1.5*min(1.2, fA))[..., None]*col((1.5, .80, .36)); lz = lz+(ss(t, T_FOGO-.3, T_FOGO+.2)*.20)*col((1.2, .8, .5)); return Lc*(1-m_)+(np.clip(fl[..., :3], 0, 1)**2.0*lz*2.1*(1+so_))*esq[..., None]
    if t < T_CINZA+.1: Lc = poe_flechas(Lc)
    if vivoA:
        dp = np.min([np.hypot(X-p_[2][0]-(p_[3][0]-p_[2][0])*u_, Y-p_[2][1]-(p_[3][1]-p_[2][1])*u_) for p_ in (jA["pp"], jA["pl"]) for u_ in (0, .5, 1)], 0); fr = 34-48*ss(t, .5, 6.6)-8*n; cru = np.clip((fr-dp)/9+.5, 0, 1)*(t < 9)              # so os pes ainda sao brancos
        bd = lambda sx, sy, s: np.clip(ca-shift(gf(ca, s*k), (sy*k, sx*k), order=1), 0, 1)*ca; frio = bd(-5, 1, 2.2); topo = bd(1, 6, 2.2); d = np.hypot(X-ax, Y-ay)
        base = .030+.018*n+.028*np.clip(n-.25, 0, 1); c = np.repeat(base[..., None], 3, -1)*col((1, .97, .95)); c += frio[..., None]*col((.55, .68, .85))*.85+bd(4, -1, 2.0)[..., None]*col((.26, .33, .45))*.42
        c += (topo+frio*.5)[..., None]*col((1.7, .62, .16))*min(1.2, fA)*np.exp(-(d/230)**2)[..., None]
        viva = (1-ss(t, 6.4, 7.6))*.9+.10+.9*ss(t, T_CINZA-.25, T_CINZA+.15); fio = np.exp(-(n/.045)**2)*np.clip(mc(G["n1"], [(Y*.8+40) % 512, (X*.8-t*9) % 512], order=1, mode="wrap")+.25, 0, 1); c += fio[..., None]*col((1.6, .34, .05))*viva*.62*(.8+.2*math.sin(t*5))
        c += (np.exp(-((dp-fr-5)/12)**2)*pes_*(fr > -14))[..., None]*col((2.4, .75, .10))
        c = c*(1-cru[..., None])+cru[..., None]*(col((.80, .74, .66))+col((.5, .16, .02))*pes_)*(1-.92*ss(t, 6.6, 7.6))
        if t > T_CINZA: c += (np.clip(1-np.abs(ca-.5)*2, 0, 1)*2.0)[..., None]*col((1.6, .42, .06))
        Lc = Lc*(1-ca[..., None])+c*ca[..., None]
    if t > T_CINZA:
        cz = camada(t, cinza, 3 if t < 9.6 else 1); mo = ss(t, 8.1, 8.9); s = np.exp(-((X-HX)/118)**2-((Y-CHAO-6)/17)**2)*mo*.75; Lc = Lc*(1-s[..., None])
        q = np.clip(cz[..., :3], 0, 1)**2.2; lz = 1.5+1.2*np.clip((X-HX)/90, -.7, 1)*.6; Lc = Lc*(1-cz[..., 3:])+q*lz[..., None]*col((.92, .97, 1.08))
        Lc = poe_flechas(Lc)
        if t < 13.5: b = camada(t, brasa, 1); Lc = Lc+b[..., :3]*col((1.5, .8, .3))+leve(b[..., 3], 11*k)[..., None]*col((1, .30, .05))*.75
        pz = ss(t, 8.0, 8.5)*(1-ss(t, 8.6, 10.6))
        if pz > 0: u = t-8.0; nv = mc(G["n1"], [(Y*.8+u*30) % 512, (X*.6) % 512], order=1, mode="wrap"); Lc += (np.exp(-((X-HX)/(130+70*u))**2-((Y-CHAO+20+18*u)/(36+22*u))**2)*np.clip(.55+.6*nv, 0, 1.4)*pz*.10*esq)[..., None]*col((.85, .93, 1.05))
    o = agx(Lc.astype(np.float32), 1.0); l = np.clip(o-.74, 0, 1); o = 1-(1-o)*(1-np.clip(leve3(l, 12*k)*.35+leve3(l, 42*k)*.42+leve3(l, 110*k, 8)*.40, 0, 1)*.75); o *= G["vin"]
    # ---- 2027: exatamente o boneco branco, com volume leve e luz quente quando aceso
    ab = ab*(X > MURO-2); e = 6*k; sm = np.clip(ab-shift(gf(ab, 2*k), (.3*e, -e), order=1), 0, 1)*ab
    d = np.hypot(X-bx, Y-by+60); pt = np.exp(-(d/330)**2)*min(1, fB); luz = col((.97, .985, 1))[None, None]*(1-pt[..., None])+col((1.03, .985, .925))*pt[..., None]
    cor = cb[..., :3]*luz*(1-.17*sm[..., None]*col((1, .95, .9))); inc = np.clip(1-(Y-by)/2600, .9, 1); o = 1-(1-o)*(1-(leve(ab, 22*k)*.13)[..., None]*luz); o = o*(1-ab[..., None])+np.clip(cor*inc[..., None], 0, 1)
    if an > 0 and t < 6.4:
        a_ = np.abs(np.angle(np.exp(1j*(np.arctan2(Y-by, X-bx)-(math.pi+.35))))); fr_ = an*math.pi*1.1; q = np.clip((fr_-a_)*5, 0, 1)*(np.hypot(X-bx, Y-by) < C.CAB_R*E+6)*ab*(1-ss(t, T_FOGO+.1, 6.2)); bor = np.exp(-((a_-fr_)/.16)**2)*(np.hypot(X-bx, Y-by) < C.CAB_R*E+6)*ab*(an < 1)
        nb = .75+.35*mc(G["n2"], [(Y-by)*2.2 % 512, (X-bx)*2.2 % 512], order=1, mode="wrap"); q = np.clip(q*nb, 0, 1)[..., None]; o = o*(1-q)+q*(col((1, .52, .16))*(1-ss(t, T_FOGO, 5.4))+col((1, .80, .55))*ss(t, T_FOGO, 5.4)); o = np.clip(o+bor[..., None]*col((1, .85, .5)), 0, 1.2); hl = leve((q[..., 0]+bor)*.9, 14*k)[..., None]*col((1, .42, .10))*.55; o = 1-(1-np.clip(o, 0, 1))*(1-hl)
    # a chama tambem passa na frente do anel, porque nasce dentro da cabeca
    pegando = math.sin(math.pi*an) if 0 < an < 1 else 0
    fz = agx(fogo.astype(np.float32), .55); anel = np.exp(-((np.hypot(X-bx, Y-by)-(C.CAB_R-C.ANEL/2)*E)/(C.ANEL*E*.62))**4); mk = np.clip(Tq*2, 0, 1)[..., None]*(1-.88*anel*(1-.8*pegando))[..., None]*(.62*(np.hypot(X-bx, Y-by) < 120)+.4*(np.hypot(X-ax, Y-ay) < 100))[..., None]; pp = C.puxa(t); mk = np.maximum(mk, (np.clip(Tq*1.6-.25, 0, 1)*1.5*pp*np.exp(-np.maximum(0, np.abs(X-MURO)-70)**2/60**2))[..., None]); o = o*(1-mk*.6)+fz*mk*.6+fz*mk*.25*(1-o)
    lz = leve3(o, 14*k); po = camada(t, poeira, 1)[..., 3:]; o = o+po*np.clip(lz*1.7-.12, 0, .8)*(1-np.clip(ab+ca, 0, 1)[..., None])*(1-o); o = 1-(1-o)*(1-np.clip(fagu[..., :3]*1.5, 0, 1)); o = np.clip(o, 0, 1)
    # ---- camera e letras
    z = 1.0+.055*ss(t, -3.6, 4.3)+.055*clar-.030*ss(t, 5.0, 6.6)+.022*ss(t, 6.8, 9)-.037*ss(t, 9.6, 11.5); cx, cy = 540, 1040; tr = 9*clar*math.sin((t-T_FOGO)*62) if clar else 0
    o = np.clip(o+(np.random.default_rng(f).normal(0, 1, o.shape[:2])*.010)[..., None], 0, 1); rgba = np.dstack([(o*255+.5).astype(np.uint8), np.full((h, w), 255, np.uint8)]); im = skia.Image.fromarray(np.ascontiguousarray(rgba), colorType=B8)
    sf = skia.Surface(W, H); cv = sf.getCanvas(); cv.save(); cv.translate(cx, cy+tr); cv.scale(z, z); cv.translate(-cx, -cy); cv.drawImageRect(im, skia.Rect.MakeWH(W, H), skia.SamplingOptions(skia.CubicResampler.CatmullRom())); cv.restore()
    letras(cv, t, min(1, C.altB(t)), clar); return sf.makeImageSnapshot().toarray(colorType=B8)[:, :, :3]
_f = {}
def tx(cv, s, arq, z, x, y, a, cor, tr=0., grad=False, brilho=None):
    if a <= 0: return
    if (arq, z) not in _f: q = skia.Font(skia.Typeface.MakeFromFile(arq), z); q.setSubpixel(True); _f[arq, z] = q
    ft = _f[arq, z]; lg = [ft.measureText(c)+tr for c in s]; x -= (sum(lg)-tr)/2; b = skia.TextBlob.MakeFromPosText(s, [skia.Point(x+sum(lg[:i]), y) for i in range(len(s))], ft); bl = lambda q: skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, q)
    cv.drawTextBlob(b, 0, z*.03, skia.Paint(AntiAlias=True, Color=skia.Color(0, 0, 0, int(150*a)), MaskFilter=bl(max(5, z*.12))))
    if brilho: cv.drawTextBlob(b, 0, 0, skia.Paint(AntiAlias=True, Color=skia.Color(*brilho[0], int(255*a*brilho[1])), MaskFilter=bl(z*.24)))
    p = skia.Paint(AntiAlias=True, Color=skia.Color(*cor, int(255*a)))
    if grad: p.setShader(skia.GradientShader.MakeLinear([skia.Point(0, y-z*.72), skia.Point(0, y)], [skia.Color(*cor), skia.Color(*(int(v*.68) for v in cor))])); p.setAlphaf(a)
    cv.drawTextBlob(b, 0, 0, p)
def letras(cv, t, fB, clar):
    mor = ss(t, 6.4, 7.5); q = min(1, fB); m = lambda a, b, u: tuple(int(x+(y-x)*u) for x, y in zip(a, b)); BR, OU = (255, 250, 242), (255, 206, 128)
    tx(cv, "2026", IMP, 150, 270, 330, 1-.55*mor, m(BR, (168, 176, 190), mor), 4, True)
    tx(cv, "2027", IMP, 150, 810, 330, 1, m(BR, OU, .75*q), 4, True, ((255, 140, 40), min(1, .30*q+.6*clar)))
    a = ss(t, T_CINZA+.75, T_CINZA+1.25); tx(cv, "DEIXA AS CINZAS.", BAS, 46, 270, 404, a*.92, (212, 217, 227), 4)
    a = ss(t, 10.0, 10.3); tx(cv, "LEVE O FOGO.", BAS, 46, 810, 404, a, (255, 226, 176), 4, False, ((255, 140, 40), .5))
def by_(f): return np.ascontiguousarray(quadro(f)).tobytes()
if __name__ == "__main__":
    if OUT.endswith(".png"):
        from PIL import Image
        fs = [round((float(x)+C.INI)*FPS) for x in sys.argv[3].split(",")]; lg = int(sys.argv[4]) if len(sys.argv) > 4 else 400; al = lg*16//9
        with Pool(4) as p: q = p.map(quadro, fs, 1)
        n = min(6, len(fs)); o = Image.new("RGB", (n*(lg+4), -(-len(fs)//n)*(al+4)))
        for i, a in enumerate(q): o.paste(Image.fromarray(a).resize((lg, al), Image.LANCZOS), (i%n*(lg+4), i//n*(al+4)))
        o.save(OUT); sys.exit()
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1080x1920", "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
    with Pool(4) as p:
        for q in p.imap(by_, range(round(FPS*DUR)), 2): ff.stdin.write(q)
    ff.stdin.close(); sys.exit(ff.wait())
