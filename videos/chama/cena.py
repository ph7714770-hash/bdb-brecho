"""Movimento dos dois bonecos. A = 2026 (queimado, olha p/ direita), B = 2027 (branco, olha p/ esquerda e depois anda p/ direita)."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "duas-dores"))
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from boneco import ang, CAB_R, ANEL, TRACO, TRONCO, BRACO, ANTEB, COXA, CANELA, PE
E, CHAO, MURO = 1.15, 1372, 540
FPS, DUR = 30, 15.0
INI = 1.75                                                # segundos de video antes do tempo 0 da cena (a caminhada do 2026)
FIM = DUR-INI
XA, XB, L = 372, 745, (COXA+CANELA)*E
T_TOCA = 3.72                                             # a labareda alcanca a cabeca do 2027
T_FOGO, T_APAGA, T_CINZA, T_VIRA, T_ANDA = 4.42, 6.65, 7.75, 9.95, 10.95
def ss(x, a, b): u = min(1, max(0, (x-a)/(b-a))); return u*u*(3-2*u)
# ---- atuacao: cada parte do corpo tem as proprias chaves (tempo, valor) e a propria massa (mola), entao nada para nem chega junto
# hx,h quadril (frente, altura) | tr tronco | cu curva | ca cabeca | b1,b2 braco perto | c1,c2 braco longe | w,my mao no muro
KA = dict(
 hx=[(-1.8, -62), (.22, -86), (.50, -100), (.95, -62), (1.7, -42), (2.4, -44), (3.10, -58), (3.40, -80), (3.68, -67), (4.0, -71), (4.36, -69), (4.78, -56), (5.4, -52), (6.45, -49), (6.86, -78), (7.02, -76), (7.36, -112), (7.62, -122), (8.4, -150)],
 h=[(-1.8, 180), (.15, 176), (.50, 156), (.95, 177), (1.7, 174), (2.4, 178), (3.10, 173), (3.40, 184), (3.68, 172), (4.36, 171), (4.78, 178), (5.4, 173), (6.2, 170), (6.50, 176), (6.86, 148), (7.02, 154), (7.36, 126), (7.62, 112), (8.4, 88)],
 tr=[(-1.8, 31), (.18, 36), (.50, 47), (.95, 37), (1.7, 34), (2.4, 36), (3.10, 41), (3.40, 33), (3.68, 45), (4.36, 43), (4.80, 29), (5.4, 35), (6.15, 39), (6.50, 30), (6.86, 41), (7.02, 38), (7.40, 48), (8.4, 60)],
 cu=[(-1.8, 8), (.50, 13), (1.0, 8), (3.10, 10), (3.40, 3), (3.70, 10), (4.4, 9), (4.8, 5), (5.5, 9), (6.5, 7), (7.4, 14), (8.4, 20)],
 ca=[(-1.8, 6), (.10, 4), (.52, 17), (1.05, -7), (1.7, -4), (2.3, -9), (3.10, 5), (3.40, -17), (3.70, -4), (4.36, -3), (4.85, -23), (5.35, -10), (5.85, -22), (6.45, -9), (6.80, 10), (7.05, 5), (7.5, 26), (8.4, 36)],
 b1=[(-1.8, 14), (.10, 30), (.42, 62), (1, 60), (6.5, 58), (7.4, 52), (8.4, 40)], b2=[(-1.8, 40), (.10, 66), (.42, 92), (1, 90), (6.5, 88), (7.4, 74), (8.4, 60)],
 c1=[(-1.8, 2), (.12, 0), (.50, 34), (.95, 6), (2.4, 4), (3.10, 0), (3.40, -20), (3.72, 2), (4.36, -4), (4.80, 26), (5.4, 8), (6.45, 4), (6.86, 20), (7.4, 0), (8.4, -6)], c2=[(-1.8, 30), (.12, 28), (.50, 66), (.95, 38), (2.4, 36), (3.10, 28), (3.40, 12), (3.72, 34), (4.36, 26), (4.80, 64), (5.4, 36), (6.45, 30), (6.86, 46), (7.4, 18), (8.4, 10)],
 w=[(.12, 0), (.40, 1), (20, 1)], my=[(.40, 1074), (.62, 1088), (2.4, 1085), (5.4, 1089), (6.5, 1096), (6.86, 1120), (7.4, 1156), (8.4, 1215)])
KB = dict(
 hx=[(-1.8, 0), (.42, 0), (.66, -15), (1.15, -4), (2.0, -3), (2.45, -9), (3.02, -45), (3.45, -50), (3.68, -45), (3.9, -53), (4.38, -51), (4.68, -108), (4.98, -96), (5.35, -92), (5.9, -84), (6.7, -82), (7.36, -7), (8.0, -4), (8.8, -9), (9.35, -2), (9.95, 0), (20, 0)],
 h=[(-1.8, 207), (.42, 207), (.66, 199), (1.15, 206), (2.0, 205), (2.45, 203), (3.02, 190), (3.9, 188), (4.38, 185), (4.64, 196), (4.90, 172), (5.30, 199), (5.9, 206), (6.7, 204), (7.36, 203), (8.8, 201), (9.35, 205), (9.95, 208), (20, 208)],
 tr=[(-1.8, 1), (-.55, 1), (-.25, -1), (.42, 0), (.66, -8), (1.15, 5), (1.6, 11), (2.0, 17), (2.45, 14), (3.02, 39), (3.45, 41), (3.68, 38), (3.9, 44), (4.38, 46), (4.66, 6), (4.92, 21), (5.35, 3), (5.9, -1), (6.4, 3), (6.75, 7), (7.4, 21), (7.9, 18), (8.8, 25), (9.35, 11), (9.95, -1), (10.45, -4), (10.9, 5), (11.6, 7), (12.4, 5), (20, 5)],
 cu=[(-1.8, 1), (.66, -3), (1.2, 2), (2, 4), (3, 7), (4.38, 9), (4.66, -3), (4.95, 7), (5.4, 0), (6.4, 2), (7.4, 6), (8.8, 9), (9.4, 5), (9.95, -1), (10.5, -4), (11.5, 0), (20, 0)],
 ca=[(-1.8, 3), (-.75, 2), (-.42, -7), (.42, -4), (.68, -11), (1.15, 11), (1.6, 6), (2.05, 1), (2.45, 7), (3.02, 5), (3.5, 10), (3.72, 2), (3.95, 8), (4.38, 9), (4.68, -28), (4.95, 4), (5.35, -13), (5.9, 15), (6.45, 17), (6.75, 2), (7.4, 17), (7.9, 13), (8.8, 27), (9.35, 20), (9.95, 2), (10.5, -8), (11, 0), (12, -3), (20, -3)],
 b1=[(-1.8, -5), (.42, -5), (.66, 14), (1.1, 6), (1.45, 34), (2.0, 70), (4.38, 70), (4.68, 118), (5.0, 48), (5.35, 22), (5.9, 42), (6.45, 46), (6.8, 34), (7.35, 70), (8.9, 66), (9.4, 10), (9.95, -4), (20, -4)], b2=[(-1.8, 7), (.42, 8), (.66, 46), (1.1, 26), (1.45, 84), (2.0, 88), (4.38, 88), (4.68, 134), (5.0, 86), (5.35, 58), (5.9, 104), (6.45, 112), (6.8, 80), (7.35, 88), (8.9, 86), (9.4, 30), (9.95, 7), (20, 7)],
 c1=[(-1.8, 7), (.42, 7), (.66, 20), (1.15, 5), (2.0, -5), (2.45, 0), (3.02, 16), (3.9, 13), (4.38, 20), (4.66, 78), (4.98, -34), (5.35, 8), (5.95, 36), (6.45, 39), (6.8, 6), (7.4, 0), (8.8, 5), (9.95, 4), (20, 4)], c2=[(-1.8, 18), (.42, 18), (.66, 44), (1.15, 20), (2.0, 13), (2.45, 24), (3.02, 44), (3.9, 40), (4.38, 52), (4.66, 118), (4.98, -4), (5.35, 34), (5.95, 98), (6.45, 106), (6.8, 34), (7.4, 14), (8.8, 22), (9.95, 11), (20, 11)],
 w=[(1.16, 0), (1.48, .50), (1.72, .42), (1.98, 1), (4.44, 1), (4.55, 0), (6.98, 0), (7.40, 1), (8.95, 1), (9.22, 0), (20, 0)], my=[(1.4, 1050), (1.98, 1078), (2.2, 1086), (3, 1090), (4.4, 1085), (6.9, 1070), (7.40, 1084), (8.4, 1092), (9.0, 1108), (20, 1108)])
# ---- passos: (tira do chao, pisa, destino, altura, arrasta)
PA = dict(p0=-398., l0=-330., p=[(-1.70, -1.24, -262, 20, 0), (-.80, -.36, -96, 22, 0), (.06, .30, 12, 13, 0)], l=[(-1.24, -.74, -184, 9, 1), (-.30, .10, -70, 8, 1), (.44, .78, -22, 9, 1)])
_pb = [("l", 11.00, 11.52, 66), ("p", 11.45, 11.93, 178), ("l", 11.87, 12.33, 296), ("p", 12.28, 12.73, 418), ("l", 12.68, 13.12, 542), ("p", 13.07, 13.50, 666)]
PB = dict(p0=6., l0=-6., p=[(4.56, 4.84, -66, 15, 0), (7.02, 7.42, 8, 12, 0), (10.12, 10.36, 7, 9, 0)]+[(a, b, x, 21, 0) for k, a, b, x in _pb if k == "p"], l=[(2.48, 2.96, -104, 14, 0), (4.86, 5.16, -124, 12, 0), (6.66, 7.08, -14, 14, 0), (10.42, 10.68, -7, 9, 0)]+[(a, b, x, 21, 0) for k, a, b, x in _pb if k == "l"])
def _pe(k, st, t):
    """tornozelo (x, altura, inclinacao do pe): calcanhar sai primeiro, ponta por ultimo; toca com o calcanhar e assenta"""
    x = st[k+"0"]; LP = PE*E
    for a, b, x1, alto, arr in st[k]:
        anda_ = abs(x1-x) > 45; fr = 1 if x1 >= x else -1; rol = math.radians((34 if anda_ and fr > 0 else 9)*(1-.35*arr)); tq = (0 if arr else -17*fr if fr > 0 else 14) if anda_ else 0
        if t >= b+.10: x = x1; continue
        if t >= b: u = (t-b)/.10; g = math.radians(tq)*(1-u*u*(3-2*u)); return x1, max(0, math.sin(max(0, g))*LP), g
        if t < a-.17: return x, 0, 0
        if t < a: u = (t-a+.17)/.17; g = rol*u*u; return x+LP*(1-math.cos(g)), LP*math.sin(g), g
        u = (t-a)/(b-a); xa, ha = x+LP*(1-math.cos(rol)), LP*math.sin(rol); m = u*u*u*(u*(6*u-15)+10); m = .45*(u*u*(3-2*u))+.55*m if arr else m; hb = max(0, math.sin(math.radians(max(0, tq)))*LP)
        return xa+(x1-xa)*m, ha*(1-u)**1.5+hb*u+alto*math.sin(math.pi*u**.8), rol*(1-min(1, u*1.25))**1.0*(1+.5*math.sin(math.pi*u))*1.+math.radians(tq)*ss(u, .55, 1)+(math.radians(20)*math.sin(math.pi*u) if arr else 0)
    return x, 0, 0
HZ = 240; _T = np.arange(int((DUR+1)*HZ))/HZ-INI; _N = len(_T); _ss = lambda a, b: np.array([ss(t, a, b) for t in _T])
def _curva(k, adianta): return PchipInterpolator(*zip(*k), extrapolate=False)(np.clip(_T+adianta, k[0][0], k[-1][0]))
def _mola(alvo, w, z, forca=None):
    y = np.empty(_N); p, v = alvo[0], 0.; d = 1/HZ
    for i in range(_N): v += (w*w*(alvo[i]-p)-2*z*w*v+(0 if forca is None else forca[i]))*d; p += v*d; y[i] = p
    return y
def _lento(seed, f):                                       # deriva organica, nunca igual, nunca parada
    r = np.random.default_rng(seed); n = int((DUR+4)*f)+4; return PchipInterpolator(np.arange(n)/f-INI-1, r.uniform(-1, 1, n))(_T)
def _acel(x): return gaussian_filter1d(np.gradient(np.gradient(x, 1/HZ), 1/HZ), HZ*.025)
#        massa de cada parte: (rapidez, amortecimento, atraso em relacao ao quadril)
ML = dict(hx=(13, .72, .03), h=(15, .62, .03), tr=(13, .62, 0), cu=(11, .55, -.03), ca=(12, .46, -.07), b1=(12, .55, -.03), b2=(12, .42, -.09), c1=(9, .42, -.05), c2=(9, .36, -.12), w=(30, .9, 0), my=(16, .8, 0))
def _atua(q):
    K, st = (KA, PA) if q == "a" else (KB, PB); sd = 10 if q == "a" else 40; M = {c: _curva(K[c], 2*ML[c][1]/ML[c][0]+ML[c][2]) for c in ML}
    pp, pl = (np.array([_pe(k, st, t) for t in _T]) for k in "pl"); meio = gaussian_filter1d((pp[:, 0]+pl[:, 0])/2, HZ*.13, mode="nearest"); dif = gaussian_filter1d(pp[:, 0]-pl[:, 0], HZ*.03, mode="nearest")
    an = 1-_ss(.10, .42) if q == "a" else _ss(10.95, 11.25)          # quanto esta andando
    M["hx"] = M["hx"]*(1-an)+(meio+(-14 if q == "a" else 10))*an
    amp = (.15 if q == "a" else .20)*an; M["b1"] += -dif*amp; M["b2"] += -dif*amp*1.05+np.maximum(0, -dif)*amp*.35; M["c1"] += dif*amp; M["c2"] += dif*amp*1.05+np.maximum(0, dif)*amp*.35
    M["tr"] += an*np.abs(dif)*.02+(an*dif*.022 if q == "a" else 0)                    # o 2026 manca: cai pra frente num passo e nao no outro
    # respiracao: o 2026 ofega e vai parando, o 2027 e calmo e puxa o ar no susto
    if q == "a": fr = np.interp(_T, [-1.8, .5, 1.5, 3, 4.6, 5.6, 6.5, 7], [1.15, 1.5, 1.3, 1.1, 1.0, .75, .5, .4]); fo = np.interp(_T, [-1.8, .4, 1, 3, 3.5, 4.4, 5, 6, 6.7, 7.2], [.6, 1.1, 1.2, .8, .3, .4, 1., .7, .5, 0])
    else: fr = np.interp(_T, [-1.8, .4, .8, 2, 4.4, 5, 6, 7, 10], [.30, .34, .6, .42, .5, 1.1, .7, .4, .32]); fo = np.interp(_T, [-1.8, .4, .8, 2, 4.4, 4.9, 6, 7, 10.8, 11.3], [.8, .8, 1.2, .8, .6, 1.8, 1.2, .8, .9, .3])
    ar = np.sin(np.cumsum(fr)/HZ*2*np.pi); ar = (ar+.25*np.sin(2*np.cumsum(fr)/HZ*2*np.pi+.6))*fo
    M["cu"] -= 1.8*ar; M["tr"] -= 1.3*ar; M["h"] += 1.6*ar; M["b1"] += 1.4*ar; M["c1"] += 1.8*ar; M["ca"] += .9*np.roll(ar, int(.09*HZ))
    vivo = 1-.6*an; k = 1.5 if q == "a" else 1.
    for c, a, f in (("hx", 4.0, .55), ("h", 1.6, .8), ("tr", 1.7, .6), ("ca", 2.6, .75), ("c1", 3., .5), ("c2", 5., .65), ("b1", 2., .5), ("b2", 3., .6)): M[c] = M[c]+a*k*vivo*_lento(sd+len(c)*7+ord(c[0]), f)
    if q == "a":                                          # joelhos falham de leve, sem vibrar
        for t0, g in ((1.42, 7), (2.12, 5), (5.05, 9), (5.95, 12)): u = np.clip(_T-t0, 0, None); M["h"] -= g*np.sin(np.minimum(np.pi, u*9))*np.exp(-u*1.5); M["tr"] += g*.35*np.sin(np.minimum(np.pi, u*8))
    # cada pisada comprime o corpo
    for k_ in "pl":
        for a, b, x1, alto, arr in st[k_]: u = np.clip(_T-b, 0, None); M["h"] -= (7 if abs(x1) > 0 else 3)*np.exp(-u*9)*np.sin(np.minimum(u*13, np.pi))*(1.35 if q == "a" and k_ == "p" else 1)
    V = {c: _mola(M[c], *ML[c][:2]) for c in ("hx", "h")}; LL = (L*.988)**2
    teto = np.min([np.sqrt(np.maximum(1600, LL-(p[:, 0]-V["hx"])**2))+p[:, 1] for p in (pp, pl)], 0); e = teto-V["h"]; V["h"] = gaussian_filter1d(teto-(np.logaddexp(0, e/3.)*3.), HZ*.018, mode="nearest"); V["h"] = np.minimum(V["h"], teto)
    V["tr"] = _mola(M["tr"], *ML["tr"][:2]); V["cu"] = _mola(M["cu"], *ML["cu"][:2])
    ox = V["hx"]+np.sin(np.radians(V["tr"]))*TRONCO*E; oy = V["h"]+np.cos(np.radians(V["tr"]))*TRONCO*E; ax, ay = _acel(ox), _acel(oy); livre = 1-np.clip(_curva(K["w"], 0), 0, 1)
    V["ca"] = _mola(M["ca"], *ML["ca"][:2], forca=np.clip(-ax*.10, -500, 500))                    # a cabeca fica pra tras e depois alcanca
    V["b1"] = _mola(M["b1"], *ML["b1"][:2], forca=np.clip(-ax*.16, -900, 900)*livre); V["b2"] = _mola(M["b2"], *ML["b2"][:2], forca=np.clip(-ax*.22, -1300, 1300)*livre)
    V["c1"] = _mola(M["c1"], *ML["c1"][:2], forca=np.clip(-ax*.18, -1000, 1000)); V["c2"] = _mola(M["c2"], *ML["c2"][:2], forca=np.clip(-ax*.26, -1500, 1500))
    V["b2"] = np.maximum(V["b2"], V["b1"]+2); V["c2"] = np.maximum(V["c2"], V["c1"]+2)                 # cotovelo nao dobra ao contrario
    V["w"] = np.clip(_mola(M["w"], *ML["w"][:2]), 0, 1); V["my"] = _mola(M["my"], *ML["my"][:2])
    return np.stack([V["hx"], V["h"], V["tr"], V["cu"], V["ca"], pp[:, 0], pp[:, 1], pl[:, 0], pl[:, 1], V["b1"], V["b2"], V["c1"], V["c2"], V["w"], V["my"], pp[:, 2], pl[:, 2]], 1)
_P = {q: _atua(q) for q in "ab"}
def giro(t): return math.pi*(1-.5*ss(t, T_VIRA, 10.42)-.5*ss(t, 10.42, T_ANDA+.10))
def pose(q, t): i = min(_N-1.001, max(0., (t+INI)*HZ)); a = int(i); return _P[q][a]*(1-i+a)+_P[q][a+1]*(i-a)
def pisadas():                                            # para o som: (tempo, x na tela, quem, forca, arrasta)
    r = [(b, XA+x, "a", .9 if not arr else .6, arr, b-a) for k in "pl" for a, b, x, alto, arr in PA[k]]
    for k in "pl":
        for a, b, x, alto, arr in PB[k]: r.append((b, XB+x*(1 if a > 10 else -1), "b", 1. if a > 10.9 or a == 4.56 else .55, 0, b-a))
    return sorted(r)
def dois_ossos(ox, oy, x, y, a, b, sinal):
    dx, dy = x-ox, y-oy; d = max(1e-3, math.hypot(dx, dy)); m = (a+b)*.997
    if d > m: dx, dy, d = dx*m/d, dy*m/d, m
    t = math.atan2(dy, dx)+sinal*math.acos(max(-1, min(1, (a*a+d*d-b*b)/(2*a*d)))); return (ox+a*math.cos(t), oy+a*math.sin(t)), (ox+dx, oy+dy)
def juntas(q, t):
    """pontos na tela, girando o boneco inteiro no eixo vertical (perfil -> frente -> perfil)"""
    v = pose(q, t); X0 = XA if q == "a" else XB; th = 0. if q == "a" else giro(t); c, s = math.cos(th), math.sin(th)
    P = lambda p, z=0: (X0+p[0]*c+z*s, p[1]); sol = CHAO-15
    qd = (v[0], sol-v[1]); d = ang(180-v[2], TRONCO*E); om = (qd[0]+d[0], qd[1]+d[1]); h = ang(180-v[2]*.75-v[4], (CAB_R+22)*E); cb = (om[0]+h[0], om[1]+h[1])
    n = v[3]*E; l = TRONCO*E; meio = ((qd[0]+om[0])/2-d[1]/l*n*-1*-1, (qd[1]+om[1])/2+d[0]/l*n*-1)
    r = dict(quadril=P(qd), ombro=P(om), cab=P(cb), pesc=P((om[0]+h[0]*.27, om[1]+h[1]*.27)), meio=P(meio), c=c)
    for nome, i, z, ig in (("pp", 5, 23, 15), ("pl", 7, -23, 16)):
        jo, to = dois_ossos(*qd, v[i], sol-v[i+1], COXA*E, CANELA*E, -1); g = v[ig]; r[nome] = [P(qd, z*.7), P(jo, z), P(to, z), P((to[0]+math.cos(g)*PE*E, to[1]+math.sin(g)*PE*E), z*1.25)]
    for nome, i, z in (("bp", 9, 46), ("bl", 11, -46)):
        a = ang(v[i], BRACO*E); b = ang(v[i+1], ANTEB*E); co = (om[0]+a[0], om[1]+a[1]); m = (co[0]+b[0], co[1]+b[1])
        if nome == "bp" and v[13] > 0:                       # mao presa no muro
            ax = MURO-X0-12 if q == "a" else X0-MURO-12; w = v[13]; al = (m[0]+(ax-m[0])*w, m[1]+(v[14]-m[1])*w); co2, m2 = dois_ossos(*om, *al, BRACO*E, ANTEB*E, 1); k = min(1, w*3); co = (co[0]+(co2[0]-co[0])*k, co[1]+(co2[1]-co[1])*k); m = (m[0]+(m2[0]-m[0])*k, m[1]+(m2[1]-m[1])*k)
        r[nome] = [P(om, z*.55), P(co, z), P(m, z)]
    return r
# ---- atraso da chama: segue a cabeca com inercia
def _atraso(q):
    x = np.array([juntas(q, t)["cab"] for t in _T]); y = x.copy()
    for i in range(1, _N): y[i] = y[i-1]+(x[i]-y[i-1])*(1-math.exp(-1/HZ/.17))
    return x, y-x
CAB = {q: _atraso(q) for q in "ab"}
def cab(q, t): i = min(_N-1, max(0, (t+INI)*HZ)); x, d = CAB[q]; return [np.interp(i, np.arange(_N), a[:, k]) for a in (x, d) for k in (0, 1)]
_i = lambda t, k: float(PchipInterpolator(*zip(*k))(min(max(t, k[0][0]), k[-1][0])))
def altA(t):                                               # forca da fonte de fogo (1 = chama normal do 2026)
    return _i(t, [(-2, 1), (1.5, 1), (2.7, .85), (3.15, .62), (3.38, .30), (3.50, .26), (3.62, .9), (3.75, 1.5), (4.25, 1.5), (4.42, .9), (4.7, .50), (5.4, .48), (6.0, .34), (6.35, .22), (6.65, 0), (20, 0)])
def altB(t): return _i(t, [(-2, 0), (4.05, 0), (4.30, .30), (4.42, 1.25), (4.62, 1.3), (4.95, .95), (5.4, 1), (20, 1)])
def anel(t): return ss(t, T_TOCA+.05, T_FOGO+.02)             # quanto do anel do 2027 ja pegou fogo (0 a 1)
def puxa(t): return ss(t, 3.48, 3.74)*(1-ss(t, 4.40, 4.66))    # o ar leva a labareda para o outro lado
def furo(t): return ss(t, 3.45, 3.72)*(1-ss(t, 4.55, 5.25))    # abertura quente na parede de luz
