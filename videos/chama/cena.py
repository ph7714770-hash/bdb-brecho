"""Movimento dos dois bonecos. A = 2026 (queimado, olha p/ direita), B = 2027 (branco, olha p/ esquerda e depois anda p/ direita)."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "duas-dores"))
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from boneco import ang, CAB_R, ANEL, TRACO, TRONCO, BRACO, ANTEB, COXA, CANELA, PE
E, CHAO, MURO = 1.15, 1372, 540
FPS, DUR = 30, 17.0
INI = 3.85                                                # segundos de video antes do tempo 0 da cena (a caminhada do 2026)
FIM = DUR-INI
XA, XB, L = 372, 745, (COXA+CANELA)*E
T_TOCA = 3.72                                             # a labareda alcanca a cabeca do 2027
T_FOGO, T_APAGA, T_CINZA, T_VIRA, T_ANDA = 4.42, 6.65, 7.75, 9.95, 10.95
def ss(x, a, b): u = min(1, max(0, (x-a)/(b-a))); return u*u*(3-2*u)
# ---- atuacao: cada parte do corpo tem as proprias chaves (tempo, valor) e a propria massa (mola), entao nada para nem chega junto
# hx,h quadril (frente, altura) | tr tronco | cu curva | ca cabeca | b1,b2 braco perto | c1,c2 braco longe | w,my mao no muro
# 2026: engatinha, os bracos cedem, rasteja, alcanca a parede e se ergue de joelhos
KA = dict(
 hx=[(-3.9, -514), (-3.42, -458), (-2.95, -410), (-2.42, -352), (-1.95, -314), (-1.80, -302), (-1.52, -262), (-1.12, -261), (-.74, -214), (-.42, -212), (-.04, -166), (.60, -165), (1.05, -128), (1.34, -98), (1.75, -72), (2.4, -66), (3.10, -70), (3.40, -86), (3.68, -67), (4.0, -71), (4.36, -69), (4.78, -62), (5.4, -66), (6.45, -64), (6.86, -98), (7.02, -95), (7.36, -122), (7.62, -134), (8.4, -150)],
 h=[(-3.9, 104), (-3.2, 97), (-2.9, 104), (-2.38, 92), (-2.05, 102), (-1.82, 97), (-1.55, 20), (-1.44, 28), (-1.2, 21), (-.92, 26), (-.55, 20), (-.22, 26), (.45, 20), (.76, 25), (1.05, 58), (1.34, 86), (1.75, 105), (3.10, 100), (3.40, 106), (3.68, 101), (4.36, 100), (4.78, 105), (5.4, 101), (6.2, 97), (6.48, 103), (6.86, 82), (7.02, 87), (7.36, 64), (7.62, 57), (8.4, 44)],
 tr=[(-3.9, 77), (-3.0, 73), (-2.40, 82), (-2.02, 74), (-1.80, 85), (-1.55, 88), (-1.2, 85), (-.93, 77), (-.55, 86), (-.25, 77), (.02, 84), (.38, 71), (.70, 75), (1.05, 59), (1.35, 50), (1.75, 37), (2.4, 38), (3.10, 43), (3.40, 33), (3.68, 45), (4.36, 43), (4.80, 29), (5.4, 36), (6.15, 41), (6.50, 31), (6.86, 45), (7.02, 41), (7.40, 53), (8.4, 66)],
 cu=[(-3.9, 13), (-2.4, 16), (-1.9, 10), (-1.55, -2), (.3, 0), (1.1, 10), (1.8, 8), (3.10, 10), (3.40, 3), (3.70, 10), (4.4, 9), (4.8, 5), (5.5, 9), (6.5, 7), (7.4, 14), (8.4, 20)],
 ca=[(-3.9, 18), (-3.25, 32), (-2.75, 6), (-2.38, 26), (-1.95, 30), (-1.74, 20), (-1.52, 5), (-1.15, 7), (-.92, -12), (-.55, 6), (-.25, -14), (.0, 3), (.38, -16), (.72, 4), (1.05, 2), (1.35, 16), (1.85, -7), (2.3, -9), (3.10, 5), (3.40, -17), (3.70, -4), (4.36, -3), (4.85, -23), (5.35, -10), (5.85, -22), (6.45, -9), (6.80, 12), (7.05, 6), (7.5, 24), (8.4, 30)],
 b1=[(-3.9, 40), (20, 40)], b2=[(-3.9, 70), (20, 70)],
 c1=[(-3.9, 0), (1.0, 0), (1.35, 14), (1.8, 3), (2.4, 5), (3.10, 0), (3.40, -20), (3.72, 2), (4.36, -4), (4.80, 24), (5.4, 8), (6.45, 4), (6.86, 18), (7.4, 4), (8.4, -4)], c2=[(-3.9, 30), (1.0, 30), (1.35, 44), (1.8, 34), (3.10, 28), (3.40, 12), (3.72, 34), (4.36, 26), (4.80, 58), (5.4, 34), (6.45, 28), (6.86, 40), (7.4, 26), (8.4, 20)],
 w=[(-3.9, 1), (20, 1)], my=[(-3.9, 0), (20, 0)])
KB = dict(
 hx=[(-3.9, 0), (-1.60, 0), (-1.36, -17), (-.85, -5), (.40, -3), (.62, -14), (.98, -8), (1.35, -20), (1.75, -33), (2.45, -34), (3.02, -46), (3.45, -50), (3.68, -45), (3.9, -53), (4.38, -51), (4.68, -94), (4.98, -88), (5.30, -62), (5.75, -42), (6.1, -38), (6.7, -36), (7.36, -7), (8.0, -4), (8.8, -9), (9.35, -2), (9.95, 0), (20, 0)],
 h=[(-3.9, 207), (-1.60, 207), (-1.38, 198), (-.9, 206), (.40, 205), (.62, 199), (.96, 204), (1.36, 158), (1.72, 107), (1.84, 102), (2.1, 109), (3.02, 107), (3.9, 104), (4.38, 101), (4.64, 111), (4.90, 96), (5.22, 108), (5.76, 197), (6.05, 206), (6.7, 204), (7.36, 203), (8.8, 201), (9.35, 205), (9.95, 208), (20, 208)],
 tr=[(-3.9, 1), (-3.1, 0), (-2.5, 4), (-1.60, 5), (-1.38, -9), (-.85, 9), (-.2, 15), (.40, 13), (.62, -5), (1.0, 10), (1.36, 27), (1.75, 13), (2.0, 20), (2.45, 22), (3.02, 39), (3.45, 41), (3.68, 38), (3.9, 44), (4.38, 46), (4.66, 1), (4.92, 19), (5.28, 36), (5.75, 8), (6.05, -2), (6.4, 3), (6.75, 7), (7.4, 21), (7.9, 18), (8.8, 25), (9.35, 11), (9.95, -1), (10.45, -4), (10.9, 5), (11.6, 7), (12.4, 5), (20, 5)],
 cu=[(-3.9, 1), (-1.4, -3), (-.6, 4), (.62, -2), (1.35, 8), (2, 4), (3, 7), (4.38, 9), (4.66, -3), (4.95, 7), (5.3, 8), (5.9, 0), (6.4, 2), (7.4, 6), (8.8, 9), (9.4, 5), (9.95, -1), (10.5, -4), (11.5, 0), (20, 0)],
 ca=[(-3.9, 3), (-3.3, 2), (-2.9, 12), (-2.1, 15), (-1.60, 13), (-1.38, -7), (-.85, 23), (-.2, 25), (.40, 25), (.62, 5), (1.0, 23), (1.36, 10), (1.75, 16), (2.05, 6), (2.45, 7), (3.02, 5), (3.5, 10), (3.72, 2), (3.95, 8), (4.38, 9), (4.68, -28), (4.95, 4), (5.28, -6), (5.75, -10), (6.05, 15), (6.45, 17), (6.75, 6), (7.4, 25), (7.9, 21), (8.8, 30), (9.35, 20), (9.95, 2), (10.5, -8), (11, 0), (12, -3), (20, -3)],
 b1=[(-3.9, -5), (-1.60, -4), (-1.36, 18), (-.85, 6), (-.2, 26), (.40, 22), (.62, 12), (1.05, 16), (1.5, 40), (2.05, 70), (4.38, 70), (4.68, 118), (5.0, 48), (5.3, 34), (5.9, 42), (6.45, 46), (6.8, 34), (7.35, 70), (8.9, 66), (9.4, 10), (9.95, -4), (20, -4)], b2=[(-3.9, 7), (-1.60, 9), (-1.36, 56), (-.85, 24), (-.2, 66), (.40, 58), (.62, 62), (1.05, 44), (1.5, 88), (2.05, 88), (4.38, 88), (4.68, 134), (5.0, 86), (5.3, 50), (5.9, 104), (6.45, 112), (6.8, 80), (7.35, 88), (8.9, 86), (9.4, 30), (9.95, 7), (20, 7)],
 c1=[(-3.9, 7), (-1.60, 7), (-1.36, 24), (-.85, 4), (.40, 5), (.62, 20), (1.05, 8), (1.6, 20), (2.0, 4), (2.45, 4), (3.02, 16), (3.9, 13), (4.38, 20), (4.66, 78), (4.98, -34), (5.3, -6), (5.95, 36), (6.45, 39), (6.8, 6), (7.4, 0), (8.8, 5), (9.95, 4), (20, 4)], c2=[(-3.9, 18), (-1.60, 18), (-1.36, 48), (-.85, 18), (.40, 20), (.62, 44), (1.05, 26), (1.6, 46), (2.0, 26), (2.45, 28), (3.02, 44), (3.9, 40), (4.38, 52), (4.66, 118), (4.98, -4), (5.3, 24), (5.95, 98), (6.45, 106), (6.8, 34), (7.4, 14), (8.8, 22), (9.95, 11), (20, 11)],
 w=[(1.5, 0), (1.74, .45), (1.84, .42), (2.05, 1), (4.44, 1), (4.55, 0), (6.98, 0), (7.40, 1), (8.95, 1), (9.22, 0), (20, 0)], my=[(1.4, 1105), (2.05, 1122), (3, 1130), (4.4, 1126), (6.9, 1070), (7.40, 1084), (8.4, 1092), (9.0, 1108), (20, 1108)])
# ---- apoios do 2026: joelhos (posicao do tornozelo, a canela deitada no chao) e maos. (sai, chega, x, altura do arco) ; mao perto termina na parede
JA = dict(p0=-634., l0=-600., p=[(-3.88, -3.44, -546, 7), (-2.96, -2.46, -438, 7), (-1.80, -1.50, -464, 0), (-1.34, -1.08, -396, 5), (-.44, -.04, -372, 0), (.62, 1.02, -180, 4)], l=[(-3.42, -2.97, -494, 7), (-2.42, -1.94, -408, 6), (-1.80, -1.46, -470, 0), (-1.10, -.72, -420, 0), (-.66, -.42, -350, 5), (.96, 1.36, -172, 4)])
MA = dict(p0=-338., l0=-402., p=[(-3.44, -3.00, -256, 24), (-2.44, -1.98, -146, 20), (-1.80, -1.52, -28, 0), (-1.42, -1.16, 46, 26)], l=[(-3.90, -3.46, -306, 22), (-2.98, -2.48, -204, 24), (-1.80, -1.49, -52, 0), (-.76, -.46, 90, 26), (.44, .64, 24, 12)])
# a chegada cabe na metade da tela: aproxima os primeiros apoios
_perto = lambda x, d: x+.42*max(0, -302-(x+d))
KA["hx"] = [(t, _perto(x, 0)) for t, x in KA["hx"]]
for _q, _d in ((JA, 120), (MA, -140)):
    for _k in "pl": _q[_k+"0"] = _perto(_q[_k+"0"], _d); _q[_k] = [(a, b, _perto(x, _d), h) for a, b, x, h in _q[_k]]
PAREDE = [(.04, 46, 0), (.22, 112, 92), (.40, 156, 74), (.80, 156, 70), (.92, 146, 130), (1.06, 156, 222), (1.5, 156, 226), (4.4, 156, 228), (6.5, 156, 220), (6.86, 156, 196), (7.4, 156, 150), (8.4, 156, 96)]      # (tempo, x, altura)
_pb = [("l", 11.00, 11.52, 66), ("p", 11.45, 11.93, 178), ("l", 11.87, 12.33, 296), ("p", 12.28, 12.73, 418), ("l", 12.68, 13.12, 542), ("p", 13.07, 13.50, 666)]
AJ = (1.10, 1.62, 5.40)                                   # 2027 se ajoelha com a perna de tras, na ponta do pe
PB = dict(p0=6., l0=-6., p=[(1.00, 1.36, 44, 16, 0), (5.72, 5.98, -2, 13, 0), (7.02, 7.42, 8, 12, 0), (10.12, 10.36, 7, 9, 0)]+[(a, b, x, 21, 0) for k, a, b, x in _pb if k == "p"], l=[(-1.52, -1.24, -40, 10, 0), (AJ[0], AJ[1], -138, 10, 0), (AJ[2], 5.74, -64, 13, 0), (6.66, 7.08, -14, 14, 0), (10.42, 10.68, -7, 9, 0)]+[(a, b, x, 21, 0) for k, a, b, x in _pb if k == "l"])
def _apoio(k, st, t):
    """apoio que se arrasta: sai devagar, chega firme"""
    x = st[k+"0"]
    for a, b, x1, alto in st[k]:
        if t >= b: x = x1; continue
        if t > a: u = (t-a)/(b-a); m = u*u*(3-2*u); return x+(x1-x)*m, alto*math.sin(math.pi*u**.85)
        break
    return x, 0.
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
    K, st = (KA, JA) if q == "a" else (KB, PB); sd = 10 if q == "a" else 40; M = {c: _curva(K[c], 2*ML[c][1]/ML[c][0]+ML[c][2]) for c in ML}
    pp, pl = (np.array([(*_apoio(k, st, t), 3.08) if q == "a" else _pe(k, st, t) for t in _T]) for k in "pl")
    if q == "b": g = .95*_ss(AJ[1]-.30, AJ[1]-.02)*(1-_ss(AJ[2]-.06, AJ[2]+.12)); pl[:, 1] += np.sin(g)*PE*E*(pl[:, 1] < 40); pl[:, 2] += g
    meio = gaussian_filter1d((pp[:, 0]+pl[:, 0])/2, HZ*.13, mode="nearest"); dif = gaussian_filter1d(pp[:, 0]-pl[:, 0], HZ*.03, mode="nearest")
    an = 0*_T if q == "a" else _ss(10.95, 11.25)          # quanto esta andando
    M["hx"] = M["hx"]*(1-an)+(meio+(-14 if q == "a" else 10))*an
    amp = (.15 if q == "a" else .20)*an; M["b1"] += -dif*amp; M["b2"] += -dif*amp*1.05+np.maximum(0, -dif)*amp*.35; M["c1"] += dif*amp; M["c2"] += dif*amp*1.05+np.maximum(0, dif)*amp*.35
    M["tr"] += an*np.abs(dif)*.02+(an*dif*.022 if q == "a" else 0)                    # o 2026 manca: cai pra frente num passo e nao no outro
    # respiracao: o 2026 ofega e vai parando, o 2027 e calmo e puxa o ar no susto
    if q == "a": fr = np.interp(_T, [-1.8, .5, 1.5, 3, 4.6, 5.6, 6.5, 7], [1.15, 1.5, 1.3, 1.1, 1.0, .75, .5, .4]); fo = np.interp(_T, [-1.8, .4, 1, 3, 3.5, 4.4, 5, 6, 6.7, 7.2], [.6, 1.1, 1.2, .8, .3, .4, 1., .7, .5, 0])
    else: fr = np.interp(_T, [-1.8, .4, .8, 2, 4.4, 5, 6, 7, 10], [.30, .34, .6, .42, .5, 1.1, .7, .4, .32]); fo = np.interp(_T, [-1.8, .4, .8, 2, 4.4, 4.9, 6, 7, 10.8, 11.3], [.8, .8, 1.2, .8, .6, 1.8, 1.2, .8, .9, .3])
    ar = np.sin(np.cumsum(fr)/HZ*2*np.pi); ar = (ar+.25*np.sin(2*np.cumsum(fr)/HZ*2*np.pi+.6))*fo
    M["cu"] -= 1.8*ar; M["tr"] -= 1.3*ar; M["h"] += 1.6*ar; M["b1"] += 1.4*ar; M["c1"] += 1.8*ar; M["ca"] += .9*np.roll(ar, int(.09*HZ))
    vivo = 1-.6*an if q == 'b' else .45+.55*_ss(1.2, 1.9); k = 1.5 if q == "a" else 1.
    for c, a, f in (("hx", 4.0, .55), ("h", 1.6, .8), ("tr", 1.7, .6), ("ca", 2.6, .75), ("c1", 3., .5), ("c2", 5., .65), ("b1", 2., .5), ("b2", 3., .6)): M[c] = M[c]+a*k*vivo*_lento(sd+len(c)*7+ord(c[0]), f)
    if q == "a":                                          # joelhos falham de leve, sem vibrar
        for t0, g in ((2.12, 4), (5.05, 7), (5.95, 9)): u = np.clip(_T-t0, 0, None); M["h"] -= g*np.sin(np.minimum(np.pi, u*9))*np.exp(-u*1.5); M["tr"] += g*.35*np.sin(np.minimum(np.pi, u*8))
    # cada pisada comprime o corpo
    for k_ in "pl":
        for a, b, x1, alto, *_ in st[k_]: u = np.clip(_T-b, 0, None); M["h"] -= (7 if q == "b" else 5 if alto else 0)*np.exp(-u*9)*np.sin(np.minimum(u*13, np.pi))
    V = {c: _mola(M[c], *ML[c][:2]) for c in ("hx", "h")}; LL = (L*.988)**2
    teto = np.min([np.sqrt(np.maximum(1600, LL-(p[:, 0]-V["hx"])**2))+p[:, 1] for p in (pp, pl)], 0) if q == "b" else np.min([np.sqrt(np.maximum(24**2, (COXA*E)**2-(V["hx"]-p[:, 0]-CANELA*E)**2)) for p in (pp, pl)], 0); e = teto-V["h"]; V["h"] = gaussian_filter1d(teto-(np.logaddexp(0, e/3.)*3.), HZ*.018, mode="nearest"); V["h"] = np.minimum(V["h"], teto)
    V["tr"] = _mola(M["tr"], *ML["tr"][:2]); V["cu"] = _mola(M["cu"], *ML["cu"][:2])
    ox = V["hx"]+np.sin(np.radians(V["tr"]))*TRONCO*E; oy = V["h"]+np.cos(np.radians(V["tr"]))*TRONCO*E; ax, ay = _acel(ox), _acel(oy); livre = 1-np.clip(_curva(K["w"], 0), 0, 1)
    V["ca"] = _mola(M["ca"], *ML["ca"][:2], forca=np.clip(-ax*.10, -500, 500))                    # a cabeca fica pra tras e depois alcanca
    V["b1"] = _mola(M["b1"], *ML["b1"][:2], forca=np.clip(-ax*.16, -900, 900)*livre); V["b2"] = _mola(M["b2"], *ML["b2"][:2], forca=np.clip(-ax*.22, -1300, 1300)*livre)
    V["c1"] = _mola(M["c1"], *ML["c1"][:2], forca=np.clip(-ax*.18, -1000, 1000)); V["c2"] = _mola(M["c2"], *ML["c2"][:2], forca=np.clip(-ax*.26, -1500, 1500))
    V["b2"] = np.maximum(V["b2"], V["b1"]+2); V["c2"] = np.maximum(V["c2"], V["c1"]+2)                 # cotovelo nao dobra ao contrario
    V["w"] = np.clip(_mola(M["w"], *ML["w"][:2]), 0, 1); V["my"] = _mola(M["my"], *ML["my"][:2])
    ex = np.zeros((6, _N))
    if q == "a":                                          # maos no chao, depois na parede
        m, n = (np.array([_apoio(k, MA, t) for t in _T]) for k in "pl"); par = PchipInterpolator([k[0] for k in PAREDE], [k[1:] for k in PAREDE])(np.clip(_T, PAREDE[0][0], PAREDE[-1][0])); no = _T > PAREDE[0][0]
        ex[0], ex[1], ex[2] = np.where(no, par[:, 0], m[:, 0]), np.where(no, par[:, 1], m[:, 1]), 1; ex[3], ex[4], ex[5] = n[:, 0], n[:, 1], 1-_ss(1.02, 1.36)
    # flechas balancam com os trancos do corpo
    fl = _mola(np.zeros(_N), 24, .16, forca=np.clip(_acel(ox)*.55+_acel(oy)*.35, -4200, 4200))
    return np.stack([V["hx"], V["h"], V["tr"], V["cu"], V["ca"], pp[:, 0], pp[:, 1], pl[:, 0], pl[:, 1], V["b1"], V["b2"], V["c1"], V["c2"], V["w"], V["my"], pp[:, 2], pl[:, 2], *ex, fl], 1)
_P = {q: _atua(q) for q in "ab"}
def giro(t): return math.pi*(1-.5*ss(t, T_VIRA, 10.42)-.5*ss(t, 10.42, T_ANDA+.10))
def pose(q, t): i = min(_N-1.001, max(0., (t+INI)*HZ)); a = int(i); return _P[q][a]*(1-i+a)+_P[q][a+1]*(i-a)
def pisadas():                                            # para o som: (tempo, x na tela, quem, forca, arrasta)
    r = [(b, XA+x+(CANELA*E if st is JA else 0), "a", (.55 if st is JA else .45) if alto else .35, not alto, b-a) for st in (JA, MA) for k in "pl" for a, b, x, alto in st[k]]
    for k in "pl":
        for a, b, x, alto, arr in PB[k]: r.append((b, XB+x*(1 if a > 10 else -1), "b", 1. if a > 10.9 or a == AJ[0] else .55, 0, b-a))
    return sorted(r)
def dois_ossos(ox, oy, x, y, a, b, sinal):
    dx, dy = x-ox, y-oy; d = max(1e-3, math.hypot(dx, dy)); m = (a+b)*.997
    if d > m: dx, dy, d = dx*m/d, dy*m/d, m
    t = math.atan2(dy, dx)+sinal*math.acos(max(-1, min(1, (a*a+d*d-b*b)/(2*a*d)))); return (ox+a*math.cos(t), oy+a*math.sin(t)), (ox+dx, oy+dy)
def juntas(q, t):
    """pontos na tela, girando o boneco inteiro no eixo vertical (perfil -> frente -> perfil)"""
    v = pose(q, t); X0 = XA if q == "a" else XB; th = 0. if q == "a" else giro(t); c, s = math.cos(th), math.sin(th)
    P = lambda p, z=0: (X0+p[0]*c+z*s, p[1]); sol = CHAO-15
    qd = (v[0], sol-v[1]); d = ang(180-v[2], TRONCO*E); om = (qd[0]+d[0], qd[1]+d[1]); h = ang(180-v[2]*.75-v[4], (CAB_R+22)*E); cb = (om[0]+h[0], min(om[1]+h[1], CHAO-CAB_R*E-3)); h = (cb[0]-om[0], cb[1]-om[1])
    n = v[3]*E; l = TRONCO*E; meio = ((qd[0]+om[0])/2-d[1]/l*n*-1*-1, (qd[1]+om[1])/2+d[0]/l*n*-1)
    r = dict(quadril=P(qd), ombro=P(om), cab=P(cb), pesc=P((om[0]+h[0]*.27, om[1]+h[1]*.27)), meio=P(meio), c=c)
    for nome, i, z, ig in (("pp", 5, 23, 15), ("pl", 7, -23, 16)):
        jo, to = dois_ossos(*qd, v[i], sol-v[i+1], COXA*E, CANELA*E, -1); jo = (jo[0], min(jo[1], sol)); g = v[ig]; r[nome] = [P(qd, z*.7), P(jo, z), P(to, z), P((to[0]+math.cos(g)*PE*E, to[1]+math.sin(g)*PE*E), z*1.25)]
    for nome, i, z in (("bp", 9, 46), ("bl", 11, -46)):
        a = ang(v[i], BRACO*E); b = ang(v[i+1], ANTEB*E); co = (om[0]+a[0], om[1]+a[1]); m = (co[0]+b[0], co[1]+b[1])
        if q == "b" and nome == "bp" and v[13] > 0:                       # mao presa no muro
            ax = MURO-X0-12 if q == "a" else X0-MURO-12; w = v[13]; al = (m[0]+(ax-m[0])*w, m[1]+(v[14]-m[1])*w); co2, m2 = dois_ossos(*om, *al, BRACO*E, ANTEB*E, 1); k = min(1, w*3); co = (co[0]+(co2[0]-co[0])*k, co[1]+(co2[1]-co[1])*k); m = (m[0]+(m2[0]-m[0])*k, m[1]+(m2[1]-m[1])*k)
        if q == "a":                                          # maos apoiadas (chao ou parede)
            ax, ah, w = v[17:20] if nome == "bp" else v[20:23]
            if w > 0: al = (m[0]+(ax-m[0])*w, m[1]+(sol-ah-m[1])*w); co2, m2 = dois_ossos(*om, *al, BRACO*E, ANTEB*E, 1); co = (co[0]+(co2[0]-co[0])*w, co[1]+(co2[1]-co[1])*w); m = (m[0]+(m2[0]-m[0])*w, m[1]+(m2[1]-m[1])*w)
            co = (co[0], min(co[1], sol)); m = (m[0], min(m[1], sol))
        r[nome] = [P(om, z*.55), P(co, z), P(m, z)]
    return r
# ---- atraso da chama: segue a cabeca com inercia
def _atraso(q):
    x = np.array([juntas(q, t)["cab"] for t in _T]); y = x.copy()
    for i in range(1, _N): y[i] = y[i-1]+(x[i]-y[i-1])*(1-math.exp(-1/HZ/.17))
    return x, y-x
CAB = {q: _atraso(q) for q in "ab"}
def cab(q, t): i = min(_N-1, max(0, (t+INI)*HZ)); x, d = CAB[q]; return [np.interp(i, np.arange(_N), a[:, k]) for a in (x, d) for k in (0, 1)]
# ---- flechas cravadas no 2026: (parte, ponto, inclinacao, comprimento, tem penas)
FLE = [("tr", .20, 30, 112, 1), ("tr", .50, 6, 134, 1), ("tr", .80, 38, 104, 1), ("tr", .36, -20, 58, 0), ("pp", .50, 34, 98, 1), ("canela", .45, -24, 90, 1)]
def flechas(t):
    """(x, y, dx, dy, comprimento, penas): entra pelas costas e aponta para fora"""
    j = juntas("a", t); bal = pose("a", t)[23]; o = []
    for n, (parte, u, inc, comp, penas) in enumerate(FLE):
        if parte == "tr": a, m, b = j["quadril"], j["meio"], j["ombro"]; x, y = [(1-u)**2*a[c]+2*u*(1-u)*m[c]+u*u*b[c] for c in (0, 1)]; d = [2*(1-u)*(m[c]-a[c])+2*u*(b[c]-m[c]) for c in (0, 1)]; s = 1
        elif parte == "pp": a, b = j["pp"][:2]; x, y = [a[c]+(b[c]-a[c])*u for c in (0, 1)]; d = [b[c]-a[c] for c in (0, 1)]; s = -1
        else: a, b = j["pp"][1:3]; x, y = [a[c]+(b[c]-a[c])*u for c in (0, 1)]; d = [b[c]-a[c] for c in (0, 1)]; s = -1
        k = math.atan2(-d[0]*s, d[1]*s)-math.radians(inc)*s+math.radians(bal*(.8+.12*n)); o.append((x, y, math.cos(k), math.sin(k), comp, penas))
    return o
_i = lambda t, k: float(PchipInterpolator(*zip(*k))(min(max(t, k[0][0]), k[-1][0])))
def altA(t):                                               # forca da fonte de fogo (1 = chama normal do 2026)
    return _i(t, [(-4, 1), (-1.7, 1), (-1.4, .72), (.3, .74), (1.5, .95), (2.7, .85), (3.15, .62), (3.38, .30), (3.50, .26), (3.62, .9), (3.75, 1.5), (4.25, 1.5), (4.42, .9), (4.7, .50), (5.4, .48), (6.0, .34), (6.35, .22), (6.65, 0), (20, 0)])
def altB(t): return _i(t, [(-2, 0), (4.05, 0), (4.30, .30), (4.42, 1.25), (4.62, 1.3), (4.95, .95), (5.4, 1), (20, 1)])
def anel(t): return ss(t, T_TOCA+.05, T_FOGO+.02)             # quanto do anel do 2027 ja pegou fogo (0 a 1)
def puxa(t): return ss(t, 3.48, 3.74)*(1-ss(t, 4.40, 4.66))    # o ar leva a labareda para o outro lado
def furo(t): return ss(t, 3.45, 3.72)*(1-ss(t, 4.55, 5.25))    # abertura quente na parede de luz
