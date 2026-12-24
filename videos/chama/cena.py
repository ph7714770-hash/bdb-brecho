"""Movimento dos dois bonecos. A = 2026 (queimado, olha p/ direita), B = 2027 (branco, olha p/ esquerda e depois anda p/ direita)."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "duas-dores"))
import numpy as np
from scipy.interpolate import PchipInterpolator
from boneco import ang, CAB_R, ANEL, TRACO, TRONCO, BRACO, ANTEB, COXA, CANELA, PE
E, CHAO, MURO = 1.15, 1372, 540
FPS, DUR = 30, 15.0
INI = 1.75                                                # segundos de video antes do tempo 0 da cena (a caminhada do 2026)
FIM = DUR-INI
XA, XB, L = 372, 745, (COXA+CANELA)*E
T_TOCA = 3.72                                             # a labareda alcanca a cabeca do 2027
T_FOGO, T_APAGA, T_CINZA, T_VIRA, T_ANDA = 4.42, 6.65, 7.75, 9.95, 10.95
def ss(x, a, b): u = min(1, max(0, (x-a)/(b-a))); return u*u*(3-2*u)
# quadril(frente, altura) tronco curva cabeca | pe perto(frente, alt) | pe longe | bracos perto, longe | mao no muro(peso, y)
KA = [(0.00, -62, 176, 32, 8, 8, 12, 0, -22, 0, 16, 48, 2, 34, 0, 1100), (.35, -62, 175, 32, 8, 5, 12, 0, -22, 0, 18, 50, 2, 34, 0, 1100), (.75, -48, 180, 33, 6, -6, 12, 0, -22, 0, 55, 85, 6, 40, .6, 1090),
      (1.0, -42, 179, 36, 7, -8, 12, 0, -22, 0, 60, 90, 8, 44, 1, 1085), (2.5, -40, 177, 35, 8, -6, 12, 0, -22, 0, 60, 90, 6, 40, 1, 1085), (3.2, -62, 175, 41, 8, -8, 12, 0, -22, 0, 60, 90, 0, 30, 1, 1085),
      (3.85, -71, 172, 43, 9, -4, 12, 0, -22, 0, 60, 90, -4, 26, 1, 1085), (4.35, -71, 172, 43, 9, -3, 12, 0, -22, 0, 60, 90, -4, 26, 1, 1085), (4.72, -66, 178, 33, 4, -20, 12, 0, -22, 0, 60, 90, 24, 60, 1, 1085), (5.4, -50, 180, 32, 6, -20, 12, 0, -22, 0, 60, 90, 12, 44, 1, 1085),
      (6.4, -48, 176, 33, 8, -14, 12, 0, -22, 0, 60, 90, 6, 34, 1, 1088), (7.0, -76, 164, 38, 12, 6, 12, 0, -22, 0, 55, 80, 0, 22, 1, 1104), (7.7, -124, 122, 50, 16, 24, 12, 0, -22, 0, 50, 70, -4, 16, 1, 1160), (8.4, -150, 88, 60, 20, 34, 12, 0, -22, 0, 40, 60, -6, 10, 1, 1215)]
KB = [(0.00, 0, 207, 0, 1, 0, 8, 0, -14, 0, -7, 6, 8, 20, 0, 1085), (1.05, 1, 206, 1, 2, 2, 8, 0, -14, 0, -6, 8, 8, 22, 0, 1085), (1.35, -2, 206, 4, 2, 10, 8, 0, -14, 0, 14, 40, 6, 20, .1, 1085),
      (1.85, -4, 204, 17, 4, 5, 8, 0, -14, 0, 70, 88, -4, 14, 1, 1085), (2.35, -4, 204, 16, 4, 4, 8, 0, -14, 0, 70, 88, -4, 12, 1, 1085), (2.65, -26, 199, 27, 6, 5, 8, 0, -58, 26, 70, 88, 6, 26, 1, 1085), (3.0, -46, 191, 39, 7, 6, 8, 0, -104, 0, 70, 88, 14, 40, 1, 1085),
      (3.8, -53, 188, 44, 8, 8, 8, 0, -104, 0, 70, 88, 16, 44, 1, 1085), (4.40, -54, 187, 45, 8, 9, 8, 0, -104, 0, 70, 88, 16, 44, 1, 1085), (4.66, -56, 192, 34, 3, -12, 8, 0, -104, 0, 70, 88, 40, 74, 1, 1085), (5.05, -44, 196, 27, 4, -16, 8, 0, -104, 0, 70, 88, 26, 56, 1, 1085), (5.4, -22, 201, 20, 4, -10, 8, 0, -58, 24, 70, 88, 6, 30, 1, 1085),
      (5.8, -3, 205, 14, 3, -3, 8, 0, -14, 0, 70, 88, -4, 12, 1, 1085), (6.7, -3, 205, 14, 3, 0, 8, 0, -14, 0, 70, 88, -4, 12, 1, 1085), (7.4, -8, 203, 21, 6, 17, 8, 0, -14, 0, 70, 88, 2, 18, 1, 1088), (8.6, -9, 202, 24, 7, 24, 8, 0, -14, 0, 66, 86, 4, 20, 1, 1092),
      (9.15, -3, 205, 11, 5, 24, 8, 0, -14, 0, 14, 38, 4, 18, .05, 1130), (9.9, 0, 208, -1, 0, 2, 5, 0, -5, 0, -4, 6, 4, 10, 0, 1130), (10.35, 0, 209, -3, -2, -3, 3, 0, -3, 0, -2, 6, 2, 8, 0, 1130), (10.95, 0, 207, 4, 0, 0, 6, 0, -6, 0, 2, 12, -2, 10, 0, 1130)]
_f = lambda k: (PchipInterpolator([q[0] for q in k], np.array([q[1:] for q in k], float)), k[-1][0])
FA, FB = _f(KA), _f(KB)
# ---- caminhada com pes que nao escorregam
PASSO, TP = 146, .45; NP = 7; pe = {"l": [(-6, 0)], "p": [(6, 0)]}; cen = [0.]; q = {"l": -6., "p": 6.}
for i in range(NP): k = "lp"[i % 2]; q[k] = PASSO*(i+.55); pe[k].append((q[k], i)); cen.append((q["l"]+q["p"])/2)
_h = PchipInterpolator(np.arange(NP+1)*TP, cen)
def _pe(k, u):
    x, alt = pe[k][0][0], 0
    for (a, _), (b, i) in zip(pe[k], pe[k][1:]):
        v = (u-i*TP)/(TP*1.06)
        if v >= 1: x = b
        elif v > 0: w = v*v*(3-2*v); return a+(b-a)*w, 27*math.sin(math.pi*v**.8)
    return x, alt
def anda(v, u):
    w = ss(u, 0, .4); f = u/TP*math.pi; v = v.copy(); u = min(u, NP*TP-.01)
    v[0] = _h(u); v[5:7] = _pe("p", u); v[7:9] = _pe("l", u); d = max(abs(v[5]-v[0]), abs(v[7]-v[0])); alvo = min(206, math.sqrt(max(1, (L*.985)**2-min(d, 90)**2))); v[1] += (alvo-v[1])*min(1, u/.2)
    b = math.sin(f+.2); v[2] += 4*w; v[4] += 1.5*math.sin(2*f)*w; v[9] += 27*b*w; v[10] += (27*b+16)*w; v[11] -= 27*b*w; v[12] += (-27*b+16)*w; return v
# ---- 2026 chega andando: passos curtos e desiguais, perna de tras arrasta
PA_ = {"p": [-398., -262., 12.], "l": [-330., -148., -22.]}      # pisadas de cada pe (relativas a XA): perto, longe
FA_ = {"p": [(-1.72, -1.28), (-.84, -.40)], "l": [(-1.27, -.80), (-.38, .12)]}
def _pa(k, t):
    x, alt = PA_[k][0], 0
    for (a, b), x1 in zip(FA_[k], PA_[k][1:]):
        if t >= b: x = x1
        elif t > a: w = (t-a)/(b-a); return x+(x1-x)*w*w*(3-2*w), (24 if k == "p" else 11)*math.sin(math.pi*w**.75)
    return x, alt
def chega(v, t):
    v = v.copy(); (a, ha), (b, hb) = _pa("p", t), _pa("l", t); w = 1-ss(t, -.25, .30); meio = (a+b)/2+5
    v[5], v[6], v[7], v[8] = a, ha, b, hb; v[0] += (meio-v[0]-22-(v[0]+62))*w if w > 0 else 0
    f = math.sin((t+1.72)/.90*2*math.pi); g = abs(math.sin((t+1.28)/.90*math.pi))
    d = max(abs(a-v[0]), abs(b-v[0])); v[1] += (min(192, math.sqrt(max(900, (L*.97)**2-min(d, 150)**2)))-9*g-v[1])*w
    v[2] += (-6+6*g)*w; v[4] += (4*math.sin(f*1.4)-6)*w; v[9] += (-22*f-4)*w; v[10] += (-22*f-8)*w; v[11] += (24*f+4)*w; v[12] += (24*f)*w; return v
def giro(t): return math.pi*(1-.5*ss(t, T_VIRA, 10.3)-.5*ss(t, 10.55, T_ANDA+.05))
def pose(q, t):
    f, fim = FA if q == "a" else FB; v = f(min(max(t, 0), fim)).copy()
    if q == "b" and t > T_ANDA: v = anda(v, t-T_ANDA)
    if q == "a" and t < .30: v = chega(v, t)
    r = (1.5 if q == "a" else .7)*(1-.6*ss(t, T_ANDA, T_ANDA+.3)); v[1] += r*math.sin(t*2.3); v[2] += .5*r*math.sin(t*2.3+.6); v[4] += r*math.sin(t*1.7+1)
    if q == "a": tr = .5+.9*ss(t, 6, 7); v[2] += tr*.5*math.sin(t*31); v[4] += tr*math.sin(t*37)                    # fraqueza
    return v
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
    for nome, i, z in (("pp", 5, 23), ("pl", 7, -23)):
        jo, to = dois_ossos(*qd, v[i], sol-v[i+1], COXA*E, CANELA*E, -1); g = math.radians(min(38, v[i+1]*1.1)); r[nome] = [P(qd, z*.7), P(jo, z), P(to, z), P((to[0]+math.cos(g)*PE*E, to[1]+math.sin(g)*PE*E), z*1.25)]
    for nome, i, z in (("bp", 9, 46), ("bl", 11, -46)):
        a = ang(v[i], BRACO*E); b = ang(v[i+1], ANTEB*E); co = (om[0]+a[0], om[1]+a[1]); m = (co[0]+b[0], co[1]+b[1])
        if nome == "bp" and v[13] > 0:                       # mao presa no muro
            ax = MURO-X0-12 if q == "a" else X0-MURO-12; w = v[13]; al = (m[0]+(ax-m[0])*w, m[1]+(v[14]-m[1])*w); co2, m2 = dois_ossos(*om, *al, BRACO*E, ANTEB*E, 1); k = min(1, w*3); co = (co[0]+(co2[0]-co[0])*k, co[1]+(co2[1]-co[1])*k); m = (m[0]+(m2[0]-m[0])*k, m[1]+(m2[1]-m[1])*k)
        r[nome] = [P(om, z*.55), P(co, z), P(m, z)]
    return r
# ---- atraso da chama: segue a cabeca com inercia
_N = int((DUR+1)*120); _T = np.arange(_N)/120-INI
def _atraso(q):
    x = np.array([juntas(q, t)["cab"] for t in _T]); y = x.copy()
    for i in range(1, _N): y[i] = y[i-1]+(x[i]-y[i-1])*(1-math.exp(-1/120/.17))
    return x, y-x
CAB = {q: _atraso(q) for q in "ab"}
def cab(q, t): i = min(_N-1, max(0, (t+INI)*120)); x, d = CAB[q]; return [np.interp(i, np.arange(_N), a[:, k]) for a in (x, d) for k in (0, 1)]
_i = lambda t, k: float(PchipInterpolator(*zip(*k))(min(max(t, k[0][0]), k[-1][0])))
def altA(t):                                               # forca da fonte de fogo (1 = chama normal do 2026)
    return _i(t, [(-2, 1), (1.5, 1), (2.7, .85), (3.15, .62), (3.38, .30), (3.50, .26), (3.62, .9), (3.75, 1.5), (4.25, 1.5), (4.42, .9), (4.7, .50), (5.4, .48), (6.0, .34), (6.35, .22), (6.65, 0), (20, 0)])
def altB(t): return _i(t, [(-2, 0), (4.05, 0), (4.30, .30), (4.42, 1.25), (4.62, 1.3), (4.95, .95), (5.4, 1), (20, 1)])
def anel(t): return ss(t, T_TOCA+.05, T_FOGO+.02)             # quanto do anel do 2027 ja pegou fogo (0 a 1)
def puxa(t): return ss(t, 3.48, 3.74)*(1-ss(t, 4.40, 4.66))    # o ar leva a labareda para o outro lado
def furo(t): return ss(t, 3.45, 3.72)*(1-ss(t, 4.55, 5.25))    # abertura quente na parede de luz
