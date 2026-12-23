"""Duas Dores: animacao vertical 1080x1920. Uso: python3 render.py [saida.mp4] | python3 render.py --quadros t1,t2,... saida.png"""
import io, math, os, subprocess, sys
from bisect import bisect_right
from multiprocessing import Pool
import numpy as np
from scipy.interpolate import PchipInterpolator
from boneco import ang, joelho, CAB_R, TRONCO, BRACO, ANTEB
import skia
from fontTools.ttLib import TTFont
from boneco import desenha, CANAIS

# ---------- edite aqui ----------
GANCHO = ["Duas dores.", "Você escolhe uma."]
FINAL = ["A disciplina pesa gramas.", "O arrependimento, toneladas."]
ROTULO_A, ROTULO_B = "Dor da disciplina", ["Dor do", "arrependimento"]
ASSINATURA = ""            # ex.: "@seuperfil"
# --------------------------------
W, H, FPS, DUR, SUB = 1080, 1920, 30, 11.0, 6
E, G = .5, 1400.0
AQUI = os.path.dirname(os.path.abspath(__file__))

def fonte(peso, tam):
    f = TTFont(f"{AQUI}/../../fonts/unbounded-latin-{peso}-normal.woff2"); f.flavor = None
    b = io.BytesIO(); f.save(b)
    return skia.Font(skia.Typeface.MakeFromData(skia.Data.MakeWithCopy(b.getvalue())), tam)

# ---------- terreno ----------
PA = [(170, 640), (285, 655), (385, 680), (510, 630)]
PB = [(730, 1320), (810, 1300), (885, 1345), (945, 1315)]
SVG_A = "M95,790 L170,640 L198,752 L226,700 L250,758 L285,655 L318,762 L350,722 L362,752 L385,680 L455,820 L510,630 C560,830 650,960 770,960 C870,960 950,860 1000,760"
SVG_B = "M120,1200 C140,1430 250,1560 390,1560 C540,1560 600,1420 640,1290 L690,1440 L730,1320 L768,1405 L810,1300 L850,1425 L885,1345 L915,1430 L945,1315 L1000,1420"

def cub(a, b, c, d, n=400):
    t = np.linspace(0, 1, n)[:, None]; a, b, c, d = map(np.array, (a, b, c, d))
    return (1-t)**3*a + 3*(1-t)**2*t*b + 3*(1-t)*t*t*c + t**3*d

class Pista:
    """Deslizamento com energia: rapido no fundo, lento no alto."""
    def __init__(s, segs, t0, v0, ini=0.0, atrito=.12):
        p = np.vstack([cub(*x) for x in segs]); p = p[np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-6]]
        L = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        a = np.unwrap(np.arctan2(*np.gradient(p, L, axis=0).T[::-1]))
        s.t, s.d = [t0], [ini]; v, d, t = v0, ini, t0
        while d < L[-1]:
            v = max(60, v + (G * math.sin(np.interp(d, L, a)) - atrito * v) / 1000); d += v / 1000; t += .001
            s.t.append(t); s.d.append(d)
        s.L, s.p, s.a, s.t0, s.t1, s.v1 = L, p, a, t0, t, v
    def em(s, t):
        d = np.interp(t, s.t, s.d)
        x, y, a = (np.interp(d, s.L, c) for c in (s.p[:, 0], s.p[:, 1], s.a))
        return x + math.sin(a) * 11, y - math.cos(a) * 11, math.degrees(a)

# ---------- poses ----------
def pe(p): return p[0] - 5, p[1] - 11

def K(t, ease, hip, n, f, lean=0, bend=0, head=0, na=(-8, 6), fa=(10, 22), rot=0):
    """n / f = pe perto / pe longe. ('w',x,y) mundo; (x,y) relativo ao quadril."""
    r = lambda q: (q[1] - hip[0], q[2] - hip[1]) if q[0] == "w" else q
    return t, ease, np.array([*hip, rot, lean, bend, head, *r(n), *r(f), *na, *fa], float)

EASE = dict(io=lambda u: u*u*(3-2*u), lin=lambda u: u, **{"in": lambda u: u*u, "out": lambda u: 1-(1-u)**2})

def toca(ks, t):
    i = min(max(bisect_right([k[0] for k in ks], t) - 1, 0), len(ks) - 1)
    if i == len(ks) - 1 or t <= ks[0][0]:
        return ks[i][2].copy()
    a, b = ks[i], ks[i + 1]
    return a[2] + (b[2] - a[2]) * EASE[b[1]]((t - a[0]) / (b[0] - a[0]))

def sentado(pista, t, na, fa, lean=-22):
    x, y, a = pista.em(t); rot = a * .55; d = math.radians(a - rot)
    def g(px, py): return px*math.cos(d) - py*math.sin(d), px*math.sin(d) + py*math.cos(d)
    w = math.sin(t * 19) * 5
    return np.array([x, y, rot, lean, 8, 6, *g(91, -7), *g(87, -30), na[0]+w, na[1]+w, fa[0]-w, fa[1]-w], float)

W_ = lambda p: ("w", *pe(p))
P1, P2, P3, P4 = PA
Q1, Q2, Q3, Q4 = PB
# A: disciplina
TA_PULO, TA_POUSO = 3.12, 4.06
pistaA = Pista([((510, 630), (560, 830), (650, 960), (770, 960)), ((770, 960), (870, 960), (950, 860), (1000, 760))], TA_POUSO, 560, ini=95)
KA = [
    K(0.00, "io", (170, 541), W_(P1), (30, 58), 8, 4, na=(-28, -8), fa=(30, 52)),
    K(0.42, "io", (232, 570), W_(P1), W_(P2), 16, 6, 4, na=(34, 58), fa=(-30, -14)),
    K(0.58, "out", (240, 584), W_(P1), W_(P2), 34, 14, 14, na=(48, 92), fa=(-52, -30)),
    K(1.02, "io", (284, 555), (-14, 60), W_(P2), 10, 5, 4, na=(6, 24), fa=(-10, 8)),
    K(1.48, "io", (338, 584), W_(P3), W_(P2), 14, 6, 4, na=(-34, -14), fa=(36, 60)),
    K(1.64, "out", (346, 598), W_(P3), W_(P2), 36, 14, 14, na=(-60, -34), fa=(50, 96)),
    K(2.08, "io", (383, 580), W_(P3), (-22, 58), 6, 4, 2, na=(-14, 4), fa=(18, 36)),
    K(2.34, "io", (381, 579), W_(P3), W_(P3), -4, -3, -6, na=(-10, 6), fa=(10, 22)),
    K(2.56, "io", (381, 579), W_(P3), W_(P3), -3, -2, -8, na=(-12, 4), fa=(10, 20)),
    K(2.90, "io", (366, 632), W_(P3), W_(P3), 58, 12, -22, na=(-88, -66), fa=(-70, -52)),
    K(3.00, "lin", (365, 635), W_(P3), W_(P3), 60, 12, -24, na=(-92, -70), fa=(-74, -56)),
    K(3.12, "in", (388, 578), W_(P3), W_(P3), 12, -4, -8, na=(110, 138), fa=(122, 150)),
    K(3.34, "out", (0, 0), (-14, 91), (-34, 82), 4, -8, -8, na=(158, 176), fa=(150, 172)),
    K(3.66, "io", (0, 0), (30, 66), (10, 74), 6, 2, 0, na=(120, 150), fa=(100, 134)),
    K(4.06, "io", (0, 0), (40, 72), (26, 78), -2, 6, 0, na=(100, 128), fa=(80, 118)),
]
# B: arrependimento
TB = 5.12
pistaB = Pista([((120, 1200), (140, 1430), (250, 1560), (390, 1560)), ((390, 1560), (540, 1560), (600, 1420), (640, 1290))], TB, 120, ini=14, atrito=.0)
B0 = (120, 1200)
CH = dict(na=(-52, 40), fa=(38, 158))        # mao na cintura + mao no queixo
KB = [K(0, "io", (116, 1099), W_(B0), W_(B0), -2, -3, 6, **CH)]
for i, tt in enumerate((.9, 1.8, 2.7, 3.5)):
    KB.append(K(tt, "io", (116 + (i % 2) * 2, 1099 + (i % 2) * 2), W_(B0), W_(B0), (3, -2)[i % 2], (2, -3)[i % 2], (14, 2)[i % 2], **CH))
KB += [
    K(4.35, "io", (116, 1099), W_(B0), W_(B0), -4, -4, -6, **CH),
    K(4.62, "io", (116, 1099), W_(B0), W_(B0), -6, -6, -8, na=(150, 172), fa=(140, 164)),
    K(4.86, "io", (116, 1120), W_(B0), W_(B0), 20, 6, 0, na=(-50, -30), fa=(-40, -20)),
    K(5.12, "in", (0, 0), (50, 66), (62, 52), -4, 6, 0, na=(60, 90), fa=(80, 110)),
]
TB_LIP = pistaB.t1
lx, ly, la = pistaB.em(TB_LIP)
POUSO = (768, 1238)
# mortal de costas com fisica: centro de massa em arco balistico e giro com momento angular constante
SUBIDA = 205                                              # altura do centro de massa acima da saida (px)
def massa(v):
    """centro de massa e inercia (em torno dele) no referencial do corpo"""
    e = E; dx, dy = ang(180-v[3], TRONCO*e); pts = [((0, 0), (dx, dy), 43.)]
    hx, hy = ang(180-v[3]*.75-v[5], (CAB_R+22)*e); c = (dx+hx, dy+hy); pts.append((c, c, 9.))
    for fx, fy in (v[6:8], v[8:10]):
        k, a = joelho(fx, fy, e); pts += [((0, 0), k, 11.), (k, a, 6.5)]
    for a1, a2 in (v[10:12], v[12:14]):
        x, y = ang(a1, BRACO*e); u, w = ang(a2, ANTEB*e); q = (dx+x, dy+y); pts += [((dx, dy), q, 3.5), (q, (q[0]+u, q[1]+w), 3.)]
    M = sum(p[2] for p in pts); mx = sum((p[0][0]+p[1][0])/2*p[2] for p in pts)/M; my = sum((p[0][1]+p[1][1])/2*p[2] for p in pts)/M; I = 0
    for a, b, m in pts:
        cx, cy = (a[0]+b[0])/2-mx, (a[1]+b[1])/2-my; I += m*(cx*cx+cy*cy+((a[0]-b[0])**2+(a[1]-b[1])**2)/12)
    return mx, my, I/M+150
def gira(x, y, g): c, q = math.cos(math.radians(g)), math.sin(math.radians(g)); return x*c-y*q, x*q+y*c
class Mortal:
    # k do voo: (lean, bend, head, pe perto, pe longe, braco perto, braco longe)
    def __init__(s, ini, fim):
        K_ = [(0, ini), (.13, [0, 0, -14, -14, -14, 10, 90, -4, 88, 168, 178, 156, 170]),            # estica e joga os bracos pra cima
              (.24, [0, 0, 4, -6, -8, 34, 74, 26, 78, 128, 150, 118, 142]),
              (.40, [0, 0, 44, 22, 22, 40, 20, 45, 29, 62, 104, 54, 98]),                              # encolhe: joelhos no peito, maos na canela
              (.60, [0, 0, 47, 24, 26, 41, 18, 46, 27, 60, 104, 52, 98]),
              (.76, [0, 0, 16, 8, 14, 32, 74, 48, 60, 74, 96, 58, 84]),                                # abre procurando o chao
              (.90, [0, 0, 2, 0, 12, -6, 88, 34, 78, 112, 130, 98, 118])]
        K_ = [(k, np.array(v, float) if len(v) == 14 else np.array([0, 0, 0]+list(v[2:]), float)) for k, v in K_]+[(1, fim)]
        s.ks = PchipInterpolator([k for k, _ in K_], np.array([v for _, v in K_])); s.ini, s.fim = ini, fim
        a, b = massa(ini), massa(fim); g0 = ini[2]; ax, ay = gira(a[0], a[1], g0)
        s.c0 = (ini[0]+ax, ini[1]+ay); s.c1 = (fim[0]+b[0], fim[1]+b[1]); s.vy = -math.sqrt(2*G*SUBIDA)
        s.T = (-s.vy+math.sqrt(s.vy**2+2*G*(s.c1[1]-s.c0[1])))/G
        k = np.linspace(0, 1, 400); w = np.array([1/massa(s.ks(q))[2] for q in k]); w *= np.minimum(1, .35+k/.10*.65); an = np.r_[0, np.cumsum((w[1:]+w[:-1])/2)]; s.k, s.an = k, g0+(-360-g0)*an/an[-1]
    def em(s, u):
        k = min(1, max(0, u/s.T)); v = s.ks(k).copy(); g = float(np.interp(k, s.k, s.an)); mx, my, _ = massa(v); mx, my = gira(mx, my, g)
        v[0] = s.c0[0]+(s.c1[0]-s.c0[0])*k-mx; v[1] = s.c0[1]+s.vy*u+G*u*u/2-my; v[2] = g; return v
_fim = K(0, "lin", POUSO, W_(Q1), W_(Q2), 8, 0, 0, na=(130, 160), fa=(120, 150))[2]
MORTAL = Mortal(sentado(pistaB, TB_LIP, (150, 170), (135, 155)), _fim)
TB_IMP = TB_LIP + MORTAL.T
ti = TB_IMP
def Z(dt): return ti + dt
KI = [
    K(Z(0), "lin", POUSO, W_(Q1), W_(Q2), 8, 0, 0, na=(130, 160), fa=(120, 150)),
    K(Z(.10), "out", (772, 1268), W_(Q1), W_(Q2), 62, 18, 26, na=(40, 60), fa=(50, 70)),
    K(Z(.34), "io", (766, 1256), W_(Q1), W_(Q2), 52, 14, 20, na=(16, 24), fa=(26, 34)),
    K(Z(.95), "io", (766, 1258), W_(Q1), W_(Q2), 58, 16, 26, na=(10, 20), fa=(20, 30)),
    K(Z(1.35), "io", (776, 1240), W_(Q1), W_(Q2), 26, 8, 4, na=(-24, 0), fa=(26, 50)),
    K(Z(1.70), "io", (800, 1236), (-22, 62), W_(Q2), 24, 8, 4, na=(20, 44), fa=(-20, 0)),
    K(Z(2.02), "in", (848, 1262), W_(Q3), W_(Q2), 26, 8, 6, na=(-40, -20), fa=(40, 66)),
    K(Z(2.14), "out", (852, 1280), W_(Q3), W_(Q2), 66, 20, 30, na=(30, 44), fa=(44, 60)),
    K(Z(2.50), "io", (849, 1277), W_(Q3), W_(Q2), 60, 18, 32, na=(8, 16), fa=(18, 26)),
    K(Z(3.10), "io", (849, 1280), W_(Q3), W_(Q2), 66, 20, 38, na=(4, 12), fa=(14, 22)),
    K(Z(3.70), "io", (849, 1278), W_(Q3), W_(Q2), 63, 19, 36, na=(6, 14), fa=(16, 24)),
]
MANCHAS_A = [(P1, -.2, 17), (P2, .44, 19), (P3, 1.5, 23)]
MANCHAS_B = [(Q1, ti, 34), (Q2, ti + .03, 38), (Q3, ti + 2.04, 32)]
IMPACTOS = [(.43, 3), (1.5, 3), (ti, 20), (ti + 2.04, 8)]
VX_A, VY_A = pistaA.v1 * math.cos(math.radians(pistaA.em(pistaA.t1)[2])), pistaA.v1 * math.sin(math.radians(pistaA.em(pistaA.t1)[2]))

def mistura(a, b, u): u = EASE["io"](min(1, max(0, u))); return a + (b - a) * u

def poseA(t):
    if t < TA_PULO: return toca(KA, t)
    if t < TA_POUSO:
        v = toca(KA, t); u = t - TA_PULO; T = TA_POUSO - TA_PULO
        x0, y0 = KA[11][2][:2]; x1, y1, a1 = pistaA.em(TA_POUSO)
        v[0] = x0 + (x1-x0)*u/T; v[1] = y0 + ((y1-y0) - G*T*T/2)/T*u + G*u*u/2
        s = sentado(pistaA, TA_POUSO, (60, 90), (80, 110)); w = mistura(v, s, (u/T - .7)/.3); w[:2] = v[:2]
        return w
    if t < pistaA.t1:
        k = (t - TA_POUSO) / .3
        return sentado(pistaA, t, (60 + 95*min(1, k), 90 + 85*min(1, k)), (80 + 60*min(1, k), 110 + 50*min(1, k)))
    u = t - pistaA.t1; v = sentado(pistaA, pistaA.t1, (155, 175), (140, 160))
    v[0] += VX_A*u; v[1] += VY_A*u + G*u*u/2
    return v

def poseB(t):
    if t < TB:
        v = toca(KB, t)
        if t > 4.86:
            u = EASE["in"]((t-4.86)/(TB-4.86)); x, y, _ = pistaB.em(TB)
            s = sentado(pistaB, TB, (60, 90), (80, 110)); a = KB[-2][2]
            v = a + (s - a)*u
        return v
    if t < TB_LIP:
        k = min(1, (t - TB) / .4)
        return sentado(pistaB, t, (60 + 90*k, 90 + 80*k), (80 + 55*k, 110 + 45*k))
    if t < ti:
        return MORTAL.em(t - TB_LIP)
    v = toca(KI, t); u = t - ti
    tr = 1.1 if u > .3 else 0            # tremor de dor (so tronco e bracos)
    v[3] += math.sin(t*47)*tr; v[10] += math.sin(t*53)*2*tr; v[12] += math.sin(t*41)*2*tr
    return v

# ---------- desenho ----------
_c = {}
def rec():
    if not _c:
        _c.update(h=fonte(700, 50), f=fonte(700, 40), r=fonte(400, 34),
                  A=skia.Path(), B=skia.Path())
        for k, s in (("A", SVG_A), ("B", SVG_B)): _c[k] = svg(s)
    return _c

def svg(s):
    p = skia.Path()
    for tok in s.replace("M", "|M").replace("L", "|L").replace("C", "|C").split("|")[1:]:
        n = [float(x) for x in tok[1:].replace(",", " ").split()]
        {"M": p.moveTo, "L": p.lineTo, "C": p.cubicTo}[tok[0]](*n)
    return p

def ss(t, a, b): u = min(1, max(0, (t-a)/(b-a))); return u*u*(3-2*u)

def texto(cv, s, f, x, y, a, centro=False, cor=(255, 255, 255)):
    if a <= 0: return
    if centro: x -= f.measureText(s) / 2
    cv.drawString(s, x, y, f, skia.Paint(AntiAlias=True, Color=skia.Color(*cor, int(a*255))))

def terreno(cv, path, y0, y1, manchas, t, a):
    base = dict(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=10, StrokeJoin=skia.Paint.kMiter_Join, StrokeMiter=9)
    p = skia.Paint(**base); p.setShader(skia.GradientShader.MakeLinear([(0, y0), (0, y1)], [0xFFF2F2F2, 0xFF757575, 0xFF9A9A9A], [0, .3, 1]))
    p.setAlphaf(a); cv.drawPath(path, p)
    for (x, y), t0, r in manchas:
        k = ss(t, t0, t0 + .5)
        if k <= 0: continue
        cv.save(); c = skia.Path()
        rr = r * (.45 + .55*k) if t0 >= 0 else r
        c.moveTo(x-40, y-30); c.lineTo(x+40, y-30); c.lineTo(x+40, y+rr*.8)       # borda escorrida
        for i, h in enumerate((1.25, .7, 1.5, .85, 1.15, .75)): c.lineTo(x+22-i*9, y+rr*h)
        c.lineTo(x-40, y+rr*.8); c.close(); cv.clipPath(c, doAntiAlias=True)
        cv.drawPath(path, skia.Paint(**base, Color=skia.Color(196, 12, 22, int(255*a)))); cv.restore()

def gotas(cv, t):
    rng = np.random.RandomState(4)
    for (x, y), t0, n, f in ((P2, .43, 4, .6), (P3, 1.5, 4, .6), (Q1, ti, 9, 1), (Q2, ti, 9, 1), (Q3, ti+2.04, 6, .8)):
        for _ in range(n):
            vx, vy, r = rng.uniform(-190, 190)*f, rng.uniform(-420, -150)*f, rng.uniform(2.5, 5)
            u = t - t0
            if 0 < u < .6:
                cv.drawCircle(x+vx*u, y-6+vy*u+G*u*u/2, r*(1-u/.6), skia.Paint(AntiAlias=True, Color=skia.Color(196, 12, 22)))

def quadro(t):
    c = rec(); sf = skia.Surface(W, H); cv = sf.getCanvas()
    bg = skia.Paint(); bg.setShader(skia.GradientShader.MakeLinear([(0, 0), (0, H)], [0xFF000000, 0xFF050505, 0xFF141414], [0, .4, 1])); cv.drawPaint(bg)
    s = sum(a*math.exp(-(t-q)*9)*math.sin((t-q)*70) for q, a in IMPACTOS if t >= q)
    cv.translate(s*.35, s)
    foco = ss(t, 4.55, 5.05); aA, aB = 1-.62*foco, .42+.58*foco
    fim = ss(t, ti+.9, ti+1.3); g = 1-ss(t, ti-.1, ti+.1)
    for i, l in enumerate(GANCHO): texto(cv, l, c["h"], W/2, 222+i*66, g, True)
    for i, l in enumerate(FINAL): texto(cv, l, c["f"], W/2, 232+i*62, ss(t, ti+.8+i*.7, ti+1.1+i*.7), True)
    terreno(cv, c["A"], 630, 960, MANCHAS_A, t, aA); terreno(cv, c["B"], 1200, 1560, MANCHAS_B, t, aB)
    texto(cv, ROTULO_A, c["r"], 95, 905, aA)
    for i, l in enumerate(ROTULO_B): texto(cv, l, c["r"], 690, 1502+i*46, aB)
    if ASSINATURA: texto(cv, ASSINATURA, c["r"], W/2, 1680, .6, True)
    va = poseA(t)
    if va[0] < W+200: desenha(cv, dict(zip(CANAIS, va)), E)
    desenha(cv, dict(zip(CANAIS, poseB(t))), E, .55+.45*foco)
    gotas(cv, t)
    return sf.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)[:, :, :3]

def borrado(i):
    ac = np.zeros((H, W, 3), np.uint16)
    for k in range(SUB): ac += quadro(i/FPS + k/SUB*.5/FPS)
    return (ac // SUB).astype(np.uint8).tobytes()

if __name__ == "__main__":
    print(f"A pousa {TA_POUSO:.2f} sai {pistaA.t1:.2f} | B desce {TB:.2f} rampa {TB_LIP:.2f} impacto {ti:.2f}")
    if "--quadros" in sys.argv:
        ts = [float(x) for x in sys.argv[2].split(",")]; from PIL import Image
        ims = [Image.fromarray(quadro(t)).crop((0, 150, W, 1600)).resize((432, 580)) for t in ts]
        n = 6; o = Image.new("RGB", (n*436, -(-len(ims)//n)*584), "#444")
        for i, m in enumerate(ims): o.paste(m, (i % n*436, i//n*584))
        o.save(sys.argv[3]); sys.exit()
    import som
    wav = "/tmp/duas-dores.wav"; som.gera(wav, DUR, dict(passos=[.43, 1.5], pulo=TA_PULO, desA=(TA_POUSO, pistaA.t1), desB=(TB, TB_LIP), impacto=ti, passo2=ti+2.04))
    out = sys.argv[1] if len(sys.argv) > 1 else f"{AQUI}/duas-dores.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", wav,
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-af", "loudnorm=I=-14:TP=-2:LRA=11,aresample=192000,alimiter=limit=0.7:level=false", "-ar", "48000", "-c:a", "aac", "-b:a", "192k", "-t", str(DUR), "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    with Pool(4) as p:
        for b in p.imap(borrado, range(int(DUR*FPS)), 4): ff.stdin.write(b)
    ff.stdin.close(); sys.exit(ff.wait())
