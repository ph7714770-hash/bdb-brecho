"""Roteiro no tempo: video (s) -> cena, pose, camera, luz e textos."""
import os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import render as R
FPS, DUR = 30, 12.0
CORTE, B_INI = 5.10, 4.15
LENTA = (R.TB_LIP + .12, R.ti - .10, .42)          # camera lenta antes da queda
_v = np.arange(0, DUR - CORTE + 1, 1/600); _p = [B_INI]
for _ in _v[1:]: _p.append(_p[-1] + (LENTA[2] if LENTA[0] < _p[-1] < LENTA[1] else 1) / 600)
def pose_t(v): return ("A", v) if v < CORTE else ("B", float(np.interp(v - CORTE, _v, _p)))
def video_b(p): return CORTE + float(np.interp(p, _p, _v))
def ss(t, a, b): u = min(1, max(0, (t-a)/(b-a))); return u*u*(3-2*u)
def chaves(t, ks):
    for (a, x), (b, y) in zip(ks, ks[1:]):
        if t <= b: return x + (y-x)*ss(t, a, b)
    return ks[-1][1]
def _segue(f, a, b, sig):
    t = np.arange(a, b, 1/120); q = np.array([f(x)[:2] for x in t]) * .01; q[:, 1] *= -1
    k = np.exp(-.5*(np.arange(-90, 91)/120/sig)**2); k /= k.sum()
    q = np.stack([np.convolve(np.pad(q[:, i], 90, "edge"), k, "valid") for i in (0, 1)], 1)
    return lambda x: (np.interp(x, t, q[:, 0]), np.interp(x, t, q[:, 1]))
SA, SB = _segue(R.poseA, -.2, 5.3, .13), _segue(R.poseB, 3.5, 12, .12)
def camera(v):
    """alvo x, alvo z, distancia (= altura visivel), giro"""
    c, p = pose_t(v)
    if c == "A":
        x, z = SA(min(p, 4.72)); k = ss(p, .55, 1.25)
        fx, fz = chaves(p, [(0, 2.50), (.42, 2.74)]), chaves(p, [(0, -6.30), (.42, -6.42)])
        d = chaves(p, [(0, 2.35), (.42, 1.75), (.55, 1.7), (1.25, 4.5), (2.4, 4.1), (3.0, 3.7), (3.5, 5.6), (4.2, 5.0), (5.1, 6.2)])
        al = (fx + (x+.25-fx)*k, fz + (z+.45-fz)*k); g = chaves(p, [(0, -4), (1.25, 0), (3.9, 0), (4.6, 4)])
    else:
        x, z = SB(p); fim = ss(p, R.ti+.2, R.ti+1.2)
        d = chaves(p, [(B_INI, 4.3), (5.0, 4.8), (5.8, 5.4), (6.4, 5.2), (R.ti-.05, 4.1), (R.ti+.3, 4.9), (R.ti+2, 4.7), (R.ti+4.2, 4.0)])
        al = (x+chaves(p, [(6.0, .25), (6.5, -.25), (6.70, .28), (R.ti+.12, .5), (R.ti+1.2, .42)]), z+.45+.25*fim); g = chaves(p, [(B_INI, 0), (5.9, 4), (6.6, -5), (R.ti+.3, 0), (R.ti+4, 3)])
    b = 0
    for cc, q, a in (("A", .43, .035), ("A", 1.5, .04), ("B", R.ti, .20), ("B", R.ti+2.04, .07)):
        if cc == c and p >= q: b += a*math.exp(-(p-q)*8)*math.sin((p-q)*75)
    return al[0]+b*.4, al[1]+b, d, g
def dourado(v):
    c, p = pose_t(v)
    return ss(p, 2.9, 4.3) if c == "A" else 1 - ss(p, 5.9, R.ti-.05)
# (inicio, fim, linhas, tamanho)
TEXTOS = [(0.0, .68, ["Duas dores."], 64, 1330),
          (1.12, 2.05, ["Você", "escolhe uma."], 56),
          (2.15, CORTE-.1, ["Disciplina:", "dói agora."], 56),
          (CORTE+.1, video_b(R.TB_LIP)+.1, ["Arrependimento:", "dói depois."], 56),
          (video_b(R.ti)+1.0, 99, ["Uma dor passa."], 60),
          (video_b(R.ti)+2.3, 99, ["", "A outra fica."], 60)]
EVENTOS = dict(passos=[.43, 1.5], pulo=R.TA_PULO, desA=(R.TA_POUSO, R.pistaA.t1), desB=(video_b(R.TB), video_b(R.TB_LIP)),
               impacto=video_b(R.ti), passo2=video_b(R.ti+2.04), silencio=(video_b(LENTA[0]), video_b(R.ti)))
