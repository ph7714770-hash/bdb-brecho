"""Boneco branco de palito. Medidas e cores tiradas das imagens de referencia.

Pose = dict com quadril, rotacao, tronco, pes (relativos ao quadril) e angulos dos bracos.
Angulos de braco: 0 = pra baixo, 90 = pra frente, 180 = pra cima, negativo = pra tras.
"""
import math
import skia

BRANCO, FUNDO_MEMBRO, PRETO = 0xFFFFFFFF, 0xFFD9CACB, 0xFF000000
# unidades da folha de poses (cabeca com raio externo 68)
CAB_R, ANEL, TRACO = 68, 22, 27
TRONCO, BRACO, ANTEB, COXA, CANELA, PE = 130, 80, 80, 92, 92, 30
CANAIS = "hx hy rot lean bend head nx ny fx fy na1 na2 fa1 fa2".split()


def ang(a, l):
    r = math.radians(a)
    return math.sin(r) * l, math.cos(r) * l


def joelho(fx, fy, e):
    """IK de 2 ossos, joelho sempre pra frente. Devolve joelho e tornozelo."""
    a, b = COXA * e, CANELA * e
    d = max(1e-3, math.hypot(fx, fy))
    m = (a + b) * .998
    if d > m:
        fx, fy, d = fx * m / d, fy * m / d, m
    c = max(-1, min(1, (a * a + d * d - b * b) / (2 * a * d)))
    t = math.atan2(fy, fx) - math.acos(c)
    return (a * math.cos(t), a * math.sin(t)), (fx, fy)


def desenha(cv, p, e=.5, alpha=1.0):
    def tinta(cor, w=TRACO, canto=True):
        q = skia.Paint(AntiAlias=True, Color=cor, Style=skia.Paint.kStroke_Style, StrokeWidth=w * e,
                       StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join)
        if canto:
            q.setPathEffect(skia.CornerPathEffect.Make(16 * e))
        return q

    def linha(pts, cor, w=TRACO):
        path = skia.Path(); path.moveTo(*pts[0])
        for q in pts[1:]:
            path.lineTo(*q)
        cv.drawPath(path, tinta(cor, w))

    cv.save()
    if alpha < 1:
        cv.saveLayerAlpha(None, int(alpha * 255))
    cv.translate(p["hx"], p["hy"]); cv.rotate(p["rot"])
    dx, dy = ang(180 - p["lean"], TRONCO * e)
    omb = (dx, dy)

    def perna(fx, fy, cor):
        k, a = joelho(fx, fy, e)
        d = math.atan2(a[1] - k[1], a[0] - k[0]) - math.pi / 2 - .12
        linha([(0, 0), k, a, (a[0] + math.cos(d) * PE * e, a[1] + math.sin(d) * PE * e)], cor)

    def braco(a1, a2, cor):
        x, y = ang(a1, BRACO * e); u, v = ang(a2, ANTEB * e)
        c = (omb[0] + x, omb[1] + y)
        linha([omb, c, (c[0] + u, c[1] + v)], cor)

    braco(p["fa1"], p["fa2"], FUNDO_MEMBRO)
    perna(p["fx"], p["fy"], FUNDO_MEMBRO)
    hx, hy = ang(180 - p["lean"] * .75 - p["head"], (CAB_R + 22) * e)
    cab = (omb[0] + hx, omb[1] + hy)
    linha([omb, cab], FUNDO_MEMBRO, 23)
    cv.drawCircle(*cab, (CAB_R - ANEL / 2) * e, skia.Paint(AntiAlias=True, Color=PRETO))
    cv.drawCircle(*cab, (CAB_R - ANEL / 2) * e, skia.Paint(
        AntiAlias=True, Color=BRANCO, Style=skia.Paint.kStroke_Style, StrokeWidth=ANEL * e))
    # tronco levemente curvo
    n = p["bend"] * e
    l = math.hypot(*omb)
    path = skia.Path(); path.moveTo(0, 0)
    path.quadTo(omb[0] / 2 + omb[1] / l * n, omb[1] / 2 - omb[0] / l * n, *omb)
    cv.drawPath(path, tinta(BRANCO, canto=False))
    perna(p["nx"], p["ny"], BRANCO)
    braco(p["na1"], p["na2"], BRANCO)
    if alpha < 1:
        cv.restore()
    cv.restore()
