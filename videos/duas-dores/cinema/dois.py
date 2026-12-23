"""python dois.py <pasta dos passes> <saida.mp4 | folha.png t1,t2,...>: os dois bonecos 2D no mundo 3D, tempos iguais aos do 2D"""
import sys, os, io, math, random, subprocess
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, skia
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter as gf, zoom as zm, shift
import render as R
import ritmo
from boneco import desenha, CANAIS
P, OUT = sys.argv[1], sys.argv[2]; FPS, DUR, SUB = 30, ritmo.DUR, 10; W, H = 1080, 1920
ss, ti = R.ss, R.ti
GANCHO, FINAL = ["DUAS DORES", "VOCÊ ESCOLHE UMA"], ["UMA DOR PASSA", "A OUTRA FICA"]
_A = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets"); _U = _A+"/fontes-usuario/"; _F = {}
FONTE = _A+"/fontes/LeagueGothic-Regular.ttf"; IMPACTO, BASICA, CLASSICA = _U+"Coolvetica Hv Comp.otf", _U+"CreatoDisplay-Medium.otf", _U+"AlteHaasGroteskBold.ttf"
USUARIO = os.environ.get("ESTILO") == "usuario"          # fontes enviadas pelo usuario
def fonte(z, arq=FONTE):
    if (z, arq) not in _F:
        tf = skia.Typeface.MakeFromFile(arq); assert tf, arq
        f = skia.Font(tf, z); f.setSubpixel(True); _F[z, arq] = f
    return _F[z, arq]
OURO, CLARO, VERM = (240, 200, 130), (255, 250, 242), (226, 52, 48)
G = {}
def carrega():
    if G: return
    for n in ("base", "a_frio", "a_ouro", "b_frio", "b_ouro"):
        s, l = np.load(f"{P}/{n}.npy"), np.load(f"{P}/{n}_limpo.npy")
        G[n] = l; d = s-l; G["s_"+n] = d if n != "base" else d
    m = np.load(f"{P}/mascara.npy"); G["frente"], G["perto"] = np.clip(m[..., 0], 0, 1), np.clip(m[..., 1], 0, 1)
    h, w = m.shape[:2]; G["hw"] = h, w; G["y"], G["x"] = np.mgrid[0:h, 0:w].astype(np.float32); k = h/H; G["y"] /= k; G["x"] /= k
# ---------- AgX (aproximacao polinomial) ----------
A1 = np.array([[.842479, .0784336, .0792237], [.0423283, .878469, .0791661], [.0423757, .0784336, .879142]], np.float32)
A2 = np.linalg.inv(A1).astype(np.float32)
def agx(x, exp=0.):
    x = np.maximum(x*2**exp, 0) @ A1.T; x = np.clip((np.log2(np.maximum(x, 1e-10))+12.47393)/(4.026069+12.47393), 0, 1); x2 = x*x; x4 = x2*x2
    x = 15.5*x4*x2 - 40.14*x4*x + 31.96*x4 - 6.868*x2*x + .4298*x2 + .1191*x - .00232
    x = np.maximum(x, 0)**1.28; l = (x @ np.array([.2126, .7152, .0722], np.float32))[..., None]; x = l+(x-l)*1.25
    return np.clip(x @ A2.T, 0, 1)
# ---------- roteiro da luz ----------
def pesos(t):
    ga = ss(t, 2.9, 4.3); foco = ss(t, 4.5, 5.05); cai = ss(t, ti-.45, ti+.05); fimA = 1-.62*foco-.24*ss(t, ti-.2, ti+.5)
    return dict(base=1.0, a_frio=(1-.85*ga)*fimA, a_ouro=(.10+.90*ga)*fimA, b_ouro=(.30+.70*foco)*(1-.93*cai), b_frio=.05+.95*cai), foco, cai, ga
MAN = [(R.P1, -1, "a"), (R.P2, .42, "a"), (R.P3, 1.48, "a"), (R.Q1, ti, "b"), (R.Q2, ti+.02, "b"), (R.Q3, ti+2.03, "b")]
def mancha(t, c):
    m = np.zeros(G["hw"], np.float32)
    for (x, y), q, l in MAN:
        if l == c:
            k = 1. if q < 0 else ss(t, q, q+.7)
            if k > 0: m = np.maximum(m, (np.abs(G["x"]-x) < 34) * np.clip((y-20+k*110-G["y"])/6, 0, 1))
    return m[..., None]
# ---------- particulas (px do 2D) ----------
rg = random.Random(9); FA = []
for pista, a, b, n in ((R.pistaA, R.TA_POUSO, R.pistaA.t1, 260), (R.pistaB, R.TB, R.TB_LIP, 360)):
    for _ in range(n):
        tb = rg.uniform(a+.02, b); x, y, _a = pista.em(tb); x2, y2, _ = pista.em(tb+.01); f = rg.uniform(15, 60)
        FA.append((tb, x+rg.uniform(-4, 4), y+9, (x2-x)*f+rg.uniform(-100, 40), (y2-y)*f-rg.uniform(20, 260), rg.uniform(.18, .55), rg.uniform(1.3, 3.0)))
GO = []
for (x, y), q, n, v in ((R.P2, .43, 14, .75), (R.P3, 1.5, 14, .75), (R.Q1, ti, 24, 1), (R.Q2, ti+.02, 24, 1), (R.Q3, ti+2.04, 16, .8)):
    for _ in range(n): GO.append((q, x, y-6, rg.uniform(-210, 210)*v, rg.uniform(-470, -130)*v, rg.uniform(1.8, 4.6)))
PO = [(rg.uniform(0, W), rg.uniform(0, H), rg.uniform(-9, 9), rg.uniform(-14, 5), rg.uniform(.7, 2.0) if rg.random() < .88 else rg.uniform(3, 6), rg.uniform(0, 6.28)) for _ in range(330)]
def poeira(cv, t):
    for x, y, vx, vy, r, f in PO:                         # graos no ar; perto da lente ficam grandes e macios
        X, Y = (x+vx*t+9*math.sin(t*.5+f)) % W, (y+vy*t+6*math.cos(t*.4+f)) % H; a = (.55+.45*math.sin(t*1.1+f))*(1 if r < 2.5 else .22)
        p = skia.Paint(AntiAlias=True, Color=skia.Color(255, 255, 255, int(230*a)))
        if r > 2.5: p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, r*.35))
        cv.drawCircle(X, Y, r, p)
def camada(t, fn, SUB=SUB, v=1.):
    """desenha em RGBA com borrao de movimento"""
    h, w = G["hw"]; ac = np.zeros((h, w, 4), np.float32)
    for i in range(SUB):
        sf = skia.Surface(w, h); cv = sf.getCanvas(); cv.clear(0); cv.scale(w/W, h/H); fn(cv, t+i/SUB*.5/FPS*v)
        q = sf.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType).astype(np.float32); q[..., :3] *= q[..., 3:]/255; ac += q
    return ac/(255*SUB)
def bon(lado):
    f = R.poseA if lado == "a" else R.poseB
    def fn(cv, t):
        v = f(t)
        if v[0] < W+220: desenha(cv, dict(zip(CANAIS, v)), R.E)
    return fn
def faiscas(cv, t):
    for tb, x, y, vx, vy, vd, e in FA:
        u = t-tb
        if 0 < u < vd:
            k = 1-u/vd; X, Y = x+vx*u, y+vy*u+450*u*u; L = .035
            cv.drawLine(X, Y, X-vx*L, Y-(vy+900*u)*L, skia.Paint(AntiAlias=True, StrokeWidth=e*(.5+.5*k), StrokeCap=skia.Paint.kRound_Cap, Color=skia.Color(255, int(125+110*k), int(40+130*k*k), int(255*min(1, k*2)))))
def gotas(cv, t):
    for q, x, y, vx, vy, r in GO:
        u = t-q
        if 0 < u < .8:
            X, Y = x+vx*u, y+vy*u+700*u*u; a = math.degrees(math.atan2(vy+1400*u, vx)); s = min(.9, math.hypot(vx, vy+1400*u)/900)
            cv.save(); cv.translate(X, Y); cv.rotate(a); cv.drawOval(skia.Rect.MakeLTRB(-r*(1+s), -r, r*(1+s), r), skia.Paint(AntiAlias=True, Color=skia.Color(130, 4, 10))); cv.drawCircle(-r*.2, -r*.3, r*.3, skia.Paint(AntiAlias=True, Color=skia.Color(235, 90, 95))); cv.restore()
LEVE = lambda a, s, q=4: zm(gf(a[::q, ::q], s/q), q, order=1)[:a.shape[0], :a.shape[1]]
def quadro(f):
    carrega(); T = f/FPS; t = float(ritmo.cena(T)); v = ritmo.taxa(T); w, foco, cai, ga = pesos(t); k = G["hw"][0]/H
    ma, mb = mancha(t, "a"), mancha(t, "b"); L = 0
    for n, q in w.items():
        L = L + q*(G[n] + G["s_"+n]*(np.maximum(ma, mb)))
    ca, cb = camada(t, bon("a"), v=v), camada(t, bon("b"), v=v); fr = G["frente"][..., None]; pt = G["perto"]
    if t > R.TB: fr = fr*1.0
    aA, aB = ca[..., 3]*(1-fr[..., 0]), cb[..., 3]*(1-fr[..., 0])
    # sombra do boneco no cenario proximo + luz que ele devolve
    for al, fo in ((ca[..., 3], .55), (cb[..., 3], .5+.15*foco)):
        s = np.clip(LEVE(shift(al, (16*k, -13*k), order=0), 7*k)*1.25, 0, 1)*pt; L = L*(1-fo*s[..., None])
    luzA = np.array((.55, .76, 1))*(1-ga)+np.array((1, .72, .38))*ga; luzB = np.array((1, .72, .38))*(1-cai)+np.array((.5, .73, 1))*cai
    brA = 1.0; brB = .80+.20*foco                      # quem espera fica um pouco mais apagado
    L = L.astype(np.float32) + (LEVE(aA, 30*k)[..., None]*luzA*.10*brA + LEVE(aB, 30*k)[..., None]*luzB*.10*brB*brB).astype(np.float32)*(1+pt[..., None])
    fa = camada(t, faiscas, v=v) if R.TA_POUSO < t < R.TB_LIP+.6 else None
    if fa is not None: L = L + LEVE(fa[..., 3], 22*k)[..., None]*np.array((1, .45, .12), np.float32)*1.6
    o = agx(L.astype(np.float32), 1.0)
    l = np.clip(o-.72, 0, 1); o = 1-(1-o)*(1-np.clip(sum(np.stack([LEVE(l[..., c], s*k) for c in range(3)], -1)*m for s, m in ((12, .35), (40, .4), (100, .4))), 0, 1)*.7)
    o *= (1-.38*np.clip((np.hypot(G["x"]/W-.5, (G["y"]/H-.5)*1.02)-.34)/.42, 0, 1)**1.6)[..., None]
    for cam, al, luz, br in ((ca, aA, luzA, brA), (cb, aB, luzB, brB)):
        o = 1-(1-o)*(1-(LEVE(al, 24*k)*.13+LEVE(al, 8*k, 2)*.09)[..., None]*luz*br)
        e = 5*k; bo = (np.clip(al-shift(gf(al, 1.6*k), (.5*e, -e), order=1), 0, 1)*al)[..., None]*.55
        cor = cam[..., :3]*(1-fr); o = o*(1-al[..., None]) + (cor*(1-bo)+luz*bo*al[..., None])*br
    lz = np.stack([LEVE(o[..., c], 14*k) for c in range(3)], -1); po = camada(T, poeira, 2)[..., 3:]; o = o+po*np.clip(lz*2.1-.04, 0, 1)*(1-np.clip(aA+aB, 0, 1)[..., None])*(1-o)   # so aparece onde ha luz
    if fa is not None: o = 1-(1-o)*(1-np.clip(fa[..., :3]*1.5, 0, 1))
    if any(0 < t-q < .8 for q, *_ in GO): go = camada(t, gotas, v=v); o = o*(1-go[..., 3:]) + go[..., :3]
    # camera: quase fixa, avanca de leve para o caminho ativo e treme nos impactos
    z = 1+.045*ss(t, 0, 4.4)-.045*ss(t, 4.4, 5.3)+.05*ss(t, 5.1, ti)+.03*ss(t, ti+.1, ti+4)+.075*(math.exp(-(t-ti)*3.2) if t >= ti else 0)+.03*ss(t, R.TB_LIP, ti); cy = 960-90*ss(t, 0, 4.4)+90*ss(t, 4.4, 5.3)+110*ss(t, 5.1, ti)
    tr = sum(a*math.exp(-(t-q)*9)*math.sin((t-q)*70) for q, a in ((.43, 4), (1.5, 4), (ti, 22), (ti+2.04, 9)) if t >= q)
    o = np.clip(o + (np.random.default_rng(f).normal(0, 1, o.shape[:2])*.009)[..., None], 0, 1)
    h, wd = G["hw"]; rgba = np.dstack([(o*255+.5).astype(np.uint8), np.full((h, wd), 255, np.uint8)]); im = skia.Image.fromarray(np.ascontiguousarray(rgba), colorType=skia.kRGBA_8888_ColorType)
    sf = skia.Surface(W, H); cv = sf.getCanvas(); cv.translate(540, 960+tr); cv.scale(z, z); cv.translate(-540-tr*.35, -cy+(cy-960)*(1-1/z)*0); cv.translate(0, (cy-960)*1.0)
    q = (cy-960)*(z-1)/z; cv.translate(0, -q); cv.drawImageRect(im, skia.Rect.MakeWH(W, H), skia.SamplingOptions(skia.CubicResampler.CatmullRom()))
    def tx(s, z, x, y, a, cor=CLARO, tr=0., centro=False, grad=False, arq=FONTE):
        """letra de cartaz: espacada, com sombra macia, brilho leve e degrade de luz"""
        if a <= 0: return
        ft = fonte(z, arq); lg = [ft.measureText(c)+tr for c in s]
        if centro: x -= (sum(lg)-tr)/2
        ps = [skia.Point(x+sum(lg[:i]), y) for i in range(len(s))]; b = skia.TextBlob.MakeFromPosText(s, ps, ft)
        def pinta(p, dy=0): cv.drawTextBlob(b, 0, dy, p)
        bl = lambda q: skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, q)
        pinta(skia.Paint(AntiAlias=True, Color=skia.Color(0, 0, 0, int(190*a)), MaskFilter=bl(z*.14)), z*.03)
        pinta(skia.Paint(AntiAlias=True, Color=skia.Color(*cor, int(70*a)), MaskFilter=bl(z*.22)))
        p = skia.Paint(AntiAlias=True, Color=skia.Color(*cor, int(255*a)))
        if grad:
            baixo = tuple(int(v*.66) for v in cor); p.setShader(skia.GradientShader.MakeLinear([skia.Point(0, y-z*.72), skia.Point(0, y)], [skia.Color(*cor), skia.Color(*baixo)])); p.setAlphaf(a)
        pinta(p)
    if USUARIO:                                           # impacto / basica / classica
        tx("Dor da disciplina", 37, 72, 908, 1-.5*foco, arq=CLASSICA)
        tx("Dor do", 37, 690, 1510, .5+.5*foco, arq=CLASSICA); tx("arrependimento", 37, 690, 1554, .5+.5*foco, arq=CLASSICA)
        cv.resetMatrix(); ga_ = 1-ss(t, ti-.1, ti+.1); q0, q1 = ti+.6, ti+1.75
        tx("DUAS DORES", 150, W/2, 204, ga_, tr=3+.35*T, centro=True, grad=True, arq=IMPACTO); tx("VOCÊ ESCOLHE UMA", 41, W/2, 274, ga_, OURO, 8+.35*T, True, arq=BASICA)
        soco = 1+.22*(1-ss(t, q1, q1+.14))                # a ultima frase entra com um soco
        tx("UMA DOR PASSA", 46, W/2, 158, ss(t, q0, q0+.3), tr=9+.7*max(0, t-q0), centro=True, arq=BASICA); tx("A OUTRA FICA", round(158*soco, 1), W/2, 306+(soco-1)*60, ss(t, q1, q1+.12), VERM, 3+.7*max(0, t-q1), True, True, arq=IMPACTO)
    else:
        tx("DOR DA DISCIPLINA", 46, 72, 912, 1-.5*foco, tr=4)
        tx("DOR DO", 46, 690, 1516, .5+.5*foco, tr=4); tx("ARREPENDIMENTO", 46, 690, 1564, .5+.5*foco, tr=4)
        cv.resetMatrix(); ga_ = 1-ss(t, ti-.1, ti+.1)         # titulo respira: espacamento abre devagar
        tx(GANCHO[0], 118, W/2, 196, ga_, tr=5+.38*T, centro=True, grad=True); tx(GANCHO[1], 60, W/2, 270, ga_, OURO, 9+.46*T, True)
        q0, q1 = ti+.6, ti+1.75
        tx(FINAL[0], 104, W/2, 196, ss(t, q0, q0+.35), tr=5+.9*max(0, t-q0), centro=True, grad=True); tx(FINAL[1], 104, W/2, 306, ss(t, q1, q1+.3), VERM, 5+.9*max(0, t-q1), True, True)
    return sf.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)[:, :, :3]
def by(f): return np.ascontiguousarray(quadro(f)).tobytes()
if __name__ == "__main__":
    if OUT.endswith(".png"):
        from PIL import Image
        fs = [round(float(x)*FPS) for x in sys.argv[3].split(",")]; lg = int(sys.argv[4]) if len(sys.argv) > 4 else 400; al = lg*16//9
        with Pool(4) as p: q = p.map(quadro, fs, 1)
        n = min(5, len(fs)); o = Image.new("RGB", (n*(lg+4), -(-len(fs)//n)*(al+4)))
        for i, a in enumerate(q): o.paste(Image.fromarray(a).resize((lg, al), Image.LANCZOS), (i%n*(lg+4), i//n*(al+4)))
        o.save(OUT); sys.exit()
    import efeitos; wav = OUT+".wav"; efeitos.gera(wav, DUR)
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1080x1920", "-r", str(FPS), "-i", "-", "-i", wav, "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264", "-crf", "18", "-preset", "medium", 
        "-ar", "48000", "-c:a", "aac", "-b:a", "192k", "-t", str(DUR), "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
    with Pool(4) as p:
        for q in p.imap(by, range(round(FPS*DUR)), 2): ff.stdin.write(q)
    ff.stdin.close(); r = ff.wait(); os.remove(wav); sys.exit(r)
