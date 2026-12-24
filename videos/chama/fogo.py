"""python fogo.py <saida.npz> [previa.png t1,t2,...]: simulacao 2D de fluido do fogo (calor, empuxo, turbulencia).
A labareda sai da cabeca do 2026, atravessa o furo na parede e acende o 2027. Guarda temperatura e fagulhas por quadro."""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from scipy.fft import rfft2, irfft2, fftfreq, rfftfreq
import cena as C
from cena import CHAO, MURO, FPS, DUR, INI, E, ss
PX, X0, Y0, NX, NY = 2.0, -220, 330, 810, 540               # celula de 2 px; dominio com folga nas bordas
SUBS = 3; DT = 1/FPS/SUBS
def roda(q0=0, q1=None):
    cv2.setNumThreads(1); rng = np.random.default_rng(3); jj, ii = np.mgrid[0:NY, 0:NX].astype(np.float32); X, Y = X0+(ii+.5)*PX, Y0+(jj+.5)*PX
    u, v, T = (np.zeros((NY, NX), np.float32) for _ in range(3)); k2 = (2-2*np.cos(2*np.pi*fftfreq(NY)))[:, None]+(2-2*np.cos(2*np.pi*rfftfreq(NX)))[None]; k2[0, 0] = 1
    borda = np.clip(np.minimum(np.minimum(ii, NX-1-ii), np.minimum(jj, NY-1-jj))/30, 0, 1); chao = Y > CHAO+2
    def leva(f, bx, by): return cv2.remap(f, bx, by, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    def advecta(f, U, V, nitido=True):                      # MacCormack: mantem as labaredas nitidas
        bx, by = ii-U*DT/PX, jj-V*DT/PX; a = leva(f, bx, by)
        if not nitido: return a
        b = leva(a, ii+U*DT/PX, jj+V*DT/PX); c = a+.5*(f-b); g = cv2.dilate(f, np.ones((3, 3), np.uint8)); h = cv2.erode(f, np.ones((3, 3), np.uint8)); return np.clip(c, leva(h, bx, by), leva(g, bx, by))
    def ruido():
        a = np.zeros((NY, NX), np.float32)
        for n, p in ((14, 1.), (30, .7), (64, .45)): a += p*cv2.resize(rng.normal(0, 1, (n, int(n*1.5))).astype(np.float32), (NX, NY), interpolation=cv2.INTER_CUBIC)
        return a
    r0, r1, tr, nn = ruido(), ruido(), 0, .16; quadros, FG, sai_f, ant = [], [], [], {}; escuro = lambda d: np.clip(d, 0, 1)
    NQ = q1 or round(DUR*FPS)
    for q in range(q0-24, NQ):                                # esquenta antes do primeiro quadro
        for s in range(SUBS):
            t = (q+s/SUBS)/FPS-INI; tt = max(t, q0/FPS-INI)
            tr += DT
            if tr > nn: r0, r1, tr = r1, ruido(), 0
            nz = r0+(r1-r0)*(tr/nn); ny_, nx_ = np.gradient(nz)
            # ---- fontes: brasa dentro do anel, com velocidade da cabeca
            fA, fB, an = C.altA(tt), C.altB(tt), C.anel(tt); fontes = []
            ax, ay, *_ = C.cab("a", tt); bx, by, *_ = C.cab("b", tt)
            pisca = 1+.16*math.sin(t*23)+.12*math.sin(t*37+1)
            if fA > .02: fontes.append((ax, ay+16, 15+22*min(1.3, fA)**.6, min(1, .55+.5*fA)*pisca, 1.0, "a"))
            if fB > .02: fontes.append((bx, by+14, 20+25*min(1.2, fB), 1.06*pisca, 1.0, "b"))
            pes = 1-ss(tt, 6.0, 7.4)
            if pes > .03 and tt < 7.8:
                ja = C.juntas("a", tt)
                for i, p in enumerate(("pp", "pl")):
                    (cx, cy), (dx, dy) = ja[p][2], ja[p][3]
                    for w in (-.1, .75): fontes.append((cx+(dx-cx)*w, cy+(dy-cy)*w+4, 12*pes**.5, .80*pes**.4*(1+.35*math.sin(t*(19+5*i)+w*9)), .6, f"{p}{w}"))
            alvo = np.zeros_like(T)
            for x, y, r, f, w, n in fontes:
                px, py = ant.get(n, (x, y)); ant[n] = (x, y); vx, vy = np.clip((x-px)/DT, -900, 900), np.clip((y-py)/DT, -900, 900)
                m = escuro((1-np.hypot(X-x, (Y-y)*(1. if w == 1. else 1.3))/r)*2.2+.25*nz)*(np.hypot(X-x, Y-y) < r*1.35); alvo = np.maximum(alvo, m*f); u += (vx*.8-u)*m*.35; v += (vy*.8-60-v)*m*.35
            if 0 < an < 1:                                  # fogo caminha pelo anel do 2027, dos dois lados, a partir do ponto de contato
                R = (C.CAB_R-C.ANEL/2)*E; d = np.hypot(X-bx, Y-by); a = np.abs(np.angle(np.exp(1j*(np.arctan2(Y-by, X-bx)-(math.pi+.35))))); m = escuro(1.4-np.abs(d-R)/13)*escuro((an*math.pi*1.08-a)*4)*escuro(1-(an*math.pi-a-1.6)*1.1)*(d < R+30); alvo = np.maximum(alvo, m*(.75+.25*nz)*(1-ss(an, .85, 1)))
            T = np.maximum(T, np.minimum(1.12, alvo).astype(np.float32))
            # ---- forcas
            pu = C.puxa(tt); esq = X < MURO
            fy = -T*(2500*np.where(esq, .92, 1.0)); fx = np.zeros_like(T)
            if pu > 0:                                      # o ar puxa a labareda num arco por cima, ate a cabeca do 2027
                cam = [(ax+6, ay-50), (ax+52, ay-104), (MURO, min(ay, by)-104), (bx-30, by-84), (bx-4, by-30)]; cam = np.array(cam); melhor = np.full(T.shape, 1e9, np.float32); gx = np.zeros_like(T); gy = np.zeros_like(T); prog = np.zeros_like(T)
                for n_, ((xa, ya), (xb, yb)) in enumerate(zip(cam, cam[1:])):
                    ex, ey = xb-xa, yb-ya; L = math.hypot(ex, ey); h = np.clip(((X-xa)*ex+(Y-ya)*ey)/L/L, 0, 1); d = np.hypot(X-xa-h*ex, Y-ya-h*ey); m = d < melhor; prog = np.where(m, n_+h, prog); melhor = np.where(m, d, melhor); gx = np.where(m, ex/L*900-(X-xa-h*ex)*7, gx); gy = np.where(m, ey/L*900-(Y-ya-h*ey)*7, gy)
                w = np.exp(-((melhor+13*nz)/58)**2)*pu*np.where(X > bx-26, .35, 1); u += (gx-u)*w*.17; v += (gy-v)*w*.17; fy *= 1-.85*w
                ida, volta = 4.15*ss(tt, 3.52, 3.98), 4.2*ss(tt, 4.36, 4.74)      # a labareda avanca, depois se solta do 2026 e e toda sugada
                nz2 = np.roll(np.concatenate([nz, nz[:, ::-1]], 1), int(t*700/PX) % (2*NX), 1)[:, :NX]; gr = 27+7*math.sin(t*31)+13*nz2
                m = escuro((1-melhor/np.maximum(gr, 6))*1.7)*escuro((ida-prog)*2.2)*escuro((prog-volta)*2.2); T = T+(np.maximum(m*(1.02+.16*nz2), T)-T)*.32
            colunas = []
            if fA > .02 and pu < .9: dx = C.cab("a", tt)[2]; colunas.append((ax, ay+20, dx*1.5, 70+150*min(1.2, fA), 30+16*min(1, fA), 430, (1-pu)*min(1, fA*2)))
            if max(fB, .7*an) > .05: dx = C.cab("b", tt)[2]; g_ = max(fB, .7*an); colunas.append((bx, by+20, dx*2.6, 372*min(1.2, g_), 53, 560, min(1, g_*1.3)))
            for x, y, dob, alt, larg0, vel, pw in colunas:
                h = np.clip((y-Y)/alt, 0, 1); se = dob*h**1.5+alt*.05*h*math.sin(t*4.3+x*.01-1.)+alt*.045*h*np.sin(t*7.9-h*4.5); d = X-x-se; larg = larg0*(1.0-.62*h)+14*nz*h
                w = np.exp(-(d/np.maximum(larg, 9))**2)*(Y < y)*(Y > y-alt*1.1)*pw*.15; v += (-vel*(.45+.75*h)-v)*w; u += (dob*1.5*h**.5*vel/alt-d*(3.2+3*h)-u)*w
                # combustivel queimando ao longo da labareda: da corpo a chama, em lufadas que sobem
                h2 = (y-6-Y)/(alt*.86); corpo = np.interp(h2, [-.06, 0, .10, .26, .48, .72, 1], [0, .62, .95, 1, .60, .26, 0]).astype(np.float32)*larg0; sobe = np.roll(np.concatenate([nz, nz[::-1]]), -int(t*vel*.8/PX) % (2*NY), 0)[:NY]
                m = escuro((1-np.abs(d-10*sobe*h)/np.maximum(corpo, 1))*1.9+(.12+.62*h)*sobe-.30*h)*(corpo > 1)*pw; f = m*(1.04-.52*h)+.10*sobe*m; T = T+(np.maximum(f, T)-T)*.30
                aba = np.exp(-(np.abs(d)-larg*1.5)**2/(larg*.7+6)**2)*(Y < y)*(Y > y-alt)*pw; u -= np.sign(d)*aba*DT*900      # ar frio entra pelos lados
            pot = np.clip(T*3, 0, 1); fx += ny_*pot*15000; fy += -nx_*pot*15000
            om = cv2.Sobel(v, cv2.CV_32F, 1, 0, scale=.125)-cv2.Sobel(u, cv2.CV_32F, 0, 1, scale=.125); ab = np.abs(om); gx = cv2.Sobel(ab, cv2.CV_32F, 1, 0, scale=.125); gy = cv2.Sobel(ab, cv2.CV_32F, 0, 1, scale=.125); g = np.sqrt(gx*gx+gy*gy)+1e-3
            u += DT*(fx+ 9*gy/g*om); v += DT*(fy-9*gx/g*om)
            # ---- solidos: chao e parede (com furo quente durante a passagem)
            fu = C.furo(tt); par = (np.abs(X-MURO) < 5) & ~((np.abs(Y-(min(ay, by)-76)) < 92*fu) & (fu > .05)); sol = chao | par
            u[sol] = 0; v[sol] = 0
            expa = np.clip(alvo-.35, 0, 1)*PX*2.6; expa[sol] = 0
            f = irfft2(rfft2((np.roll(u, -1, 1)-np.roll(u, 1, 1)+np.roll(v, -1, 0)-np.roll(v, 1, 0))*.5-expa)/-k2, s=T.shape).astype(np.float32); u -= (np.roll(f, -1, 1)-np.roll(f, 1, 1))*.5; v -= (np.roll(f, -1, 0)-np.roll(f, 1, 0))*.5; u[sol] = 0; v[sol] = 0
            u *= borda*(1-.9*DT); v *= borda*(1-.9*DT); u0, v0 = u, v; u, v = advecta(u0, u0, v0), advecta(v0, u0, v0); T = advecta(T, u0, v0)
            # ---- resfria: vida curta do lado velho, longa no novo; labareda da passagem vive mais
            vida = np.where(esq, .20+.16*min(1.5, fA)+.35*pu, .34+.16*min(1.3, fB)); vida = np.where((Y > 1230) & ((np.abs(X-ax) > 95) | (Y > ay+70)), .24, vida); vida = np.where(~esq & (Y > by+66), .07, vida); vida = np.where(esq & (Y > ay+70) & (Y < 1230), .10, vida); vida = np.where(esq & (Y < 1230) & (np.abs(X-ax) > 170) & (pu < .05), .12, vida)
            topo = np.where(esq, np.interp(ay-Y, [130, 250], [1, .16]), np.interp(by-Y, [270, 410], [1, .13])).astype(np.float32); vida = vida*topo
            T = np.maximum(0, T-DT/vida*(.55+.65*(1-np.clip(T, 0, 1)))*np.clip(1+.35*nz, .35, 2)).astype(np.float32); T[par] = 0
            if (~esq).any() and fB < .02 and an == 0 and pu == 0: T[~esq] *= .8
        if q < q0: continue
        # ---- fagulhas levadas pelo proprio vento do fogo
        t = q/FPS-INI; n = 0
        nasce = [(ax, ay-30, .5*min(1, fA)), (bx, by-60, 1.1*min(1, fB))]+[(C.juntas("a", t)["pp"][2][0], CHAO-22, .45*pes)]*(t < 7.6)
        if pu > .2: nasce += [(MURO+rng.uniform(-30, 30), min(ay, by)-100, 7)]
        if 0 <= t-C.T_FOGO < .10: nasce += [(bx, by-60, 45)]
        for x, y, tx in nasce:
            for _ in range(rng.poisson(max(0, tx))): e = 260 if tx > 5 else 60; FG.append([x+rng.normal(0, 16), y+rng.normal(0, 14), rng.normal(0, e), rng.normal(-60, e), 0, rng.uniform(.4, 1.5), rng.uniform(1.1, 3.0)])
        viv = []
        for p in FG:
            i, j = int((p[0]-X0)/PX), int((p[1]-Y0)/PX); w = (u[j, i], v[j, i]) if 0 <= i < NX and 0 <= j < NY else (0, 0); a = 1-math.exp(-5/FPS); p[2] += (w[0]*.9-p[2])*a+rng.normal(0, 26); p[3] += (w[1]*.9-30-p[3])*a+rng.normal(0, 26)
            nx = p[0]+p[2]/FPS
            if (nx-MURO)*(p[0]-MURO) < 0 and C.furo(t) < .3: p[2] *= -.4; nx = p[0]
            p[0] = nx; p[1] += p[3]/FPS; p[4] += 1/FPS
            if p[4] < p[5]: viv.append(p); sai_f.append((q, *p))
        FG = viv; quadros.append((np.clip(T/1.15, 0, 1)*255+.5).astype(np.uint8))
        if q % 90 == 0: print(q, f"T {T.max():.2f} vmax {np.abs(v).max():.0f}", flush=True)
    return np.array(quadros), np.array(sai_f, np.float32)
RAMPA = None
def cor(T):
    """temperatura -> luz linear: vermelho escuro, laranja, amarelo, quase branco"""
    p = [0, .10, .24, .44, .66, .86, 1.0]; r = [0, .10, .85, 1.8, 2.6, 3.2, 3.7]; g = [0, .006, .09, .40, 1.0, 1.75, 2.45]; b = [0, .001, .008, .030, .10, .36, .95]; return np.stack([np.interp(T, p, c) for c in (r, g, b)], -1).astype(np.float32)
if __name__ == "__main__":
    if len(sys.argv) > 2: q, f = roda(*map(int, sys.argv[2:4]))
    else:                                                 # tres trechos ao mesmo tempo, emendados em momentos calmos
        from multiprocessing import Pool
        c = [0, round((2.8+INI)*FPS), round((9.6+INI)*FPS), round(DUR*FPS)]
        with Pool(3) as p: r = p.starmap(roda, list(zip(c, c[1:])))
        q, f = np.concatenate([a for a, _ in r]), np.concatenate([b for _, b in r])
    np.savez_compressed(sys.argv[1], T=q, F=f)
