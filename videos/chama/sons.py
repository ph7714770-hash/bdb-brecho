"""python sons.py <saida.wav>: so gravacoes reais CC0 (som/ e ../duas-dores/assets/som), sem musica, no tempo da animacao."""
import sys, os, subprocess, math
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, fftconvolve
import cena as C
from cena import DUR, INI, T_TOCA, T_FOGO, T_APAGA, T_CINZA, T_ANDA, TP, NP
SR = 48000; _c = {}
def le(n):
    if n not in _c:
        p = next(q for d in (AQUI+"/som/", AQUI+"/../duas-dores/assets/som/") for e in (".ogg", ".flac") for q in [d+n+e] if os.path.exists(q))
        a = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True, check=True).stdout, np.float32).reshape(-1, 2).astype(float); _c[n] = a/abs(a).max()
    return _c[n]
def tom(a, v): x = np.arange(0, len(a)-1, v); return np.stack([np.interp(x, np.arange(len(a)), a[:, c]) for c in (0, 1)], 1)
def filt(a, f, tipo): return sosfiltfilt(butter(2, f, tipo, fs=SR, output="sos"), a, axis=0)
def pan(a, p): p = np.clip(p, -1, 1)*.6; return a*np.stack([np.cos((p+1)*np.pi/4), np.sin((p+1)*np.pi/4)], -1)*1.414
N = int(DUR*SR); rng = np.random.default_rng(8); seco, sala = np.zeros((N, 2)), np.zeros((N, 2)); T = np.arange(N)/SR
def poe(t, a, g, x=540, rev=.25, pico=False):
    a = pan(a, x/540-1)*g; i = int((t+INI)*SR)-(int(abs(a).max(1).argmax()) if pico else 0)
    if i < 0: a = a[-i:]; i = 0
    k = min(len(a), int(.004*SR)); a = a.copy(); a[-k:] *= np.linspace(1, 0, k)[:, None]; a = a[:max(0, N-i)]; seco[i:i+len(a)] += a; sala[i:i+len(a)] += a*rev
def cauda(a, d): return a*np.exp(-np.arange(len(a))/SR*d)[:, None]
def chama(env, x, g, v, corte):
    """fogo continuo: graos longos e sobrepostos da gravacao de lanca-chamas, com volume da chama desenhada"""
    f = filt(tom(le("flamer"), v), corte, "band"); f /= abs(f).max(); t = -INI
    while t < DUR-INI-.05:
        n = int(rng.uniform(.16, .30)*SR); i = rng.integers(int(.06*SR), max(int(.07*SR), len(f)-n-int(.05*SR))); a = f[i:i+n]*np.hanning(len(f[i:i+n]))[:, None]; e = np.interp(t+.1, T[::480]-INI, env); k = np.interp(t, T[::480]-INI, x)
        if e > .01: poe(t, a, g*e*rng.uniform(.7, 1.2), k, .12)
        t += .055
def estalos(env, x, taxa, g):
    """lenha estalando: transientes curtissimos de pedra e osso"""
    fo = ["osso_0", "osso_2", "osso_3", "pedra_0", "pedra_3", "lamina_4"]; t = -INI
    while t < DUR-INI-.1:
        t += rng.exponential(1/taxa); e = np.interp(t, T[::480]-INI, env)
        if e <= .02 or rng.random() > e: continue
        a = tom(le(fo[rng.integers(len(fo))]), rng.uniform(1.6, 3.4)); p = int(abs(a).max(1).argmax()); a = cauda(filt(a[max(0, p-60):p+int(.05*SR)], 1400, "high"), rng.uniform(70, 220)); poe(t, a/abs(a).max(), g*rng.uniform(.12, 1)**1.8, np.interp(t, T[::480]-INI, x), .5)
q = T[::480]-INI; eA = np.array([C.altA(t) for t in q]); eB = np.array([C.altB(t) for t in q]); xA = np.array([C.cab("a", t)[0] for t in q]); xB = np.array([C.cab("b", t)[0] for t in q]); eB = eB*np.clip(1-(xB-1080)/520, 0, 1)
pes = np.array([1-C.ss(t, 6.2, 7.6) for t in q])
chama(eA, xA, .15, 1.25, [260, 5200]); chama(pes*.6, xA-60, .08, 1.5, [400, 6500]); chama(eB, xB, .30, .72, [70, 4200]); chama(eB, xB, .12, 1.1, [500, 7500])
estalos(np.clip(eA*.8+pes*.5, 0, 1), xA, 9, .30); estalos(np.minimum(eB, 1), xB, 11, .40)
# ar do ambiente
a = filt(le("ambi_sauna")[int(.5*SR):int(6*SR)], 600, "low"); a /= abs(a).max(); k = SR; j = np.ones(len(a)); j[:k] = np.sqrt(np.linspace(0, 1, k)); j[-k:] = j[:k][::-1]; cama = np.zeros((N+2*len(a), 2)); i = 0
while i < N+k: cama[i:i+len(a)] += a*j[:, None]; i += len(a)-k
seco += cama[k:k+N]*.045
# maos no muro de luz, passo atras
poe(1.0, tom(le("perc_impact2"), 1.7), .20, 500, .6, True); poe(1.0, tom(le("pedra_0"), 1.3), .10, 500, .5)
poe(1.85, tom(le("perc_impact2"), 1.45), .26, 580, .6, True)
pisa = lambda t, x, g: (poe(t, cauda(filt(tom(le("perc_door"), 1.35), 1500, "low"), 14), .55*g, x, .3, True), poe(t, cauda(filt(tom(le("pedra_3"), 1.5), 900, "high"), 25), .10*g, x, .4))
pisa(3.0, 850, .8); pisa(5.8, 760, .55); poe(3.05, tom(le("perc_swash"), .8), .08, 560, .4, True)
# 2026 chega: passos no carvao, um pe arrasta
for t, x, g, arr in ((-1.28, 110, .8, 0), (-.80, 220, .55, 1), (-.40, 384, .9, 0), (.12, 350, .5, 1)):
    pisa(t, x, .9*g)
    for _ in range(16): a = tom(le(["pedra_0", "pedra_3", "pedra_6"][rng.integers(3)]), rng.uniform(1.5, 3)); p = int(abs(a).max(1).argmax()); poe(t+rng.uniform(-.02-.30*arr, .09), cauda(filt(a[max(0, p-80):p+int(.05*SR)], 700, "high"), 60), .10*g*rng.uniform(.3, 1), x, .3)
# a labareda atravessa: ronco que caminha da esquerda para a direita e cresce
f = filt(tom(le("flamer"), .95), [120, 6500], "band"); t = 3.55
while t < T_FOGO+.15:
    n = int(.20*SR); i = rng.integers(int(.06*SR), len(f)-n-100); u = (t-3.55)/(T_FOGO-3.55); poe(t, f[i:i+n]*np.hanning(n)[:, None], (.12+.42*u)*rng.uniform(.8, 1.2), 440+230*u, .2); t += .045
poe(T_TOCA+.13, cauda(tom(le("flamer_switch"), 1.25), 3), .42, 590, .4, True)
# a chama quase morre, o ar e puxado... e pega
w = tom(le("ambi_dark_woosh"), 1.7); p = int(abs(w).max(1).argmax()); w = w[max(0, p-int(.75*SR)):p]; w = w*np.linspace(0, 1, len(w))[:, None]**1.8; poe(T_FOGO-.06-len(w)/SR, w, .42, 560, .2)
poe(T_FOGO, tom(le("flamer_switch"), .9), .75, 600, .3, True); poe(T_FOGO+.01, tom(le("fireball"), .62), .95, 640, .4, True); poe(T_FOGO+.05, tom(le("fireball"), .38), .60, 640, .4, True)
b = le("misc_cineboom"); b = b[max(0, int(abs(b).max(1).argmax())-int(.03*SR)):int(5*SR)]; poe(T_FOGO, b*np.exp(-np.maximum(0, np.arange(len(b))/SR-.10)*2.4)[:, None], .62, 540, .1, True); poe(T_FOGO, tom(le("perc_impact1"), .7), .40, 600, .5)
# 2026 apaga: chiado que morre
g = le("gas_leak"); g = np.tile(g, (1+int(1.6*SR)//len(g), 1))[:int(1.6*SR)]; poe(T_APAGA-.08, cauda(filt(g, [2200, 11000], "band"), 3.2), .34, 440, .5); poe(T_APAGA-.05, cauda(tom(le("ambi_swoosh"), 1.2), 2.5), .10, 440, .5)
# vira cinza: centenas de graos de pedra caindo
for t in np.sort(np.concatenate([rng.normal(T_CINZA+.62, .22, 150), rng.uniform(T_CINZA+.1, T_CINZA+2.1, 45)])):
    a = tom(le(["pedra_0", "pedra_3", "pedra_6", "osso_6"][rng.integers(4)]), rng.uniform(1.1, 2.6)); p = int(abs(a).max(1).argmax()); poe(max(0, t), cauda(filt(a[max(0, p-100):p+int(.09*SR)], 500, "high"), rng.uniform(30, 90)), .13*rng.uniform(.2, 1)*(1 if t < T_CINZA+1.2 else .4), 330+rng.normal(0, 60), .4)
poe(T_CINZA+.45, tom(le("pedra_6"), .75), .34, 330, .5); poe(T_CINZA+.62, tom(le("pedra_0"), .6), .30, 330, .5); poe(T_CINZA+.70, cauda(filt(tom(le("perc_impact1"), .75), 700, "low"), 5), .42, 330, .4, True); poe(T_CINZA+.55, tom(le("perc_swash"), .55), .10, 330, .5, True)
# frase final, passos que vao embora
poe(10.05, tom(le("perc_impact1"), .62), .55, 700, .5, True); poe(10.05, cauda(tom(le("fireball"), .8), 3), .22, 800, .4, True)
for i in range(NP):
    t = T_ANDA+TP*(i+1.0); x = C.XB+C.cen[i+1]
    if t < DUR-INI-.1: pisa(t, x, .85*max(0, 1-max(0, x-1000)/700))
n = int(1.5*SR); e = np.arange(n)/SR; ir = rng.standard_normal((n, 2))*np.exp(-e*4.6)[:, None]; ir[:int(.012*SR)] = 0; ir = filt(ir, [200, 4800], "band"); ir /= np.sqrt((ir**2).sum(0))
mix = seco+np.stack([fftconvolve(sala[:, c], ir[:, c])[:N] for c in (0, 1)], 1)*.9; mix = filt(mix, 28, "high"); k = int(.5*SR); mix[-k:] *= np.linspace(1, 0, k)[:, None]
mix /= abs(mix).max(); G = float(os.environ.get("GANHO", 4.0)); mix = np.tanh(mix*G)/np.tanh(G)*.62; wavfile.write(sys.argv[1], SR, (mix*32767).astype(np.int16))
r = [np.sqrt((mix[int(t*SR):int((t+.5)*SR)]**2).mean()) for t in np.arange(0, DUR, .5)]; print("dB a cada .5s", [round(20*math.log10(v+1e-6)) for v in r])
