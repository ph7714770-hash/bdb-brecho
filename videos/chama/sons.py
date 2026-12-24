"""python sons.py <saida.wav>: poucas gravacoes limpas (CC0), uma por acao, presas aos tempos da animacao. Sem musica, sem chiado continuo."""
import sys, os, subprocess, math
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, fftconvolve
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
import cena as C
from cena import DUR, INI, T_FOGO, T_APAGA, T_CINZA
SR = 48000; N = int(DUR*SR); rng = np.random.default_rng(3); seco, sala = np.zeros((N, 2)), np.zeros((N, 2)); _c = {}
def le(n):
    """mono, sem silencio no comeco, pico 1"""
    if n not in _c:
        p = next(AQUI+"/som/"+n+e for e in (".mp3", ".flac", ".ogg") if os.path.exists(AQUI+"/som/"+n+e)); a = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"], capture_output=True, check=True).stdout, np.float32).astype(float); _c[n] = a/abs(a).max()
    return _c[n]
def tom(a, v): return np.interp(np.arange(0, len(a)-1, v), np.arange(len(a)), a)
def filt(a, f, tipo): return sosfiltfilt(butter(2, f, tipo, fs=SR, output="sos"), a)
def env(a, sobe, desce): n = np.arange(len(a))/SR; return a*np.minimum(1, n/max(sobe, 1e-4))*np.minimum(1, (len(a)/SR-n)/desce)
def poe(t, a, g, x=540, rev=.15, pico=False):
    """t = instante em que o som bate (inicio, ou o pico se pico=True); x = posicao na tela, pode variar"""
    i = int((t+INI)*SR)-(int(abs(a).argmax()) if pico else 0); p = (np.clip(np.broadcast_to(x, a.shape)/540-1, -1, 1)*.6+1)*math.pi/4; b = np.stack([np.cos(p), np.sin(p)], 1)*1.414*a[:, None]*10**(g/20)
    if i < 0: b = b[-i:]; i = 0
    b = b[:max(0, N-i)]; seco[i:i+len(b)] += b; sala[i:i+len(b)] += b*rev
q = np.arange(0, N, 480)/SR-INI; TT = np.arange(N)/SR-INI
serie = lambda f: np.interp(TT, q, gaussian_filter1d(np.array([f(t) for t in q]), 3))
# 1. fogueira: uma gravacao so, corrida, baixinha; silencia logo antes de a cabeca acender
f1 = filt(filt(le("campfire-1"), 120, "high"), 7500, "low"); f1 /= np.sqrt((f1**2).mean())
def fogueira(vel, ini, g, vol, x): a = tom(np.roll(f1, -int(ini*SR)), vel); a = np.tile(a, 2)[:N]; poe(-INI, a*vol, g, x, .05)
sil = serie(lambda t: 1-.92*(C.ss(t, 4.12, 4.34)-C.ss(t, T_FOGO-.02, T_FOGO+.02)))
fogueira(1.0, 0, -37, serie(lambda t: min(1.2, C.altA(t)))*sil, serie(lambda t: C.cab("a", t)[0]))
fogueira(.86, 6.2, -33, serie(lambda t: (t > T_FOGO)*min(1.15, C.altB(t))*max(0, 1-max(0, C.cab("b", t)[0]-1080)/420)), serie(lambda t: C.cab("b", t)[0]))
# 2. passos: o 2026 pisa em carvao (granulado), o 2027 em piso liso
for n, (t, x, quem, forca, arr, dur) in enumerate(C.pisadas()):
    if t > DUR-INI-.05: continue
    v = rng.uniform(.93, 1.07); g = 20*math.log10(forca)-max(0, x-1080)/60
    if quem == "a":                                       # joelhos e maos no carvao; quando se arrasta, so o rocar do corpo
        if t > .5 and x > 480: continue
        if not arr: poe(t, tom(le(f"footstep_snow_00{n%5}"), .80*v), -14+g, x, .08); poe(t, tom(le("footstep_carpet_001"), .72*v), -19+g, x, .08)
    else: poe(t, tom(le(f"footstep_concrete_00{n%4}"), .82*v), -20+g, x, .45); poe(t, tom(le("footstep_carpet_000"), .9*v), -23+g, x, .35)
# 3. maos na parede de luz
def mao(t, g, x, v): poe(t, tom(le("footstep_carpet_003"), v), g, x, .35); poe(t+.005, tom(le("foley-glass-touch"), v*.8), g-9, x, .6)
mao(.40, -14, 520, .85); mao(1.06, -17, 520, .92); mao(2.05, -20, 560, 1.05); mao(7.40, -21, 560, 1.0)
# desaba de barriga e se arrasta: um raspao por puxada, no ritmo do corpo
poe(-1.55, tom(le("impactSoft_heavy_000"), .9), -12, 330, .15, True); poe(-1.55, tom(le("cloth1"), .7), -16, 330, .12, True); poe(-1.53, tom(le("footstep_snow_002"), .6), -14, 330, .1)
def arrasta(t0, t1, g, x):
    a = np.concatenate([tom(le(f"footstep_snow_00{i}"), v)[:int(.16*SR)] for i, v in ((3, .55), (0, .62), (4, .5), (1, .6))]); m = int((t1-t0)*SR); b = np.zeros(m)
    for i in range(7): c = tom(le(f"footstep_snow_00{i%5}"), rng.uniform(.42, .6))[:int(.22*SR)]; c = env(c, .03, .10); k = int(m*i/8); c = c[:m-k]; b[k:k+len(c)] += c*rng.uniform(.5, 1)
    c = tom(filt(le("cloth3"), 200, "high"), .42)[:m]; b[:len(c)] += c*.5; poe(t0, env(b, .10, .20), g, x, .08)
arrasta(-1.12, -.62, -20, 350); arrasta(-.42, .06, -21, 400); arrasta(.66, 1.30, -23, 400)
# 4. o fogo atravessa: um sopro so, da esquerda para a direita, com o pico quando a labareda entra na cabeca
a = tom(filt(le("whoosh-slow-hard"), 5200, "low"), .52); k = int(abs(a).argmax()); n = np.arange(len(a)); poe(3.98, a, -13, np.interp((n-k)/SR, [-.45, 0, .45], [430, 580, 680]), .20, True)
a = env(tom(le("reverse-whoosh-medium-soft"), .9), .05, .01); a = a[:int(abs(a).argmax())+400]; poe(T_FOGO-.02-len(a)/SR, a, -20, 640, .2)
# 5. a cabeca acende: a unica batida forte
poe(T_FOGO, tom(le("boom-hit-medium"), .92), -8, 600, .12, True); a = tom(le("fireball"), .78); poe(T_FOGO+.05, a, -10, 640, .22, True)
a = env(tom(filt(le("fireball"), 1800, "low"), .42), .02, .8); poe(T_FOGO+.18, a, -17, 660, .25, True)
# 6. o 2026 apaga: sopro curto e macio
a = env(tom(filt(filt(le("hiss-1"), 5500, "low"), 700, "high"), .62), .02, .6); a /= abs(a).max(); poe(T_APAGA-.10, a, -25, 440, .3)
# 7. joelhos cedem, corpo vira cinza e assenta
poe(6.88, tom(le("cloth3"), .8), -26, 380, .15); poe(7.42, tom(le("cloth1"), .75), -22, 350, .2); poe(7.50, tom(le("impactSoft_heavy_000"), .95), -16, 340, .2)
for t, g, v in ((7.98, -21, .60), (8.12, -19, .72), (8.27, -17, .55), (8.41, -16, .64), (8.56, -19, .80), (8.74, -23, .95), (8.97, -28, 1.1), (9.25, -32, 1.2)): a = le(f"footstep_snow_00{rng.integers(5)}"); poe(t, tom(a, v), g, 330+rng.uniform(-50, 50), .15)
for t, v, g in ((8.62, 1.25, -21), (8.74, 1.5, -25), (8.93, 1.1, -26)): poe(t, tom(le("foley-wood-touch"), v), g, 340, .2)          # flechas caem no monte
poe(8.40, tom(le("impactSoft_heavy_002"), .85), -15, 330, .2)
# sala curta e discreta, limitador suave no lugar de volume forcado
n = int(.9*SR); e = np.arange(n)/SR; ir = rng.standard_normal((n, 2))*np.exp(-e*8)[:, None]; ir[:int(.010*SR)] = 0; ir = np.stack([filt(ir[:, c], [250, 3800], "band") for c in (0, 1)], 1); ir /= np.sqrt((ir**2).sum(0))
mix = seco+np.stack([fftconvolve(sala[:, c], ir[:, c])[:N] for c in (0, 1)], 1)*.7; mix = np.stack([filt(mix[:, c], 32, "high") for c in (0, 1)], 1); k = int(.35*SR); mix[-k:] *= np.linspace(1, 0, k)[:, None]; mix[:480] *= np.linspace(0, 1, 480)[:, None]
mix *= 10**(float(os.environ.get("GANHO", 8))/20); teto = .74; g = np.minimum(1, teto/np.maximum(1e-9, abs(mix).max(1))); g = gaussian_filter1d(minimum_filter1d(g, int(.012*SR)), int(.002*SR)); r = np.empty(N); s = 1.; al = math.exp(-1/(.16*SR))
for i in range(N): s = min(g[i], 1-(1-s)*al); r[i] = s
mix = np.clip(mix*r[:, None], -teto, teto); print("limitador: reducao maxima %.1f dB" % (20*math.log10(r.min()))); wavfile.write(sys.argv[1], SR, (mix*32767).astype(np.int16))
b = [np.sqrt((mix[int(t*SR):int((t+.25)*SR)]**2).mean()) for t in np.arange(0, DUR, .25)]; print("dB a cada .25s", [round(20*math.log10(v+1e-6)) for v in b])
