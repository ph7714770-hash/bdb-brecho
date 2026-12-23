"""Efeitos sonoros do video (sem musica): so gravacoes reais CC0 de assets/som, sincronizadas com a animacao.
python efeitos.py <saida.wav>"""
import os, sys, subprocess
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(AQUI, ".."))
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, fftconvolve
import render as R
import ritmo
V = ritmo.video
SR = 48000; PASTA = os.path.join(AQUI, "..", "assets", "som"); _c = {}
def le(nome):
    if nome not in _c:
        p = next(os.path.join(PASTA, nome+e) for e in (".ogg", ".flac") if os.path.exists(os.path.join(PASTA, nome+e)))
        b = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True, check=True).stdout
        a = np.frombuffer(b, np.float32).reshape(-1, 2).astype(float); _c[nome] = a/abs(a).max()
    return _c[nome]
def tom(a, v):                                              # velocidade de fita: v<1 = mais grave, pesado e longo
    x = np.arange(0, len(a)-1, v); return np.stack([np.interp(x, np.arange(len(a)), a[:, c]) for c in (0, 1)], 1)
def filt(a, f, tipo): return sosfiltfilt(butter(2, f, tipo, fs=SR, output="sos"), a, axis=0)
def pan(a, p): p = np.clip(p, -1, 1)*.6; return a*np.stack([np.cos((p+1)*np.pi/4), np.sin((p+1)*np.pi/4)], -1)*1.414
def gera(saida, dur):
    N = int(dur*SR); rng = np.random.default_rng(4); seco, sala = np.zeros((N, 2)), np.zeros((N, 2)); ti = V(R.ti)
    def poe(t, a, g, x=540, rev=.25, pico=False):
        a = pan(a, x/540-1)*g; i = int(t*SR)-(int(abs(a).max(1).argmax()) if pico else 0)
        if i < 0: a = a[-i:]; i = 0
        k = min(len(a), int(.004*SR)); a = a.copy(); a[-k:] *= np.linspace(1, 0, k)[:, None]
        a = a[:max(0, N-i)]; seco[i:i+len(a)] += a; sala[i:i+len(a)] += a*rev
    def espeto(t, x, f, l, o):
        """pe cravando: ponta raspa, carne cede, osso estala, pedra solta"""
        poe(t, filt(tom(le(f"lamina_{l}"), .95), 7500, "low"), .95*f, x, .3, True)
        poe(t, filt(tom(le(f"lamina_{ {0: 3, 3: 8, 4: 6, 6: 0, 8: 4}[l] }"), .62), 1900, "low"), .95*f, x, .2, True)
        poe(t+.015, tom(le(f"osso_{o}"), .8), .85*f, x, .3)
        poe(t, tom(le("perc_door"), 1.25)[int(.0*SR):int(.9*SR)], .80*f, x, .2, True)
        poe(t+.09, le("pedra_3"), .18*f, x, .5)
    def trilho(pista, t0, t1, g, v0):
        """aco raspando: graos da gravacao de lamina; volume e tom seguem a velocidade do boneco"""
        ts = np.arange(t0, t1, .001); xy = np.array([pista.em(float(ritmo.cena(t)))[:2] for t in ts]); vel = np.hypot(*np.gradient(xy, .001, axis=0).T); vel /= vel.max()
        base = np.concatenate([le("aco_raspando"), le("lamina_4")[:int(.13*SR)], le("lamina_8")[:int(.12*SR)]]); t = t0
        ini = [int(q*SR) for q in np.arange(.07, .17, .004)]
        while t < t1-.02:
            q = vel[min(len(vel)-1, int((t-t0)/.001))]; x = xy[min(len(xy)-1, int((t-t0)/.001)), 0]; n = int(rng.uniform(.05, .09)*SR)
            a = tom(le("aco_raspando")[rng.choice(ini):][:n], v0*(.55+.55*q)*rng.uniform(.94, 1.06)); a = a*np.hanning(len(a))[:, None]
            poe(t, filt(a, 7800, 'low') if len(a) > 40 else a, g*(.12+.88*q**1.4)*rng.uniform(.7, 1.15), x, .35); t += rng.uniform(.009, .017)
        m = int((t1-t0)*SR); e = np.interp(np.arange(m)/SR, ts-t0, vel)[:, None]; r = np.minimum(1, np.minimum(np.arange(m)/(.12*SR), (m-np.arange(m))/(.05*SR)))[:, None]
        s = le("ambi_sauna")[SR:SR+m]; s = s/np.abs(s).max(); chi = filt(s, [3500, 11000], "band"); ron = filt(tom(le("ambi_sauna")[2*SR:2*SR+m], .5)[:m], [90, 420], "band")
        poe(t0, chi*e**2*r, g*.28, 700, .15); poe(t0, ron/np.abs(ron).max()*e*r, g*.85, 600, .2)
    # ar da caverna, quase imperceptivel (nao e musica)
    a = filt(le("ambi_sauna")[int(.5*SR):int(6*SR)], 700, "low"); a = a/np.abs(a).max(); k = SR; loop = a.copy(); cama = np.zeros((N+len(a), 2)); j = np.ones(len(a)); j[:k] = np.sqrt(np.linspace(0, 1, k)); j[-k:] = np.sqrt(np.linspace(1, 0, k)); i = 0
    while i < N: cama[i:i+len(a)] += loop*j[:, None]; i += len(a)-k
    cama = cama[k//2:k//2+N] if len(cama) >= k//2+N else cama[:N]; seco[:len(cama)] += cama*.035
    # caminho 1
    espeto(V(.43), 226+60, .85, 4, 0); espeto(V(1.5), 380, .9, 0, 2)
    poe(V(R.TA_PULO)-.03, le("pedra_0"), .30, 380, .4); poe(V(R.TA_PULO)+.14, tom(le("perc_swoosh"), .85), .30, 420, .3, True)
    poe(V(R.TA_POUSO), tom(le("perc_impact1"), .95), .42, 510, .35); poe(V(R.TA_POUSO), le("aco_raspando"), .22, 510, .4)
    trilho(R.pistaA, V(R.TA_POUSO), V(R.pistaA.t1), .42, .80); poe(V(R.pistaA.t1)+.12, tom(le("perc_swoosh"), 1.05), .20, 1040, .4, True)
    # caminho 2
    poe(V(R.TB), tom(le("perc_impact2"), 1.05), .34, 120, .35); trilho(R.pistaB, V(R.TB), V(R.TB_LIP), .46, .70)
    poe(V(R.TB_LIP)+.05, le("pedra_0"), .22, 640, .4); poe(V(R.TB_LIP+.5*R.MORTAL.T), tom(le("perc_swoosh"), .74), .40, 720, .4, True)
    w = tom(le("ambi_dark_woosh"), 1.5); q = int((.55)*SR); p = int(abs(w).max(1).argmax()); w = w[max(0, p-q):p]*np.linspace(0, 1, min(p, q))[:, None]**1.5; poe(ti-.10-len(w)/SR, w, .42, 740, .2)   # ar puxa e corta seco antes da queda
    # queda
    espeto(ti, 740, 1.25, 6, 6); espeto(ti+.035, 860, 1.0, 3, 3)
    b = le("misc_cineboom"); b = b[max(0, int(abs(b).max(1).argmax())-int(.03*SR)):int(6.5*SR)]; poe(ti, b*np.exp(-np.maximum(0, np.arange(len(b))/SR-.12)*1.9)[:, None], .80, 540, .1, True)
    poe(ti+.01, tom(le("perc_impact1"), .62), .70, 760, .45); poe(ti+.12, tom(le("pedra_6"), .8), .28, 800, .5); poe(ti+.24, tom(le("pedra_0"), .9), .18, 860, .5); poe(ti+.42, tom(le("pedra_3"), 1.1), .10, 700, .6)
    espeto(V(R.ti+2.04), 960, 1.1, 8, 2); poe(V(R.ti+2.04), tom(le("perc_door"), .7), .40, 900, .3, True)
    # sala de pedra: reverberacao unica para tudo soar no mesmo lugar
    n = int(1.7*SR); e = np.arange(n)/SR; ir = rng.standard_normal((n, 2))*np.exp(-e*4.2)[:, None]; ir[:int(.012*SR)] = 0; ir = filt(ir, [180, 4200], "band"); ir /= np.sqrt((ir**2).sum(0))
    mix = seco+np.stack([fftconvolve(sala[:, c], ir[:, c])[:N] for c in (0, 1)], 1)*.9
    mix = filt(mix, 28, "high"); mix[-int(.35*SR):] *= np.linspace(1, 0, int(.35*SR))[:, None]
    mix /= np.abs(mix).max(); mix = np.tanh(mix*3.4)/np.tanh(3.4)*.74; wavfile.write(saida, SR, (mix*32767).astype(np.int16)); return mix
if __name__ == "__main__": gera(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else ritmo.DUR)
