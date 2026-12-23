"""Trilha e efeitos 100% sintetizados (sem direitos autorais de terceiros)."""
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt
SR = 48000

def amostra(nome):
    """som real (CC0) de assets/som, estereo 48 kHz, pico 1"""
    import os, subprocess
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "som", nome+".flac")
    b = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(b, np.float32).reshape(-1, 2).astype(float); return a/max(1e-6, abs(a).max())

def gera(saida, dur, ev):
    N = int(dur * SR); mix = np.zeros((N, 2)); rng = np.random.default_rng(3)
    def poe(t, s, g=1., pan=0.):
        i = int(t * SR); s = s[:max(0, N - i)]
        mix[i:i+len(s), 0] += s * g * (1 - max(0, pan)); mix[i:i+len(s), 1] += s * g * (1 + min(0, pan))
    eixo = lambda d: np.arange(int(d * SR)) / SR
    ruido = lambda d: rng.standard_normal(int(d * SR))
    filt = lambda s, f, tipo: sosfilt(butter(2, f, tipo, fs=SR, output="sos"), s)
    def nota(f, d=2.2):
        t = eixo(d); s = sum(a * np.sin(2*np.pi*f*k*t) * np.exp(-t*(1.6+k*1.3)) for k, a in ((1, 1), (2, .45), (3, .18), (4, .08)))
        return s * np.minimum(1, t / .004)
    midi = lambda n: 440 * 2 ** ((n - 69) / 12)
    # piano em la menor ate o impacto; depois so notas graves e soltas
    imp = ev["impacto"]; acordes = [(57, 64, 69, 72), (53, 60, 65, 69), (48, 55, 64, 67), (55, 62, 67, 71)]
    passo, i = .29, 0
    while i * passo < imp - .15:
        ac = acordes[(i // 6) % 4]; poe(i*passo, nota(midi(ac[(0, 1, 2, 3, 2, 1)[i % 6]])), .13, (-.25, .25)[i % 2]); i += 1
    for dt, n in ((.9, 45), (.9, 57), (1.75, 52), (2.75, 41), (2.75, 53), (3.4, 45)):
        if imp + dt < dur: poe(imp + dt, nota(midi(n), 3), .17)
    def espeto(t, g):
        e = eixo(.16); poe(t, filt(ruido(.16), [1800, 7000], "band") * np.exp(-e*60), .5*g)
        poe(t, np.sin(2*np.pi*(95*e - 90*e*e)) * np.exp(-e*22), .5*g)
    def vento(t0, t1, g, f=(400, 2600)):
        d = t1 - t0; e = eixo(d); s = filt(ruido(d), list(f), "band"); poe(t0, s * np.sin(np.pi*np.minimum(1, e/d))**1.5, g)
    for t in ev["passos"]: espeto(t, .8)
    vento(ev["pulo"] - .05, ev["pulo"] + .4, .16)
    a, b = ev["desA"]; vento(a, b + .3, .17, (300, 1800))
    a, b = ev["desB"]; vento(a, b + .1, .19, (300, 1800)); vento(b, imp, .13, (700, 3500))
    if "silencio" in ev:                      # tudo some e fica so o coracao antes da queda
        a, b = (int(x*SR) for x in ev["silencio"]); r = int(.12*SR); env = np.ones(N); env[a:b] = .10; env[a-r:a] = np.linspace(1, .10, r); mix *= env[:, None]
        for t, g in ((ev["silencio"][0]+.05, .5), (ev["silencio"][0]+.24, .38)):
            e = eixo(.3); poe(t, np.sin(2*np.pi*(58*e-40*e*e))*np.exp(-e*16)*np.minimum(1, e/.006), g)
    e = eixo(1.1); poe(imp, np.sin(2*np.pi*(38*e + 60*(1-np.exp(-e*18))/18)) * np.exp(-e*4.5), 1.0)
    espeto(imp, 1.6); espeto(imp + .05, 1.1); espeto(ev["passo2"], 1.2)
    e = eixo(dur - imp); poe(imp, (np.sin(2*np.pi*55*e) + .5*np.sin(2*np.pi*55.4*e)) * np.minimum(1, e/.8), .06)
    # reverb curto
    for d, g in ((.031, .22), (.047, .18), (.071, .13), (.113, .1), (.173, .07)):
        k = int(d*SR); mix[k:] += mix[:-k, ::-1] * g
    for t, nome, g, ancora, corte in ev.get("amostras", ()):   # ancora: "pico" encaixa o ponto mais forte em t; "fim" termina em t
        a = amostra(nome); 
        if corte: a = a[:int(corte*SR)]; k = min(len(a), int(.15*SR)); a[-k:] *= np.linspace(1, 0, k)[:, None]
        i = int(t*SR)-(int(abs(a).max(1).argmax()) if ancora == "pico" else len(a) if ancora == "fim" else 0)
        if i < 0: a = a[-i:]; i = 0
        a = a[:max(0, N-i)]; mix[i:i+len(a)] += a*g
    mix[-int(.25*SR):] *= np.linspace(1, 0, int(.25*SR))[:, None]
    wavfile.write(saida, SR, (np.tanh(mix * 1.1) * .9 * 32767).astype(np.int16))
