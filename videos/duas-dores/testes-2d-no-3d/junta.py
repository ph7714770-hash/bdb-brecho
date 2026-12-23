"""junta.py <fundo.png> <saida.png> <1|2|3>: acabamento de filme + boneco 2D em cor exata"""
import sys, numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter as g, shift
f, out, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
L = lambda p: np.asarray(Image.open(p).convert("RGB")).astype(np.float32)/255
a = L(f); m = L(f.replace(".png", "_m.png")); h, w, _ = a.shape; k = h/1920
r, v = m[..., 0], m[..., 1]; cob = np.clip(r+v, 0, 1)
l = np.clip(a-.72, 0, 1); b = sum(np.stack([g(l[..., c], s*k) for c in range(3)], -1)*q for s, q in ((8, .35), (30, .4), (90, .45)))
o = 1-(1-a)*(1-np.clip(b, 0, 1)*.8)
y, x = np.mgrid[0:h, 0:w]; o *= (1-.42*np.clip((np.hypot(x/w-.5, (y/h-.48)*1.05)-.28)/.45, 0, 1)**1.6)[..., None]
o = o + (g(np.random.default_rng(1).normal(0, 1, (h, w)), .7*k)*.014)[..., None]
luz, (dx, dy) = {1: ((.62, .80, 1), (1, -.5)), 2: ((1, .72, .38), (1, -.6)), 3: ((.50, .72, 1), (1, -.4))}[N]
luz = np.array(luz)
halo = g(cob, 26*k)*.10 + g(cob, 9*k)*.07                      # o boneco emite um leve brilho no ar
o = 1-(1-np.clip(o, 0, 1))*(1-halo[..., None]*luz)
d = 7*k; borda = np.clip(cob-shift(g(cob, 2.5*k), (-dy*d, -dx*d), order=1), 0, 1)*cob   # fio de luz na borda
cor = lambda c: np.array(c)*(1-borda[..., None]*.55) + luz*borda[..., None]*.55
o = o*(1-cob[..., None]) + cor((1, 1, 1))*r[..., None] + cor((217/255, 202/255, 203/255))*v[..., None]
Image.fromarray((np.clip(o, 0, 1)*255).astype(np.uint8)).save(out)
