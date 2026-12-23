"""python monta.py <pasta> <saida.mp4|folha.png>: boneco 2D em cor exata + acabamento + textos + som"""
import sys, os, io, glob, subprocess
import numpy as np
from multiprocessing import Pool
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter as g, shift
from fontTools.ttLib import TTFont
import tempo as T, render as R
P, OUT = sys.argv[1], sys.argv[2]; AQ = os.path.dirname(os.path.abspath(__file__))
_t = TTFont(f"{AQ}/../../../fonts/unbounded-latin-700-normal.woff2"); _t.flavor = None; _b = io.BytesIO(); _t.save(_b)
def fonte(px): return ImageFont.truetype(io.BytesIO(_b.getvalue()), px)
def quadro(f):
    v = f/T.FPS; a = np.asarray(Image.open(f"{P}/{f:04d}.png").convert("RGB")).astype(np.float32)/255; z = np.load(f"{P}/{f:04d}.npz")
    h, w, _ = a.shape; k = h/1920; r = z["perto"].astype(np.float32)/255; q = np.minimum(z["longe"].astype(np.float32)/255, 1-r)
    r, q = g(r, .45), g(q, .45); cob = np.clip(r+q, 0, 1)
    l = np.clip(a-.72, 0, 1); b = sum(np.stack([g(l[..., c], s*k) for c in range(3)], -1)*m for s, m in ((8, .35), (30, .4), (90, .45)))
    o = 1-(1-a)*(1-np.clip(b, 0, 1)*.8)
    y, x = np.mgrid[0:h, 0:w]; o *= (1-.42*np.clip((np.hypot(x/w-.5, (y/h-.48)*1.05)-.28)/.45, 0, 1)**1.6)[..., None]
    o = o + (np.random.default_rng(f).normal(0, 1, (h, w))*.010)[..., None]
    d = T.dourado(v); luz = np.array((.55, .76, 1))*(1-d) + np.array((1, .72, .38))*d
    o = 1-(1-np.clip(o, 0, 1))*(1-(g(cob, 26*k)*.10+g(cob, 9*k)*.07)[..., None]*luz)
    e = 7*k; bo = (np.clip(cob-shift(g(cob, 2.5*k), (.5*e, -e), order=1), 0, 1)*cob)[..., None]*.55
    o = o*(1-cob[..., None]) + (1-bo+luz*bo)*r[..., None] + (np.array((217, 202, 203))/255*(1-bo)+luz*bo)*q[..., None]
    c, p = T.pose_t(v); fl = max(T.ss(v, T.CORTE-.16, T.CORTE-.02)*(v < T.CORTE), 0.45*(1-T.ss(v, T.CORTE, T.CORTE+.2))*(v >= T.CORTE)); o = o+(1-o)*min(fl, .5)*np.array((1, .93, .80))
    W, H = 1080, 1920; im = Image.fromarray((np.clip(o, 0, 1)*255).astype(np.uint8)).resize((W, H), Image.LANCZOS)
    tx = Image.new("L", (W, H), 0); dr = ImageDraw.Draw(tx)
    for t0, t1, ls, tam, *yy in T.TEXTOS:
        al = min(T.ss(v, t0-.01, t0+.18) if t0 > 0 else 1, 1-T.ss(v, t1-.2, t1)); ft = fonte(tam)
        if al > 0:
            for i, s in enumerate(ls): dr.text((W/2, (yy[0] if yy else 270)+i*78+(1-al)*14), s, font=ft, fill=int(255*al), anchor="mm")
    A = np.asarray(im).astype(np.float32); m = np.asarray(tx).astype(np.float32)[..., None]/255; so = g(m[..., 0], 14)[..., None]*.75
    A *= 1-so; A = A*(1-m)+255*m
    return A.astype(np.uint8)
def by(f): return quadro(f).tobytes()
if __name__ == "__main__":
    fs = sorted(int(os.path.basename(x)[:4]) for x in glob.glob(P+"/*.npz"))
    if OUT.endswith(".png"):
        n = min(8, len(fs)); o = Image.new("RGB", (n*304, -(-len(fs)//n)*536))
        for i, f in enumerate(fs): o.paste(Image.fromarray(quadro(f)).resize((300, 533)), (i%n*304, i//n*536))
        o.save(OUT); sys.exit()
    assert fs == list(range(int(T.FPS*T.DUR))), f"faltam quadros: {len(fs)}"
    import som; wav = "/tmp/cinema.wav"; som.gera(wav, T.DUR, T.EVENTOS)
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1080x1920", "-r", str(T.FPS), "-i", "-", "-i", wav, "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264", "-crf", "21", "-preset", "medium", "-af", "loudnorm=I=-14:TP=-2:LRA=11,aresample=192000,alimiter=limit=0.7:level=false",
        "-ar", "48000", "-c:a", "aac", "-b:a", "192k", "-t", str(T.DUR), "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
    with Pool(4) as pool:
        for q in pool.imap(by, fs, 2): ff.stdin.write(q)
    ff.stdin.close(); sys.exit(ff.wait())
