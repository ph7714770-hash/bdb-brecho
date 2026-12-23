"""python mundo.py <pasta> <escala%> <amostras> [passes]: cenario fixo com os DOIS caminhos (1 px do 2D = 0.01 no plano y=0).
Gera uma imagem linear (.npy) por grupo de luz, com e sem sangue, e as mascaras."""
import sys, time
ARG = sys.argv[1:]
from pecas import *
import OpenEXR
OUT, ESC, AM = ARG[0], int(ARG[1]), int(ARG[2]); os.makedirs(OUT, exist_ok=True)
PASSES = ARG[3].split(",") if len(ARG) > 3 else ["base", "a_frio", "a_ouro", "b_frio", "b_ouro", "mascara"]
import render as R
random.seed(11)
def bloco(x0, x1, z, esp, y0=-.75, y1=2.6):
    n = 26; me = bpy.data.meshes.new("b"); vs = []; fs = []
    for i in range(n+1):                      # borda de pedra irregular
        x = x0+(x1-x0)*i/n; j = random.uniform(-.09, .09); k = random.uniform(0, .22)
        vs += [(x, y0+j, z), (x, y1, z), (x, y1, z-esp), (x, y0+j+.12, z-esp-k)]
    for i in range(n):
        a, b = i*4, i*4+4
        for q in range(4): fs.append((a+q, a+(q+1) % 4, b+(q+1) % 4, b+q))
    fs += [(0, 3, 2, 1), (n*4, n*4+1, n*4+2, n*4+3)]
    me.from_pydata(vs, [], fs); me.materials.append(ACO); C.objects.link(bpy.data.objects.new("b", me))
def trilho(segs):
    q = np.vstack([R.cub(*s, 160) for s in segs]); q = q[np.r_[True, np.hypot(*np.diff(q, axis=0).T) > 1e-6]]; d = np.gradient(q, axis=0); a = np.arctan2(d[:, 1], d[:, 0]); L = .62; vs = []; fs = []
    for (x, y), an in zip(q, a):
        nx, ny = math.sin(an), -math.cos(an)
        for e in (0, 10): vs += [((x-nx*e)*U, -L, -(y-ny*e)*U), ((x-nx*e)*U, L, -(y-ny*e)*U)]
    for i in range(len(q)-1):
        b = i*4; c = b+4; fs += [(b, c, c+1, b+1), (b+2, b+3, c+3, c+2), (b, b+2, c+2, c), (b+1, c+1, c+3, b+3)]
    fs += [(0, 1, 3, 2), (c, c+2, c+3, c+1)]
    me = bpy.data.meshes.new("t"); me.from_pydata(vs, [], fs); me.materials.append(TRI); C.objects.link(bpy.data.objects.new("t", me))
    for s in (-L, L): tubo([(x*U, s, -(y+4)*U) for x, y in q[::4]], .045, BORDA)
TRI = aco("trilho", base=(.40, .38, .36)); BORDA = mat("borda", (.72, .68, .62), .2, 1)
SANGUENTOS, FRENTE_M = [], []
def ponta(p, chao_z, raio, r=None):
    nome = f"p{p[0]}"; tip = -p[1]*U+.15; m = aco(nome, tip, r) if r else aco(nome); espinho(p[0]*U, -.12, tip, chao_z, raio, m); FRENTE_M.append(m)
    if r: SANGUENTOS.append(nome)
# caminho A
bloco(.55, 5.05, -8.15, .28)
for p in (R.P1, R.P2, R.P3): ponta(p, -8.3, .40, .55)
for p in ((226, 700+14), (350, 722+14), (455, 752)): ponta(p, -8.3, .26)
espinho(5.05, .1, -6.42, -8.3, .36)
trilho([((510, 630), (560, 830), (650, 960), (770, 960)), ((770, 960), (870, 960), (950, 860), (1000, 760))])
for _ in range(20): espinho(random.uniform(.8, 4.9), random.uniform(.8, 2.3), random.uniform(-7.7, -6.9), -8.3, random.uniform(.16, .30))
# caminho B
trilho([((120, 1200), (140, 1430), (250, 1560), (390, 1560)), ((390, 1560), (540, 1560), (600, 1420), (640, 1290))])
bloco(6.45, 10.25, -14.45, .22)
for p in (R.Q1, R.Q2, R.Q3): ponta(p, -14.6, .32, .62)
ponta(R.Q4, -14.6, .32); espinho(6.5, .1, -13.05, -14.6, .3)
for _ in range(20): espinho(random.uniform(6.8, 10.1), random.uniform(.8, 2.3), random.uniform(-14.1, -13.2), -14.6, random.uniform(.16, .28))
# fundo: campo de espinhos distante, some na nevoa
chao(-19.2)
for _ in range(150):
    y = random.uniform(5, 24); espinho(random.uniform(-7, 18), y, random.uniform(-18.2, -16.2)+max(0, y-9)*.16, -19.2, random.uniform(.35, .7))
for x, y, h in ((-3.2, 17, -8.5), (1.2, 21, -10.5), (12.6, 18, -7.8), (9.2, 22, -11), (15.6, 21, -9.5), (5.6, 23, -12.4)): espinho(x, y, h, -19.2, random.uniform(1.6, 2.4))
nevoa((5.4, 14.2, -9.6), (46, 26, 34), .011, (.95, .96, 1), .35)

def luzes(g):
    for o in list(C.objects):
        if o.type == "LIGHT": bpy.data.objects.remove(o)
    ceu((.02, .03, .05), .10 if g == "base" else 0)
    if g == "base":
        area((-3, -9, -3), (5, 0, -9), 330, (.78, .86, 1), 4); area((14, -8, -12), (6, 0, -12), 150, (.8, .87, 1), 4)
    elif g == "a_frio":
        spot((3.0, 4.2, 3.5), (3.0, 3.0, -8), 9000, FRIO, 30, .6, .25); spot((2.4, -2.2, .5), (2.8, 0, -7.6), 2400, (.88, .94, 1), 40, .7, .06)
        area((-1.2, 2.5, -5.5), (2.6, 0, -7.4), 420, (.45, .65, 1), 1.4); area((6, -3.6, -6.4), (2.8, 0, -7.6), 90, (.6, .75, 1), 1.2)
    elif g == "a_ouro":
        area((10.6, 8.5, -6.3), (7.6, 1, -8.6), 1500, QUENTE, 2.8); spot((7.0, -2.0, -2.0), (7.5, 0, -9.4), 1700, (1, .74, .42), 52, .8, .08); area((13.4, 1.5, -5.0), (7.4, 0, -9), 700, QUENTE, 1)
    elif g == "b_ouro":
        area((3.0, 9.5, -12.4), (3.2, 1, -14.8), 1500, QUENTE, 2.8); spot((3.2, -2.2, -7.6), (3.6, 0, -15.2), 1900, (1, .74, .42), 56, .8, .08); area((-.8, 1.4, -11.4), (2.6, 0, -14.8), 330, QUENTE, 1)
    elif g == "b_frio":
        spot((8.6, 4.6, 5.5), (8.4, 3.2, -14.4), 30000, (.55, .72, 1), 15, .6, .25); spot((8.0, -2.4, -7.0), (8.4, 0, -14), 2300, (.82, .91, 1), 36, .7, .06)
        area((11.6, 2.2, -12.2), (8.4, 0, -13.8), 420, (.40, .62, 1), 1.3)
D = 24.0; cd = bpy.data.cameras.new("c"); cd.sensor_fit = "VERTICAL"; cd.sensor_height = 36; cd.lens = 36*D/19.2
cd.dof.use_dof = True; cd.dof.focus_distance = D; cd.dof.aperture_fstop = .28
o = bpy.data.objects.new("c", cd); o.location = (5.4, -D, -9.6); o.rotation_euler = (math.pi/2, 0, 0); C.objects.link(o); S.camera = o
r = S.render; r.engine = "CYCLES"; c = S.cycles; c.device = "CPU"; c.samples = AM; c.use_denoising = True; c.denoiser = "OPENIMAGEDENOISE"; c.adaptive_threshold = .015
c.max_bounces = 5; c.volume_bounces = 0; c.caustics_reflective = c.caustics_refractive = False; c.sample_clamp_indirect = 4
r.resolution_x, r.resolution_y, r.resolution_percentage = 1080, 1920, ESC; r.use_persistent_data = False
im = r.image_settings; im.file_format = "OPEN_EXR"; im.color_depth = "16"
def sai(nome):
    t = time.time(); r.filepath = f"{OUT}/{nome}.exr"; bpy.ops.render.render(write_still=True); np.save(f"{OUT}/{nome}.npy", ler(r.filepath)); os.remove(r.filepath); print(f"PASSE {nome} {time.time()-t:.0f}s", flush=True)
def ler(p):
    a = next(iter(OpenEXR.File(p).channels().values())).pixels; return np.asarray(a, np.float32)[..., :3]
for g in PASSES:
    if g == "mascara": continue
    luzes(g)
    for nome in SANGUENTOS: SANG[nome][0].inputs[2].default_value = SANG[nome][1]
    r.use_border = False; sai(g)
    for nome in SANGUENTOS: SANG[nome][0].inputs[2].default_value = SANG[nome][1]-9
    sai(g+"_limpo")
if "mascara" in PASSES:                                    # R = espinhos da frente, G = tudo do cenario proximo
    r.use_border = False; luzes("x"); perto = {TRI, BORDA, ACO, *FRENTE_M}
    for o in list(C.objects):
        if o.name.startswith(("Cube", "Plane")) or (o.type == "MESH" and o.location.y > 4): bpy.data.objects.remove(o)
    for m in bpy.data.materials:
        m.use_nodes = True; t = m.node_tree; t.nodes.clear(); e = t.nodes.new("ShaderNodeEmission"); e.inputs[0].default_value = (1 if m in FRENTE_M else 0, 1 if m in perto else 0, 0, 1); t.links.new(e.outputs[0], t.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    c.use_denoising = False; c.samples = 32; c.max_bounces = 0; cd.dof.use_dof = False; sai("mascara")
