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
from mathutils import noise as NZ
TEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "texturas")
def vestir(m, nome, esc, claro=1., sat=.35, metal=0., relevo=.05, rug=(.45, 1.), tinta=(1, 1, 1)):
    """aplica textura escaneada (Poly Haven, CC0) em projecao de caixa pela posicao"""
    t = m.node_tree; n, l = t.nodes, t.links; b = n["Principled BSDF"]
    g = n.new("ShaderNodeNewGeometry"); mp = n.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (esc,)*3; mp.inputs["Rotation"].default_value = (.3, .2, .5); l.new(g.outputs["Position"], mp.inputs[0])
    def img(c, cs):
        q = n.new("ShaderNodeTexImage"); q.image = bpy.data.images.load(os.path.join(TEX, f"{nome}_{c}.jpg"), check_existing=True); q.image.colorspace_settings.name = cs; q.projection = "BOX"; q.projection_blend = .3; l.new(mp.outputs[0], q.inputs[0]); return q.outputs[0]
    h = n.new("ShaderNodeHueSaturation"); h.inputs["Saturation"].default_value = sat; h.inputs["Value"].default_value = claro; l.new(img("cor", "sRGB"), h.inputs["Color"])
    mx = n.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"; mx.inputs[0].default_value = 1; l.new(h.outputs[0], mx.inputs[6]); mx.inputs[7].default_value = (*tinta, 1); l.new(mx.outputs[2], b.inputs["Base Color"])
    mr = n.new("ShaderNodeMapRange"); mr.inputs[3].default_value, mr.inputs[4].default_value = rug; l.new(img("rug", "Non-Color"), mr.inputs[0]); l.new(mr.outputs[0], b.inputs["Roughness"])
    bp = n.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 1; bp.inputs["Distance"].default_value = relevo; l.new(img("alt", "Non-Color"), bp.inputs["Height"]); l.new(bp.outputs[0], b.inputs["Normal"]); b.inputs["Metallic"].default_value = metal; return m
PEDRA = dict(nome="rock_face_03", esc=.62, claro=.50, sat=.20, relevo=.09, rug=(.16, .62), tinta=(.86, .93, 1))
vestir(ACO, **PEDRA)
def rocha(x, y, z, k, f): p = Vector((x*f, y*f, z*f)); return NZ.multi_fractal(p, 1., 2.1, 5)*k
def espinho(x, y, tip, base, raio, m=None):
    """lasca de rocha esculpida: facetas, fendas verticais e ponta exata em (x, y, tip)"""
    longe = y > 4; NA, NH = (26, 22) if longe else (56, 64); fase = random.random()*50; lados = random.choice((4, 5, 6)); gira = random.random()*6; vs = []; fs = []; alt = tip-base; inc = random.uniform(-.10, .10)*raio
    for i in range(NH):
        u = i/NH; z = base+alt*(1-(1-u)**1.0); rr = raio*(1-u)**1.12*(1.12-.12*u)+.006
        for a in range(NA):
            an = a/NA*2*math.pi; fac = math.cos(math.pi/lados)/math.cos((an+gira) % (2*math.pi/lados)-math.pi/lados); q = rr*(.35+.65*fac)
            nx, ny = math.cos(an), math.sin(an); d = NZ.multi_fractal(Vector((nx*1.1+fase, ny*1.1, z*.8)), 1., 2.1, 5)-.9; d2 = abs(NZ.noise(Vector((nx*2.6+fase, ny*2.6, z*.5+3))))
            q *= max(.45, 1+.24*d-.38*max(0, .16-d2)/.16*(1-u)); vs.append((x+nx*q+inc*math.sin(u*math.pi), y+ny*q, z))
    vs.append((x, y, tip))
    for i in range(NH-1):
        for a in range(NA): b = (a+1) % NA; fs.append((i*NA+a, i*NA+b, (i+1)*NA+b, (i+1)*NA+a))
    for a in range(NA): fs.append(((NH-1)*NA+a, (NH-1)*NA+(a+1) % NA, len(vs)-1))
    me = bpy.data.meshes.new("e"); me.from_pydata(vs, [], fs); me.materials.append(m or ACO); o = bpy.data.objects.new("e", me); C.objects.link(o); o["y"] = y; return o
def bloco(x0, x1, z, esp, y0=-.75, y1=2.6):
    """plataforma de rocha: caixa subdividida e deformada; embaixo quebra em pontas"""
    import bmesh
    bm = bmesh.new(); NX, NY, NZz = 110, 44, 12; P = {}
    def v(i, j, k):
        if (i, j, k) in P: return P[i, j, k]
        a, b, c = i/NX, j/NY, k/NZz; X, Y, Z = x0+(x1-x0)*a, y0+(y1-y0)*b, z-esp*(1-c); f = NZ.multi_fractal(Vector((X*1.5, Y*1.5, Z*1.5+7)), 1., 2.1, 5)-.9; e = min(a, 1-a, b*.8, 1)*(x1-x0)
        X += (.12*f)*(1 if a < .5 else -1)*(1 if min(a, 1-a) < .02 else .2); Y += (.13*f+.05) if b < .04 else 0
        Z += .035*f if c > .99 else 0
        if c < .01: Z += .07-abs(f)*.17
        P[i, j, k] = bm.verts.new((X, Y, Z)); return P[i, j, k]
    def face(*q): bm.faces.new([v(*c) for c in q])
    for i in range(NX):
        for j in range(NY): face((i, j, NZz), (i+1, j, NZz), (i+1, j+1, NZz), (i, j+1, NZz)); face((i, j, 0), (i, j+1, 0), (i+1, j+1, 0), (i+1, j, 0))
        for k in range(NZz): face((i, 0, k), (i+1, 0, k), (i+1, 0, k+1), (i, 0, k+1))
    for j in range(NY):
        for k in range(NZz): face((0, j, k), (0, j, k+1), (0, j+1, k+1), (0, j+1, k)); face((NX, j, k), (NX, j+1, k), (NX, j+1, k+1), (NX, j, k+1))
    me = bpy.data.meshes.new("b"); bm.to_mesh(me); me.materials.append(ACO); C.objects.link(bpy.data.objects.new("b", me))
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
TRI = aco("trilho", base=(.40, .38, .36)); BORDA = mat("borda", (.72, .68, .62), .22, 1)
vestir(TRI, "rusty_metal_02", .55, .55, .30, .9, .012, (.18, .55), (1, .95, .88))
SANGUENTOS, FRENTE_M = [], []
def ponta(p, chao_z, raio, r=None):
    nome = f"p{p[0]}"; tip = -p[1]*U+.15; m = aco(nome, tip, r) if r else aco(nome); vestir(m, **PEDRA); espinho(p[0]*U, -.12, tip, chao_z, raio, m); FRENTE_M.append(m)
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
chao(-19.2); vestir(bpy.data.materials["chao"], "rocks_ground_05", .16, .40, .25, 0, .12, (.12, .7), (.85, .92, 1))
for _ in range(150):
    y = random.uniform(5, 24); espinho(random.uniform(-7, 18), y, random.uniform(-18.2, -16.2)+max(0, y-9)*.16, -19.2, random.uniform(.35, .7))
for x, y, h in ((-3.2, 17, -8.5), (1.2, 21, -10.5), (12.6, 18, -7.8), (9.2, 22, -11), (15.6, 21, -9.5), (5.6, 23, -12.4)): espinho(x, y, h, -19.2, random.uniform(1.6, 2.4))
nevoa((5.4, 14.2, -9.6), (46, 26, 34), .011, (.95, .96, 1), .35)

def luzes(g):
    for o in list(C.objects):
        if o.type == "LIGHT": bpy.data.objects.remove(o)
    ceu((.02, .03, .05), .10 if g == "base" else 0)
    if g == "base":
        area((-3, -9, -3), (5, 0, -9), 150, (.78, .86, 1), 4); area((14, -8, -12), (6, 0, -12), 70, (.8, .87, 1), 4)
    elif g == "a_frio":
        spot((3.0, 4.2, 3.5), (3.0, 3.0, -8), 9000, FRIO, 30, .6, .25); spot((2.4, -2.2, .5), (2.8, 0, -7.6), 2400, (.88, .94, 1), 40, .7, .06)
        area((-2.4, 3.0, -5.0), (2.6, 0, -7.4), 1100, (.45, .65, 1), 2.4); area((6, -3.6, -6.4), (2.8, 0, -7.6), 90, (.6, .75, 1), 1.2)
    elif g == "a_ouro":
        area((10.6, 8.5, -6.3), (7.6, 1, -8.6), 1700, QUENTE, 7); spot((7.0, -2.0, -2.0), (7.5, 0, -9.4), 1700, (1, .74, .42), 52, .8, .08); area((13.4, 1.5, -5.0), (7.4, 0, -9), 700, QUENTE, 1)
    elif g == "b_ouro":
        area((3.0, 9.5, -12.4), (3.2, 1, -14.8), 1700, QUENTE, 7); spot((3.2, -2.2, -7.6), (3.6, 0, -15.2), 1900, (1, .74, .42), 56, .8, .08); area((-.8, 1.4, -11.4), (2.6, 0, -14.8), 330, QUENTE, 1)
    elif g == "b_frio":
        spot((8.6, 4.6, 5.5), (8.4, 3.2, -14.4), 30000, (.55, .72, 1), 15, .6, .25); spot((8.0, -2.4, -7.0), (8.4, 0, -14), 2300, (.82, .91, 1), 36, .7, .06)
        area((13.2, 3.0, -11.4), (8.4, 0, -13.8), 1100, (.40, .62, 1), 2.4)
D = 24.0; cd = bpy.data.cameras.new("c"); cd.sensor_fit = "VERTICAL"; cd.sensor_height = 36; cd.lens = 36*D/19.2
cd.dof.use_dof = True; cd.dof.focus_distance = D; cd.dof.aperture_fstop = .28
o = bpy.data.objects.new("c", cd); o.location = (5.4, -D, -9.6); o.rotation_euler = (math.pi/2, 0, 0); C.objects.link(o); S.camera = o
r = S.render; r.engine = "CYCLES"; c = S.cycles; c.device = "CPU"; c.samples = AM; c.use_denoising = True; c.denoiser = "OPENIMAGEDENOISE"; c.adaptive_threshold = .015
c.max_bounces = 5; c.volume_bounces = 0; c.caustics_reflective = c.caustics_refractive = False; c.sample_clamp_indirect = 4
r.resolution_x, r.resolution_y, r.resolution_percentage = 1080, 1920, ESC; r.use_persistent_data = False
im = r.image_settings; im.file_format = "OPEN_EXR"; im.color_depth = "16"
def sai(nome):
    for o in C.objects: o.visible_camera = o.type != 'LIGHT'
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
        if o.name.startswith(("Cube", "Plane")) or (o.type == "MESH" and (o.location.y > 4 or o.get('y', 0) > 4)): bpy.data.objects.remove(o)
    for m in bpy.data.materials:
        m.use_nodes = True; t = m.node_tree; t.nodes.clear(); e = t.nodes.new("ShaderNodeEmission"); e.inputs[0].default_value = (1 if m in FRENTE_M else 0, 1 if m in perto else 0, 0, 1); t.links.new(e.outputs[0], t.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    c.use_denoising = False; c.samples = 32; c.max_bounces = 0; cd.dof.use_dof = False; sai("mascara")
