"""python mundo.py <pasta> <escala%> <amostras> [passes]: 2026 (carvao) | parede de luz | 2027 (sala limpa).
1 px do 2D = 0.01 no plano y=0. Um .npy linear por grupo de luz."""
import sys, os, time
ARG = sys.argv[1:]; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "duas-dores", "cinema"))
from pecas import *
import OpenEXR
from mathutils import noise as NZ
OUT, ESC, AM = ARG[0], int(ARG[1]), int(ARG[2]); os.makedirs(OUT, exist_ok=True)
PASSES = ARG[3].split(",") if len(ARG) > 3 else ["base", "fogo1", "fogo2", "fogo3", "velho"]
TEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "duas-dores", "assets", "texturas"); random.seed(4)
Z, X0 = -13.72, 5.4                                         # chao e parede
def vestir(m, nome, esc, claro, sat, relevo, rug, tinta):
    t = m.node_tree; n, l = t.nodes, t.links; b = n["Principled BSDF"]
    g = n.new("ShaderNodeNewGeometry"); mp = n.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (esc,)*3; mp.inputs["Rotation"].default_value = (.3, .2, .5); l.new(g.outputs["Position"], mp.inputs[0])
    def img(c, cs):
        q = n.new("ShaderNodeTexImage"); q.image = bpy.data.images.load(os.path.join(TEX, f"{nome}_{c}.jpg"), check_existing=True); q.image.colorspace_settings.name = cs; q.projection = "BOX"; q.projection_blend = .3; l.new(mp.outputs[0], q.inputs[0]); return q.outputs[0]
    h = n.new("ShaderNodeHueSaturation"); h.inputs["Saturation"].default_value = sat; h.inputs["Value"].default_value = claro; l.new(img("cor", "sRGB"), h.inputs["Color"])
    mx = n.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"; mx.inputs[0].default_value = 1; l.new(h.outputs[0], mx.inputs[6]); mx.inputs[7].default_value = (*tinta, 1); l.new(mx.outputs[2], b.inputs["Base Color"])
    mr = n.new("ShaderNodeMapRange"); mr.inputs[3].default_value, mr.inputs[4].default_value = rug; l.new(img("rug", "Non-Color"), mr.inputs[0]); l.new(mr.outputs[0], b.inputs["Roughness"])
    bp = n.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 1; bp.inputs["Distance"].default_value = relevo; l.new(img("alt", "Non-Color"), bp.inputs["Height"]); l.new(bp.outputs[0], b.inputs["Normal"]); return m
CARV = vestir(mat("carvao", (.03,)*3, .4), "rock_face_03", 1.1, .16, .1, .05, (.16, .6), (.92, .95, 1))
ROCHA = vestir(mat("rocha", (.05,)*3, .5), "rock_face_03", .5, .26, .12, .10, (.25, .75), (.88, .93, 1))
TERRA = vestir(mat("terra", (.02,)*3, .5), "rocks_ground_05", .22, .13, .1, .12, (.2, .8), (.9, .94, 1))
def malha(nome, vs, fs, m, liso=False):
    me = bpy.data.meshes.new(nome); me.from_pydata(vs, [], fs); me.materials.append(m)
    if liso: me.polygons.foreach_set("use_smooth", [True]*len(me.polygons))
    o = bpy.data.objects.new(nome, me); C.objects.link(o); return o
def lasca(x, y, tip, base, raio):
    NA, NH = 34, 34; f = random.random()*50; L = random.choice((4, 5, 6)); g = random.random()*6; vs, fs = [], []
    for i in range(NH):
        u = i/NH; z = base+(tip-base)*u; r = raio*(1-u)**1.1*(1.1-.1*u)+.006
        for a in range(NA):
            an = a/NA*2*math.pi; fac = math.cos(math.pi/L)/math.cos((an+g) % (2*math.pi/L)-math.pi/L); nx, ny = math.cos(an), math.sin(an); q = r*(.35+.65*fac)*max(.45, 1+.26*(NZ.multi_fractal(Vector((nx*1.1+f, ny*1.1, z*.8)), 1., 2.1, 5)-.9)); vs.append((x+nx*q, y+ny*q, z))
    vs.append((x, y, tip))
    for i in range(NH-1):
        for a in range(NA): b = (a+1) % NA; fs.append((i*NA+a, i*NA+b, (i+1)*NA+b, (i+1)*NA+a))
    fs += [((NH-1)*NA+a, (NH-1)*NA+(a+1) % NA, len(vs)-1) for a in range(NA)]; malha("l", vs, fs, ROCHA)
# ---- 2026: chao de carvao ondulado, pedras soltas e espinhos no fundo
NX, NY = 150, 230; vs = []
for j in range(NY+1):
    for i in range(NX+1):
        x, y = -9+(X0+9)*i/NX, -19+49*j/NY; perto = math.exp(-((x-3.9)/1.6)**2-(y/1.5)**2)
        vs.append((x, y, Z-.05+(NZ.fractal(Vector((x*.8, y*.8, 1)), 1., 2., 5)*.11)*(1-.8*perto)))
malha("terra", vs, [(j*(NX+1)+i, j*(NX+1)+i+1, (j+1)*(NX+1)+i+1, (j+1)*(NX+1)+i) for j in range(NY) for i in range(NX)], TERRA, True)
PED = []
for k in range(26):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=1, location=(0, 0, -300)); o = bpy.context.object; f = random.random()*90
    for v in o.data.vertices:
        c = v.co.copy(); v.co = c*(1+.55*NZ.noise(c*1.1+Vector((f, 0, 0)))+.22*NZ.noise(c*2.7+Vector((0, f, 0))))
    o.data.materials.append(CARV); PED.append(o.data)
for _ in range(8600):
    y = random.uniform(-16.5, 11); x = random.uniform(max(-5.5, X0-7.5-y*.35), X0-.08); r = .022+.115*random.random()**3.2
    if abs(x-3.9) < .9 and abs(y) < .55: r = min(r, .05)
    if x+r > X0-.05: continue
    o = bpy.data.objects.new("p", random.choice(PED)); o.location = (x, y, Z-.03+r*.35+NZ.fractal(Vector((x*.8, y*.8, 1)), 1., 2., 5)*.09); o.scale = (r*random.uniform(.8, 1.3), r, r*random.uniform(.6, 1)); o.rotation_euler = (random.random()*6, random.random()*6, random.random()*6); C.objects.link(o)
for _ in range(46):
    y = random.uniform(6, 25); lasca(random.uniform(-7-y*.2, X0-.9), y, Z+random.uniform(.8, 2.6)+max(0, y-8)*.24, Z-.4, random.uniform(.3, .75))
for x, y, h in ((.4, 20, -6.0), (-3.2, 17, -7.4), (3.4, 24, -7.6), (-6, 24, -4)): lasca(x, y, h, Z-.5, random.uniform(1.5, 2.2))
nevoa((X0-10.2, 13, -5), (20, 26, 22), .020, (.93, .95, 1), .3)
# ---- 2027: piso polido que sobe em curva (fundo infinito)
PISO = mat("piso", (.50, .53, .58), .24, spec=.6, coat=.35); PISO.node_tree.nodes["Principled BSDF"].inputs["Coat Roughness"].default_value = .10
per = [(-16, Z), (6.5, Z)]+[(6.5+5*math.sin(a), Z+5-5*math.cos(a)) for a in np.linspace(.05, math.pi/2, 28)]+[(11.5, 12)]
malha("piso", [(x, y, z) for y, z in per for x in (X0+.02, 30)], [(2*i, 2*i+1, 2*i+3, 2*i+2) for i in range(len(per)-1)], PISO, True); pi = C.objects['piso'].data; pi.materials.append(mat('parede', (.40, .43, .48), .95, spec=.05))
for f in pi.polygons: f.material_index = int(f.index > 6)
# ---- parede de luz: miolo opaco, face direita forte, face esquerda fraca, quina visivel
def luzm(n, f, cor): m = mat(n, cor, emis=f); m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0, 0, 0, 1); return m
Y0, Y1, TOPO, e = -4.2, 30, 9, .035
def quad(n, a, m): malha(n, a, [(0, 1, 2, 3)], m)
MD, ME, MQ, MN = luzm("dir", 1, (.80, .89, 1)), luzm("esq", 1, (.72, .84, 1)), luzm("quina", 1, (.93, .97, 1)), mat("preto", (0, 0, 0))
for x, m in ((X0+e, MD), (X0-e, ME), (X0, MN)): quad("f", [(x, Y0+.01, Z), (x, Y1, Z), (x, Y1, TOPO), (x, Y0+.01, TOPO)], m)
quad("q", [(X0-e, Y0, Z), (X0+e, Y0, Z), (X0+e, Y0, TOPO), (X0-e, Y0, TOPO)], MQ)
def luzes(g):
    for o in list(C.objects):
        if o.type == "LIGHT": bpy.data.objects.remove(o)
    b = g == "base"; ceu((.02, .03, .05), .10 if b else 0)
    for m, f in ((MD, .42), (ME, .16), (MQ, 7)): m.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = f if b else 0
    if b:
        area((12, -7, -3), (7.5, 2, -13), 60, (.80, .89, 1), 6); area((8, 3, 4), (7.5, 5, -11), 110, (.72, .84, 1), 5)
        spot((-1.0, 13, 9), (1.8, 11, -13), 8200, FRIO, 34, .9, .6); area((-6, -6, -4), (2.5, 0, -13), 170, (.62, .76, 1), 4)
    elif g.startswith("fogo"):                              # chama do 2027 em tres posicoes
        x = (6.4, 8.4, 10.6)[int(g[-1])-1]; bola((x, -.1, -8.0), 330, .32)
    else: bola((4.55, -.25, -8.8), 90, .18); bola((3.9, -.35, -13.35), 26, .12)
def bola(p, w, r):
    l = bpy.data.lights.new("b", "POINT"); l.energy = w; l.color = (1, .50, .17); l.shadow_soft_size = r; o = bpy.data.objects.new("b", l); o.location = p; C.objects.link(o)
D = 24.0; cd = bpy.data.cameras.new("c"); cd.sensor_fit = "VERTICAL"; cd.sensor_height = 36; cd.lens = 36*D/19.2; cd.dof.use_dof = True; cd.dof.focus_distance = D; cd.dof.aperture_fstop = .16
o = bpy.data.objects.new("c", cd); o.location = (5.4, -D, -9.6); o.rotation_euler = (math.pi/2, 0, 0); C.objects.link(o); S.camera = o
r = S.render; r.engine = "CYCLES"; c = S.cycles; c.device = "CPU"; c.samples = AM; c.use_denoising = True; c.denoiser = "OPENIMAGEDENOISE"; c.adaptive_threshold = .015
c.max_bounces = 5; c.volume_bounces = 0; c.caustics_reflective = c.caustics_refractive = False; c.sample_clamp_indirect = 4
r.resolution_x, r.resolution_y, r.resolution_percentage = 1080, 1920, ESC; r.use_persistent_data = False
im = r.image_settings; im.file_format = "OPEN_EXR"; im.color_depth = "16"
for g in PASSES:
    luzes(g); t = time.time()
    for o in C.objects: o.visible_camera = o.type != "LIGHT"; o.visible_glossy = o.type != "LIGHT"
    r.filepath = f"{OUT}/{g}.exr"; bpy.ops.render.render(write_still=True)
    a = next(iter(OpenEXR.File(r.filepath).channels().values())).pixels; np.save(f"{OUT}/{g}.npy", np.asarray(a, np.float32)[..., :3]); os.remove(r.filepath); print(f"PASSE {g} {time.time()-t:.0f}s", flush=True)
