"""python quadros.py <pasta> <escala%> <amostras> <threads> f1,f2-f3:passo ...  -> gera fundo (png) + mascara (npz)"""
import sys, time
ARG = sys.argv[1:]
from pecas import *
import tempo as T, render as R, OpenEXR
OUT, ESC, AM, TH = ARG[0], int(ARG[1]), int(ARG[2]), int(ARG[3]); os.makedirs(OUT, exist_ok=True)
FR = []
for a in ARG[4].split(","):
    if "-" in a: i, f = a.split(":")[0].split("-"); FR += range(int(i), int(f)+1, int(a.split(":")[1]) if ":" in a else 1)
    else: FR.append(int(a))
FR = [f for f in FR if not os.path.exists(f"{OUT}/{f:04d}.npz")]
if not FR: sys.exit()
CENA = T.pose_t(FR[0]/T.FPS)[0]; assert all(T.pose_t(f/T.FPS)[0] == CENA for f in FR), "um processo por cena"

# boneco: transparente para a camera, mas grava a silhueta (AOV) e faz sombra
def aov(m, nome):
    t = m.node_tree; n, l = t.nodes, t.links; o = n["Material Output"]; lp = n.new("ShaderNodeLightPath"); mx = n.new("ShaderNodeMixShader"); tr = n.new("ShaderNodeBsdfTransparent")
    l.new(lp.outputs["Is Camera Ray"], mx.inputs[0]); l.new(n["Principled BSDF"].outputs[0], mx.inputs[1]); l.new(tr.outputs[0], mx.inputs[2]); l.new(mx.outputs[0], o.inputs["Surface"])
    g = n.new("ShaderNodeNewGeometry"); s = n.new("ShaderNodeMath"); s.operation = "SUBTRACT"; s.inputs[0].default_value = 1; l.new(g.outputs["Backfacing"], s.inputs[1])
    a = n.new("ShaderNodeOutputAOV"); a.aov_name = nome; l.new(s.outputs[0], a.inputs["Value"])
    x = S.view_layers[0].aovs.add(); x.name = nome; x.type = "VALUE"
aov(BRANCO, "perto"); aov(TRAS, "longe")

def trilho(segs, base):
    q = np.vstack([R.cub(*s, 70) for s in segs]); q = q[np.r_[True, np.hypot(*np.diff(q, axis=0).T) > 1e-6]]; d = np.gradient(q, axis=0); a = np.arctan2(d[:, 1], d[:, 0]); L = .5; vs = []; fs = []
    for (x, y), an in zip(q, a):
        nx, ny = math.sin(an), -math.cos(an)
        for e in (3, 12): vs += [((x-nx*e)*U, -L, -(y-ny*e)*U), ((x-nx*e)*U, L, -(y-ny*e)*U)]
    for i in range(len(q)-1):
        b = i*4; c = b+4; fs += [(b, c, c+1, b+1), (b+2, b+3, c+3, c+2), (b, b+2, c+2, c), (b+1, c+1, c+3, b+3)]
    fs += [(0, 1, 3, 2), (c, c+2, c+3, c+1)]
    me = bpy.data.meshes.new("t"); me.from_pydata(vs, [], fs); me.materials.append(aco("trilho", base=(.34, .32, .30))); C.objects.link(bpy.data.objects.new("t", me))
    bo = mat("borda", (.6, .54, .46), .22, 1)
    for s in (-L, L): tubo([(x*U, s, -y*U) for x, y in q[::3]], .032, bo)

MANCHA, GOT = [], []
def ponta(p, t0, r, chao_z, n=16, v=2.4):
    x, y = p; nome = f"p{x}"; espinho(x*U, -.12, -y*U+.17, chao_z, .52, aco(nome, -y*U+.17, r)); MANCHA.append((nome, t0))
    rg = random.Random(x)
    for _ in range(n):
        d = Vector((rg.uniform(-1, 1), rg.uniform(-.7, .5), rg.uniform(.4, 1.5)))*v*rg.uniform(.35, 1)
        o = esfera((0, 0, 0), rg.uniform(.007, .021), SANGUE); GOT.append((o, Vector((x*U, -.12, -y*U+.1)), d, max(t0, 0) if t0 >= 0 else 99))

ceu_cor = (.02, .03, .05)
if CENA == "A":
    CH = -11.5
    for p, t0 in ((R.P1, -1), (R.P2, .42), (R.P3, 1.48)): ponta(p, t0, .5, CH)
    espinho(4.9, 0, -6.34, CH, .42)
    trilho([((510, 630), (560, 830), (650, 960), (770, 960)), ((770, 960), (870, 960), (950, 860), (1000, 760))], 0)
    for x, h in ((.6, -7.5), (2.28, -7.25), (3.35, -7.4), (4.4, -7.7)): espinho(x, .15, h, CH, .33)
    alto = lambda x: (-9.6, -7.3) if x < 5 else (-10.6, -9.0)
    PISTA, T0, T1, XS = R.pistaA, R.TA_POUSO, R.pistaA.t1, (-5, 17)
else:
    CH = -17.2
    for p, t0 in ((R.Q1, R.ti), (R.Q2, R.ti+.02), (R.Q3, R.ti+2.03)): ponta(p, t0, .62, CH, 24, 3.0)
    trilho([((120, 1200), (140, 1430), (250, 1560), (390, 1560)), ((390, 1560), (540, 1560), (600, 1420), (640, 1290))], 0)
    for x, h in ((9.45, -13.0), (10.2, -13.3), (6.9, -14.2), (7.7, -14.1), (8.5, -14.2), (9.15, -14.0)): espinho(x, .15, h, CH, .36)
    alto = lambda x: (-15.2, -12.6) if x > 5.5 else (-16.6, -15.4)
    PISTA, T0, T1, XS = R.pistaB, R.TB, R.TB_LIP, (-5, 17)
for _ in range(120):
    x, y = random.uniform(*XS), random.uniform(1.3, 11); a, b = alto(x); espinho(x, y, random.uniform(a, b), CH, random.uniform(.3, .55))
for x in np.arange(XS[0], XS[1], 1.9): espinho(x+random.uniform(-.4, .4), -1.35, alto(x)[0]-.6, CH, .34)
chao(CH); nevoa((6, 7.7, CH+6), (34, 14, 20), .026, (.95, .95, 1), .4)

# luzes que seguem o boneco
def luz(tipo, **k):
    l = bpy.data.lights.new("l", tipo); o = bpy.data.objects.new("l", l); C.objects.link(o)
    for a, b in k.items(): setattr(l, a, b)
    return o
def mira(o, p, alvo, w): o.location = p; o.rotation_euler = (Vector(alvo)-Vector(p)).to_track_quat("-Z", "Y").to_euler(); o.data.energy = w
FEIXE = luz("SPOT", color=FRIO, spot_size=math.radians(28), spot_blend=.6, shadow_soft_size=.15)
TOPO = luz("SPOT", color=(.9, .95, 1), spot_size=math.radians(30), spot_blend=.5, shadow_soft_size=.05)
CONTRA = luz("AREA", color=(.45, .65, 1), size=1.2, shape="DISK"); FRENTE = luz("AREA", color=(.85, .92, 1), size=1.5, shape="DISK")
SOL = luz("AREA", color=(1, .60, .26), size=1.8, shape="DISK"); BRASA = luz("POINT", color=(1, .5, .15), shadow_soft_size=.1)

# faiscas: nascem no contato e ficam para tras, com rastro
rg = random.Random(9); FA = []
for _ in range(420):
    tb = rg.uniform(T0+.03, T1); x, y, a = PISTA.em(tb); x2, y2, _a = PISTA.em(tb+.01); sp = math.hypot(x2-x, y2-y); 
    vel = Vector(((x2-x), 0, -(y2-y)))*rg.uniform(.15, .6) + Vector((rg.uniform(-1, .3), rg.uniform(-1.1, .8), rg.uniform(.3, 2.6)))
    FA.append((tb, Vector((x*U, rg.uniform(-.2, .12), -y*U-.09)), vel, rg.uniform(.18, .55), rg.uniform(.0018, .0045)))

cd = bpy.data.cameras.new("c"); cd.lens = 36; cd.sensor_fit = "VERTICAL"; cd.sensor_height = 36; cd.dof.use_dof = True; CAMO = bpy.data.objects.new("c", cd); C.objects.link(CAMO); S.camera = CAMO
r = S.render; r.engine = "CYCLES"; c = S.cycles; c.device = "CPU"; c.samples = AM; c.use_denoising = True; c.denoiser = "OPENIMAGEDENOISE"; c.adaptive_threshold = .03
c.max_bounces = 4; c.volume_bounces = 0; c.caustics_reflective = c.caustics_refractive = False; c.sample_clamp_indirect = 4; c.transparent_max_bounces = 24
r.resolution_x, r.resolution_y, r.resolution_percentage = 1080, 1920, ESC; r.threads_mode = "FIXED"; r.threads = TH; r.use_persistent_data = True
S.view_settings.view_transform = "AgX"; S.view_settings.look = "AgX - Medium High Contrast"; S.view_settings.exposure = .5
FIXOS = set(C.objects); im = r.image_settings
for f in FR:
    t0 = time.time(); v = f/T.FPS; _, p = T.pose_t(v)
    for o in [o for o in C.objects if o not in FIXOS]:
        d = o.data; bpy.data.objects.remove(o)
        if d.users == 0: (bpy.data.meshes if isinstance(d, bpy.types.Mesh) else bpy.data.curves).remove(d)
    P = dict(zip(CANAIS, (R.poseA if CENA == "A" else R.poseB)(p))); boneco(P)
    hx, hz = P["hx"]*U, -P["hy"]*U; g = T.dourado(v)
    for nome, q in MANCHA:
        a, base, rr = SANG[nome]; k = T.ss(p, q, q+.6) if q >= 0 else 1; a.inputs[2].default_value = base - (0 if k >= 1 else (1-k)*rr*1.7 + (9 if k <= 0 else 0))
    for o, x, d, q in GOT:
        u = p-q; o.hide_render = not 0 < u < .75
        if u > 0: o.location = x + d*u + Vector((0, 0, -7*u*u)); o.scale = (1, 1, 1+min(1.2, abs(d.z-14*u)*.25))
    viva = [(x+vv*(p-tb)+Vector((0, 0, -4.5*(p-tb)**2)), vv+Vector((0, 0, -9*(p-tb))), 1-(p-tb)/vd, e) for tb, x, vv, vd, e in FA if 0 < p-tb < vd]
    for x, vv, k, e in viva:
        cu = bpy.data.curves.new("f", "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = e*(.4+.6*k); cu.bevel_resolution = 1; s = cu.splines.new("POLY"); s.points.add(1)
        s.points[0].co = (*x, 1); s.points[1].co = (*(x-vv*.045), 1); cu.materials.append(FAISCA); C.objects.link(bpy.data.objects.new("f", cu))
    X, Z, D, G = T.camera(v); alvo = (hx, 0, hz)
    mira(FEIXE, (hx+.3, 2.6, hz+6.5), (hx+.1, 1.3, hz-1), 2700*(1-g)); mira(TOPO, (hx-.5, -.9, hz+5.5), alvo, 1300)
    mira(CONTRA, (hx+3, 1.7, hz+1), alvo, 300*(1-g)+20); mira(FRENTE, (hx-2.6, -3.4, hz+1.4), (hx+.2, 0, hz-.9), 95-35*g)
    if CENA == "A": mira(SOL, (12.6, 6.5, -5.0), (7, 0, -8), 260+1700*g)
    else: mira(SOL, (4.6, 7, -12.0), (4, 0, -14.5), 1700*g)
    BRASA.location = (hx-.15, -.25, hz+.05); BRASA.data.energy = 12 if T0 < p < T1 else 0
    ceu(tuple(a*(1-g)+b*g for a, b in zip((.012, .02, .04), (.10, .05, .025))), .12)
    CAMO.location = (X, -D, Z-.45); cd.shift_y = .45/D; CAMO.rotation_euler = (math.pi/2, 0, 0); CAMO.rotation_euler.rotate_axis("Z", math.radians(G)); cd.dof.focus_distance = D; cd.dof.aperture_fstop = 1.6 if D > 2.5 else 2.8
    bpy.ops.render.render(); res = bpy.data.images["Render Result"]
    im.media_type = "IMAGE"; im.file_format = "PNG"; res.save_render(f"{OUT}/{f:04d}.png")
    im.media_type = "MULTI_LAYER_IMAGE"; im.file_format = "OPEN_EXR_MULTILAYER"; tmp = f"{OUT}/_{CENA}{f}.exr"; res.save_render(tmp)
    m = {}
    for part in OpenEXR.File(tmp, separate_channels=True).parts:
        for k, ch in part.channels.items():
            for n in ("perto", "longe"):
                if n in k: m[n] = np.clip(np.asarray(ch.pixels, np.float32), 0, 1)
    os.remove(tmp); np.savez_compressed(f"{OUT}/{f:04d}.npz", perto=(m["perto"]*255).astype(np.uint8), longe=(m["longe"]*255).astype(np.uint8))
    print(f"QUADRO {f} {time.time()-t0:.1f}s", flush=True)
