"""python cena.py <1|2|3> <saida.png> [escala%] [amostras]"""
import sys, math, random, time
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))
import bpy, numpy as np
from mathutils import Vector
from boneco import ang, joelho, CANAIS, CAB_R, ANEL, TRACO, TRONCO, BRACO, ANTEB, PE
N, OUT = int(sys.argv[1]), sys.argv[2]
ESC = int(sys.argv[3]) if len(sys.argv) > 3 else 40
AM = int(sys.argv[4]) if len(sys.argv) > 4 else 32
random.seed(5); E = .5; U = .01
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene; C = S.collection; PERS = []

# ---------- materiais ----------
def mat(nome, cor, rough=.5, metal=0., emis=0., spec=.5, coat=0.):
    m = bpy.data.materials.new(nome); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*cor, 1); b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal; b.inputs["Specular IOR Level"].default_value = spec
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Emission Color"].default_value = (*cor, 1); b.inputs["Emission Strength"].default_value = emis
    return m
def lin(h): return tuple(((int(h[i:i+2], 16)/255+.055)/1.055)**2.4 for i in (0, 2, 4))
BRANCO = mat("branco", (.93, .93, .93), .42, emis=.24)
TRAS = mat("tras", lin("D9CACB"), .5, emis=.10)
SANGUE = mat("sangue", (.32, .002, .004), .12, spec=.7, coat=1)
FAISCA = mat("faisca", (1, .30, .04), emis=9)

def aco(nome, tipz=None, r=.3, base=(.10, .105, .12)):
    """Metal/pedra escura com desgaste; perto da ponta pode ter sangue."""
    m = mat(nome, base, .34, .85); t = m.node_tree; n, l = t.nodes, t.links; b = n["Principled BSDF"]
    g = n.new("ShaderNodeNewGeometry"); no = n.new("ShaderNodeTexNoise"); no.inputs["Scale"].default_value = 9; no.inputs["Detail"].default_value = 8
    l.new(g.outputs["Position"], no.inputs["Vector"])
    bp = n.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = .35; bp.inputs["Distance"].default_value = .02
    l.new(no.outputs[0], bp.inputs["Height"]); l.new(bp.outputs[0], b.inputs["Normal"])
    mr = n.new("ShaderNodeMapRange"); mr.inputs[1].default_value = .3; mr.inputs[2].default_value = .7; mr.inputs[3].default_value = .2; mr.inputs[4].default_value = .55
    l.new(no.outputs[0], mr.inputs[0]); l.new(mr.outputs[0], b.inputs["Roughness"])
    if tipz is not None:
        sp = n.new("ShaderNodeSeparateXYZ"); l.new(g.outputs["Position"], sp.inputs[0])
        # escorridos: ruido esticado na vertical
        mp = n.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (14, 14, 1.2); l.new(g.outputs["Position"], mp.inputs[0])
        n2 = n.new("ShaderNodeTexNoise"); n2.inputs["Scale"].default_value = 1; l.new(mp.outputs[0], n2.inputs["Vector"])
        a = n.new("ShaderNodeMath"); a.operation = "MULTIPLY_ADD"; a.inputs[1].default_value = r*2.6; a.inputs[2].default_value = -(tipz - r) - r*1.3
        l.new(n2.outputs[0], a.inputs[0])
        s = n.new("ShaderNodeMath"); s.operation = "ADD"; l.new(sp.outputs[2], s.inputs[0]); l.new(a.outputs[0], s.inputs[1])
        c = n.new("ShaderNodeMapRange"); c.inputs[1].default_value = -.01; c.inputs[2].default_value = .01; l.new(s.outputs[0], c.inputs[0])
        mx = n.new("ShaderNodeMixShader"); l.new(c.outputs[0], mx.inputs[0]); l.new(b.outputs[0], mx.inputs[1])
        q = n.new("ShaderNodeBsdfPrincipled"); q.inputs["Base Color"].default_value = (.16, .001, .002, 1); q.inputs["Roughness"].default_value = .12; q.inputs["Coat Weight"].default_value = 1
        q.inputs["Emission Color"].default_value = (.5, .0, .005, 1); q.inputs["Emission Strength"].default_value = .012
        l.new(q.outputs[0], mx.inputs[2]); l.new(mx.outputs[0], n["Material Output"].inputs["Surface"])
    return m
ACO = aco("aco")

# ---------- geometria ----------
def tubo(pts, r, m, fil=.08):
    P = [Vector(p) for p in pts]; q = [P[0]]
    for i in range(1, len(P)-1):
        a, b = P[i-1]-P[i], P[i+1]-P[i]; f = min(fil, a.length*.45, b.length*.45)
        A, B = P[i]+a.normalized()*f, P[i]+b.normalized()*f
        q += [A*(1-t)**2 + P[i]*2*t*(1-t) + B*t*t for t in np.linspace(0, 1, 9)]
    q.append(P[-1])
    c = bpy.data.curves.new("t", "CURVE"); c.dimensions = "3D"; c.bevel_depth = r; c.bevel_resolution = 8
    s = c.splines.new("POLY"); s.points.add(len(q)-1)
    for i, v in enumerate(q): s.points[i].co = (*v, 1)
    c.materials.append(m); C.objects.link(bpy.data.objects.new("t", c))
    for v in (q[0], q[-1]): esfera(v, r, m)

def esfera(p, r, m, esc=(1, 1, 1)):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=14, radius=r, location=p); o = bpy.context.object
    o.scale = esc; o.data.materials.append(m); o.data.polygons.foreach_set("use_smooth", [True]*len(o.data.polygons)); return o

def boneco(p):
    antes = set(C.objects)
    R = math.radians(p["rot"]); hx, hy = p["hx"], p["hy"]
    def w(q, y): 
        x, z = q; X = x*math.cos(R)-z*math.sin(R); Z = x*math.sin(R)+z*math.cos(R)
        return ((hx+X)*U, y, -(hy+Z)*U)
    omb = ang(180-p["lean"], TRONCO*E); r = TRACO*E*U/2
    def perna(fx, fy, y, m):
        k, a = joelho(fx, fy, E); d = math.atan2(a[1]-k[1], a[0]-k[0]) - math.pi/2 - .12
        tubo([w((0, 0), y*.4), w(k, y), w(a, y), w((a[0]+math.cos(d)*PE*E, a[1]+math.sin(d)*PE*E), y)], r, m)
    def braco(a1, a2, y, m):
        x, z = ang(a1, BRACO*E); u, v = ang(a2, ANTEB*E); c = (omb[0]+x, omb[1]+z)
        tubo([w(omb, y*.3), w(c, y), w((c[0]+u, c[1]+v), y*1.15)], r, m)
    braco(p["fa1"], p["fa2"], .05, TRAS); perna(p["fx"], p["fy"], .04, TRAS)
    h = ang(180-p["lean"]*.75-p["head"], (CAB_R+22)*E); cab = (omb[0]+h[0], omb[1]+h[1])
    tubo([w(omb, .11), w((omb[0]+h[0]*.3, omb[1]+h[1]*.3), .11)], r*.85, TRAS)
    c = w(cab, 0)
    bpy.ops.mesh.primitive_torus_add(major_radius=(CAB_R-ANEL/2)*E*U, minor_radius=ANEL*E*U/2, major_segments=96, minor_segments=24, location=c, rotation=(math.pi/2, 0, 0))
    o = bpy.context.object; o.data.materials.append(BRANCO); o.data.polygons.foreach_set("use_smooth", [True]*len(o.data.polygons))
    n = p["bend"]*E; l = math.hypot(*omb); m = (omb[0]/2+omb[1]/l*n, omb[1]/2-omb[0]/l*n)
    tubo([w(tuple((1-t)**2*0+2*t*(1-t)*m[i]+t*t*omb[i] for i in (0, 1)), 0) for t in np.linspace(0, 1, 14)], r, BRANCO)
    perna(p["nx"], p["ny"], -.03, BRANCO); braco(p["na1"], p["na2"], -.04, BRANCO)
    PERS[:] = [o for o in C.objects if o not in antes]
    for o in PERS: o.visible_camera = False
    return Vector(c)

def espinho(x, y, tip, base, raio, m=None):
    bpy.ops.mesh.primitive_cone_add(vertices=random.choice((5, 6, 7)), radius1=raio, radius2=.004, depth=tip-base, location=(x, y, (tip+base)/2), rotation=(0, 0, random.random()*6))
    o = bpy.context.object
    for v in o.data.vertices:
        if v.co.z < 0: v.co.x *= random.uniform(.8, 1.25); v.co.y *= random.uniform(.8, 1.25)
    o.data.materials.append(m or ACO); return o

def area(p, alvo, w, cor, tam, forma="DISK"):
    l = bpy.data.lights.new("a", "AREA"); l.energy = w; l.color = cor; l.size = tam; l.shape = forma
    o = bpy.data.objects.new("a", l); o.location = p; o.rotation_euler = (Vector(alvo)-Vector(p)).to_track_quat("-Z", "Y").to_euler(); C.objects.link(o); return l
def spot(p, alvo, w, cor, graus, blend=.6, r=.15):
    l = bpy.data.lights.new("s", "SPOT"); l.energy = w; l.color = cor; l.spot_size = math.radians(graus); l.spot_blend = blend; l.shadow_soft_size = r
    o = bpy.data.objects.new("s", l); o.location = p; o.rotation_euler = (Vector(alvo)-Vector(p)).to_track_quat("-Z", "Y").to_euler(); C.objects.link(o)
def nevoa(cen, tam, dens, cor=(1, 1, 1), an=.35):
    bpy.ops.mesh.primitive_cube_add(size=1, location=cen); o = bpy.context.object; o.scale = tam
    m = bpy.data.materials.new("nevoa"); m.use_nodes = True; t = m.node_tree; t.nodes.clear()
    v = t.nodes.new("ShaderNodeVolumePrincipled"); v.inputs["Density"].default_value = dens; v.inputs["Color"].default_value = (*cor, 1); v.inputs["Anisotropy"].default_value = an
    t.links.new(v.outputs[0], t.nodes.new("ShaderNodeOutputMaterial").inputs["Volume"]); o.data.materials.append(m)
def camera(p, alvo, mm, foco, f, roll=0):
    c = bpy.data.cameras.new("c"); c.lens = mm; c.sensor_fit = "VERTICAL"; c.sensor_height = 36; c.dof.use_dof = True; c.dof.aperture_fstop = f
    c.dof.focus_distance = foco[1]-p[1]
    k = c.lens/36/(alvo[1]-p[1]); c.shift_x = (alvo[0]-p[0])*k; c.shift_y = (alvo[2]-p[2])*k
    o = bpy.data.objects.new("c", c); o.location = p; o.rotation_euler = (math.pi/2, 0, 0); o.rotation_euler.rotate_axis('Z', math.radians(roll)); C.objects.link(o); S.camera = o
def pose(**k): return dict(zip(CANAIS, [0]*14)) | k
def gotas(p, n, v, g=4):
    for _ in range(n):
        d = Vector((random.uniform(-1, 1), random.uniform(-.6, .6), random.uniform(.2, 1.4)))*v*random.uniform(.3, 1)
        t = random.uniform(.05, .25); q = Vector(p)+d*t+Vector((0, 0, -g*t*t)); esfera(q, random.uniform(.005, .018), SANGUE, (1, 1, random.uniform(1, 1.8)))
def chao(z):
    bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, z)); bpy.context.object.data.materials.append(mat("chao", (.02, .021, .024), .3, .2))

wd = bpy.data.worlds.new("w"); S.world = wd; wd.use_nodes = True
def ceu(cor, f): b = wd.node_tree.nodes["Background"]; b.inputs[0].default_value = (*cor, 1); b.inputs[1].default_value = f
FRIO, QUENTE = (.62, .78, 1), (1, .62, .28)

if N == 1:      # abertura: o pe desce no espinho
    tip = (0.05, -.12, 0.17)
    boneco(pose(hx=2, hy=-99, lean=13, bend=6, head=8, nx=-2, ny=88, fx=-42, fy=46, na1=-72, na2=-40, fa1=62, fa2=104))
    espinho(tip[0], tip[1], .17, -2.6, .42, aco('s1', .17, .55))
    for x, y, h in ((-.95, .1, -.10), (1.05, .05, -.16), (-1.9, .5, -.3), (2.0, .6, -.25)): espinho(x, y, h, -2.6, .4, aco("sx", h, .3) if x == -.95 else None)
    for _ in range(70):
        x, y = random.uniform(-6, 6), random.uniform(.9, 9)
        espinho(x, y, random.uniform(-1.1, .1), -2.6, random.uniform(.3, .5))
    for x, y, h in ((-.75, -1.25, -.95), (.8, -1.05, -.9)): espinho(x, y, h, -2.6, .33)
    gotas((.05, -.09, .0), 16, 2.2)
    chao(-2.6); nevoa((0, 7.6, 0), (24, 14, 14), .03)
    spot((.3, 2.6, 6.5), (.1, 1.2, -1), 2600, FRIO, 30); spot((-1.2, -.8, 6), (0, 0, .4), 900, (1, .97, .93), 26); area((-3.2, -2.6, 2.0), (0, 0, .9), 22, (.8, .88, 1), 1.6)
    area((2.8, 1.6, 1.2), (0, 0, .5), 330, FRIO, 1); area((1.1, -1.9, .5), (0, 0, -.3), 16, (1, .8, .7), .5)
    ceu((.02, .03, .05), .12)
    camera((.25, -3.3, -.45), (.02, 0, .62), 27, (0, 0, 0), 1.4)
elif N == 2:    # descida: luz dourada
    from render import pistaA, sentado
    t = pistaA.t0+.50; v = sentado(pistaA, t, (150, 172), (128, 150)); p = dict(zip(CANAIS, v)); cab = boneco(p)
    q = pistaA.p[::4]; L = .55
    me = bpy.data.meshes.new("pista"); a = pistaA.a[::4]; vs = []; fs = []
    ex = [(510-i*0, 630) for i in ()]
    for (x, y), an in zip(q, a):
        nx, ny = math.sin(an), -math.cos(an); e = 9
        for (X, Y) in ((x-nx*4, y-ny*4), (x-nx*4-nx*e, y-ny*4-ny*e)): vs += [(X*U, -L, -Y*U), (X*U, L, -Y*U)]
    for i in range(len(q)-1):
        b = i*4; c = b+4
        fs += [(b, c, c+1, b+1), (b+2, b+3, c+3, c+2), (b, b+2, c+2, c), (b+1, c+1, c+3, b+3)]
    me.from_pydata(vs, [], fs); me.materials.append(aco("trilho", base=(.32, .30, .28))); me.polygons.foreach_set("use_smooth", [False]*len(fs)); o = bpy.data.objects.new("pista", me); C.objects.link(o)
    for s in (-L, L): tubo([(x*U, s, -y*U) for x, y in q[::3]], .035, mat("borda", (.6, .52, .42), .22, 1))
    for x, y in ((170, 640), (285, 655), (385, 680)):
        espinho(x*U, 0, -y*U, -11, .5, aco("m%d" % x, -y*U, .4))
    espinho(4.95, 0, -6.28, -11, .42)
    for _ in range(60):
        x, y = random.uniform(-3, 16), random.uniform(2.0, 12); espinho(x, y, random.uniform(-10.2, -8.2) + max(0, 4.5-x)*.25, -11.5, random.uniform(.35, .6))
    hx, hz = p["hx"]*U, -p["hy"]*U; rx = pistaA.em(t)[2]; T = Vector((math.cos(math.radians(rx)), 0, -math.sin(math.radians(rx))))
    for _ in range(130):
        d = random.random()**1.7*1.7; x = Vector((hx, random.uniform(-.25, .2), hz-.08)) - T*d + Vector((0, random.uniform(-.3, .3)*d, random.random()*.45*d))
        dr = (-T+Vector((random.uniform(-.3, .3), random.uniform(-.3, .3), random.uniform(0, .7)))).normalized()*random.uniform(.02, .11)
        c = bpy.data.curves.new("f", "CURVE"); c.dimensions = "3D"; c.bevel_depth = random.uniform(.0012, .0036); s = c.splines.new("POLY"); s.points.add(1); s.points[0].co = (*x, 1); s.points[1].co = (*(x+dr), 1); c.materials.append(FAISCA); C.objects.link(bpy.data.objects.new("f", c))
    l = bpy.data.lights.new("b", "POINT"); l.energy = 14; l.color = (1, .5, .15); l.shadow_soft_size = .1; o = bpy.data.objects.new("b", l); o.location = Vector((hx, -.2, hz))-T*.3; C.objects.link(o)
    chao(-11.5); nevoa((7, 7.7, -7), (30, 14, 16), .022, (1, .85, .65), .6)
    area((12.5, 6.5, -5.2), (hx, 0, hz), 1900, QUENTE, 1.6); area((hx-2.5, -4, hz+3), (hx, 0, hz+.6), 85, (1, .9, .8), 1.4); area((hx+3.2, 1.2, hz+1.6), (hx, 0, hz+.3), 330, QUENTE, .9); area((3, 3, -4), (hx, 0, hz), 120, FRIO, 2)
    ceu((.10, .05, .025), .12)
    camera((hx-.8, -5.0, hz-.2), (hx+.15, 0, hz+.45), 36, (hx, 0, hz), 1.6)
else:           # queda: frio e escuro
    from render import PB, pe
    q1, q2 = PB[0], PB[1]; hip = (766, 1256)
    p = pose(hx=hip[0], hy=hip[1], lean=60, bend=17, head=30, na1=6, na2=16, fa1=18, fa2=28)
    p["nx"], p["ny"] = pe(q1)[0]-hip[0], pe(q1)[1]-hip[1]; p["fx"], p["fy"] = pe(q2)[0]-hip[0], pe(q2)[1]-hip[1]
    cab = boneco(p); X, Z = 7.72, -12.7
    for (x, y), dy, r in ((q1, -.12, .5), (q2, -.12, .5)): espinho(x*U, dy, -y*U+.17, -15.6, .34, aco('q%d' % x, -y*U+.17, r+.15)); gotas((x*U, dy, -y*U), 14, 2.4)
    for x, y, h, b in ((8.85, .0, -13.35, 1), (9.7, .3, -12.75, 0), (6.55, .1, -13.1, 0), (5.8, .5, -12.5, 0), (8.2, 1.2, -12.2, 0), (7.0, 1.5, -11.9, 0)): espinho(x, y, h, -15.6, .36, aco("k%s" % x, h, .3) if b else None)
    for x, y, h in ((6.75, -1.3, -13.75), (8.7, -1.45, -13.65)): espinho(x, y, h, -15.6, .34)
    for _ in range(75):
        x, y = random.uniform(1, 15), random.uniform(2, 11); espinho(x, y, random.uniform(-13.6, -11.6), -15.6, random.uniform(.3, .5))
    chao(-15.6); nevoa((X, 7.6, -12), (24, 14, 14), .035, (.85, .92, 1))
    spot((X+.3, 2.4, -5.5), (X, 1.4, Z-1), 3000, (.55, .72, 1), 26, .5); spot((X-.6, -.7, -7), (X, 0, Z), 850, (.85, .92, 1), 24); area((X+3, 1.6, -11.6), (X, 0, Z+.2), 300, (.4, .62, 1), 1)
    area((X-2.6, -3.2, -11.6), (X, 0, Z), 16, (.8, .88, 1), 1.4)
    ceu((.012, .02, .04), .12)
    camera((X+.2, -4.3, -13.1), (X+.3, 0, -12.45), 36, (X, 0, Z), 1.8)

r = S.render; r.engine = "CYCLES"; c = S.cycles; c.device = "CPU"; c.samples = AM; c.use_denoising = True; c.denoiser = "OPENIMAGEDENOISE"; c.use_adaptive_sampling = True; c.adaptive_threshold = .02
c.max_bounces = 5; c.volume_bounces = 0; c.caustics_reflective = False; c.caustics_refractive = False; c.sample_clamp_indirect = 4
r.resolution_x, r.resolution_y, r.resolution_percentage = 1080, 1920, ESC; r.threads_mode = "AUTO"
S.view_settings.view_transform = "AgX"; S.view_settings.look = "AgX - Medium High Contrast" if N != 1 else "AgX - Medium High Contrast"; S.view_settings.exposure = .5
r.image_settings.file_format = "PNG"; r.filepath = OUT
t = time.time(); bpy.ops.render.render(write_still=True); print("RENDER %.0fs" % (time.time()-t))

# ---------- 2a passada: mascara exata do boneco (vermelho = branco, verde = membro de tras) ----------
def chapado(m, cor):
    m.use_nodes = True; t = m.node_tree; t.nodes.clear(); e = t.nodes.new("ShaderNodeEmission"); e.inputs[0].default_value = (*cor, 1)
    t.links.new(e.outputs[0], t.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
for o in list(C.objects):
    if o.type == "LIGHT" or (o.data and getattr(o.data, "materials", None) and o.data.materials[0].name.startswith("nevoa")): bpy.data.objects.remove(o)
for m in bpy.data.materials: chapado(m, (1, 0, 0) if m == BRANCO else (0, 1, 0) if m == TRAS else (0, 0, 0))
for o in PERS: o.visible_camera = True
ceu((0, 0, 0), 0); S.view_settings.view_transform = "Raw"; S.view_settings.look = "None"; S.view_settings.exposure = 0
c.use_denoising = False; c.use_adaptive_sampling = False; c.samples = max(16, AM//2); c.max_bounces = 0; r.filepath = OUT.replace(".png", "_m.png")
bpy.ops.render.render(write_still=True)
