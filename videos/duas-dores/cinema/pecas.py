"""Pecas 3D: materiais, boneco 2D e luzes (Blender)."""
import sys, os, math, random
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bpy, numpy as np
from mathutils import Vector
from boneco import ang, joelho, CANAIS, CAB_R, ANEL, TRACO, TRONCO, BRACO, ANTEB, PE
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

SANG = {}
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
    if tipz is not None: SANG[nome] = (a, a.inputs[2].default_value, r)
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
def pose(**k): return dict(zip(CANAIS, [0]*14)) | k
def chao(z):
    bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, z)); bpy.context.object.data.materials.append(mat("chao", (.02, .021, .024), .3, .2))

wd = bpy.data.worlds.new("w"); S.world = wd; wd.use_nodes = True
def ceu(cor, f): b = wd.node_tree.nodes["Background"]; b.inputs[0].default_value = (*cor, 1); b.inputs[1].default_value = f
FRIO, QUENTE = (.62, .78, 1), (1, .62, .28)

