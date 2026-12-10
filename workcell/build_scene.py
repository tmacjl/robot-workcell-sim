"""Build the editable, stand-alone MJCF from the bundled GCR5-910 URDF and STL."""
import json
import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from layout import BIN_FLOOR_Z, BIN_RIM_Z, DT, ITEMS, ROOT, SIDES, TABLE_Z, TCP_Z, bin_center, sign

COLORS = {
    "pearl": (.83,.85,.87), "lid": (.90,.91,.89), "metal": (.46,.52,.53),
    "steel": (.27,.34,.36), "dark": (.11,.15,.16), "belt": (.19,.23,.23),
    "cabinet": (.31,.45,.46), "fabric_white": (.87,.87,.81), "seam": (.65,.68,.62),
    "rubber": (.078,.086,.093), "red": (.76,.14,.16), "green": (.19,.78,.55),
    "amber": (.93,.59,.21), "screen": (.077,.16,.17), "white": (.94,.94,.9),
}
def fmt(v):
    if isinstance(v,(list,tuple,np.ndarray)):
        return " ".join(f"{float(x):.9g}" for x in v)
    return str(v)

def el(parent, tag, **attrs):
    return ET.SubElement(parent,tag,{k:fmt(v) for k,v in attrs.items() if v is not None})

def rgb(c):
    return (*COLORS.get(c,c),1) if isinstance(c,str) else (*c,1)

def geom(p,name,kind,size,color,pos=(0,0,0),contact=0,**extra):
    attrs=dict(name=name,type=kind,size=size,pos=pos,rgba=rgb(color),contype=contact,
               conaffinity=15 if contact else 0,group=0 if contact else 1)
    attrs.update(extra)
    return el(p,"geom",**attrs)

def beam(p,name,a,b,r,col):
    return geom(p,name,"capsule",(r,),col,pos=None,fromto=(*a,*b),mass=0)

def box(p,name,pos,size,col,contact=0,**kw):
    return geom(p,name,"box",size,col,pos,contact,**kw)

def cyl(p,name,pos,r,h,col,contact=0,**kw):
    return geom(p,name,"cylinder",(r,h),col,pos,contact,**kw)

def geom_mesh(p,name,mesh,color,contact=0,**kw):
    return geom(p,name,"mesh",None,color,None,contact,mesh=mesh,**kw)

def quat(rpy, about_z=0.0):
    r,p,y=rpy
    cr,sr,cp,sp,cy,sy=math.cos(r/2),math.sin(r/2),math.cos(p/2),math.sin(p/2),math.cos(y/2),math.sin(y/2)
    q=np.array([cr*cp*cy+sr*sp*sy,sr*cp*cy-cr*sp*sy,cr*sp*cy+sr*cp*sy,cr*cp*sy-sr*sp*cy])
    z=np.array([math.cos(about_z/2),0,0,math.sin(about_z/2)])
    out=np.zeros(4); mj.mju_mulQuat(out,q,z)
    return out

def mesh_data(asset,name,vertices,faces):
    el(asset,"mesh",name=name,vertex=np.array(vertices).ravel(),face=" ".join(str(i) for f in faces for i in f))

def open_bag_skin(asset):
    # Four independent textile walls, open at the top. Slight folds soften the silhouette.
    vertices=[]; faces=[]
    for edge in range(4):
        corners=np.array([[-.14,-.12],[.14,-.12],[.14,.12],[-.14,.12]])
        a,b=corners[edge],corners[(edge+1)%4]
        start=len(vertices)
        for level,z in enumerate([.015,.078,.177,.25]):
            for k in range(9):
                t=k/8
                xy=a*(1-t)+b*t
                bulge=1+.048*math.sin(math.pi*t)*math.sin(level*1.0+2.5*k)
                xy=xy*([.86,.96,1,.99][level])*bulge
                dz=.012*math.sin(math.pi*t) if level==3 else 0
                vertices.append((*xy,z-dz))
        for row in range(3):
            for k in range(8):
                i=start+9*row+k
                faces.extend([(i,i+1,i+10),(i,i+10,i+9)])
    # Model the inner cloth as well, so the open bags are visible from both sides.
    outer_n=len(vertices)
    vertices.extend([(x*.982,y*.982,z+.0003) for x,y,z in vertices[:outer_n]])
    faces.extend([(c+outer_n,b+outer_n,a+outer_n) for a,b,c in list(faces)])
    mesh_data(asset,"bag_skin",vertices,faces)

def setup_world(world,asset):
    el(asset,"texture",name="floor_tiles",type="2d",builtin="checker",rgb1=(.45,.46,.46),rgb2=(.47,.48,.48),width=128,height=128)
    el(asset,"material",name="floor_mat",texture="floor_tiles",texrepeat=(2,2),texuniform="true",reflectance="0",specular=".05",shininess=".08")
    el(asset,"texture",name="sky",type="skybox",builtin="gradient",rgb1=(.62,.72,.74),rgb2=(.87,.89,.87),width=128,height=512)
    geom(world,"ground","plane",(4,4,.05),"white",contact=1,material="floor_mat")
    el(world,"light",name="softbox",pos=(-2.4,-3.5,5.0),dir=(.36,.52,-1),directional="true",diffuse=(.52,.50,.47),ambient=(.10,.10,.11),specular=(.11,.11,.11),castshadow="true")
    el(world,"light",name="fill",pos=(2.2,-.4,3.1),dir=(-.65,.1,-1),directional="true",diffuse=(.225,.235,.25),specular=(.05,.05,.05),castshadow="false")
    for name,eye,at,fov in [
        ("overview",(.43,-2.92,2.42),(0,.035,.90),36),
        ("front",(.02,-3.0,1.53),(0,.045,1.025),34),
        ("top",(.0,-.012,3.10),(0,0,.82),51),
        ("workcell_rgbd",(0,-.43,1.73),(0,-.055,.82),54)]:
        v=np.asarray(at)-eye; v=v/np.linalg.norm(v)
        x=np.cross(v,[0,0,1]); x/=np.linalg.norm(x); y=np.cross(x,v)
        el(world,"camera",name=name,pos=eye,xyaxes=(*x,*y),fovy=fov)
    box(world,"rear_wall",(0,2.6,2.2),(4.4,.05,2.2),(.57,.60,.60))
    for x in (-2.2,-1.1,0,1.1,2.2):
        box(world,f"wall_joint_{x}",(x,2.543,2.2),(.003,.003,2.2),(.48,.52,.52))
    box(world,"cabinet",(0,-.03,.40),(.335,.395,.384),"cabinet",1)
    for side in (-1,1):
        for y in (-.34,.28):
            cyl(world,f"foot_{side}_{y}",(side*.285,y,.019),.032,.018,"rubber")
    box(world,"table_top",(0,-.035,TABLE_Z-.021),(.36,.413,.021),"belt",1)
    for s in (-1,1):
        box(world,f"table_rail_{s}",(s*.354,-.035,TABLE_Z-.013),(.007,.413,.017),"metal",1)
    box(world,"front_trim",(0,-.433,.758),(.328,.007,.008),"steel")
    box(world,"service_door",(0,-.428,.37),(.285,.008,.292),"cabinet")
    for x in (-.245,.245):
        box(world,f"service_handle_{x}",(x,-.444,.59),(.014,.008,.008),"steel")
    # Pedestal and opposite, horizontally mounted bases match the video.
    box(world,"pedestal_foot",(0,.30,.85),(.115,.096,.028),"steel",1)
    cyl(world,"pedestal_post",(0,.31,1.11),.067,.242,"pearl",1)
    cyl(world,"pedestal_band",(0,.31,1.11),.069,.006,"red")
    box(world,"shoulder_bridge",(0,.31,1.40),(.109,.07,.07),"pearl",1)
    # Feed hopper sits behind the shared pick surface in the reference view.
    hv=[];hf=[]
    for z,rx,ry in [(0,.087,.07),(.30,.27,.205),(.45,.27,.205)]:
        hv.extend([(-rx,-ry,z),(rx,-ry,z),(rx,ry,z),(-rx,ry,z)])
    for j in (0,4):
        for k in range(4):
            a=j+k;b=j+(k+1)%4;hf.extend([(a,b,b+4),(a,b+4,a+4)])
    n=len(hv);hv.extend([(x*.985,y*.985,z+.001) for x,y,z in hv[:n]])
    hf.extend([(c+n,b+n,a+n) for a,b,c in list(hf)])
    mesh_data(asset,"hopper_skin",hv,hf)
    hopper=el(world,"body",name="rear_hopper",pos=(-.62,.70,1.18))
    geom_mesh(hopper,"feed_hopper","hopper_skin","lid")
    box(hopper,"hopper_outlet",(0,0,-.02),(.09,.073,.025),"metal",1)
    for s in (-1,1):
        box(world,f"rear_frame_{s}",(s*.38,.73,1.25),(.010,.010,.52),"metal",1)
    box(world,"frame_crossbar",(0,.73,1.765),(.39,.010,.010),"metal",1)
    for x in (-.145,.145):
        box(hopper,f"hopper_support_{x}",(x,.11,-.18),(.011,.011,.39),"steel",1)

def add_bag(world,side,num):
    x,y=bin_center(side,num)
    name=f"{side}{num}"
    bag=el(world,"body",name="bin_"+name,pos=(x,y,BIN_FLOOR_Z))
    box(bag,name+"_floor",(0,0,-.01),(.139,.119,.01),"fabric_white",1,friction=(.8,.015,.001))
    geom_mesh(bag,name+"_cloth","bag_skin","fabric_white")
    # Rigid interior plates approximate a bag on its support. The visible cloth has no contacts.
    for axis,(dx,dy) in enumerate(((.14,0),(0,.12))):
        for s in (-1,1):
            size=(.004,.12,.124) if axis==0 else (.14,.004,.124)
            box(bag,f"{name}_liner_{axis}_{s}",(s*dx,s*dy,.123),size,"fabric_white",1,group=3)
    for dx in (-.14,.14):
        for dy in (-.12,.12):
            beam(bag,f"{name}_frame_{dx}_{dy}",(dx,dy,-.53),(dx,dy,.278),.005,"metal")
            # Woven loops run up to the four frame posts.
            start=(dx*.84,dy*.86,.225); mid=(dx,dy,.28); end=(dx*.99,dy*.67,.244)
            beam(bag,f"{name}_strap_a_{dx}_{dy}",start,mid,.006,"white")
            beam(bag,f"{name}_strap_b_{dx}_{dy}",mid,end,.006,"white")
    for dy in (-.12,.12):
        beam(bag,f"{name}_rail_{dy}",(-.141,dy,-.48),(.141,dy,-.48),.004,"steel")
    box(bag,name+"_tag",(0,-.121,.166),(.044,.002,.017),"green" if side=="L" else "amber")
    el(bag,"site",name=name+"_target",pos=(0,0,.06),size=".007",group=4,rgba=(0,0,0,0))

def add_arm(world,act,contact,tendons,urdf,side,home):
    s=sign(side); bit=2 if side=="L" else 4
    base=el(world,"body",name=side+"_base",pos=(s*.115,.31,1.40),quat=quat((0,s*math.pi/2,0)))
    geom_mesh(base,side+"_base_shell","base_link","pearl",bit)
    old=base
    links={l.get("name"):l for l in urdf.findall("link")}
    # Source joint frames are kept in URDF coordinates, including when the ready pose is used as qpos0.
    for i,j in enumerate(urdf.findall("joint")):
        xyz=j.find("origin").get("xyz"); angles=list(map(float,j.find("origin").get("rpy").split()))
        child=j.find("child").get("link")
        b=el(old,"body",name=f"{side}_{child}",pos=xyz,quat=quat(angles,home[i]),gravcomp=1)
        lm=j.find("limit"); jt=f"{side}_J{i+1}"
        el(b,"joint",name=jt,axis=j.find("axis").get("xyz"),ref=home[i],
           range=(float(lm.get("lower")),float(lm.get("upper"))),type="hinge",
           damping=(2,2,1.5,.7,.5,.3)[i],armature=(.12,.12,.085,.025,.018,.012)[i])
        mass=links[child].find("inertial/mass").get("value")
        color="dark" if i==5 else "pearl"
        geom_mesh(b,side+"_"+child+"_shell",child,color,bit,mass=mass)
        # Narrow visual trim around the joint's machined cap; no added inertia.
        if i in (0,1,2,3,4):
            rz=(.059,.057,.054,.041,.039)[i]
            z=(.082,.089,-.075,.028,.027)[i]
            cyl(b,f"{side}_trim_{i}",(0,0,z),rz,.002,"red",mass=0)
        effort=float(lm.get("effort"))
        el(act,"position",name=jt,joint=jt,kp=(1700,1800,1400,540,430,330)[i],kv=(85,90,67,26,19,14)[i],
           forcerange=(-effort,effort),ctrlrange=(float(lm.get("lower")),float(lm.get("upper"))))
        old=b
    add_hand(old,act,tendons,side,bit)
    # These pairs overlap by design at the mount and spherical wrist in the source geometry.
    el(contact,"exclude",body1=side+"_base",body2=side+"_link_1")
    el(contact,"exclude",body1=side+"_neg",body2=side+"_pos")
    for n1,n2 in [(side+"_link_3",side+"_link_5"),(side+"_link_4",side+"_link_6"),(side+"_link_5",side+"_hand")]:
        el(contact,"exclude",body1=n1,body2=n2)

def add_hand(wrist,act,tendons,side,bit):
    hand=el(wrist,"body",name=side+"_hand",gravcomp=1)
    # Equivalent translating pads implement the closing envelope of the adaptive two-finger tool.
    cyl(hand,side+"_adapter",(0,0,.009),.041,.009,"metal",bit,mass=.09)
    cyl(hand,side+"_palm",(0,0,.061),.043,.045,"rubber",bit,mass=.845)
    cyl(hand,side+"_led",(0,0,.044),.044,.003,"green",mass=0)
    box(hand,side+"_palm_end",(0,0,.107),(.034,.028,.010),"dark",bit,mass=.045)
    el(hand,"site",name=side+"_tcp",pos=(0,0,TCP_Z),size=".007",rgba=(0,0,0,0))
    for k in (-1,1):
        label=side+("_neg" if k<0 else "_pos")
        digit=el(hand,"body",name=label,pos=(k*.066,0,.112),gravcomp=1)
        for yy,post in [(-.011,"a"),(.011,"b")]:
            anchor=label+"_base_"+post;moving=label+"_tip_"+post
            el(hand,"site",name=anchor,pos=(k*.028,yy,.104),size=.001,rgba=(0,0,0,0))
            el(digit,"site",name=moving,pos=(0,yy,.021),size=.001,rgba=(0,0,0,0))
            t=el(tendons,"spatial",name=label+"_link_"+post,width=.004,rgba=(.23,.26,.27,1))
            el(t,"site",site=anchor);el(t,"site",site=moving)
        joint=label+"_slide"
        el(digit,"joint",name=joint,type="slide",axis=(k,0,0),ref=.06,range=(0,.06),damping=.9,armature=.012)
        beam(digit,label+"_knuckle",(k*.002,0,.0),(k*.006,0,.044),.007,"steel")
        box(digit,label+"_pad",(0,0,TCP_Z-.112),(.006,.016,.019),"rubber",bit,mass=.06,
            friction=(1.2,.012,.001),condim=4,solref=(.005,1))
        el(act,"position",name=joint,joint=joint,kp=2800,kv=10,forcerange=(-20,20),ctrlrange=(0,.06))

def add_item(world,key):
    label,side,n,shape,(sx,sy),h,mass,(x,y)=ITEMS[key]
    b=el(world,"body",name=key,pos=(x,y,TABLE_Z+h+.001))
    el(b,"freejoint",name=key+"_free")
    palettes={"cardboard_box":(.71,.48,.26),"takeout_container":(.83,.77,.65),
              "plastic_bottle":(.60,.83,.83),"fabric":(.20,.34,.45),"waste_glass":(.27,.54,.40),
              "beverage_can":(.68,.26,.17),"plastic_bag":(.20,.24,.24),"other_plastic":(.80,.82,.75)}
    size=(sx,h) if shape=="cylinder" else (sx,sy,h)
    if key=="plastic_bag":
        geom(b,key+"_solid","box",(sx*.91,sy*.92,h*.95),palettes[key],contact=8,mass=mass,rgba=(0,0,0,0),friction=(.9,.02,.001),condim=4)
        geom(b,key+"_fold","ellipsoid",(sx,sy,h),palettes[key],mass=0)
        for dy in (-.010,.010):
            beam(b,key+str(dy),(-.024,dy,.014),(.008,dy+.004,.024),.003,"steel")
    else:
        geom(b,key+"_solid",shape,size,palettes[key],contact=8,mass=mass,friction=(.9,.02,.001),condim=4)
    if key=="plastic_bottle":
        cyl(b,key+"_neck",(0,0,h+.006),.014,.007,"lid",mass=0)
        cyl(b,key+"_cap",(0,0,h+.015),.016,.005,"green",mass=0)
        cyl(b,key+"_label",(0,0,.002),sx+.0006,.012,"white",mass=0)
    if key=="beverage_can":
        for z in (-h+.002,h-.001):cyl(b,key+str(z),(0,0,z),sx+.0008,.002,"metal",mass=0)
        cyl(b,key+"_band",(0,0,-.013),sx+.0005,.004,"amber",mass=0)
    if key=="waste_glass":cyl(b,key+"_mouth",(0,0,h+.001),sx*.9,.004,"metal",mass=0)
    if key=="cardboard_box":box(b,key+"_tape",(0,0,h+.0004),(.009,sy,.0005),(.89,.74,.48),mass=0)
    if key=="takeout_container":box(b,key+"_lid",(0,0,h), (sx+.002,sy+.003,.0025),"white",mass=0)
    if key=="fabric":
        for yy in (-.023,-.006,.011):beam(b,key+str(yy),(-sx+.002,yy,h),(sx-.002,yy+.004,h),.0018,(.38,.51,.55))
    if key=="other_plastic":cyl(b,key+"_lip",(0,0,h),sx+.0015,.002,"white",mass=0)

def build(home=None):
    if home is None:
        path=ROOT/"home.json"
        home=json.loads(path.read_text()) if path.exists() else {s:[0]*6 for s in SIDES}
    root=ET.Element("mujoco",model="DUCO GCR5-910 dual-arm dry-waste sorting")
    el(root,"compiler",angle="radian",meshdir="assets",autolimits="true",inertiafromgeom="auto",inertiagrouprange=(0,1))
    el(root,"option",timestep=DT,integrator="implicitfast",cone="elliptic",iterations=45,gravity=(0,0,-9.81))
    el(root,"size",nkey=1)
    vis=el(root,"visual");el(vis,"global",offwidth=1280,offheight=800,azimuth=95,elevation=-25)
    el(vis,"quality",offsamples=2,shadowsize=2048);el(vis,"headlight",ambient=(.26,.26,.26),diffuse=(.18,.18,.18),specular=(.035,.035,.035))
    el(vis,"map",znear=.008,zfar=12,fogstart=3,fogend=10)
    el(root,"statistic",center=(0,0,.90),extent=1.36)
    default=el(root,"default"); el(default,"geom",condim=3,friction=(.8,.015,.001),solref=(.008,1),solimp=(.94,.985,.001))
    asset=el(root,"asset")
    for mesh in ["base_link"]+[f"link_{i}" for i in range(1,7)]:el(asset,"mesh",name=mesh,file=mesh+".stl")
    open_bag_skin(asset)
    world=el(root,"worldbody");setup_world(world,asset)
    contact=el(root,"contact");tendons=el(root,"tendon");act=el(root,"actuator");urdf=ET.parse(ROOT/"assets/gcr5_910.urdf").getroot()
    for side in SIDES:
        for n in range(1,4):add_bag(world,side,n)
        add_arm(world,act,contact,tendons,urdf,side,home[side])
    for key in ITEMS:add_item(world,key)
    ready=el(root,"keyframe"); el(ready,"key",name="ready",ctrl=[v for side in SIDES for v in [*home[side],.06,.06]])
    ET.indent(root,space="  ")
    xml=ROOT/"workcell.xml";ET.ElementTree(root).write(xml,encoding="unicode")
    return xml

if __name__=="__main__":
    print(build())
