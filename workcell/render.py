"""Render actual MuJoCo states, including with Apple's off-screen OpenGL renderer."""
import argparse
import ctypes
import json
from pathlib import Path
import shutil
import subprocess
import sys

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from layout import BIN_FLOOR_Z, BIN_RIM_Z, ITEMS, ROOT, bin_center

class MacContext:
    def __init__(self,software=False):
        c=ctypes
        self.gl=c.CDLL("/System/Library/Frameworks/OpenGL.framework/OpenGL")
        pf=c.c_void_p();n=c.c_int();self.ctx=c.c_void_p()
        # kCGLPFAAllowOfflineRenderers exposes the software renderer without a display server.
        # kCGLPFARendererID + kCGLRendererGenericFloatID explicitly select Apple's CPU rasterizer.
        attrs=(70,0x00020400,0) if software else (96,0)
        if self.gl.CGLChoosePixelFormat((c.c_int*len(attrs))(*attrs),c.byref(pf),c.byref(n)) or not pf.value:
            raise RuntimeError("Could not choose a macOS off-screen OpenGL format")
        ec=self.gl.CGLCreateContext(pf,None,c.byref(self.ctx));self.gl.CGLDestroyPixelFormat(pf)
        if ec or self.gl.CGLSetCurrentContext(self.ctx):raise RuntimeError("Could not open the CGL context")
        self.gl.glGetString.restype=c.c_char_p
        self.renderer_name=self.gl.glGetString(0x1F01).decode()
    def make_current(self):
        if self.gl.CGLSetCurrentContext(self.ctx):
            raise RuntimeError("Could not activate the off-screen camera context")
    def close(self):
        self.gl.CGLSetCurrentContext(None);self.gl.CGLDestroyContext(self.ctx)

class Camera:
    def __init__(self,model,width=960,height=608,*,software=False):
        self.m=model;self.d=mj.MjData(model);self.width=width;self.height=height
        if sys.platform=="darwin":
            self.gl=MacContext(software);self.scene=mj.MjvScene(model,maxgeom=2500)
            self.renderer_name=self.gl.renderer_name
            self.opts=mj.MjvOption();self.cam=mj.MjvCamera()
            self.ctx=mj.MjrContext(model,mj.mjtFontScale.mjFONTSCALE_100)
            mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN,self.ctx)
            self.rect=mj.MjrRect(0,0,width,height);self.buf=np.zeros((height,width,3),np.uint8)
            self.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION]=0
        else:
            self.renderer=mj.Renderer(model,height=height,width=width)
            if software:
                from OpenGL.GL import GL_RENDERER, glGetString
                self.renderer_name=(glGetString(GL_RENDERER) or b"").decode()
        if software and not any(name in self.renderer_name.lower() for name in ("software","llvmpipe","softpipe","swrast")):
            actual=self.renderer_name
            self.close()
            raise RuntimeError(f"CPU rendering requested; active renderer: {actual}")
    def shot(self,qpos,camera):
        self.d.qpos[:]=qpos;mj.mj_forward(self.m,self.d)
        if sys.platform!="darwin":
            self.renderer.update_scene(self.d,camera=camera)
            return Image.fromarray(self.renderer.render())
        self.gl.make_current()
        self.cam.type=mj.mjtCamera.mjCAMERA_FIXED;self.cam.fixedcamid=self.m.camera(camera).id
        mj.mjv_updateScene(self.m,self.d,self.opts,None,self.cam,mj.mjtCatBit.mjCAT_ALL,self.scene)
        mj.mjr_render(self.rect,self.scene,self.ctx);mj.mjr_readPixels(self.buf,None,self.rect,self.ctx)
        return Image.fromarray(self.buf[::-1].copy())

    def rgbd(self, qpos, camera):
        """Return aligned RGB and optical-axis Z in metres at the same simulator state."""
        rgb = np.asarray(self.shot(qpos, camera))
        if sys.platform != "darwin":
            self.renderer.enable_depth_rendering()
            try:
                return rgb, self.renderer.render().copy()
            finally:
                self.renderer.disable_depth_rendering()

        flags = self.scene.flags.copy()
        previous_map = self.ctx.readDepthMap
        raw = np.empty((self.height, self.width), dtype=np.float32)
        try:
            # macOS CGL supports the standard depth mapping: 0 is near and 1 is far.
            self.ctx.readDepthMap = mj.mjtDepthMap.mjDEPTH_ZERONEAR
            self.scene.flags[mj.mjtRndFlag.mjRND_SEGMENT] = True
            self.scene.flags[mj.mjtRndFlag.mjRND_IDCOLOR] = True
            mj.mjr_render(self.rect, self.scene, self.ctx)
            mj.mjr_readPixels(None, raw, self.rect, self.ctx)
        finally:
            self.scene.flags[:] = flags
            self.ctx.readDepthMap = previous_map
        near = float(self.m.stat.extent * self.m.vis.map.znear)
        far = float(self.m.stat.extent * self.m.vis.map.zfar)
        distance_from_far = 1.0 - raw[::-1].astype(np.float64)
        z = near * far / (near + distance_from_far * (far - near))
        return rgb, z.astype(np.float32)

    def close(self):
        if sys.platform=="darwin":
            self.gl.make_current()
            self.ctx.free()
            self.gl.close()
        else:self.renderer.close()

def font(sz,bold=False):
    candidates=["/System/Library/Fonts/STHeiti Medium.ttc","/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    for p in candidates:
        if Path(p).exists():return ImageFont.truetype(p,sz)
    return ImageFont.load_default(size=sz)

FONTS={s:font(s) for s in (15,17,19,21,24,28,31)}
PHRASE={"ready":"取料准备","approach":"移动至物体上方","descend":"对准抓取点","grip":"两指闭合","lift":"提起物体",
        "carry":"移向目标桶","place":"降低放置高度","release":"松爪落桶","return":"机械臂回位"}
DEST={"L1":"纸盒 / 纸包装","L2":"塑料瓶","L3":"废玻璃","R1":"塑料餐盒、袋及其他塑料","R2":"织物","R3":"金属罐"}
def text(d,p,label,size,color):
    d.text(p,label,font=FONTS[size],fill=color,stroke_width=0)

def annotate_bin(image,cam,key):
    if not key:return
    _,side,index,*_=ITEMS[key]
    x,y=bin_center(side,index)
    cid=cam.m.camera("overview").id
    eye=cam.d.cam_xpos[cid]; axes=cam.d.cam_xmat[cid].reshape(3,3)
    focal=.5*cam.height/np.tan(np.deg2rad(cam.m.cam_fovy[cid])*.5)
    def pixel(pt):
        a,b,c=axes.T@(np.asarray(pt)-eye)
        return (int(cam.width*.5-focal*a/c),int(cam.height*.5+focal*b/c))
    draw=ImageDraw.Draw(image)
    edge=[pixel((x+dx,y+dy,BIN_RIM_Z+.009)) for dx,dy in [(-.14,-.12),(.14,-.12),(.14,.12),(-.14,.12)]]
    accent="#88E6BA" if side=="L" else "#FFC975"
    draw.line(edge+[edge[0]], fill=accent,width=2)
    u,v=pixel((x,y,BIN_RIM_Z+.025))
    draw.rounded_rectangle((u-17,v-13,u+18,v+11),radius=4,fill="#193336",outline=accent)
    draw.text((u,v),f"{side}{index}",font=FONTS[17],fill=accent,anchor="mm")

def panel(image,t,stage,key,done,total,rate):
    page=Image.new("RGB",(1280,720),"#101F26")
    page.paste(image,(0,76));draw=ImageDraw.Draw(page)
    white="#EDF2EF";muted="#A4B2B2";green="#8BDABD";amber="#F2BD77"
    text(draw,(28,17),"双臂干垃圾分拣",31,white)
    text(draw,(287,26),"DUCO GCR5-910   /   CTEK CTAG2F120S",19,muted)
    text(draw,(995,24),"MuJoCo  ·  仿真回放",21,green)
    x=982
    text(draw,(x,98),"当前物料",17,muted)
    label=ITEMS[key][0] if key else ("分拣完成" if done==total else "中央抓取区")
    text(draw,(x,131),label,28,white)
    text(draw,(x,179),PHRASE[stage],19,green if key else muted)
    draw.line((x,227,1248,227),fill="#37474C")
    text(draw,(x,245),"目标桶位",17,muted)
    target=(ITEMS[key][1]+str(ITEMS[key][2])) if key else ""
    left_y=294
    for j,(dest,lbl) in enumerate(DEST.items()):
        y=left_y+j*47
        active=dest==target
        color=green if dest[0]=="L" else amber
        if active:draw.rounded_rectangle((x-6,y-5,1252,y+29),radius=5,fill="#243B40")
        text(draw,(x+4,y),dest,21,color)
        text(draw,(x+51,y+1),lbl,17,white if active else muted)
    draw.line((x,602,1248,602),fill="#37474C")
    text(draw,(x,620),f"已入桶   {done} / {total}",24,white)
    text(draw,(28,688),"场景尺寸为估计值   ·   六桶分流依据二期联调手册",17,muted)
    text(draw,(965,687),f"仿真 {t:05.1f} s     |     {rate:g} 倍速",17,muted)
    return page

def render(replay,out,ffmpeg,rate):
    arr=np.load(replay,allow_pickle=False);m=mj.MjModel.from_xml_path(str(ROOT/"workcell.xml"))
    m.vis.quality.shadowsize=640; m.vis.quality.offsamples=0
    reader=Camera(m);fps=18;timeline=arr['time']
    traces=json.loads((Path(replay).parent/'results.json').read_text());total=len(traces)
    times=np.arange(timeline[0],timeline[-1]+.001,rate/fps)
    indices=np.clip(np.searchsorted(timeline,times),0,len(timeline)-1).tolist()
    indices += [len(timeline)-1]*fps
    cmd=[ffmpeg,"-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1280x720","-r",str(fps),
         "-i","-","-an","-vcodec","libx264","-preset","veryfast","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(out)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for i in indices:
            frame=reader.shot(arr["qpos"][i],"overview")
            annotate_bin(frame,reader,str(arr["item"][i]))
            frame=panel(frame,timeline[i],str(arr["stage"][i]),str(arr["item"][i]),int(arr["completed"][i]),total,rate)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError("Video encoding failed")
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
        reader.close()

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--replay",type=Path,default=ROOT/"results/replay.npz")
    ap.add_argument("--output",type=Path,default=ROOT/"sorting.mp4");ap.add_argument("--ffmpeg",default=shutil.which("ffmpeg"))
    ap.add_argument("--rate",type=float,default=3.0);ap.add_argument("--still",choices=["overview","front","top"])
    args=ap.parse_args()
    if args.still:
        m=mj.MjModel.from_xml_path(str(ROOT/"workcell.xml"));cam=Camera(m,1100,700)
        try:cam.shot(m.qpos0,args.still).save(args.output)
        finally:cam.close()
        return
    if not args.ffmpeg:ap.error("Pass --ffmpeg or install ffmpeg to encode an MP4.")
    render(args.replay,args.output,args.ffmpeg,args.rate)

if __name__=="__main__":main()
