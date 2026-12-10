"""Render recorded physics at one second of video per second of simulation."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from cpu_fixture_model import TRAY_START, TRAY_TRAVEL_M, load_workcell
from layout import BIN_RIM_Z, ITEMS, TABLE_Z, bin_center
from render import Camera, annotate_bin, font
from rgbd_probe import CAMERA, WIDTH, HEIGHT, DEPTH_PALETTE, DEPTH_STOPS_M, METRES_PER_UNIT, encode_depth


TITLES = {"moving_tray":"移动托盘上的金属罐", "jaw_clearance":"三件并排的窄间隙抓取",
          "lying_pair":"横放的塑料瓶与金属罐", "tight_gap":"相隔 5 毫米的纸盒与玻璃罐",
          "stacked":"纸盒上叠放织物", "rolling_can":"滚动的横罐",
          "mixed_eight":"八件垃圾连续分拣", "demo":"纸盒与金属罐分拣", "random":"随机摆位分拣"}
STAGES = {"ready":"等待相机", "observe":"重新拍摄桌面", "home":"机械臂返回起始位",
          "open_before_pick":"张开夹爪", "transfer_above_pick":"移向抓取点上方",
          "orient_above_pick":"调整夹爪方向", "pregrasp":"接近目标", "grasp":"下降到抓取点",
          "close_on_target":"双指闭合", "lift":"抬起夹爪", "place":"移向分类桶",
          "release":"松开夹爪", "confirm_release":"检查夹爪开度", "return_home":"机械臂回位",
          "return_empty":"夹空后直接回位", "finished":"本轮结束"}
STAGES.update(settle_wrist="等待腕部稳定", verify_settled="确认物体在桶内稳定")
PICK_STAGES = {"transfer_above_pick", "orient_above_pick", "pregrasp", "grasp", "close_on_target", "lift"}
FONTS = {n:font(n) for n in (15,17,19,21,25,27)}
FPS = 15


def one_x_frames(times, *, cover_end=False):
    duration = times[-1]-times[0]
    count = int(np.ceil(duration*FPS-1e-8)) if cover_end else round(duration*FPS)
    pts = times[0]+np.arange(max(1,count))/FPS
    return np.searchsorted((times[:-1]+times[1:])*.5, pts)


def observation_indices(times, items, stages, rows):
    if all("capture_sim_s" in row for row in rows):
        return np.searchsorted([row["capture_sim_s"] for row in rows], times, side="right")-1
    # Older trajectories recorded the action boundary but omitted capture timestamps.
    source = -1
    indices = []
    for i, key in enumerate(items):
        if key and (i == 0 or not items[i-1]):
            source = min(source+1, len(rows)-1)
        elif stages[i]=="finished":
            source = len(rows)-1
        indices.append(source)
    return indices


def information_panel(directory, row, origin_time=0.):
    panel = Image.new("RGB",(324,448),"#183537")
    draw = ImageDraw.Draw(panel)
    draw.text((14,12),"最近一次视觉识别",font=FONTS[21],fill="#f1f7f1")
    if row is None:
        draw.text((14,53),"等待本轮第一帧",font=FONTS[17],fill="#bfdbce")
        return panel
    stamp = f"  ·  拍摄于 {row['capture_sim_s']-origin_time:.2f} 秒" if "capture_sim_s" in row else ""
    draw.text((14,47),"MobileSAM 分割"+stamp,font=FONTS[15],fill="#bfdbce")
    with Image.open(directory/"observations"/(row["observation_id"]+".png")) as im:
        shot = im.convert("RGB").crop((65,52,564,437)).resize((312,240),Image.Resampling.LANCZOS)
    panel.paste(shot,(6,75))
    labels = [ITEMS[k][0] for k in row["detected"]]
    lines = [""]
    for label in labels:
        joined = "、".join(filter(None,[lines[-1],label]))
        if draw.textlength(joined,font=FONTS[17]) > 297:
            lines.append(label)
        else:
            lines[-1] = joined
    if not labels:
        lines = ["本帧没有候选抓姿"]
    for i, line in enumerate(lines):
        draw.text((14,326+i*23),line,font=FONTS[17],fill="#f4fbf4")
    masks = row.get("mask_instances")
    detail = (f"分割轮廓 {len(masks)} 个   ·   " if masks is not None else "")+f"候选抓姿 {row['candidate_count']} 个"
    draw.text((14,386),detail,font=FONTS[15],fill="#bfdbce")
    draw.text((14,415),f"CPU 感知耗时  {row['timings']['perception_s']:.2f} 秒",font=FONTS[15],fill="#bfdbce")
    return panel


def point_camera(model, target, offset, fovy):
    camera = model.camera("front")
    z = np.asarray(offset)/np.linalg.norm(offset)
    x = np.cross([0.,0.,1.], z)
    x /= np.linalg.norm(x)
    axes = np.column_stack((x, np.cross(z,x), z))
    mj.mju_mat2Quat(camera.quat, axes.ravel())
    camera.pos[:] = np.asarray(target)+offset
    camera.fovy[0] = fovy


def grasp_position(camera, action):
    sensor = camera.d.cam("workcell_rgbd")
    optical = np.asarray(action["camera_grasp"]["T_camera_grasp"])[:3,3]
    return sensor.xpos+sensor.xmat.reshape(3,3) @ (optical * [1.,-1.,-1.])


def select_view(camera, trial, action, stage):
    if stage in {"place","release","confirm_release","return_home","return_empty"}:
        return "overview"
    if trial["scene"]=="moving_tray":
        target = [TRAY_START[0],TRAY_START[1]-TRAY_TRAVEL_M*.5,TABLE_Z+.09]
        point_camera(camera.m,target,np.array([.47,-.11,.25]),45)
    elif action and stage in PICK_STAGES:
        target = grasp_position(camera,action)
        target[2] = TABLE_Z+.085
        point_camera(camera.m,target,np.array([.16,-.43,.28]),45)
    else:
        point_camera(camera.m,[0.,-.12,TABLE_Z+.04],np.array([.08,-.73,.62]),42)
    return "front"


def front_pixel(camera, point):
    view = camera.d.cam("front")
    x,y,z = view.xmat.reshape(3,3).T @ (point-view.xpos)
    if z >= 0:
        return None
    focal = .5*camera.height/np.tan(np.deg2rad(camera.m.camera("front").fovy[0])*.5)
    return round(camera.width/2-focal*x/z), round(camera.height/2+focal*y/z)


def mark_point(frame, camera, point, label):
    where = front_pixel(camera,point)
    if where is None:
        return
    u,v = where
    draw = ImageDraw.Draw(frame)
    draw.ellipse((u-7,v-7,u+7,v+7),outline="#ffcf6b",width=2)
    draw.text((u+10,v-18),label,font=FONTS[15],fill="#fff2c1",stroke_width=2,stroke_fill="#3c4342")


def displaced_neighbour(action,t):
    if not action:
        return None
    for key,destination in action["actual_arrivals"].items():
        if key==action["prediction"] or destination==f"{ITEMS[key][1]}{ITEMS[key][2]}":
            continue
        for event in action["physics"].get("first_contacts",[]):
            if key+"_solid" in event["pair"] and .65 <= t-event["first_sim_s"] <= 5.65:
                return key,destination
    return None


def wrong_arrival(arrivals):
    for key,actual in arrivals.items():
        expected = f"{ITEMS[key][1]}{ITEMS[key][2]}"
        if actual != expected:
            return f"{ITEMS[key][0]}误入 {actual}，应进 {expected}"
    return ""


def physical_status(action, stage, t):
    if stage=="return_empty":
        return "夹爪已闭到底，空手回位复拍", "#a93f24"
    key = action["prediction"]
    marks = action["physics"].get("checkpoints",{})
    closed = marks.get("after_close_on_target")
    lifted = marks.get("after_lift")
    released = marks.get("after_release")
    if released and t >= released["sim_s"]:
        return "夹爪已在桶位打开", "#436761"
    touched = []
    for event in action["physics"].get("first_contacts",[]):
        if event["first_sim_s"] > t:
            continue
        for geom in event["pair"]:
            item = geom.removesuffix("_solid")
            if item in ITEMS and item!=key and item not in touched:
                touched.append(item)
    if touched:
        return "指垫碰到相邻物体："+"、".join(ITEMS[item][0] for item in touched), "#a93f24"
    if closed and t >= closed["sim_s"] and key not in closed["both_pads"]:
        return "闭合时双指没有夹住目标", "#a93f24"
    if lifted and t >= lifted["sim_s"]:
        if key not in lifted["both_pads"]:
            return "抬起后目标未在两指间", "#a93f24"
        return "抬起后双指仍夹住目标", "#22694f"
    if closed and t >= closed["sim_s"]:
        return "双指已接触目标", "#22694f"
    return STAGES.get(stage,stage), "#436761"


def encoder_command(path, width, height):
    return [imageio_ffmpeg.get_ffmpeg_exe(),"-nostdin","-hide_banner","-loglevel","error","-y",
            "-f","rawvideo","-pix_fmt","rgb24","-s",f"{width}x{height}","-r",str(FPS),"-i","-",
            "-an","-c:v","libx264","-threads","2","-preset","veryfast","-crf","20",
            "-pix_fmt","yuv420p","-movflags","+faststart",str(path)]


def parallel_canvas():
    page = Image.new("RGB",(1280,744),"#152c32")
    draw = ImageDraw.Draw(page)
    draw.text((16,10),"双臂并行抓取",font=FONTS[27],fill="#f0f5ef")
    draw.text((220,19),"MuJoCo 物理仿真",font=FONTS[19],fill="#bdcec7")
    draw.text((16,63),"工位全景",font=FONTS[21],fill="#e3eee6")
    draw.text((648,63),"工位相机 · RGB",font=FONTS[21],fill="#e3eee6")
    draw.text((1083,67),"640 × 480",font=FONTS[17],fill="#afc7bf")
    draw.line((638,582,638,726),fill="#385059")
    draw.text((881,591),"同帧深度 · 光轴距离",font=FONTS[21],fill="#ecf3ec")
    lo = round(DEPTH_STOPS_M[0]/METRES_PER_UNIT)
    ramp = Image.fromarray(DEPTH_PALETTE[None,lo:]).resize((210,12))
    page.paste(ramp,(882,637))
    draw.text((881,656),"0.35 m",font=FONTS[17],fill="#d2dfd6")
    draw.text((1037,656),"2.0 m",font=FONTS[17],fill="#d2dfd6")
    draw.text((881,695),"深灰表示无有效深度",font=FONTS[15],fill="#afc7bf")
    return page


def sensor_panel(camera, qpos):
    rgb,z_m = camera.rgbd(qpos,CAMERA)
    panel = Image.new("RGB",(324,448),"#183537")
    draw = ImageDraw.Draw(panel)
    draw.text((10,8),"当前工位相机 · RGB",font=FONTS[21],fill="#f1f7f1")
    panel.paste(Image.fromarray(rgb).resize((312,234)),(6,43))
    depth = Image.fromarray(DEPTH_PALETTE[encode_depth(z_m)])
    panel.paste(depth.resize((192,144),Image.Resampling.NEAREST),(6,292))
    draw.text((205,296),"同帧深度",font=FONTS[17],fill="#dbe8df")
    lo = round(DEPTH_STOPS_M[0]/METRES_PER_UNIT)
    panel.paste(Image.fromarray(DEPTH_PALETTE[None,lo:]).resize((108,9)),(205,341))
    draw.text((205,358),"0.35–2.0 m",font=FONTS[15],fill="#bfd1c8")
    return panel


def encode_parallel(trajectory, *, output=None, variant="standard"):
    """Render both arms, the workcell camera and its aligned depth from the same qpos."""
    trajectory = Path(trajectory)
    with np.load(trajectory,allow_pickle=False) as saved:
        q, times, stages, items, done = (saved[k] for k in ("qpos","time","stage","item","completed"))
    model = load_workcell(variant)
    if (times.ndim != 1 or not len(times) or not np.isfinite(times).all() or
            np.any(np.diff(times)<=0) or q.shape != (len(times),model.nq) or
            items.shape != (len(times),2) or stages.shape != items.shape or done.shape != times.shape):
        raise ValueError("Expected a timestamped two-arm replay from this workcell")
    total = len(set(items.flat)-{""})
    out = Path(output) if output is not None else trajectory.with_suffix(".mp4")
    if out.resolve()==trajectory.resolve():
        raise ValueError("Choose an MP4 output separate from the trajectory")
    out.parent.mkdir(parents=True,exist_ok=True)
    base = parallel_canvas()
    view_size = (624,468)
    model.vis.quality.offsamples = 0
    model.vis.quality.shadowsize = 256
    point_camera(model,[0.,-.075,1.01],np.array([.24,-2.03,1.21]),38.5)
    camera = Camera(model,WIDTH,HEIGHT,software=True)
    if hasattr(camera,"scene"):
        camera.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
    try:
        with tempfile.TemporaryDirectory(dir=out.parent) as staging:
            tmp = Path(staging)/"replay.mp4"
            with subprocess.Popen(encoder_command(tmp,*base.size),stdin=subprocess.PIPE) as proc:
                for i in one_x_frames(times,cover_end=True):
                    page = base.copy()
                    outside = camera.shot(q[i],"front")
                    rgb, z_m = camera.rgbd(q[i],CAMERA)
                    page.paste(outside.resize(view_size),(12,96))
                    page.paste(Image.fromarray(rgb).resize(view_size),(644,96))
                    depth = Image.fromarray(DEPTH_PALETTE[encode_depth(z_m)])
                    page.paste(depth.resize((208,156),Image.Resampling.NEAREST),(644,578))
                    draw = ImageDraw.Draw(page)
                    elapsed = times[i]-times[0]
                    draw.text((623,16),f"仿真 {elapsed:05.1f} 秒",font=FONTS[21],fill="#e8f3ef")
                    draw.text((850,16),"1× 原速",font=FONTS[21],fill="#bdcec7")
                    draw.text((1069,16),f"入桶  {int(done[i])} / {total}",font=FONTS[21],fill="#9be8c3")
                    for j,(side,tag,accent) in enumerate((("L","左臂","#9be8c3"),("R","右臂","#ffcf88"))):
                        key,stage = str(items[i,j]),str(stages[i,j])
                        y = 601+64*j
                        draw.text((20,y),tag,font=FONTS[21],fill=accent)
                        if key:
                            label,_,index,*_ = ITEMS[key]
                            draw.text((99,y),f"{label}  →  {side}{index}",font=FONTS[21],fill="#eaf1eb")
                            draw.text((338,y+3),STAGES.get(stage,stage),font=FONTS[19],fill="#bdcec7")
                        else:
                            draw.text((99,y),"待命",font=FONTS[21],fill="#bdcec7")
                    proc.stdin.write(page.tobytes())
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("Could not encode the two-arm replay")
            tmp.replace(out)
    finally:
        camera.close()
    return out


def encode(directory, name="demo", *, output=None):
    directory = Path(directory)
    if directory.is_file() and directory.suffix.lower()==".npz":
        return encode_parallel(directory,output=output)
    trial = next(t for t in json.loads((directory/"results.json").read_text())["trials"] if t["scene"]==name)
    with np.load(directory/"replays"/name/"replay.npz",allow_pickle=False) as saved:
        q,times,stages,items,done = (saved[k] for k in ("qpos","time","stage","item","completed"))
    if items.ndim==2:
        return encode_parallel(directory/"replays"/name/"replay.npz",output=output or directory/"replay.mp4",
                               variant=trial.get("fixture_model","standard"))
    rows, actions = trial["observations"], trial["actions"]
    indices = observation_indices(times,items,stages,rows)
    by_observation = {a["observation_id"]:(n,a) for n,a in enumerate(actions,1)}
    panels = [information_panel(directory,row,times[0]) for row in rows]+[information_panel(directory,None)]
    model = load_workcell(trial.get("fixture_model","standard"))
    model.vis.quality.offsamples = 0
    model.vis.quality.shadowsize = 256
    camera = Camera(model,720,448,software=True)
    if hasattr(camera,"scene"):
        camera.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
    mj.mj_forward(model,camera.d)
    out = Path(output) if output is not None else directory/"replay.mp4"
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp = out.with_name(out.stem+".pending.mp4")
    command = encoder_command(tmp,1424,610)
    expected = len(trial["referee_expected"])
    correct = len(trial.get("referee_correct_bins",trial["referee_final_bins"]))
    total_success = sum(a["verified_success"] for a in actions)
    sensor = None
    try:
        sensor = Camera(model,WIDTH,HEIGHT,software=True)
        if hasattr(sensor,"scene"):
            sensor.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
            for i in one_x_frames(times):
                t, stage, key, source = times[i], str(stages[i]), str(items[i]), indices[i]
                number,action = by_observation.get(rows[source]["observation_id"],(0,None)) if source>=0 else (0,None)
                if action and (not key or key!=action["prediction"]):
                    action = None
                view = select_view(camera,trial,action,stage)
                neighbour = displaced_neighbour(action,t)
                if neighbour:
                    # The replay uses recorded body states to show the contact outcome.
                    # The camera that actually supplied the planner is in the right panel.
                    drop = np.asarray(bin_center(neighbour[1][0],int(neighbour[1][1])))
                    center = (drop+grasp_position(camera,action)[:2])*.5
                    point_camera(model,[*center,TABLE_Z-.05],np.array([.05,-.96,.73]),41)
                    view = "front"
                frame = camera.shot(q[i],view)
                if view=="overview" and key and stage!="return_empty":
                    annotate_bin(frame,camera,key)
                if name=="moving_tray" and action and view=="front" and stage in PICK_STAGES:
                    mark_point(frame,camera,grasp_position(camera,action),"拍照抓点")
                if neighbour:
                    obj,destination = neighbour
                    xyz = camera.d.body(obj).xpos
                    inside = np.all(np.abs(xyz[:2]-drop)<[.14,.12]) and xyz[2]<BIN_RIM_Z
                    label = ITEMS[obj][0]+(f" · 进入 {destination}" if inside else "")
                    mark_point(frame,camera,xyz,label)
                page = Image.new("RGB",(1424,610),"#f0f3ee")
                draw = ImageDraw.Draw(page)
                draw.text((20,12),TITLES.get(name,"双臂垃圾分拣"),font=FONTS[27],fill="#173638")
                if trial.get("speed_profile","default") != "default":
                    draw.text((470,21),"高速运动轨迹",font=FONTS[17],fill="#315950")
                draw.text((761,19),f"仿真  {t-times[0]:05.1f} 秒     1× 原速",font=FONTS[19],fill="#315950")
                page.paste(frame,(16,64))
                page.paste(sensor_panel(sensor,q[i]),(748,64))
                page.paste(panels[source],(1084,64))
                task,detail,colour = "拍摄工作台",STAGES.get(stage,stage),"#436761"
                if action:
                    task = f"第 {number} 次抓取   {ITEMS[key][0]} → {action['destination']}"
                    if stage=="return_empty":
                        task = f"第 {number} 次抓取   空手回位"
                    detail,colour = physical_status(action,stage,t)
                if stage=="finished":
                    task = f"本轮结束   正确落桶 {correct} / {expected} 件"
                    left = trial.get("referee_left_on_table",[])
                    wrong = wrong_arrival(trial["referee_final_bins"])
                    if wrong:
                        detail,colour = wrong,"#a93f24"
                    elif left and trial["stop"]=="no_visual_candidates":
                        detail,colour = f"桌面剩 {len(left)} 件，本帧没有候选抓姿","#a93f24"
                    elif trial["stop"]=="no_collision_free_path":
                        detail,colour = "候选路径均未通过预检","#a93f24"
                    elif trial["stop"]=="action_limit":
                        detail,colour = "达到本轮尝试次数上限","#a93f24"
                    else:
                        detail = f"抓取尝试 {len(actions)} 次，通过 {total_success} 次"
                draw.text((20,526),task,font=FONTS[25],fill="#173638")
                draw.text((20,567),detail,font=FONTS[19],fill=colour)
                previous = [a for a in actions if not a["verified_success"] and a.get("end_sim_s",np.inf)<=t]
                draw.text((761,529),f"已通过验收的抓取   {int(done[i])} 次",font=FONTS[17],fill="#436761")
                if previous:
                    last = previous[-1]
                    miss = "no_stable_two_pad_contact" in last.get("failure_reasons",[])
                    detail = wrong_arrival(last["actual_arrivals"]) or ("双指未夹住目标" if miss else "未通过验收")
                    draw.text((761,565),"此前失败 · "+detail,font=FONTS[15],fill="#a93f24")
                proc.stdin.write(page.tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Could not encode replay")
        tmp.replace(out)
    finally:
        if sensor is not None:
            sensor.close()
        camera.close()
        tmp.unlink(missing_ok=True)
    return out


def join_trials(directory,names,output):
    """Join complete, independently reset trials without retiming or re-encoding."""
    directory,output = Path(directory).resolve(),Path(output).resolve()
    tmp = output.with_name(output.stem+".pending.mp4")
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        temp = Path(temp)
        playlist,chapters = [],[";FFMETADATA1"]
        start = 0
        for name in names:
            with np.load(directory/"replays"/name/"replay.npz",allow_pickle=False) as saved:
                count = len(one_x_frames(saved["time"]))
            playlist.extend([f"file '../replays/{name}/replay.mp4'",f"duration {count/FPS:.9f}"])
            chapters.extend(["[CHAPTER]",f"TIMEBASE=1/{FPS}",f"START={start}",f"END={start+count}",
                             "title="+TITLES.get(name,name)])
            start += count
        (temp/"clips.txt").write_text("\n".join(playlist)+"\n")
        (temp/"chapters.txt").write_text("\n".join(chapters)+"\n")
        try:
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-loglevel","error","-y",
                            "-f","concat","-safe","0","-i",str(temp/"clips.txt"),
                            "-f","ffmetadata","-i",str(temp/"chapters.txt"),"-map","0:v:0",
                            "-map_metadata","1","-map_chapters","1","-c:v","copy","-movflags","+faststart",
                            str(tmp)],check=True)
            tmp.replace(output)
        finally:
            tmp.unlink(missing_ok=True)
    return output


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory",type=Path,help="Run directory or a recorded two-arm .npz trajectory")
    parser.add_argument("--scene",default="demo")
    parser.add_argument("--out",type=Path)
    opts = parser.parse_args()
    print(encode(opts.run_directory, opts.scene, output=opts.out))
