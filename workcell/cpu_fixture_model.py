"""Physical fixture used when a can arrives on a moving tray."""
import xml.etree.ElementTree as ET

import mujoco as mj

from layout import ROOT, TABLE_Z


TRAY_START = (.14, -.055)
TRAY_TRAVEL_M = .23
TRAY_SPEED_M_S = .04
TRAY_TOP_M = .0035


def load_workcell(variant):
    if variant != "moving_tray":
        return mj.MjModel.from_xml_path(str(ROOT/"workcell.xml"))
    xml = ET.parse(ROOT/"workcell.xml").getroot()
    xml.find("compiler").set("meshdir", str(ROOT/"assets"))
    tray = ET.SubElement(xml.find("worldbody"), "body", name="feed_tray",
                         pos=f"{TRAY_START[0]} {TRAY_START[1]} {TABLE_Z+.002}")
    ET.SubElement(tray, "joint", name="feed_slide", type="slide", axis="0 -1 0",
                  range=f"0 {TRAY_TRAVEL_M}", damping=".1")
    ET.SubElement(tray, "geom", name="feed_surface", type="box", size=".067 .074 .0015",
                  mass="1.3", rgba=".29 .32 .31 1", contype="1", conaffinity="15", friction=".9 .02 .001")
    ET.SubElement(xml.find("actuator"), "velocity", name="feed_speed", joint="feed_slide",
                  kv="40", ctrlrange=f"0 {TRAY_SPEED_M_S}")
    for key in xml.findall("./keyframe/key"):
        for field in ("qpos", "qvel", "ctrl"):
            if field in key.attrib:
                key.set(field, key.get(field)+" 0")
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
