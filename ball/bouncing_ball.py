#!/usr/bin/env python3
"""Drop a ball onto a floor and let it bounce.

Run from this directory:

    .venv/bin/python ball/bouncing_ball.py

Close the window to stop. Drag to orbit the camera, scroll to zoom.
"""

import os
import time

# GLFW's Wayland backend leaves MuJoCo's OpenGL context in an error state.
# When XWayland is available, use it instead.
if os.environ.get("DISPLAY"):
    os.environ.pop("WAYLAND_DISPLAY", None)

import mujoco
import mujoco.viewer

# solref is (time constant, damping ratio). A damping ratio below 1 is
# underdamped, so the contact spring rings and the ball bounces. 1 is
# critically damped and the ball just sticks.
MODEL_XML = """
<mujoco model="bouncing_ball">
  <option timestep="0.002" gravity="0 0 -9.81"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35"/>
  </visual>

  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.25 0.32 0.38"
             rgb2="0.12 0.16 0.2" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.15"/>
  </asset>

  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="4 4 0.1" material="grid" solref="0.02 0.1"/>
    <body name="ball" pos="0 0 1.5">
      <freejoint/>
      <geom name="ball" type="sphere" size="0.1" mass="0.2"
            rgba="0.85 0.2 0.15 1" solref="0.02 0.1"/>
    </body>
  </worldbody>
</mujoco>
"""


def main() -> None:
    model = mujoco.MjModel.from_xml_string(MODEL_XML)
    data = mujoco.MjData(model)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 3.5
        viewer.cam.azimuth = 120
        viewer.cam.elevation = -20
        viewer.cam.lookat[:] = [0.0, 0.0, 0.4]

        while viewer.is_running():
            step_start = time.perf_counter()
            mujoco.mj_step(model, data)
            viewer.sync()

            remaining = model.opt.timestep - (time.perf_counter() - step_start)
            if remaining > 0:
                time.sleep(remaining)


if __name__ == "__main__":
    main()
