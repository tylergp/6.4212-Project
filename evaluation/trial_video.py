"""Offscreen MP4 export from recorded Drake joint trajectories."""

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydrake.all import RigidTransform, RotationMatrix
from pydrake.geometry import (
    ClippingRange, ColorRenderCamera, MakeRenderEngineVtk,
    RenderCameraCore, RenderEngineVtkParams,
)
from pydrake.systems.sensors import CameraInfo


class TrialVideoRenderer:
    def __init__(self, env, width=800, height=600, fps=20):
        self.env = env
        self.fps = fps
        self.scene_graph = env.diagram.GetSubsystemByName("scene_graph")
        params = RenderEngineVtkParams()
        params.backend = "EGL"
        params.default_clear_color = np.array([0.91, 0.93, 0.96])
        self.scene_graph.AddRenderer("trial_video", MakeRenderEngineVtk(params))
        self.camera = ColorRenderCamera(RenderCameraCore(
            "trial_video", CameraInfo(width, height, np.deg2rad(42)),
            ClippingRange(0.005, 10), RigidTransform()), False)
        eye = env.socket_entrance + np.array([0.14, -0.19, 0.13])
        target = env.socket_entrance + np.array([0, 0, 0.025])
        z = target - eye
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        self.pose = RigidTransform(RotationMatrix(np.column_stack([x, y, z])), eye)
        self.font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)

    def write(self, path, fields, row):
        env = self.env
        times = np.r_[fields["timestamps"], row["end_time"]]
        positions = np.vstack([fields["joint_positions"], fields["next_joint_positions"][-1]])
        depths = np.r_[fields["depth"], row["final_depth"]]
        frame_times = np.arange(0, row["end_time"] + 1.0, 1 / self.fps)
        sg_context = self.scene_graph.GetMyContextFromRoot(env.context)
        initial_xy = 1000 * np.linalg.norm(row["reset"]["lateral_offset"])
        initial_tilt = np.rad2deg(np.linalg.norm(row["reset"]["rotation_offset"]))
        path.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(path, fps=self.fps, codec="libx264", quality=7,
                                pixelformat="yuv420p", macro_block_size=2,
                                output_params=["-movflags", "+faststart"],
                                ffmpeg_log_level="error") as writer:
            for t in frame_times:
                q = np.array([np.interp(t, times, positions[:, k]) for k in range(positions.shape[1])])
                env.plant.SetPositions(env.plant_context, env.iiwa, q)
                query = self.scene_graph.get_query_output_port().Eval(sg_context)
                pixels = query.RenderColorImage(self.camera, self.scene_graph.world_frame_id(), self.pose)
                image = Image.fromarray(pixels.data[:, :, :3].copy())
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, image.width, 68), fill=(22, 28, 38))
                draw.text((12, 6), f'{row["method"]} | trial {row["trial"] + 1:02d} | offset {initial_xy:.2f} mm | tilt {initial_tilt:.2f} deg', font=self.font)
                draw.text((12, 29), f't = {min(t, row["end_time"]):.2f} s | depth {1000*np.interp(t,times,depths):.2f} mm | insertion peak {row["peak_insertion_force"]:.2f} N', font=self.font)
                active = any(event["time_s"] <= t < event["time_s"] + 0.6 for event in row["recovery_events"])
                if active:
                    draw.text((12, 78), "UNLOAD / CONTACT-GUIDED RECOVERY", fill=(200, 45, 20), font=self.font)
                elif t < row["end_time"]:
                    phases = [event["phase"] for event in row.get("phase_events", []) if event["time_s"] <= t]
                    if phases:
                        draw.text((12, 78), "SLOW FINAL APPROACH", fill=(20, 80, 150), font=self.font)
                if t >= row["end_time"]:
                    draw.rectangle((0, 68, image.width, 106), fill=(22, 28, 38))
                    draw.text((12, 78), "SUCCESS" if row["success"] else row["reason"].upper(),
                              fill=(80, 220, 120) if row["success"] else (240, 100, 80), font=self.font)
                if t == 0:
                    image.save(path.with_suffix(".jpg"), quality=85)
                writer.append_data(np.asarray(image))
