"""Bind the frozen recorder's 5 kHz foot and 500 Hz cell buffers in one native process."""
import runpy


def install(source):
    from s1_go2_joint_material import JointMaterial

    buffered=runpy.run_path(source)['JointMaterial']
    JointMaterial.__init__=buffered.__init__
    JointMaterial.before_physics=buffered.before_physics
    JointMaterial.after_physics=buffered.after_physics
    JointMaterial.flush=buffered.flush
