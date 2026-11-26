"""Run every experiment in order; figures and JSON land in results/."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for name in ["exp1_clock", "exp2_capacity", "exp3_gear", "exp4_tools", "exp5_lanes", "exp6_heads", "exp7_gears"]:
    print(f"\n===== {name} =====", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, "experiments", name + ".py")], check=True)
