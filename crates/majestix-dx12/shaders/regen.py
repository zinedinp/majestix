"""Builds blit.hlsl into the DXIL files beside it, with the Vulkan SDK's dxc
(on PATH or under VULKAN_SDK):
    python regen.py
"""

import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUILDS = [
    ("blit.vs", "vs_6_0", "vs", []),
    ("linear.ps", "ps_6_0", "filtered", ["-DLINEAR"]),
    ("float.ps", "ps_6_0", "nearest", ["-DTYPE=float4"]),
    ("uint.ps", "ps_6_0", "nearest", ["-DTYPE=uint4"]),
    ("sint.ps", "ps_6_0", "nearest", ["-DTYPE=int4"]),
]


def dxc():
    sdk = os.environ.get("VULKAN_SDK")
    if sdk:
        path = os.path.join(sdk, "Bin", "dxc.exe")
        if os.path.exists(path):
            return path
    return shutil.which("dxc") or sys.exit("dxc not found: set VULKAN_SDK")


def main():
    for name, profile, entry, defines in BUILDS:
        out = os.path.join(HERE, name + ".dxil")
        subprocess.run([dxc(), "-T", profile, "-E", entry, "-O3", "-Qstrip_debug",
                        "-Qstrip_reflect", *defines, os.path.join(HERE, "blit.hlsl"),
                        "-Fo", out], check=True)
        print(os.path.relpath(out, HERE), os.path.getsize(out), "bytes")


if __name__ == "__main__":
    main()
