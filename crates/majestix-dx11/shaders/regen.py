"""Builds blit.hlsl into the DXBC files beside it, with the Windows SDK's fxc
(on PATH or in the newest SDK installed):
    python regen.py
"""

import glob
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUILDS = [
    ("blit.vs", "vs_5_0", "vs", []),
    ("linear.ps", "ps_5_0", "filtered", ["/DLINEAR"]),
    ("float.ps", "ps_5_0", "nearest", ["/DTYPE=float4"]),
    ("uint.ps", "ps_5_0", "nearest", ["/DTYPE=uint4"]),
    ("sint.ps", "ps_5_0", "nearest", ["/DTYPE=int4"]),
]


def fxc():
    found = shutil.which("fxc")
    if found:
        return found
    kits = os.path.join(os.environ.get("ProgramFiles(x86)", ""), "Windows Kits", "10", "bin")
    installed = sorted(glob.glob(os.path.join(kits, "10.*", "x64", "fxc.exe")))
    return installed[-1] if installed else sys.exit("fxc not found: install the Windows SDK")


def main():
    for name, profile, entry, defines in BUILDS:
        out = os.path.join(HERE, name + ".dxbc")
        subprocess.run([fxc(), "/nologo", "/T", profile, "/E", entry, "/O3", "/Qstrip_debug",
                        "/Qstrip_reflect", "/Qstrip_priv", *defines,
                        os.path.join(HERE, "blit.hlsl"), "/Fo", out],
                       check=True, stdout=subprocess.DEVNULL)
        print(os.path.relpath(out, HERE), os.path.getsize(out), "bytes")


if __name__ == "__main__":
    main()
