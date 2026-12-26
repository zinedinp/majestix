"""Regenerates the shaders the conformance cases load from `src/`: SPIR-V
with glslc (Vulkan 1.0) into `vulkan/`, and from it GLSL with SPIRV-Cross
into `opengl/`, the way a host feeds majestix-gl (push constants as the
`_push` uniform block, no `layout(binding)`; graphics stages as GLSL 330,
compute as 430) and DXIL and DXBC with majestix-hlsl's `dxil` example into
`directx12/` and `directx11/`.

Run from anywhere with the Vulkan SDK's tools on PATH or under VULKAN_SDK:
    python regen.py
"""

import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = ["quad.vert", "quad.frag", "sample.vert", "sample.frag",
           "instance.vert", "instance.frag",
           "handoff.vert", "handoff.frag", "fill.comp", "length.comp",
           "general.comp"]


def tool(name):
    found = shutil.which(name)
    if found:
        return found
    sdk = os.environ.get("VULKAN_SDK")
    if sdk:
        for sub in ("Bin", "bin"):
            for exe in (name, name + ".exe"):
                path = os.path.join(sdk, sub, exe)
                if os.path.exists(path):
                    return path
    sys.exit(f"{name} not found: put the Vulkan SDK on PATH or set VULKAN_SDK")


def main():
    glslc = tool("glslc")
    cross = tool("spirv-cross")
    for src in SOURCES:
        spv = os.path.join(HERE, "vulkan", src + ".spv")
        # Not optimized: SPIRV-Cross names blocks, samplers and varyings
        # from the names the optimizer would strip.
        subprocess.run([glslc, "--target-env=vulkan1.0",
                        os.path.join(HERE, "src", src), "-o", spv], check=True)
        version = "430" if src.endswith(".comp") else "330"
        out = os.path.join(HERE, "opengl", src + ".glsl")
        subprocess.run([cross, spv, "--version", version, "--no-es",
                        "--glsl-emit-push-constant-as-ubo",
                        "--no-420pack-extension", "--output", out], check=True)
        print(src, "->", os.path.relpath(spv, HERE), os.path.relpath(out, HERE))
    # Extra arguments go to cargo (`--profile ...`).
    subprocess.run(["cargo", "run", "-p", "majestix-hlsl", "--features", "cli",
                    *sys.argv[1:], "--example", "dxil", "--",
                    os.path.join(HERE, "vulkan"), os.path.join(HERE, "directx12"),
                    os.path.join(HERE, "directx11")],
                   check=True, cwd=HERE)


if __name__ == "__main__":
    main()
