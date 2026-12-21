"""Set up SAM-6D's pose model (PEM) for pose/estimate.py: clone SAM-6D at a fixed commit, build its pointnet2 CUDA ops
for the installed torch and fetch the PEM weights.

    python pose/setup.py --dir ext                     # -> ext/SAM-6D (pose/estimate.py --sam6d)

The pointnet2 ops were written for torch 1.x: the build patches them to the current tensor API and an absolute
include dir, and compiles with the nvcc matching torch's CUDA major version (--arch 7.5 = T4). PEM weights: a
sam-6d-pem-base.pth found under --inputs if given, else Google Drive (the link of SAM-6D's download script).
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

SAM6D_REPO = "https://github.com/JiehongLin/SAM-6D.git"
SAM6D_COMMIT = "1c2543b3b6faa1f1d81b3c7291f8b371d71e50c2"
PEM_GDRIVE_ID = "1joW9IvwsaRJYxoUmGo68dBVg-HcFNyI7"
DEPS = ["gorilla-core==0.2.7.8", "timm==1.0.30", "einops", "trimesh", "pycocotools", "imageio", "gdown", "pypng",
        "pytz", "ninja"]


def sh(*args, cwd=None):
    print("$", " ".join(map(str, args)), flush=True)
    subprocess.run([str(a) for a in args], check=True, cwd=cwd)


def nvcc_version(nvcc):
    out = subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout
    return out.split("release ")[-1].split(",")[0] if "release " in out else "?"


def patch_pointnet2(pn2):
    """torch 1.x ops -> current tensor API; relative include dir -> absolute (ninja runs from the build folder)."""
    for f in (pn2 / "_ext_src").rglob("*"):
        if f.suffix in (".cpp", ".cu", ".h"):
            t = f.read_text()
            f.write_text(t.replace(".data<", ".data_ptr<").replace(".type().is_cuda()", ".is_cuda()"))
    setup_py = pn2 / "setup.py"
    t = setup_py.read_text()
    rel = 'include_dirs = [os.path.join(_ext_src_root, "include")]'
    assert rel in t or "os.path.abspath(__file__)), _ext_src_root" in t, "pointnet2/setup.py changed: check it"
    setup_py.write_text(t.replace(rel, 'include_dirs = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '
                                       '_ext_src_root, "include")]'))


def build_pointnet2(pn2, arch, log):
    import torch
    nvccs = sorted(set(glob.glob("/usr/local/cuda*/bin/nvcc") + ([shutil.which("nvcc")] if shutil.which("nvcc")
                                                                  else [])))
    print("torch", torch.__version__, "| torch CUDA", torch.version.cuda, "| python", sys.version.split()[0])
    print("nvcc found:", {n: nvcc_version(n) for n in nvccs}, "| CUDA_HOME", os.environ.get("CUDA_HOME"),
          "| ninja", shutil.which("ninja"))
    env = dict(os.environ, TORCH_CUDA_ARCH_LIST=arch)
    if not env.get("CUDA_HOME") or nvcc_version(Path(env["CUDA_HOME"]) / "bin" / "nvcc").split(".")[0] != \
            str(torch.version.cuda).split(".")[0]:
        match = [n for n in nvccs if nvcc_version(n).split(".")[0] == str(torch.version.cuda).split(".")[0]]
        assert match, "no nvcc with torch's CUDA major version: the pointnet2 ops cannot be compiled"
        env["CUDA_HOME"] = str(Path(os.path.realpath(match[-1])).parents[1])
        env["PATH"] = f"{Path(match[-1]).parent}{os.pathsep}{env['PATH']}"
    print("building with CUDA_HOME", env["CUDA_HOME"], "arch", arch, flush=True)
    patch_pointnet2(pn2)
    with open(log, "w") as lf:
        rc = subprocess.run([sys.executable, "-m", "pip", "install", "-v", "--no-build-isolation", "."], cwd=pn2,
                            env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc:
        lines = Path(log).read_text().splitlines()
        print("\n".join([l for l in lines if "error" in l.lower()][:30] + ["... last lines:"] + lines[-80:]))
        sys.exit(f"pointnet2 build failed, full log {log}")
    sh(sys.executable, "-c", "import torch, pointnet2._ext; print('pointnet2 ops ok')")


def fetch_weights(pem, inputs):
    ckpt = pem / "checkpoints"
    ckpt.mkdir(exist_ok=True)
    for name in ("sam-6d-pem-base.pth", "mae_pretrain_vit_base.pth"):
        att = glob.glob(f"{inputs}/**/{name}", recursive=True) if inputs else []
        if att and not (ckpt / name).exists():
            os.symlink(att[0], ckpt / name)
    if not (ckpt / "sam-6d-pem-base.pth").exists():
        sh("gdown", "--no-cookies", "-O", ckpt / "sam-6d-pem-base.pth", PEM_GDRIVE_ID)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="where SAM-6D goes")
    ap.add_argument("--inputs", help="folder searched for attached sam-6d-pem-base.pth / mae_pretrain_vit_base.pth")
    ap.add_argument("--commit", default=SAM6D_COMMIT)
    ap.add_argument("--arch", default="7.5", help="TORCH_CUDA_ARCH_LIST for the ops (7.5 = T4)")
    ap.add_argument("--no-deps", action="store_true", help="skip pip installing SAM-6D's python packages")
    args = ap.parse_args()
    root = Path(args.dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    sam6d = root / "SAM-6D"
    if not sam6d.exists():
        sh("git", "clone", "-q", SAM6D_REPO, sam6d)
        sh("git", "checkout", "-q", args.commit, cwd=sam6d)
    pem = sam6d / "SAM-6D" / "Pose_Estimation_Model"
    if not args.no_deps:
        sh(sys.executable, "-m", "pip", "install", "-q", *DEPS)
    build_pointnet2(pem / "model" / "pointnet2", args.arch, root / "pointnet2_build.log")
    fetch_weights(pem, args.inputs)
    print(f"SAM-6D ready: {sam6d}")


if __name__ == "__main__":
    main()
