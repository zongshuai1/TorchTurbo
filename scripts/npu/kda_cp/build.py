"""Build the optional packed KDA CP libraries in a source checkout on Ascend A3."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sysconfig
import tempfile


HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parents[2] / "src/torchturbo/models/bailing_hybrid"
HEADERS = {
    "advance": "gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_h",
    "wave": "gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_dhu/op_kernel",
    "final": "kda/chunk_kda_bwd_finalize/op_kernel/arch22",
}


def prepare_headers(fla: Path, build: Path) -> None:
    """Check upstream headers and apply the CP deltas to temporary copies."""
    for line in (HERE / "headers.sha256").read_text().splitlines():
        digest, dest = line.split()
        lane, name = dest.split("/", 1)
        src = fla / HEADERS[lane] / name
        if hashlib.sha256(src.read_bytes()).hexdigest() != digest:
            raise ValueError(f"FLA header mismatch: {src}")
        target = build / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
    # The header hashes pin the inputs of this zero-context patch.
    subprocess.run(
        ["git", "apply", "--unidiff-zero", str(HERE / "headers.patch")],
        cwd=build,
        check=True,
    )


def compile_libraries(build: Path, fla: Path, catlass: Path) -> None:
    """Compile and link against the Python environment used for training."""
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    packages = Path(sysconfig.get_path("purelib"))
    torch = packages / "torch"
    npu = packages / "torch_npu"
    libs = []
    for name in ("advance", "wave", "edges", "final"):
        obj = build / f"{name}.o"
        lib = build / f"libkcp_{name}.so"
        opts = ["-O3", "--cce-auto-sync=off"] if name == "final" else ["-O2"]
        subprocess.run(
            [
                "bisheng",
                "-x",
                "asc",
                "--npu-arch=dav-2201",
                "-std=c++17",
                *opts,
                "-fPIC",
                "-Wno-macro-redefined",
                "-Wno-ignored-attributes",
                "-Wno-unused-value",
                f"-I{build / name}",
                f"-I{fla}/common",
                f"-I{catlass}/include",
                f"-I{cann}/include",
                f"-I{cann}/include/ascendc/include",
                "-c",
                str(HERE / f"{name}.asc"),
                "-o",
                str(obj),
            ],
            check=True,
        )
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-fPIC",
                "-shared",
                "-Wl,--no-as-needed",
                f"-I{npu}/include",
                f"-I{torch}/include",
                f"-I{torch}/include/torch/csrc/api/include",
                f"-I{cann}/include",
                "-I" + sysconfig.get_path("include"),
                "-o",
                str(lib),
                str(obj),
                str(HERE / f"{name}.cpp"),
                f"-L{cann}/lib64",
                f"-L{npu}/lib",
                f"-L{torch}/lib",
                "-ltorch_npu",
                "-ltorch_cpu",
                "-lc10",
                "-lascendc_runtime",
                "-lascendcl",
                "-lruntime",
                "-lprofapi",
                "-ldl",
            ],
            check=True,
        )
        libs.append(lib)
    for lib in libs:
        shutil.copy2(lib, OUTPUT / lib.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fla", type=Path, help="flash-linear-attention-npu source checkout")
    parser.add_argument("--catlass", type=Path, help="CATLASS checkout containing include/")
    parser.add_argument("--check", action="store_true", help="Check headers without CANN or an NPU")
    args = parser.parse_args()
    fla = args.fla.resolve() / "fla/ops/ascendc"
    catlass = (args.catlass or args.fla / "third_party/catlass").resolve()
    with tempfile.TemporaryDirectory() as tmp:
        build = Path(tmp)
        prepare_headers(fla, build)
        if args.check:
            print("KDA CP header hashes and patch verified")
            return
        compile_libraries(build, fla, catlass)


if __name__ == "__main__":
    main()
