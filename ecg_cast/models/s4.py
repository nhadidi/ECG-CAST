"""Unchanged released four-layer S4, with a local CUDA-header facade."""
from __future__ import annotations

import ctypes
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import sysconfig
from types import MethodType

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor"


def configure_cuda(cache_dir: Path | None = None) -> dict[str, str]:
    """Expose installed wheel headers/libraries to the original PyKeOps backend.

    Link the installed CUDA wheel headers and libraries into a local cache.
    PyKeOps builds its kernels for the active CUDA device.
    """
    site = Path(sysconfig.get_paths()["purelib"])
    if cache_dir is None:
        cache_dir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "ecg-cast"
    facade = cache_dir / "cuda"
    include, lib = facade / "include", facade / "lib"
    include.mkdir(parents=True, exist_ok=True)
    lib.mkdir(parents=True, exist_ok=True)

    def link(source: Path, destination: Path) -> None:
        if destination.is_symlink():
            if destination.resolve() == source.resolve():
                return
            destination.unlink()
        elif destination.exists():
            return
        destination.symlink_to(source)

    headers = {}
    for folder in [site / "nvidia/cuda_runtime/include",
                   site / "nvidia/cuda_nvrtc/include",
                   site / "nvidia/cuda_cccl/include",
                   site / "triton/backends/nvidia/include"]:
        if folder.is_dir():
            for source in folder.iterdir():
                headers.setdefault(source.name, source)
    for name, source in headers.items():
        # Refresh an earlier interpreter's facade, retaining the priority of
        # runtime headers over overlapping Triton fallback headers.
        link(source, include / name)
    for folder in [site / "nvidia/cuda_runtime/lib", site / "nvidia/cuda_nvrtc/lib"]:
        if folder.is_dir():
            for source in folder.glob("*.so*"):
                link(source, lib / source.name)
    for stem in ["libcudart", "libnvrtc"]:
        choices = sorted(lib.glob(stem + ".so.*"))
        if choices:
            link(choices[0].resolve(), lib / (stem + ".so"))
    driver_paths = [Path("/usr/lib/wsl/lib/libcuda.so.1"),
                    Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1")]
    driver = next((p for p in driver_paths if p.exists()), None)
    if driver:
        for name in ["libcuda.so", "libcuda.so.1"]:
            link(driver, lib / name)
    environment = {"CUDA_HOME": str(facade), "CUDA_PATH": str(facade),
                   "KEOPS_CACHE_FOLDER": str(cache_dir / "keops")}
    for name, directory in [("LD_LIBRARY_PATH", lib), ("LIBRARY_PATH", lib),
                            ("CPATH", include), ("CPLUS_INCLUDE_PATH", include)]:
        entries = [entry for entry in os.environ.get(name, "").split(":") if entry]
        environment[name] = ":".join([str(directory)] + [p for p in entries if p != str(directory)])
    os.environ.update(environment)
    # glibc snapshots LD_LIBRARY_PATH when Python starts. Explicit absolute
    # loads make an in-process configure_cuda() reliable as well as a shell
    # that exports the returned environment before starting its worker.
    for candidates in [[lib / "libcuda.so.1"], sorted(lib.glob("libnvrtc.so.*"))]:
        library = next((p for p in candidates if p.exists()), None)
        if library:
            ctypes.CDLL(str(library.resolve()), mode=ctypes.RTLD_GLOBAL)
    return environment


def source_provenance() -> dict:
    manifest = json.loads((VENDOR / "MODEL_PROVENANCE.json").read_text())
    for name, expected in manifest["files_sha256"].items():
        actual = hashlib.sha256((VENDOR / name).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Vendored model source changed: {name}")
    return manifest


def create_model(n_classes: int, *, cache_dir: Path | None = None,
                 window_samples: int = 625, setup_cuda: bool = True):
    """Create the original raw-weight model; the caller controls RNG and device."""
    if type(n_classes) is not int or n_classes < 1:
        raise ValueError("n_classes must be a positive integer")
    source_provenance()
    if setup_cuda:
        configure_cuda(cache_dir)
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    module = importlib.import_module("clinical_ts.models.s4_model")
    if not Path(module.__file__).resolve().is_relative_to(VENDOR.resolve()):
        raise RuntimeError("Another clinical_ts installation shadows the pinned model")
    return module.S4Model(d_input=12, d_output=n_classes, d_state=8, d_model=512,
                          n_layers=4, dropout=0.2, prenorm=False, l_max=window_samples,
                          transposed_input=True, bidirectional=True,
                          layer_norm=True, pooling=True)


def _linear_projection(self, x):
    matrix = x.transpose(-1, -2).contiguous()
    from torch.nn.functional import linear

    return linear(matrix, self.weight, self.bias.squeeze(-1)).transpose(-1, -2)


def use_linear_projection(model):
    for layer in model.s4_layers:
        projection = layer.output_linear[0]
        projection.forward = MethodType(_linear_projection, projection)
