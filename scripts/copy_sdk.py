"""Install the i.MX95 runtimes or export the pip libraries."""

import argparse
import importlib.util
import platform
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIB_DIR = Path("linux/arm64-v8a")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--install-npu", action="store_true")
    mode.add_argument("--export-pip", action="store_true")
    parser.add_argument(
        "--package-dir", type=Path, help="ailia package directory (not site-packages)"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "sdk/from-pip")
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() not in ("aarch64", "arm64"):
        parser.error("This library is for Linux ARM64 (i.MX95), not this host.")
    package = args.package_dir
    if package is None:
        spec = importlib.util.find_spec("ailia")
        if spec is None or spec.origin is None:
            parser.error("Install ailia with pip first, or specify --package-dir.")
        package = Path(spec.origin).parent
    llm = package.parent / "ailia_llm"
    libraries = [
        (package, "libailia.so"),
        (llm, "libailia_llm.so"),
        (package.parent / "ailia_voice", "libailia_voice.so"),
        (package.parent / "ailia_speech", "libailia_speech.so"),
    ]
    if args.install_npu:
        libraries.append((llm, "libailia_llm_neutron.so"))

    copies = []
    for directory, name in libraries:
        if not (directory / "__init__.py").is_file():
            parser.error(
                f"Missing Python package: {directory}. Install the pip packages in README.md first."
            )
        installed = directory / LIB_DIR / name
        if args.install_npu:
            source, destination = ROOT / "sdk" / LIB_DIR / name, installed
        else:
            source, destination = installed, args.output / LIB_DIR / name
        if not source.is_file():
            parser.error(f"Library not found: {source}")
        if source.resolve() == destination.resolve():
            parser.error("Source and destination must differ.")
        copies.append((source, destination))

    for source, destination in copies:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        print(f"Copied {source} -> {destination}")


if __name__ == "__main__":
    main()
