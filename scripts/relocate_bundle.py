#!/usr/bin/env python3
"""
Make 法律文书脱敏.app 100% self-contained, relocatable, and compatible across macOS 14+ versions:
1. Bundles any /opt/homebrew dylibs required by Python.framework and rewrites LC_LOAD_DYLIB to @loader_path / @executable_path.
2. Replaces hardcoded absolute symlinks & pyvenv.cfg paths in Resources/venv with relative paths.
3. Normalizes Mach-O LC_BUILD_VERSION minos > 14.0 down to 14.0 so macOS 14/15/26+ dyld loads cleanly.
4. Re-signs modified Mach-O binaries and the outer .app bundle.
"""
from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path


def is_macho(path: Path) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    try:
        with path.open("rb") as f:
            magic = f.read(4)
        return magic in {
            b"\xcf\xfa\xed\xfe",
            b"\xfe\xed\xfa\xcf",
            b"\xca\xfe\xba\xbe",
            b"\xbe\xba\xfe\xca",
        }
    except OSError:
        return False


def otool_deps(path: Path) -> list[str]:
    out = subprocess.check_output(["otool", "-L", str(path)], text=True)
    id_out = subprocess.check_output(["otool", "-D", str(path)], text=True).splitlines()
    self_id = id_out[1].strip() if len(id_out) > 1 else ""
    self_paths = {self_id, str(path), str(path.resolve())}
    deps: list[str] = []
    for line in out.splitlines()[1:]:
        s = line.strip()
        if s:
            dep = s.split(" (", 1)[0]
            if dep not in self_paths:
                deps.append(dep)
    return deps


def get_minos(path: Path) -> float | None:
    try:
        out = subprocess.check_output(
            ["vtool", "-show-build", str(path)], text=True, stderr=subprocess.DEVNULL
        )
    except Exception:
        return None
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("minos "):
            try:
                return float(s.split()[1])
            except Exception:
                return None
    return None


def main() -> int:
    bundle = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else Path(__file__).resolve().parent.parent / "dist" / "法律文书脱敏.app"
    )
    contents = bundle / "Contents"
    res = contents / "Resources"
    py_ver = res / "python-framework/Python.framework/Versions/3.12"
    py_lib = py_ver / "lib"

    if not py_ver.is_dir():
        print(f"ERROR: Python.framework not found at {py_ver}", file=sys.stderr)
        return 1

    print("== [1/5] Bundling external Homebrew dylibs into Python.framework ==")
    homebrew_dylibs = {
        "libmpdec.4.dylib": "/opt/homebrew/opt/mpdecimal/lib/libmpdec.4.dylib",
        "libcrypto.3.dylib": "/opt/homebrew/opt/openssl@3/lib/libcrypto.3.dylib",
        "libssl.3.dylib": "/opt/homebrew/opt/openssl@3/lib/libssl.3.dylib",
        "liblzma.5.dylib": "/opt/homebrew/opt/xz/lib/liblzma.5.dylib",
        "libsqlite3.dylib": "/opt/homebrew/opt/sqlite/lib/libsqlite3.dylib",
    }
    for name, src_str in homebrew_dylibs.items():
        dst = py_lib / name
        src = Path(src_str)
        if not dst.exists() and src.is_file():
            shutil.copy2(src, dst)
        if dst.is_file():
            os.chmod(dst, 0o755)
            subprocess.check_call(["install_name_tool", "-id", f"@loader_path/{name}", str(dst)])

    libssl = py_lib / "libssl.3.dylib"
    if libssl.is_file():
        for dep in otool_deps(libssl):
            if "libcrypto.3.dylib" in dep and dep != "@loader_path/libcrypto.3.dylib":
                subprocess.check_call(
                    ["install_name_tool", "-change", dep, "@loader_path/libcrypto.3.dylib", str(libssl)]
                )

    py_dylib = py_ver / "Python"
    os.chmod(py_dylib, 0o755)
    subprocess.check_call(["install_name_tool", "-id", "@rpath/Python", str(py_dylib)])

    for exe_rel, rel_to_py in [
        ("bin/python3.12", "@executable_path/../Python"),
        ("Resources/Python.app/Contents/MacOS/Python", "@executable_path/../../../../Python"),
    ]:
        exe = py_ver / exe_rel
        if exe.is_file() and not exe.is_symlink():
            os.chmod(exe, 0o755)
            for dep in otool_deps(exe):
                if dep.endswith("/Python"):
                    subprocess.check_call(["install_name_tool", "-change", dep, rel_to_py, str(exe)])

    dynload_dir = py_lib / "python3.12/lib-dynload"
    for so_file in dynload_dir.glob("*.so"):
        os.chmod(so_file, 0o755)
        for dep in otool_deps(so_file):
            if dep.startswith("/opt/homebrew") or dep.startswith("/usr/local"):
                base = os.path.basename(dep)
                if (py_lib / base).is_file():
                    subprocess.check_call(
                        ["install_name_tool", "-change", dep, f"@loader_path/../../{base}", str(so_file)]
                    )

    print("== [2/5] Fixing venv symlinks and pyvenv.cfg to pure relative paths ==")
    venv_dir = res / "venv"
    venv_bin = venv_dir / "bin"
    rel_py = "../../python-framework/Python.framework/Versions/3.12/bin/python3.12"
    for link_name, target in [
        ("python3.12", rel_py),
        ("python3", "python3.12"),
        ("python", "python3.12"),
    ]:
        lp = venv_bin / link_name
        if lp.exists() or lp.is_symlink():
            lp.unlink()
        lp.symlink_to(target)

    cfg_path = venv_dir / "pyvenv.cfg"
    cfg_path.write_text(
        "home = ../python-framework/Python.framework/Versions/3.12/bin\n"
        "include-system-site-packages = false\n"
        "version = 3.12.16\n",
        encoding="utf-8",
    )

    for script_file in venv_bin.iterdir():
        if script_file.is_symlink() or not script_file.is_file() or is_macho(script_file):
            continue
        try:
            txt = script_file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if txt.startswith("#!") and "python" in txt.splitlines()[0]:
            lines = txt.splitlines(keepends=True)
            lines[0] = "#!/usr/bin/env python3\n"
            script_file.write_text("".join(lines), encoding="utf-8")

    print("== [3/5] Normalizing Mach-O minos to 14.0 for cross-macOS compatibility ==")
    lowered_count = 0
    all_machos: list[Path] = []
    for p in contents.rglob("*"):
        if is_macho(p):
            all_machos.append(p)
            minos = get_minos(p)
            if minos is not None and minos > 14.0:
                os.chmod(p, 0o755)
                subprocess.check_call(
                    [
                        "vtool",
                        "-set-build-version",
                        "macos",
                        "14.0",
                        "15.0",
                        "-replace",
                        "-output",
                        str(p),
                        str(p),
                    ]
                )
                lowered_count += 1
    print(f"  Normalized minos on {lowered_count} Mach-O binaries (total {len(all_machos)}).")

    print("== [4/5] Updating Info.plist LSMinimumSystemVersion ==")
    plist_path = contents / "Info.plist"
    if plist_path.is_file():
        with plist_path.open("rb") as f:
            pl = plistlib.load(f)
        pl["CFBundleDisplayName"] = "法律文件本地脱敏"
        pl["LSMinimumSystemVersion"] = "14.0"
        with plist_path.open("wb") as f:
            plistlib.dump(pl, f)

    print("== [5/5] Ad-hoc signing all Mach-O binaries and app bundle ==")
    # Sign inner dylibs/so/executables first, then outer .app
    for p in sorted(all_machos, key=lambda x: len(str(x)), reverse=True):
        if p.resolve() == (contents / "MacOS/Launcher").resolve():
            continue
        subprocess.run(["codesign", "--force", "--sign", "-", str(p)], check=True, capture_output=True)
    subprocess.run(["codesign", "--force", "--sign", "-", str(contents / "MacOS/Launcher")], check=True, capture_output=True)
    subprocess.run(["codesign", "--force", "--sign", "-", str(bundle)], check=True, capture_output=True)

    # Final verification: check zero external /opt/homebrew or /Users/ references
    bad_deps = []
    for p in all_machos:
        for dep in otool_deps(p):
            if dep.startswith("/opt/homebrew") or dep.startswith("/usr/local") or dep.startswith("/Users/"):
                bad_deps.append((str(p.relative_to(bundle)), dep))
    if bad_deps:
        print("ERROR: External dependencies remain:", bad_deps, file=sys.stderr)
        return 1

    print("SUCCESS: Bundle is 100% self-contained, relocatable, and signed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
