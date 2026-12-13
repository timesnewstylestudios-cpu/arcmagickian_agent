# -*- mode: python ; coding: utf-8 -*-
"""Windows GUI build. Torch and other AVX-heavy stacks are excluded."""

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

hidden = collect_submodules("arcmagickian")
datas = collect_data_files("arcmagickian")

block_cipher = None

# Paths are relative to this spec file, which lives in packaging/.
a = Analysis(
    ["windows_main.py"],
    pathex=["../src"],
    binaries=[],
    datas=datas,
    hiddenimports=hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["torch", "tensorflow", "jax", "onnxruntime"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="arcmagickian",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="arcmagickian",
)
