#!/usr/bin/env python3
"""One-time online setup of the optional offline Argos English→German model.

The Argos library and model are installed into shared scratch by default. The UI
itself translates locally and does not call a remote translation API.
"""
from __future__ import annotations

import os

from ui.translation import argos_packages_dir

os.environ.setdefault("ARGOS_PACKAGES_DIR", str(argos_packages_dir()))
os.environ.setdefault("ARGOS_DEVICE_TYPE", "cpu")
os.environ.setdefault("ARGOS_CHUNK_TYPE", "MINISBD")

try:
    import argostranslate.package
    import argostranslate.translate
except ImportError as exc:
    raise SystemExit("Install the UI and translation dependencies first: pip install -r requirements-ui.txt") from exc

argostranslate.package.update_package_index()
matches = [p for p in argostranslate.package.get_available_packages()
           if p.from_code == "en" and p.to_code == "de"]
if not matches:
    raise SystemExit("No Argos Translate en→de package is available in the configured package index.")
package = max(matches, key=lambda p: tuple(int(part) for part in p.package_version.split(".")))
path = package.download()
argostranslate.package.install_from_path(path)
argostranslate.translate.get_translation_from_codes("en", "de")
print(f"Installed Argos en→de package {package.package_version} in {argos_packages_dir()}")
