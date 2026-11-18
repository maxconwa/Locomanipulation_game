"""Paths of the files the package ships, importable without mjlab or torch."""

from pathlib import Path

# The H1-2 with the Magpie grippers as rigid wrist masses (robot/xmls/README.md).
H12_XML: Path = Path(__file__).parent / "robot" / "xmls" / "h1_2_magpie.xml"
