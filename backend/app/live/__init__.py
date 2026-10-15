"""Optional online mode: latest Sentinel scenes for a drawn box, read straight from cloud-optimised GeoTIFFs.

Nothing here is imported by the offline pipeline; every failure becomes a ``LiveError`` with a message
that explains what the user can do (go online, widen the dates, shrink the box).
"""
