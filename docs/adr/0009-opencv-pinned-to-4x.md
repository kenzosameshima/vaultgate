# OpenCV is pinned to 4.x

`opencv-python-headless` is constrained to `<5`. OpenCV 5.0 moved the Haar
cascade classifier and its data files out of the main package, and the classic
baseline (Haar detection with LBPH) is part of what the project compares
against the modern one (YuNet with SFace). Moving to 5.x means either dropping
the classic baseline or adding the contrib package; until one of those is worth
it, automated upgrades to 5.x should be declined.
