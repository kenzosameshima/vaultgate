"""Reference face pipeline, one module per classic image-processing phase.

1. ``acquisition``: frames from a webcam, an image file or a directory.
2. ``preprocessing``: photometric normalization (gamma, denoising, CLAHE) and
   geometric normalization of the face region (landmark alignment).
3. ``segmentation``: face detection (Haar cascade or YuNet).
4. ``features``: embeddings (LBPH, Eigenfaces or SFace).
5. ``classification``: scores with an explicit direction, ranking (1:N) and
   verification (1:1). Interpretation, the access decision, belongs to the policy.
"""
