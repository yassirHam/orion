"""ORION multimodal fusion (Month 2): RGB + 3D geometry, and vision + language.

adam3d      3D-ADAM loader: registered RGB / organised point map / mask, instance-aware
            leak-free splits, train-only ROI crop
geometry    point map -> surface-normal image (a 2D "geometry" modality)
strategies  score normalisation on a normal calibration split, late fusion
            (mean / max / confidence-weighted), early (feature-level) fusion
stats       paired bootstrap confidence intervals for "fusion - best single modality"
"""
