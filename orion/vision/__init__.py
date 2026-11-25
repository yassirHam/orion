"""ORION vision pipeline (Month 1): one-class anomaly detection + localisation.

Modules
-------
mvtec       real MVTec AD loader with pixel masks and normal-only validation split
backbones   frozen patch-feature extractors (WideResNet-50 CNN, DINOv2 ViT, CLIP ViT)
patchcore   PatchCore memory bank, greedy coreset, kNN scoring with re-weighting
anomaly_map patch scores -> smoothed pixel maps -> boxes (defect "detection")
metrics     image AUROC, pixel AUROC, AUPRO@30%, F1-max, operating-point metrics
viz         heat-map overlays for qualitative failure analysis
"""
