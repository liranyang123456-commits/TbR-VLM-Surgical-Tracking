# Chessboard-11 Out-of-Domain Tracking Benchmark

This directory releases the ground-truth axis-aligned bounding-box annotations, initialization frames, and evaluation frame indices for all 11 out-of-domain high-resolution calibration sequences (`chessboard_11_annotations.json`, 4,096 x 2,160 / 1,280 x 720 px) derived from mask tight bounds.

To evaluate raw image sequences locally, point environment variables `CHESS_IMG_DIR` and `CHESS_GT_DIR` to the extracted image and mask directories before running `scripts/run_v2.py` or `scripts/run_unified_v2_all.py`.
