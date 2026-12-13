# Model Checkpoints Archive (Direct Seed-42 Weights + SHA-256 Registry)

The nine Protocol O Seed-42 checkpoints under 100 MiB are hosted directly in `checkpoints/protocol_o/` on GitHub (`resnet50_matched_seed42.pth`, `ablation_a_seed42.pth`, `ablation_b_seed42.pth`, `cnn_vit_seed42.pth`, `deit_small_seed42.pth`, `resnet18_seed42.pth`, `resnet50_last_seed42.pth`, `efficientnet_b0_seed42.pth`, and `rf_hog_seed42.pkl`) for immediate verification and inference.

Across all protocols and five seeds, the complete archive comprises 128 binary files totaling 11.46 GiB. Files exceeding GitHub's 100 MiB object limit (`vgg16_seed42.pth` at 512.21 MiB, `svm_hog_seed42.pkl` at 200.41 MiB, `custom_cnn_seed42.pth` at 196.37 MiB) and the remaining seeds/protocols are SHA-256 indexed in [`SHA256SUMS.txt`](SHA256SUMS.txt) and available from the corresponding author upon request.

- GitHub Repository: https://github.com/yashkumarkhairnar-byte/casting-defect-cnn-vit-benchmark
