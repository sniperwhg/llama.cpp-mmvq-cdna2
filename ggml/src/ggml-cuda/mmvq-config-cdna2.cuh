static constexpr __host__ __device__ ggml_cuda_mmvq_config ggml_cuda_mmvq_get_config_cdna2(ggml_type type, int J, ggml_cuda_mmvq_k_mode k_mode) {
    CASE(GGML_TYPE_Q1_0,    128, 4, 2, 1, 1, 8, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q1_0,    128, 4, 1, 1, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 26.36@2 vs 27.14 us (2.9%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 26.11@512 vs 27.15 us (3.8%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q1_0,    128, 4, 2, 2, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=2: 30.77@4 vs 31.52 us (2.4%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 29.42@64 vs 31.61 us (6.9%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q1_0,    128, 4, 2, 3, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE occupancy=per-shape-best: dense n=3: 49.10@2 vs 49.63 us (1.1%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=3: 34.53@4 vs 49.42 us (30.1%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 40.37@64 vs 49.63 us (18.7%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q1_0,    128, 4, 2, 4, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=4: 41.25@4 vs 73.94 us (44.2%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 57.15@64 vs 74.65 us (23.4%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q1_0,     64, 4, 2, 5, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE occupancy=per-shape-best: dense n=5: 66.50@4 vs 69.19 us (3.9%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=5: 57.22@4 vs 69.85 us (18.1%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q1_0,     64, 4, 2, 6, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q1_0,     64, 4, 2, 7, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q1_0,     64, 4, 2, 8, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_Q2_0,    128, 4, 2, 1, 1, 8, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q2_0,    128, 4, 1, 1, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 29.55@2 vs 32.76 us (9.8%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 30.45@512 vs 32.73 us (7.0%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q2_0,    128, 4, 2, 2, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=2: 35.25@4 vs 36.86 us (4.4%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 34.70@64 vs 36.78 us (5.7%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q2_0,    128, 4, 2, 3, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=3: 41.81@4 vs 54.59 us (23.4%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 46.50@64 vs 54.3 us (14.4%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q2_0,    128, 4, 2, 4, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=4: 45.80@4 vs 93.09 us (50.8%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 60.17@64 vs 92.63 us (35.0%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q2_0,     64, 4, 2, 5, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE occupancy=per-shape-best: dense n=5: 76.58@4 vs 77.89 us (1.7%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=5: 52.55@4 vs 77.37 us (32.1%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q2_0,     64, 4, 2, 6, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q2_0,     64, 4, 2, 7, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q2_0,     64, 4, 2, 8, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_TQ1_0,   128, 4, 2, 1, 1, 8, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_TQ1_0,   128, 4, 1, 1, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 39.63@2 vs 43.17 us (8.2%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 40.48@512 vs 43.16 us (6.2%) [NOT applied - revisit]
    CASE(GGML_TYPE_TQ1_0,   128, 4, 2, 2, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 67.87@256 vs 69.34 us (2.1%) [NOT applied - revisit]
    CASE(GGML_TYPE_TQ1_0,   128, 4, 2, 3, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 102.96@64 vs 106.36 us (3.2%) [NOT applied - revisit]
    CASE(GGML_TYPE_TQ1_0,   128, 4, 2, 4, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 129.96@64 vs 134.11 us (3.1%) [NOT applied - revisit]
    CASE(GGML_TYPE_TQ1_0,    64, 4, 2, 5, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_TQ1_0,    64, 4, 2, 6, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_TQ1_0,    64, 4, 2, 7, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_TQ1_0,    64, 4, 2, 8, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_TQ2_0,   128, 4, 2, 1, 1, 8, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_TQ2_0,   128, 4, 1, 1, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 25.53@4 vs 33.3 us (23.3%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 27.17@512 vs 33.27 us (18.3%) [NOT applied - revisit]
    CASE(GGML_TYPE_TQ2_0,   128, 4, 2, 2, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE occupancy=per-shape-best: dense n=2: 40.55@4 vs 40.96 us (1.0%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=2: 36.69@4 vs 40.65 us (9.7%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 38.91@64 vs 40.92 us (4.9%) [NOT applied - revisit]
    CASE(GGML_TYPE_TQ2_0,   128, 4, 2, 3, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE prefetch_dist=per-shape-best: dense n=3: 55.15@4 vs 55.76 us (1.1%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=3: 47.82@4 vs 55.19 us (13.4%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 53.13@64 vs 55.71 us (4.6%) [NOT applied - revisit]
    CASE(GGML_TYPE_TQ2_0,   128, 4, 2, 4, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=4: 60.16@4 vs 68.94 us (12.7%) [NOT applied - revisit]
    CASE(GGML_TYPE_TQ2_0,    64, 4, 2, 5, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=5: 72.73@4 vs 85.48 us (14.9%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=5: 83.44@128 vs 85.51 us (2.4%) [NOT applied - revisit]
    CASE(GGML_TYPE_TQ2_0,    64, 4, 2, 6, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_TQ2_0,    64, 4, 2, 7, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_TQ2_0,    64, 4, 2, 8, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=8: 119.20@4 vs 129.1 us (7.7%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=8: 126.89@128 vs 129.74 us (2.2%) [NOT applied - revisit]

    CASE(GGML_TYPE_Q4_0,    128, 4, 2, 1, 2, 8, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q4_0,    128, 1, 1, 1, 2, 4, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 36.82@4 vs 48.53 us (24.1%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 47.88@256 vs 48.56 us (1.4%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=1: 38.71@4 vs 48.78 us (20.6%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q4_0,    128, 2, 2, 2, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=2: 43.11@4 vs 51.41 us (16.1%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 50.42@64 vs 51.45 us (2.0%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=2: 43.51@4 vs 51.41 us (15.4%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q4_0,    128, 1, 2, 3, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=3: 50.57@4 vs 61.86 us (18.3%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 59.85@64 vs 61.85 us (3.2%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=3: 52.47@4 vs 61.84 us (15.2%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q4_0,    128, 1, 2, 4, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=4: 55.08@4 vs 70.91 us (22.3%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 68.16@64 vs 70.84 us (3.8%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q4_0,     64, 1, 2, 5, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=5: 62.57@4 vs 78.78 us (20.6%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=5: 75.54@1 vs 78.77 us (4.1%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q4_0,     64, 4, 2, 6, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_0,     64, 4, 2, 7, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_0,     64, 2, 2, 8, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_Q4_1,    128, 4, 2, 1, 2, 8, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q4_1,    128, 2, 1, 1, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 35.84@4 vs 44.12 us (18.8%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 43.87@256 vs 44.35 us (1.1%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=1: 35.38@4 vs 44.1 us (19.8%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q4_1,    128, 2, 2, 2, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=2: 39.25@4 vs 48.1 us (18.4%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 46.66@64 vs 47.64 us (2.1%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=2: 37.66@4 vs 47.64 us (20.9%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q4_1,    128, 2, 2, 3, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=3: 48.02@4 vs 59.17 us (18.8%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 55.83@64 vs 58.59 us (4.7%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=3: 56.97@1 vs 58.43 us (2.5%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q4_1,    128, 2, 2, 4, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=4: 56.18@4 vs 68.34 us (17.8%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 66.39@64 vs 68.14 us (2.6%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q4_1,     64, 2, 2, 5, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=5: 63.41@4 vs 83.98 us (24.5%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=5: 81.50@512 vs 83.43 us (2.3%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=5: 77.66@1 vs 83.66 us (7.2%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q4_1,     64, 4, 2, 6, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_1,     64, 4, 2, 7, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_1,     64, 4, 2, 8, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_Q5_0,    128, 4, 2, 1, 2, 8, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q5_0,    128, 4, 1, 1, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 50.39@4 vs 59.52 us (15.3%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=1: 53.94@4 vs 59.24 us (8.9%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q5_0,    128, 4, 2, 2, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=2: 53.52@4 vs 64.01 us (16.4%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=2: 62.71@4 vs 64.14 us (2.2%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q5_0,    128, 4, 2, 3, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=3: 64.74@4 vs 73.12 us (11.5%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 70.40@64 vs 73.11 us (3.7%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q5_0,    128, 4, 2, 4, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=4: 73.12@4 vs 85.6 us (14.6%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 81.74@64 vs 85.04 us (3.9%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q5_0,     64, 4, 2, 5, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=5: 76.13@4 vs 90.41 us (15.8%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q5_0,     64, 4, 2, 6, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_0,     64, 4, 2, 7, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_0,     64, 4, 2, 8, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_Q5_1,    128, 4, 2, 1, 2, 8, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q5_1,    128, 4, 1, 1, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 46.45@2 vs 49.82 us (6.8%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=1: 46.55@4 vs 50.01 us (6.9%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q5_1,    128, 4, 2, 2, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=2: 49.55@4 vs 53.92 us (8.1%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 52.78@64 vs 53.91 us (2.1%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q5_1,    128, 4, 2, 3, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=3: 62.68@4 vs 65.49 us (4.3%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 63.00@64 vs 65.32 us (3.6%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q5_1,    128, 4, 2, 4, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=4: 67.10@4 vs 75.32 us (10.9%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 73.26@64 vs 75.14 us (2.5%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q5_1,     64, 4, 2, 5, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=5: 77.30@4 vs 90.49 us (14.6%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q5_1,     64, 4, 2, 6, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_1,     64, 4, 2, 7, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_1,     64, 4, 2, 8, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=8: 97.12@4 vs 130.77 us (25.7%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=8: 122.55@256 vs 130.86 us (6.4%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=8: 116.16@4 vs 130.81 us (11.2%) [NOT applied - revisit]

    CASE(GGML_TYPE_Q8_0,    128, 4, 2, 1, 2, 8, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q8_0,    128, 4, 1, 1, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 59.71@512 vs 63.69 us (6.2%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=1: 57.51@4 vs 63.77 us (9.8%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q8_0,    128, 2, 2, 2, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 63.56@512 vs 67.44 us (5.8%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=2: 62.50@4 vs 67.34 us (7.2%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q8_0,    128, 1, 2, 3, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE vdr=per-shape-best: dense n=3: 73.29@4 vs 75.02 us (2.3%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 72.79@64 vs 74.93 us (2.9%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=3: 68.35@4 vs 74.87 us (8.7%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q8_0,    128, 1, 2, 4, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q8_0,     64, 4, 2, 5, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q8_0,     64, 4, 2, 6, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q8_0,     64, 4, 2, 7, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q8_0,     64, 1, 2, 8, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);

// ---------------------------------------------------------------------------------------------

    CASE(GGML_TYPE_Q2_K,    128, 4, 2, 1, 2, 8, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q2_K,    128, 2, 1, 1, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 33.75@512 vs 36.92 us (8.6%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=1: 30.89@4 vs 36.4 us (15.1%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q2_K,    128, 2, 2, 2, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 48.60@64 vs 56.89 us (14.6%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=2: 41.84@4 vs 56.9 us (26.5%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q2_K,    128, 1, 2, 3, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 57.43@64 vs 67.86 us (15.4%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=3: 58.49@4 vs 67.79 us (13.7%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q2_K,    128, 2, 2, 4, 2, 4, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 71.76@64 vs 93.79 us (23.5%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=4: 65.45@4 vs 93.74 us (30.2%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q2_K,     64, 4, 2, 5, 2, 4, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_Q3_K,    128, 4, 2, 1, 2, 8, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q3_K,    128, 1, 1, 1, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 40.57@512 vs 48.01 us (15.5%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=1: 39.44@2 vs 47.12 us (16.3%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q3_K,     64, 2, 2, 2, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=2: 48.36@4 vs 51.16 us (5.5%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q3_K,     64, 1, 2, 3, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_Q4_K,    128, 4, 2, 1, 2, 8, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q4_K,    128, 4, 1, 1, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE vdr=per-shape-best: dense n=1: 15.75@2 vs 46.26 us (66.0%); moe n=1: 9.60@2 vs 19.02 us (49.5%); moe n=2: 15.44@2 vs 25.88 us (40.3%); moe n=4: 28.34@2 vs 47.37 us (40.2%); moe n=8: 53.17@2 vs 92.38 us (42.4%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 13.86@256 vs 46.06 us (69.9%); moe n=1: 9.75@128 vs 18.99 us (48.7%); moe n=2: 15.46@256 vs 25.82 us (40.1%); moe n=4: 28.29@64 vs 47.5 us (40.4%); moe n=8: 53.04@64 vs 92.54 us (42.7%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=1: 14.09@2 vs 45.91 us (69.3%); moe n=1: 9.39@4 vs 25.72 us (63.5%); moe n=2: 15.50@2 vs 25.72 us (39.7%); moe n=4: 28.31@1 vs 47.55 us (40.5%); moe n=8: 53.22@2 vs 92.72 us (42.6%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q4_K,    128, 2, 2, 2, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE vdr=per-shape-best: dense n=2: 18.33@2 vs 53.63 us (65.8%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 18.33@256 vs 53.72 us (65.9%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=2: 18.78@1 vs 52.73 us (64.4%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q4_K,    128, 2, 2, 3, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_Q5_K,    128, 4, 2, 1, 2, 8, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q5_K,    128, 4, 1, 1, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE vdr=per-shape-best: dense n=1: 54.69@2 vs 54.69 us (0.0%); moe n=1: 10.75@2 vs 20.58 us (47.8%); moe n=2: 17.60@2 vs 28.71 us (38.7%); moe n=4: 32.43@2 vs 54.12 us (40.1%); moe n=8: 61.75@2 vs 106.13 us (41.8%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 52.88@128 vs 52.88 us (0.0%); moe n=1: 10.46@128 vs 20.58 us (49.2%); moe n=2: 17.66@64 vs 28.59 us (38.2%); moe n=4: 32.53@64 vs 53.42 us (39.1%); moe n=8: 62.03@64 vs 105.91 us (41.4%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=1: 48.81@4 vs 52.88 us (7.7%); moe n=1: 10.46@2 vs 27.65 us (62.2%); moe n=2: 17.71@4 vs 28.64 us (38.2%); moe n=4: 32.67@4 vs 53.43 us (38.9%); moe n=8: 61.81@1 vs 105.5 us (41.4%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q5_K,    128, 2, 2, 2, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 60.36@64 vs 61.94 us (2.6%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=2: 55.61@4 vs 61.83 us (10.1%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q5_K,    128, 2, 2, 3, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_Q6_K,    128, 4, 2, 1, 2, 8, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q6_K,    128, 1, 1, 1, 2, 4, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE vdr=per-shape-best: dense n=1: 59.01@2 vs 59.01 us (0.0%); moe n=1: 10.85@2 vs 17.49 us (38.0%); moe n=2: 18.87@2 vs 29.16 us (35.3%); moe n=4: 35.17@2 vs 53.17 us (33.9%); moe n=8: 65.50@2 vs 103.96 us (37.0%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 58.80@256 vs 59.18 us (0.6%); moe n=1: 10.81@128 vs 17.53 us (38.3%); moe n=2: 18.79@64 vs 28.71 us (34.6%); moe n=4: 34.78@64 vs 53.13 us (34.5%); moe n=8: 64.94@64 vs 103.25 us (37.1%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=1: 54.97@2 vs 58.88 us (6.6%); moe n=1: 10.75@4 vs 25.85 us (58.4%); moe n=2: 19.39@1 vs 28.72 us (32.5%); moe n=4: 35.10@2 vs 53.06 us (33.8%); moe n=8: 65.77@1 vs 103.44 us (36.4%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q6_K,    128, 2, 2, 2, 2, 4, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 64.83@256 vs 66.04 us (1.8%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=2: 60.81@4 vs 65.78 us (7.6%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q6_K,    128, 1, 2, 3, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 74.27@256 vs 75.04 us (1.0%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q6_K,     64, 2, 2, 4, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q6_K,     64, 2, 2, 5, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);

// ---------------------------------------------------------------------------------------------

    CASE(GGML_TYPE_IQ1_S,   128, 4, 1, 1, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 41.20@4 vs 58.93 us (30.1%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 55.73@64 vs 58.94 us (5.4%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ1_S,   128, 4, 2, 2, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=2: 50.37@4 vs 52.37 us (3.8%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 49.78@64 vs 52.3 us (4.8%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ1_S,   128, 4, 2, 3, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=3: 59.47@4 vs 96.37 us (38.3%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 82.42@64 vs 96.65 us (14.7%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ1_S,   128, 4, 2, 4, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=4: 59.48@4 vs 116.52 us (49.0%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 97.38@64 vs 116.22 us (16.2%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ1_S,    64, 4, 2, 5, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE occupancy=per-shape-best: dense n=5: 126.87@4 vs 129.26 us (1.8%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=5: 69.51@4 vs 127.93 us (45.7%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ1_S,    64, 4, 2, 6, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ1_S,    64, 4, 2, 7, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ1_S,    64, 4, 2, 8, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=8: 78.74@4 vs 135.42 us (41.9%) [NOT applied - revisit]

    CASE(GGML_TYPE_IQ1_M,   128, 4, 1, 1, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 44.15@2 vs 52.98 us (16.7%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 50.99@64 vs 53.27 us (4.3%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ1_M,   128, 4, 2, 2, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=2: 49.02@4 vs 56.76 us (13.6%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 54.62@64 vs 56.68 us (3.6%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ1_M,   128, 4, 2, 3, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=3: 64.82@4 vs 66.49 us (2.5%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 62.51@64 vs 66.43 us (5.9%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ1_M,   128, 4, 2, 4, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=4: 77.16@4 vs 85.52 us (9.8%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 78.78@64 vs 86.07 us (8.5%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ1_M,    64, 4, 2, 5, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=5: 81.32@4 vs 91.79 us (11.4%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ1_M,    64, 4, 2, 6, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ1_M,    64, 4, 2, 7, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ1_M,    64, 4, 2, 8, 1, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE occupancy=per-shape-best: dense n=8: 113.26@2 vs 114.53 us (1.1%) [NOT applied - revisit]

    CASE(GGML_TYPE_IQ2_XXS, 128, 4, 1, 1, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 45.64@2 vs 48.86 us (6.6%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 47.58@64 vs 49.08 us (3.1%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ2_XXS, 128, 4, 2, 2, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 52.92@64 vs 56.35 us (6.1%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ2_XXS, 128, 2, 2, 3, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=3: 65.86@4 vs 70.66 us (6.8%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 64.36@64 vs 70.13 us (8.2%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ2_XXS, 128, 1, 2, 4, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=4: 78.60@4 vs 84.05 us (6.5%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 74.63@64 vs 85.42 us (12.6%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ2_XXS,  64, 4, 2, 5, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=5: 78.37@4 vs 97.5 us (19.6%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ2_XXS,  64, 4, 2, 6, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_XXS,  64, 4, 2, 7, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_XXS,  64, 4, 2, 8, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=8: 102.16@4 vs 150.35 us (32.1%) [NOT applied - revisit]

    CASE(GGML_TYPE_IQ2_XS,  128, 4, 1, 1, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 48.64@2 vs 51.14 us (4.9%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 49.62@64 vs 51.01 us (2.7%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ2_XS,  128, 4, 2, 2, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 57.30@64 vs 61.02 us (6.1%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ2_XS,  128, 4, 2, 3, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE occupancy=per-shape-best: dense n=3: 86.46@4 vs 87.68 us (1.4%) [NOT applied - revisit]
    // GAIN-NOTE prefetch_dist=per-shape-best: dense n=3: 86.81@2 vs 88.28 us (1.7%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=3: 79.12@4 vs 88.17 us (10.3%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 76.11@64 vs 86.03 us (11.5%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ2_XS,  128, 4, 2, 4, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE prefetch_dist=per-shape-best: dense n=4: 108.09@2 vs 109.58 us (1.4%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=4: 97.35@4 vs 109.49 us (11.1%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 89.98@64 vs 108.25 us (16.9%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ2_XS,   64, 4, 2, 5, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=5: 92.09@4 vs 109.44 us (15.9%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ2_XS,   64, 4, 2, 6, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_XS,   64, 4, 2, 7, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_XS,   64, 4, 2, 8, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE occupancy=per-shape-best: dense n=8: 180.83@4 vs 185.73 us (2.6%) [NOT applied - revisit]
    // GAIN-NOTE prefetch_dist=per-shape-best: dense n=8: 181.34@8 vs 186.33 us (2.7%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=8: 117.81@4 vs 186.67 us (36.9%) [NOT applied - revisit]

    CASE(GGML_TYPE_IQ2_S,   128, 4, 1, 1, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 58.51@2 vs 60.83 us (3.8%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 58.65@64 vs 60.88 us (3.7%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ2_S,   128, 4, 2, 2, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=2: 68.01@4 vs 69.64 us (2.3%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 66.03@64 vs 69.41 us (4.9%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ2_S,   128, 4, 2, 3, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=3: 78.60@4 vs 96.89 us (18.9%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 82.39@64 vs 97.29 us (15.3%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ2_S,   128, 4, 2, 4, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=4: 91.48@4 vs 115.79 us (21.0%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 97.14@64 vs 115.33 us (15.8%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ2_S,    64, 4, 2, 5, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE occupancy=per-shape-best: dense n=5: 110.47@4 vs 117.31 us (5.8%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=5: 94.13@4 vs 116.56 us (19.2%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ2_S,    64, 4, 2, 6, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_S,    64, 4, 2, 7, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_S,    64, 4, 2, 8, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE prefetch_dist=per-shape-best: dense n=8: 186.12@2 vs 188.61 us (1.3%) [NOT applied - revisit]

    CASE(GGML_TYPE_IQ3_XXS, 128, 4, 1, 1, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 64.41@4 vs 67.89 us (5.1%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 65.98@64 vs 67.74 us (2.6%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ3_XXS, 128, 4, 2, 2, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 68.32@64 vs 71.91 us (5.0%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ3_XXS, 128, 1, 2, 3, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=3: 78.55@4 vs 87.3 us (10.0%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 80.54@64 vs 87.27 us (7.7%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ3_XXS, 128, 4, 2, 4, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=4: 92.22@4 vs 97.64 us (5.6%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 91.15@64 vs 97.5 us (6.5%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ3_XXS,  64, 2, 2, 5, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=5: 89.54@4 vs 98.99 us (9.5%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ3_XXS,  64, 4, 2, 6, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ3_XXS,  64, 4, 2, 7, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ3_XXS,  64, 1, 2, 8, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=8: 123.74@4 vs 142.42 us (13.1%) [NOT applied - revisit]

    CASE(GGML_TYPE_IQ3_S,   128, 4, 1, 1, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 69.94@2 vs 75.26 us (7.1%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 73.72@64 vs 75.33 us (2.1%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ3_S,   128, 4, 2, 2, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 76.62@64 vs 79.1 us (3.1%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ3_S,   128, 4, 2, 3, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE occupancy=per-shape-best: dense n=3: 93.13@4 vs 94.21 us (1.1%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=3: 83.19@4 vs 94.04 us (11.5%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 88.93@64 vs 94.11 us (5.5%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ3_S,   128, 4, 2, 4, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE occupancy=per-shape-best: dense n=4: 101.66@4 vs 102.95 us (1.3%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 95.43@64 vs 102.54 us (6.9%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ3_S,    64, 4, 2, 5, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ3_S,    64, 4, 2, 6, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ3_S,    64, 4, 2, 7, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ3_S,    64, 4, 2, 8, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_IQ4_XS,  128, 2, 1, 1, 4, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 35.30@2 vs 35.44 us (0.4%); moe n=1: 10.56@2 vs 28.17 us (62.5%); moe n=2: 13.42@1 vs 31.1 us (56.8%); moe n=4: 23.80@2 vs 56.88 us (58.2%); moe n=8: 44.29@2 vs 111.08 us (60.1%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 35.44@64 vs 35.48 us (0.1%); moe n=1: 9.96@64 vs 28.16 us (64.6%); moe n=2: 13.40@64 vs 31.15 us (57.0%); moe n=4: 23.70@64 vs 56.94 us (58.4%); moe n=8: 44.15@64 vs 110.77 us (60.1%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=1: 35.37@4 vs 35.37 us (0.0%); moe n=1: 11.34@4 vs 28.17 us (59.7%); moe n=2: 13.40@4 vs 31.19 us (57.0%); moe n=4: 23.79@4 vs 56.89 us (58.2%); moe n=8: 44.13@4 vs 110.86 us (60.2%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ4_XS,  128, 2, 2, 2, 4, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=2: 40.98@4 vs 42.1 us (2.7%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 38.09@64 vs 42.25 us (9.8%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ4_XS,  128, 4, 2, 3, 4, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=3: 52.03@4 vs 63.68 us (18.3%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 48.47@64 vs 63.63 us (23.8%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ4_XS,  128, 1, 2, 4, 4, 4, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=4: 52.43@4 vs 69.76 us (24.8%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 60.74@64 vs 69.61 us (12.7%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ4_XS,   64, 4, 2, 5, 4, 4, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=5: 76.01@4 vs 78.3 us (2.9%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ4_XS,   64, 4, 2, 6, 4, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ4_XS,   64, 4, 2, 7, 4, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ4_XS,   64, 4, 2, 8, 4, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=8: 78.74@4 vs 110.23 us (28.6%) [NOT applied - revisit]

    CASE(GGML_TYPE_IQ4_NL,  128, 4, 2, 1, 2, 8, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_IQ4_NL,  128, 1, 1, 1, 2, 4, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 41.98@4 vs 50.64 us (17.1%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=1: 42.02@4 vs 50.56 us (16.9%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ4_NL,  128, 4, 2, 2, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 49.58@64 vs 51.13 us (3.0%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=2: 49.73@4 vs 50.85 us (2.2%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ4_NL,  128, 4, 2, 3, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE vdr=per-shape-best: dense n=3: 50.06@4 vs 51.05 us (1.9%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ4_NL,  128, 4, 2, 4, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 50.35@64 vs 51.7 us (2.6%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=4: 50.37@4 vs 51.4 us (2.0%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ4_NL,   64, 4, 2, 5, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE vdr=per-shape-best: dense n=5: 56.60@4 vs 58.32 us (2.9%) [NOT applied - revisit]
    CASE(GGML_TYPE_IQ4_NL,   64, 4, 2, 6, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ4_NL,   64, 4, 2, 7, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ4_NL,   64, 2, 2, 8, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE vdr=per-shape-best: dense n=8: 57.63@4 vs 59.56 us (3.2%) [NOT applied - revisit]

// ---------------------------------------------------------------------------------------------

    CASE(GGML_TYPE_MXFP4,   128, 4, 2, 1, 2, 8, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_MXFP4,   128, 2, 1, 1, 2, 4, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE vdr=per-shape-best: dense n=1: 41.04@4 vs 49.71 us (17.4%); moe n=1: 25.95@4 vs 31.93 us (18.7%); moe n=4: 90.66@4 vs 97.85 us (7.3%); moe n=8: 176.63@4 vs 182.55 us (3.2%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 49.22@256 vs 49.74 us (1.0%); moe n=1: 27.52@256 vs 32.32 us (14.9%); moe n=4: 96.71@64 vs 97.53 us (0.8%); moe n=8: 183.18@256 vs 187.88 us (2.5%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=1: 40.27@4 vs 49.37 us (18.4%); moe n=1: 26.60@4 vs 32.0 us (16.9%); moe n=4: 97.41@1 vs 97.41 us (0.0%); moe n=8: 183.05@2 vs 183.53 us (0.3%) [NOT applied - revisit]
    CASE(GGML_TYPE_MXFP4,   128, 4, 2, 2, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE vdr=per-shape-best: dense n=2: 47.34@4 vs 52.25 us (9.4%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=2: 46.12@4 vs 52.31 us (11.8%) [NOT applied - revisit]
    CASE(GGML_TYPE_MXFP4,   128, 1, 2, 3, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 46.84@256 vs 48.0 us (2.4%) [NOT applied - revisit]
    CASE(GGML_TYPE_MXFP4,   128, 1, 2, 4, 2, 4, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=4: 48.31@1 vs 49.18 us (1.8%) [NOT applied - revisit]
    CASE(GGML_TYPE_MXFP4,    64, 2, 2, 5, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=5: 54.83@512 vs 55.73 us (1.6%) [NOT applied - revisit]
    CASE(GGML_TYPE_MXFP4,    64, 4, 2, 6, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_MXFP4,    64, 4, 2, 7, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_MXFP4,    64, 2, 2, 8, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_NVFP4,   128, 4, 2, 1, 4, 8, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_NVFP4,   128, 4, 1, 1, 4, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 39.06@2 vs 39.85 us (2.0%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 39.07@64 vs 39.87 us (2.0%) [NOT applied - revisit]
    CASE(GGML_TYPE_NVFP4,   128, 4, 2, 2, 4, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=2: 46.32@4 vs 52.8 us (12.3%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 46.74@64 vs 52.67 us (11.3%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=2: 47.72@2 vs 52.79 us (9.6%) [NOT applied - revisit]
    CASE(GGML_TYPE_NVFP4,   128, 4, 2, 3, 4, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE occupancy=per-shape-best: dense n=3: 70.69@4 vs 73.22 us (3.5%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=3: 52.41@4 vs 74.15 us (29.3%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 59.93@64 vs 73.59 us (18.6%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=3: 58.07@2 vs 72.98 us (20.4%) [NOT applied - revisit]
    CASE(GGML_TYPE_NVFP4,   128, 4, 2, 4, 4, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=4: 61.27@4 vs 81.77 us (25.1%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 66.90@64 vs 81.2 us (17.6%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=4: 67.95@2 vs 82.33 us (17.5%) [NOT applied - revisit]
    CASE(GGML_TYPE_NVFP4,    64, 4, 2, 5, 4, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=5: 65.40@4 vs 82.79 us (21.0%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=5: 77.54@2 vs 82.74 us (6.3%) [NOT applied - revisit]
    CASE(GGML_TYPE_NVFP4,    64, 4, 2, 6, 4, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_NVFP4,    64, 4, 2, 7, 4, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_NVFP4,    64, 4, 2, 8, 4, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE occupancy=per-shape-best: dense n=8: 128.49@4 vs 131.65 us (2.4%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=8: 95.96@4 vs 131.93 us (27.3%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=8: 103.12@2 vs 131.74 us (21.7%) [NOT applied - revisit]

    return ggml_cuda_mmvq_config(GGML_TYPE_COUNT, 128, 1, 1, 1, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
}

static constexpr __host__ __device__ ggml_cuda_mmvq_config ggml_cuda_mmvq_get_config_moe_cdna2(ggml_type type, int J, ggml_cuda_mmvq_k_mode k_mode) {
    CASE(GGML_TYPE_Q2_K,     64, 4, 2, 6, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q2_K,     64, 4, 2, 7, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q2_K,     64, 2, 2, 8, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_Q3_K,    128, 2, 2, 4, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 118.01@512 vs 119.94 us (1.6%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q3_K,     64, 2, 2, 5, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=5: 118.56@256 vs 120.37 us (1.5%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q3_K,     64, 4, 2, 6, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q3_K,     64, 4, 2, 7, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q3_K,     64, 2, 2, 8, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_Q4_K,    128, 2, 2, 4, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE vdr=per-shape-best: dense n=4: 18.71@2 vs 53.91 us (65.3%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 19.02@256 vs 54.11 us (64.8%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=4: 19.02@4 vs 52.99 us (64.1%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q4_K,     64, 2, 2, 5, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=5: 57.44@256 vs 59.08 us (2.8%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=5: 57.86@2 vs 58.63 us (1.3%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q4_K,     64, 2, 2, 6, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=6: 57.63@256 vs 59.66 us (3.4%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=6: 58.26@1 vs 59.31 us (1.8%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q4_K,     64, 2, 2, 7, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=7: 57.94@256 vs 60.16 us (3.7%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=7: 58.60@2 vs 59.73 us (1.9%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q4_K,     64, 2, 2, 8, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_Q5_K,    128, 2, 2, 4, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 65.03@256 vs 66.18 us (1.7%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q5_K,     64, 2, 2, 5, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_K,     64, 4, 2, 6, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_K,     64, 4, 2, 7, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_K,     64, 2, 2, 8, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_Q6_K,     64, 4, 2, 6, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q6_K,     64, 4, 2, 7, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q6_K,     64, 2, 2, 8, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE nthreads=per-shape-best: dense n=8: 87.01@256 vs 88.23 us (1.4%) [NOT applied - revisit]

// ---------------------------------------------------------------------------------------------

    if (type == GGML_TYPE_IQ2_XXS && J > 5) { return ggml_cuda_mmvq_config(); }
    if (type == GGML_TYPE_IQ2_XS  && J > 5) { return ggml_cuda_mmvq_config(); }
    if (type == GGML_TYPE_IQ2_S   && J > 5) { return ggml_cuda_mmvq_config(); }
    if (type == GGML_TYPE_IQ3_XXS && J > 5) { return ggml_cuda_mmvq_config(); }
    if (type == GGML_TYPE_IQ3_S   && J > 4) { return ggml_cuda_mmvq_config(); }

    return ggml_cuda_mmvq_get_config_cdna2(type, J, k_mode);
}
