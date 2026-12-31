static constexpr __host__ __device__ ggml_cuda_mmvq_config ggml_cuda_mmvq_get_config_cdna2(ggml_type type, int J, ggml_cuda_mmvq_k_mode k_mode) {
    CASE(GGML_TYPE_Q1_0,    128, 1, 2, 1, 1, 0, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q1_0,    128, 1, 1, 1, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q1_0,    128, 1, 2, 2, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q1_0,    128, 1, 2, 3, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q1_0,    128, 1, 2, 4, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q1_0,     64, 1, 2, 5, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q1_0,     64, 1, 2, 6, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q1_0,     64, 1, 2, 7, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q1_0,     64, 1, 2, 8, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_Q2_0,    128, 1, 2, 1, 1, 0, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q2_0,    128, 1, 1, 1, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q2_0,    128, 1, 2, 2, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q2_0,    128, 1, 2, 3, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q2_0,    128, 1, 2, 4, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q2_0,     64, 1, 2, 5, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q2_0,     64, 1, 2, 6, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q2_0,     64, 1, 2, 7, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q2_0,     64, 1, 2, 8, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_TQ1_0,   128, 1, 2, 1, 1, 0, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_TQ1_0,   128, 1, 1, 1, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_TQ1_0,   128, 1, 2, 2, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_TQ1_0,   128, 1, 2, 3, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_TQ1_0,   128, 1, 2, 4, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_TQ1_0,    64, 1, 2, 5, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_TQ1_0,    64, 1, 2, 6, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_TQ1_0,    64, 1, 2, 7, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_TQ1_0,    64, 1, 2, 8, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_TQ2_0,   128, 1, 2, 1, 1, 0, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_TQ2_0,   128, 1, 1, 1, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_TQ2_0,   128, 1, 2, 2, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_TQ2_0,   128, 1, 2, 3, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_TQ2_0,   128, 1, 2, 4, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_TQ2_0,    64, 1, 2, 5, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_TQ2_0,    64, 1, 2, 6, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_TQ2_0,    64, 1, 2, 7, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_TQ2_0,    64, 1, 2, 8, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_Q4_0,    128, 1, 2, 1, 2, 0, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q4_0,    128, 1, 1, 1, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_0,    128, 1, 2, 2, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_0,    128, 1, 2, 3, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_0,    128, 1, 2, 4, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_0,     64, 1, 2, 5, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_0,     64, 1, 2, 6, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_0,     64, 1, 2, 7, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_0,     64, 1, 2, 8, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_Q4_1,    128, 1, 2, 1, 2, 0, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q4_1,    128, 1, 1, 1, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_1,    128, 1, 2, 2, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_1,    128, 1, 2, 3, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_1,    128, 1, 2, 4, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_1,     64, 1, 2, 5, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_1,     64, 1, 2, 6, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_1,     64, 1, 2, 7, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_1,     64, 1, 2, 8, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_Q5_0,    128, 1, 2, 1, 2, 0, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q5_0,    128, 1, 1, 1, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_0,    128, 1, 2, 2, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_0,    128, 1, 2, 3, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_0,    128, 1, 2, 4, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_0,     64, 1, 2, 5, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_0,     64, 1, 2, 6, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_0,     64, 1, 2, 7, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_0,     64, 1, 2, 8, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_Q5_1,    128, 1, 2, 1, 2, 0, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q5_1,    128, 1, 1, 1, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_1,    128, 1, 2, 2, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_1,    128, 1, 2, 3, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_1,    128, 1, 2, 4, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_1,     64, 1, 2, 5, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_1,     64, 1, 2, 6, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_1,     64, 1, 2, 7, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_1,     64, 1, 2, 8, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);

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
    // GAIN-NOTE nthreads=per-shape-best: dense n=5: 85.41@256 vs 86.56 us (1.3%) [NOT applied - revisit]

// ---------------------------------------------------------------------------------------------

    CASE(GGML_TYPE_IQ1_S,   128, 1, 1, 1, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ1_S,   128, 1, 2, 2, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ1_S,   128, 1, 2, 3, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ1_S,   128, 1, 2, 4, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ1_S,    64, 1, 2, 5, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ1_S,    64, 1, 2, 6, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ1_S,    64, 1, 2, 7, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ1_S,    64, 1, 2, 8, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_IQ1_M,   128, 1, 1, 1, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ1_M,   128, 1, 2, 2, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ1_M,   128, 1, 2, 3, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ1_M,   128, 1, 2, 4, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ1_M,    64, 1, 2, 5, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ1_M,    64, 1, 2, 6, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ1_M,    64, 1, 2, 7, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ1_M,    64, 1, 2, 8, 1, 0, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_IQ2_XXS, 128, 1, 1, 1, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_XXS, 128, 1, 2, 2, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_XXS, 128, 1, 2, 3, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_XXS, 128, 1, 2, 4, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_XXS,  64, 1, 2, 5, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_XXS,  64, 1, 2, 6, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_XXS,  64, 1, 2, 7, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_XXS,  64, 1, 2, 8, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_IQ2_XS,  128, 1, 1, 1, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_XS,  128, 1, 2, 2, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_XS,  128, 1, 2, 3, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_XS,  128, 1, 2, 4, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_XS,   64, 1, 2, 5, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_XS,   64, 1, 2, 6, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_XS,   64, 1, 2, 7, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_XS,   64, 1, 2, 8, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_IQ2_S,   128, 1, 1, 1, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_S,   128, 1, 2, 2, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_S,   128, 1, 2, 3, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_S,   128, 1, 2, 4, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_S,    64, 1, 2, 5, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_S,    64, 1, 2, 6, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_S,    64, 1, 2, 7, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ2_S,    64, 1, 2, 8, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_IQ3_XXS, 128, 1, 1, 1, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ3_XXS, 128, 1, 2, 2, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ3_XXS, 128, 1, 2, 3, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ3_XXS, 128, 1, 2, 4, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ3_XXS,  64, 1, 2, 5, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ3_XXS,  64, 1, 2, 6, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ3_XXS,  64, 1, 2, 7, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ3_XXS,  64, 1, 2, 8, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_IQ3_S,   128, 1, 1, 1, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ3_S,   128, 1, 2, 2, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ3_S,   128, 1, 2, 3, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ3_S,   128, 1, 2, 4, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ3_S,    64, 1, 2, 5, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ3_S,    64, 1, 2, 6, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ3_S,    64, 1, 2, 7, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ3_S,    64, 1, 2, 8, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_IQ4_XS,  128, 1, 1, 1, 4, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ4_XS,  128, 1, 2, 2, 4, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ4_XS,  128, 1, 2, 3, 4, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ4_XS,  128, 1, 2, 4, 4, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ4_XS,   64, 1, 2, 5, 4, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ4_XS,   64, 1, 2, 6, 4, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ4_XS,   64, 1, 2, 7, 4, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ4_XS,   64, 1, 2, 8, 4, 0, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_IQ4_NL,  128, 1, 2, 1, 2, 0, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_IQ4_NL,  128, 1, 1, 1, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ4_NL,  128, 1, 2, 2, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ4_NL,  128, 1, 2, 3, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ4_NL,  128, 1, 2, 4, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ4_NL,   64, 1, 2, 5, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ4_NL,   64, 1, 2, 6, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ4_NL,   64, 1, 2, 7, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_IQ4_NL,   64, 1, 2, 8, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);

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
    // GAIN-NOTE nthreads=per-shape-best: dense n=8: 55.97@512 vs 57.09 us (2.0%) [NOT applied - revisit]
    // GAIN-NOTE I=per-shape-best: dense n=8: 56.00@1 vs 58.1 us (3.6%) [NOT applied - revisit]

    CASE(GGML_TYPE_NVFP4,   128, 1, 2, 1, 4, 0, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_NVFP4,   128, 1, 1, 1, 4, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_NVFP4,   128, 1, 2, 2, 4, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_NVFP4,   128, 1, 2, 3, 4, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_NVFP4,   128, 1, 2, 4, 4, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_NVFP4,    64, 1, 2, 5, 4, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_NVFP4,    64, 1, 2, 6, 4, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_NVFP4,    64, 1, 2, 7, 4, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_NVFP4,    64, 1, 2, 8, 4, 0, GGML_CUDA_MMVQ_K_DEFAULT);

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
