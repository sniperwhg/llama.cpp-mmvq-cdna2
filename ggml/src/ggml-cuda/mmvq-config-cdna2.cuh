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

    CASE(GGML_TYPE_Q8_0,    128, 1, 2, 1, 2, 0, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q8_0,    128, 1, 1, 1, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q8_0,    128, 1, 2, 2, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q8_0,    128, 1, 2, 3, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q8_0,    128, 1, 2, 4, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q8_0,     64, 1, 2, 5, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q8_0,     64, 1, 2, 6, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q8_0,     64, 1, 2, 7, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q8_0,     64, 1, 2, 8, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);

// ---------------------------------------------------------------------------------------------

    CASE(GGML_TYPE_Q2_K,    128, 4, 2, 1, 2, 8, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q2_K,    128, 2, 1, 1, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 30.89@4 vs 36.4 us (15.1%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 33.75@512 vs 36.92 us (8.6%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=1: 36.37@2 vs 36.37 us (0.0%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q2_K,    128, 2, 2, 2, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=2: 41.84@4 vs 56.9 us (26.5%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 48.60@64 vs 56.89 us (14.6%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=2: 56.93@2 vs 56.93 us (0.0%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q2_K,    128, 1, 2, 3, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=3: 58.49@4 vs 67.79 us (13.7%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 57.43@64 vs 67.86 us (15.4%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=3: 67.77@2 vs 67.77 us (0.0%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q2_K,    128, 2, 2, 4, 2, 4, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=4: 65.45@4 vs 93.74 us (30.2%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 71.76@64 vs 93.79 us (23.5%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=4: 93.73@2 vs 93.73 us (0.0%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q2_K,     64, 4, 2, 5, 2, 4, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=5: 74.80@4 vs 100.38 us (25.5%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=5: 100.16@64 vs 100.16 us (0.0%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=5: 100.34@2 vs 100.34 us (0.0%) [NOT applied - revisit]

    CASE(GGML_TYPE_Q3_K,    128, 4, 2, 1, 2, 8, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q3_K,    128, 1, 1, 1, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 39.44@2 vs 47.12 us (16.3%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 40.57@512 vs 48.01 us (15.5%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=1: 46.85@2 vs 46.85 us (0.0%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q3_K,     64, 2, 2, 2, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=2: 48.36@4 vs 51.16 us (5.5%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 51.14@64 vs 51.14 us (0.0%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=2: 51.14@2 vs 51.14 us (0.0%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q3_K,     64, 1, 2, 3, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=3: 60.63@4 vs 76.56 us (20.8%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 76.87@64 vs 76.87 us (0.0%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=3: 76.57@2 vs 76.57 us (0.0%) [NOT applied - revisit]

    CASE(GGML_TYPE_Q4_K,    128, 4, 2, 1, 2, 8, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q4_K,    128, 4, 1, 1, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 14.09@2 vs 45.91 us (69.3%); moe n=1: 9.39@4 vs 25.72 us (63.5%); moe n=2: 15.50@2 vs 25.72 us (39.7%); moe n=4: 28.31@1 vs 47.55 us (40.5%); moe n=8: 53.22@2 vs 92.72 us (42.6%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 13.86@256 vs 46.06 us (69.9%); moe n=1: 9.75@128 vs 18.99 us (48.7%); moe n=2: 15.46@256 vs 25.82 us (40.1%); moe n=4: 28.29@64 vs 47.5 us (40.4%); moe n=8: 53.04@64 vs 92.54 us (42.7%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=1: 15.75@2 vs 46.26 us (66.0%); moe n=1: 9.60@2 vs 19.02 us (49.5%); moe n=2: 15.44@2 vs 25.88 us (40.3%); moe n=4: 28.34@2 vs 47.37 us (40.2%); moe n=8: 53.17@2 vs 92.38 us (42.4%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q4_K,    128, 2, 2, 2, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=2: 18.78@1 vs 52.73 us (64.4%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 18.33@256 vs 53.72 us (65.9%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=2: 18.33@2 vs 53.63 us (65.8%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q4_K,    128, 2, 2, 3, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=3: 18.90@2 vs 52.87 us (64.3%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 18.73@512 vs 53.94 us (65.3%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=3: 18.53@2 vs 53.81 us (65.6%) [NOT applied - revisit]

    CASE(GGML_TYPE_Q5_K,    128, 4, 2, 1, 2, 8, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q5_K,    128, 4, 1, 1, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 48.81@4 vs 52.88 us (7.7%); moe n=1: 10.46@2 vs 27.65 us (62.2%); moe n=2: 17.71@4 vs 28.64 us (38.2%); moe n=4: 32.67@4 vs 53.43 us (38.9%); moe n=8: 61.81@1 vs 105.5 us (41.4%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 52.88@128 vs 52.88 us (0.0%); moe n=1: 10.46@128 vs 20.58 us (49.2%); moe n=2: 17.66@64 vs 28.59 us (38.2%); moe n=4: 32.53@64 vs 53.42 us (39.1%); moe n=8: 62.03@64 vs 105.91 us (41.4%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=1: 54.69@2 vs 54.69 us (0.0%); moe n=1: 10.75@2 vs 20.58 us (47.8%); moe n=2: 17.60@2 vs 28.71 us (38.7%); moe n=4: 32.43@2 vs 54.12 us (40.1%); moe n=8: 61.75@2 vs 106.13 us (41.8%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q5_K,    128, 2, 2, 2, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=2: 55.61@4 vs 61.83 us (10.1%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 60.36@64 vs 61.94 us (2.6%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=2: 61.66@2 vs 61.66 us (0.0%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q5_K,    128, 2, 2, 3, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=3: 64.86@2 vs 64.86 us (0.0%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 64.81@512 vs 66.04 us (1.9%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=3: 63.93@2 vs 63.93 us (0.0%) [NOT applied - revisit]

    CASE(GGML_TYPE_Q6_K,    128, 4, 2, 1, 2, 8, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q6_K,    128, 1, 1, 1, 2, 4, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=1: 54.97@2 vs 58.88 us (6.6%); moe n=1: 10.75@4 vs 25.85 us (58.4%); moe n=2: 19.39@1 vs 28.72 us (32.5%); moe n=4: 35.10@2 vs 53.06 us (33.8%); moe n=8: 65.77@1 vs 103.44 us (36.4%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=1: 58.80@256 vs 59.18 us (0.6%); moe n=1: 10.81@128 vs 17.53 us (38.3%); moe n=2: 18.79@64 vs 28.71 us (34.6%); moe n=4: 34.78@64 vs 53.13 us (34.5%); moe n=8: 64.94@64 vs 103.25 us (37.1%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=1: 59.01@2 vs 59.01 us (0.0%); moe n=1: 10.85@2 vs 17.49 us (38.0%); moe n=2: 18.87@2 vs 29.16 us (35.3%); moe n=4: 35.17@2 vs 53.17 us (33.9%); moe n=8: 65.50@2 vs 103.96 us (37.0%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q6_K,    128, 2, 2, 2, 2, 4, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=2: 60.81@4 vs 65.78 us (7.6%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=2: 64.83@256 vs 66.04 us (1.8%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=2: 66.10@2 vs 66.1 us (0.0%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q6_K,    128, 1, 2, 3, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=3: 74.39@2 vs 74.39 us (0.0%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=3: 74.27@256 vs 75.04 us (1.0%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=3: 72.67@2 vs 72.67 us (0.0%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q6_K,     64, 2, 2, 4, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=4: 75.04@1 vs 75.1 us (0.1%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 74.64@256 vs 75.39 us (1.0%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=4: 75.31@2 vs 75.31 us (0.0%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q6_K,     64, 2, 2, 5, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=5: 85.64@2 vs 85.64 us (0.0%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=5: 85.41@256 vs 86.56 us (1.3%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=5: 84.58@2 vs 84.58 us (0.0%) [NOT applied - revisit]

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
    CASE(GGML_TYPE_MXFP4,   128, 4, 2, 2, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_MXFP4,   128, 1, 2, 3, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_MXFP4,   128, 1, 2, 4, 2, 4, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_MXFP4,    64, 2, 2, 5, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_MXFP4,    64, 4, 2, 6, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_MXFP4,    64, 4, 2, 7, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_MXFP4,    64, 2, 2, 8, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);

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
    // GAIN-NOTE I=per-shape-best: dense n=8: 90.07@2 vs 90.07 us (0.0%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=8: 89.97@512 vs 90.99 us (1.1%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=8: 90.84@2 vs 90.84 us (0.0%) [NOT applied - revisit]

    CASE(GGML_TYPE_Q3_K,    128, 2, 2, 4, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=4: 117.86@4 vs 118.13 us (0.2%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 118.01@512 vs 119.94 us (1.6%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=4: 120.51@2 vs 120.51 us (0.0%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q3_K,     64, 2, 2, 5, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=5: 118.52@1 vs 118.6 us (0.1%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=5: 118.56@256 vs 120.37 us (1.5%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=5: 118.00@2 vs 118.0 us (0.0%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q3_K,     64, 4, 2, 6, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q3_K,     64, 4, 2, 7, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q3_K,     64, 2, 2, 8, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=8: 119.99@4 vs 120.14 us (0.1%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=8: 119.87@256 vs 121.66 us (1.5%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=8: 121.67@2 vs 121.67 us (0.0%) [NOT applied - revisit]

    CASE(GGML_TYPE_Q4_K,    128, 2, 2, 4, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=4: 19.02@4 vs 52.99 us (64.1%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 19.02@256 vs 54.11 us (64.8%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=4: 18.71@2 vs 53.91 us (65.3%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q4_K,     64, 2, 2, 5, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=5: 57.86@2 vs 58.63 us (1.3%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=5: 57.44@256 vs 59.08 us (2.8%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=5: 58.08@2 vs 58.16 us (0.1%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q4_K,     64, 2, 2, 6, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=6: 58.26@1 vs 59.31 us (1.8%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=6: 57.63@256 vs 59.66 us (3.4%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=6: 58.60@2 vs 58.85 us (0.4%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q4_K,     64, 2, 2, 7, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=7: 58.60@2 vs 59.73 us (1.9%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=7: 57.94@256 vs 60.16 us (3.7%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=7: 59.10@2 vs 59.35 us (0.4%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q4_K,     64, 2, 2, 8, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=8: 22.96@2 vs 59.11 us (61.2%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=8: 22.94@256 vs 59.6 us (61.5%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=8: 23.09@2 vs 59.63 us (61.3%) [NOT applied - revisit]

    CASE(GGML_TYPE_Q5_K,    128, 2, 2, 4, 2, 2, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=4: 64.92@2 vs 64.92 us (0.0%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=4: 65.03@256 vs 66.18 us (1.7%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=4: 65.93@2 vs 65.93 us (0.0%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q5_K,     64, 2, 2, 5, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=5: 71.05@2 vs 71.05 us (0.0%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=5: 70.94@256 vs 71.41 us (0.7%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=5: 70.72@2 vs 70.72 us (0.0%) [NOT applied - revisit]
    CASE(GGML_TYPE_Q5_K,     64, 4, 2, 6, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_K,     64, 4, 2, 7, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q5_K,     64, 2, 2, 8, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=8: 72.49@2 vs 72.49 us (0.0%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=8: 72.49@256 vs 72.91 us (0.6%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=8: 73.02@2 vs 73.02 us (0.0%) [NOT applied - revisit]

    CASE(GGML_TYPE_Q6_K,     64, 4, 2, 6, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q6_K,     64, 4, 2, 7, 2, 8, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q6_K,     64, 2, 2, 8, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    // GAIN-NOTE I=per-shape-best: dense n=8: 87.34@1 vs 87.41 us (0.1%) [NOT applied - revisit]
    // GAIN-NOTE nthreads=per-shape-best: dense n=8: 87.01@256 vs 88.23 us (1.4%) [NOT applied - revisit]
    // GAIN-NOTE vdr=per-shape-best: dense n=8: 88.25@2 vs 88.25 us (0.0%) [NOT applied - revisit]

// ---------------------------------------------------------------------------------------------

    if (type == GGML_TYPE_IQ2_XXS && J > 5) { return ggml_cuda_mmvq_config(); }
    if (type == GGML_TYPE_IQ2_XS  && J > 5) { return ggml_cuda_mmvq_config(); }
    if (type == GGML_TYPE_IQ2_S   && J > 5) { return ggml_cuda_mmvq_config(); }
    if (type == GGML_TYPE_IQ3_XXS && J > 5) { return ggml_cuda_mmvq_config(); }
    if (type == GGML_TYPE_IQ3_S   && J > 4) { return ggml_cuda_mmvq_config(); }

    return ggml_cuda_mmvq_get_config_cdna2(type, J, k_mode);
}
