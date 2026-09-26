#!/bin/bash

# Activate conda environment
conda activate env_kidney_tumour

# Run simulation
python slice_position_simulation_ppln_real_tumour.py \
    --max_dim 50 \
    --n_growth_per_tumour 20 \
    --no-focal \
    > ./outputs/log_real_tumour_20per_tumour_maxdim50.log 2>&1 &

python slice_position_simulation_ppln_real_tumour.py \
    --max_dim 100 \
    --n_growth_per_tumour 20 \
    --no-focal \
    > ./outputs/log_real_tumour_20per_tumour_maxdim100.log 2>&1 &
wait

python slice_position_simulation_ppln_real_tumour.py \
    --max_dim 50 \
    --n_growth_per_tumour 20 \
    --focal \
    --cluster_strength 0.2 \
    > ./outputs/log_real_tumour_20per_tumour_focal_maxdim50_clst0dot2.log 2>&1 &

python slice_position_simulation_ppln_real_tumour.py \
    --max_dim 100 \
    --n_growth_per_tumour 20 \
    --focal \
    --cluster_strength 0.2 \
    > ./outputs/log_real_tumour_20per_tumour_focal_maxdim100_clst0dot2.log 2>&1 &

wait

python slice_position_simulation_ppln_real_tumour.py \
    --max_dim 50 \
    --n_growth_per_tumour 20 \
    --focal \
    --cluster_strength 1 \
    > ./outputs/log_real_tumour_20per_tumour_focal_maxdim50_clst1.log 2>&1 &

python slice_position_simulation_ppln_real_tumour.py \
    --max_dim 100 \
    --n_growth_per_tumour 20 \
    --focal \
    --cluster_strength 1 \
    > ./outputs/log_real_tumour_20per_tumour_focal_maxdim100_clst1.log 2>&1 &