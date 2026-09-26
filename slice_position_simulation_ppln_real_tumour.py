# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# %%
# args

import argparse

parser = argparse.ArgumentParser()

parser.add_argument(
    "--max_dim",
    type=int,
    help="Maximum dimension. Default: 50"
)

parser.add_argument(
    "--n_growth_per_tumour",
    type=int,
    help="Number of growth simulations per tumour. Default: 1"
)

parser.add_argument(
    "--display_pbar",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="Display progress bar. Default: False"
)

parser.add_argument(
    "--print_per_n",
    type=int,
    default=20,
    help="Print every N iterations. Default: 20"
)

parser.add_argument(
    "--focal",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="Use focal mode. Default: False"
)

parser.add_argument(
    "--cluster_strength",
    type=float,
    default=0,
    help="Print every N iterations. Default: 20"
)

args = parser.parse_args()

max_dim = args.max_dim
N_growth_per_tumour = args.n_growth_per_tumour
display_pbar = args.display_pbar
print_per_n = args.print_per_n
cluster_strength = args.cluster_strength
FOCAL = args.focal
####

DIR_INPUTS_VOXL_REAL = f'./real_tumour_vol/tumour_voxelized_scaleless_dfs_maxdim{max_dim}/'

print(f'Experimental settings:', flush=True)
print(f'FOCAL: {FOCAL}', flush=True)
print(f'FOCAL__cluster_strength: {cluster_strength}', flush=True)
print(f'max_dim: {max_dim}', flush=True)
print(f'N_growth_per_tumour: {N_growth_per_tumour}', flush=True)
print('voxelized tumour directory:', DIR_INPUTS_VOXL_REAL, flush=True)
# %%
list_real_tumour_ids = [
    i.split('.')[0] for i in os.listdir(DIR_INPUTS_VOXL_REAL)
    if i.split('.')[0] not in [
        'case_00520_vol01'
    ] and not i.startswith('RCC')
]
list_real_tumour_ids = sorted(list_real_tumour_ids)
n_real_tumours = len(list_real_tumour_ids)

# %%
suffix = [ # please comment out non-needed options
    # 'melanoma',
    # 'reverse_melanoma',
    'uniform'
    # 'excellent'
    # 'poor'
]
assert len(suffix) == 1
suffix = suffix[0]

# %%
from collections import OrderedDict

cat_right_close_fract_viable = OrderedDict(
    [
        ('pCR', (-0.01, 0)),
        ('near pCR', (0, 0.1)),
        ('pPR', (0.1, 0.5)),
        ('pNR', (0.5, 1)),
    ]
)
if suffix == 'melanoma':
    cat_ppln_prop = OrderedDict(
        [
            ('pCR', 0.397),
            ('near pCR', 0.111),
            ('pPR', 0.143),
            ('pNR', 0.349),
        ]
    )
elif suffix == 'reverse_melanoma':
    cat_ppln_prop = OrderedDict(
        [
            ('pCR',0.111),
            ('near pCR',  0.397),
            ('pPR', 0.349),
            ('pNR', 0.143),
        ]
    )
elif suffix == 'excellent':
    cat_ppln_prop = OrderedDict(
        [
            ('pCR',0.50),
            ('near pCR',  0.25),
            ('pPR', 0.125),
            ('pNR', 0.125),
        ]
    )
elif suffix == 'poor':
    cat_ppln_prop = OrderedDict(
        [
            ('pCR',0.125),
            ('near pCR',  0.125),
            ('pPR', 0.25),
            ('pNR', 0.5),
        ]
    )
elif suffix == 'uniform':
    cat_right_close_fract_viable = OrderedDict(
    [
        ('uniform', (0, 1)),
    ]
)
    cat_ppln_prop = OrderedDict(
        [
            ('uniform', 1)
        ]
    )
else:
    raise ValueError(f'option {suffix} does not exist')

cat_ppln_prop = pd.Series(cat_ppln_prop)

# %%
N_iter = n_real_tumours*N_growth_per_tumour



if FOCAL:
    cluster_strength_suffic = str(cluster_strength).replace('.','dot')
    output_file = f'./outputs/df_sim_results_voxel_{N_iter}_samples_{suffix}_real_focal_maxdim{max_dim}_clst{cluster_strength_suffic}.csv'
else:
    output_file = f'./outputs/df_sim_results_voxel_{N_iter}_samples_{suffix}_real_maxdim{max_dim}.csv'
print(f'Output will be saved to {output_file}', flush=True)

cat_ppln_n = (cat_ppln_prop*N_iter).astype(int)
try:
    assert cat_ppln_n.sum() == N_iter
except AssertionError:
    cat_ppln_n['near pCR'] = N_iter - cat_ppln_n.loc[cat_ppln_n.index != 'near pCR'].sum()


# %%
rng = np.random.default_rng(seed=42)

# %%
prop_viable_truth_sample = []
truth_cat_sample = []
for cat, (lower, upper) in cat_right_close_fract_viable.items():
    if lower < 0: lower = 0
    width = upper - lower
    n_sample = cat_ppln_n[cat]
    prop_viable_truth = (1-rng.random(size=n_sample))*width + lower
    prop_viable_truth_sample.append(prop_viable_truth)
    truth = [cat]*n_sample
    truth_cat_sample += truth
prop_viable_truth_sample = np.concatenate(prop_viable_truth_sample)
truth_cat_sample = np.array(truth_cat_sample)

# %%
assert all(
    [
        (cat_right_close_fract_viable[k][0] < v) and (cat_right_close_fract_viable[k][1] >= v) 
        for k,v in zip(truth_cat_sample, prop_viable_truth_sample)
    ]
)

# %% [markdown]
# ## Voxelized

# %%
from voxelized_real_vol import VoxelizedRealTumour, STR_XP, STR_YP, STR_ZP

# %%
shuffled_ids = np.array(list_real_tumour_ids*N_growth_per_tumour)
rng.shuffle(shuffled_ids)

shuffled_truth_cat_sample = np.array([i for i in zip(truth_cat_sample, prop_viable_truth_sample)])
rng.shuffle(shuffled_truth_cat_sample)

shuffled_truth_cat_sample, shuffled_prop_viable_truth_sample = zip(*shuffled_truth_cat_sample)
shuffled_prop_viable_truth_sample = [float(x) for x in shuffled_prop_viable_truth_sample]

iter_params = [
    i for i in 
    zip(
        shuffled_truth_cat_sample, 
        shuffled_prop_viable_truth_sample,
        shuffled_ids
    )
]

# %%
rng = np.random.default_rng(seed=42)
from multiprocessing import Pool, cpu_count
cpu_count()

# %%

import tqdm
results_all = []
df_sim_results = []

def grow_cut_tumour_seed_in(x):
    tumour_id, seed, truth_cat, prop_vol_viable = x

    df_xyz_tumour_voxl_centre = pd.read_csv(os.path.join(DIR_INPUTS_VOXL_REAL, f'{tumour_id}.csv'))
    tumour = VoxelizedRealTumour(df_xyz_tumour_voxl_centre=df_xyz_tumour_voxl_centre)
    if not FOCAL:
        is_voxl_viable = tumour.grow_viable_area(prop_vol_viable=prop_vol_viable, seed=seed)
    else:
        is_voxl_viable = tumour.grow_viable_area_focal(
            prop_vol_viable=prop_vol_viable, 
            cluster_strength=cluster_strength,
            seed=seed
        )
    rows = []
    for n_slices in [1, 3, 5, 10, 20]:
        is_voxl_in_slices = tumour.evenly_slice_tumour(n_slices=n_slices)
        prop_vol_viable = tumour.est_percent_vol(is_voxl_in_slices=is_voxl_in_slices, is_voxl_viable=is_voxl_viable)
        row = {
            'truth_cat':truth_cat,
            'prop_vol_viable':prop_vol_viable,
            'seed':seed,
            'truth':tumour.true_percent_vol(is_voxl_viable),
            'pred':tumour.est_percent_vol(is_voxl_viable, is_voxl_in_slices),
            'n_slices':n_slices,
            'tumour_id':tumour_id,
        }
        rows.append(row)
    return rows


from datetime import datetime
time_start = datetime.now()
print(f'Starting simulation at {time_start}', flush=True)

if display_pbar:
    pbar = [None] 
    def callback(res):
        df_sim_results.append(res)
        if pbar[0] is None:
            pbar[0] = tqdm.tqdm(total=N_iter)
        pbar[0].update()
else:
    def callback(res):
        df_sim_results.append(res)
        if len(df_sim_results) % print_per_n == 0:
            end_time = datetime.now()
            time_elapsed = end_time - time_start
            print(f'{end_time}: Completed {len(df_sim_results)} of {N_iter} simulations in {time_elapsed}', flush=True)


with Pool(cpu_count()//3) as p:
    for seed, (truth_cat, prop_vol_viable, tumour_id) in enumerate(iter_params):
        x = (tumour_id, seed, truth_cat, prop_vol_viable)
        p.apply_async(grow_cut_tumour_seed_in, (x,), callback=callback)
    p.close()
    p.join()

if display_pbar:
    if pbar[0] is not None:
        pbar[0].close()
results_all += [j for i in df_sim_results for j in i] 
    

df_sim_results = pd.DataFrame(results_all)
df_sim_results.to_csv(output_file)
# %%



