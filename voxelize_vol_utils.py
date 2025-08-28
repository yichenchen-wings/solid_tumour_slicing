import numpy as np
import pandas as pd

STR_Z_UPPER = 'z_upper'
STR_Z_LOWER = 'z_lower'
STR_XP = 'xp'
STR_YP = 'yp'
STR_ZP = 'zp'

def get_voxel_centres_cube_vol(n_cubes_per_dim):
    z = np.linspace(0, n_cubes_per_dim, n_cubes_per_dim+1).astype(int) # principle axis
    x = np.linspace(0, n_cubes_per_dim, n_cubes_per_dim+1).astype(int) # left-right
    y = np.linspace(0, n_cubes_per_dim, n_cubes_per_dim+1).astype(int) # front-back

    volx_dim_size = np.diff(x).mean()

    xp, yp, zp = np.meshgrid(x, y, z)
    xp = xp.flatten()
    yp = yp.flatten()
    zp = zp.flatten()

    xyz_all_voxl_centre = np.stack((xp, yp, zp), axis=-1)
    return xyz_all_voxl_centre, volx_dim_size


from scipy.ndimage import convolve, binary_fill_holes, binary_dilation, generate_binary_structure
from scipy.spatial import distance_matrix


def select_edge_in_slice(arr_slice, *args, **kwargs):
    structure = generate_binary_structure(2, 2) 
    x = binary_dilation(arr_slice, structure=structure)
    x = binary_fill_holes(x).astype(int)
    edge_on_2d = np.zeros(x.shape)
    fil = [
        [-1,-1,-1],
        [-1, 8,-1],
        [-1,-1,-1]
    ]
    idx_is_edge = np.where(convolve(x,fil, mode='constant') > 1)
    edge_on_2d[idx_is_edge] = 1
    return edge_on_2d, np.array(idx_is_edge).T

def close_edge(edge, edge_idx):
    open_ends = []
    non_open_edge = []
    for x,y in edge_idx:
        prev_x = x-1
        next_x = x+1
        prev_y = y-1
        next_y = y+1
        selector_neighbours = (
            edge_idx[:,0] >= prev_x
        ) & (
            edge_idx[:,0] <= next_x
        ) & (
            edge_idx[:,1] >= prev_y
        ) & (
            edge_idx[:,1] <= next_y
        ) & ~(
            (edge_idx[:,0] == x) & (edge_idx[:,1] == y)
        )
        neighbours = edge_idx[selector_neighbours]
        if any(neighbours[:, 0] == x):
            not_end = any(neighbours[:, 1] == y) or (
                any(neighbours[:, 1] < y) and any(neighbours[:, 1] > y)
            )
        elif any(neighbours[:, 1] == y):
            not_end = any(neighbours[:, 0] == x) or (
                any(neighbours[:, 0] < x) and any(neighbours[:, 0] > x)
            )
        else:
            not_end = any(neighbours[:, 0] < x) and any(neighbours[:, 0] > x)
        if not_end:
            non_open_edge.append(np.array([x,y]))
        else:
            open_ends.append(np.array([x,y]))
    open_ends = np.array(open_ends)
    non_open_edge = np.array(non_open_edge)

    
    edge_closed = edge.copy().astype(int)
    if len(open_ends) >= 2:

        paired = []
        pairs = []
        for i in range(open_ends.shape[0]):
            if i in paired:
                continue
            else:
                dist = distance_matrix(open_ends[[i],:], open_ends)[0]
                closest_idx = int(np.argsort(dist)[1])
                pairs.append((i, closest_idx))
                paired.append(i)
                paired.append(closest_idx)
        del paired

        for i in pairs:
            start = open_ends[i[0]]
            end = open_ends[i[1]]
            if start[0] != end[0]:
                x_idx = 0
                y_idx = 1
            else:
                x_idx = 1
                y_idx = 0

            grad = (end[y_idx] - start[y_idx])/(end[x_idx] - start[x_idx])
            intercept = start[y_idx] - grad*start[x_idx]
            min_x = min([start[x_idx]+1, end[x_idx]])
            max_x = max([start[x_idx]+1, end[x_idx]])

            gap_xs = np.array([i for i in range(min_x, max_x)])
            gap_ys = np.round(gap_xs*grad + intercept).astype(int)

            coords_gapfill = np.array([gap_xs, gap_ys]).T.astype(int)

            edge_closed[coords_gapfill[:,x_idx], coords_gapfill[:,y_idx]] = 1

    edge_closed_idx = np.array(np.where(edge_closed)).T
    return edge_closed, edge_closed_idx

def select_edge_per_slice(arr_slice):
    edge, edge_idx = select_edge_in_slice(arr_slice)
    edge_closed, edge_closed_idx = close_edge(edge, edge_idx)
    return edge_closed

def select_edge_in_vol(arr_vol):
    out = []
    for i in range(arr_vol.shape[-1]):
        out.append(select_edge_per_slice(arr_vol[:,:,i]))
    return np.stack(out, axis=-1)


