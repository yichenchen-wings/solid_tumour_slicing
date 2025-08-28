import numpy as np
import pandas as pd

from voxelize_vol_utils import STR_XP, STR_YP, STR_Z_LOWER, STR_Z_UPPER, STR_ZP

def get_voxel_centres_cube_vol_for_sphr(r_continuous, n_cubes_per_dim):
    z = np.linspace(0,2*r_continuous, n_cubes_per_dim) # principle axis
    x = np.linspace(-r_continuous, r_continuous, n_cubes_per_dim) # left-right
    y = np.linspace(-r_continuous, r_continuous, n_cubes_per_dim) # front-back

    volx_dim_size = np.diff(x).mean()

    centre_z = r_continuous
    centre_x = 0
    centre_y = 0

    centre_xyz = np.array([centre_x, centre_y, centre_z])
    xp, yp, zp = np.meshgrid(x, y, z)
    xp = xp.flatten()
    yp = yp.flatten()
    zp = zp.flatten()

    xyz_all_voxl_centre = np.stack((xp, yp, zp), axis=-1)
    return xyz_all_voxl_centre, centre_xyz, volx_dim_size

def keep_voxel_centres_sphere_vol(xyz_all_voxl_centre, centre_xyz, volx_dim_size):
    selector = np.sqrt(((xyz_all_voxl_centre - centre_xyz)**2).sum(axis=-1)) <= 1
    xyz_sphere_cube_centre = xyz_all_voxl_centre[selector]
    cols_coords = [STR_XP, STR_YP, STR_ZP]
    df_xyz_sphere_voxl_centre = pd.DataFrame(xyz_sphere_cube_centre, columns=cols_coords)
    df_xyz_sphere_voxl_centre[STR_Z_UPPER] = df_xyz_sphere_voxl_centre[STR_ZP] + volx_dim_size/2
    df_xyz_sphere_voxl_centre[STR_Z_LOWER] = df_xyz_sphere_voxl_centre[STR_ZP] - volx_dim_size/2
    return df_xyz_sphere_voxl_centre, cols_coords

def get_voxel_centres_sphere_vol(r_continuous, n_cubes_per_dim):
    (
        xyz_all_voxl_centre, 
        centre_xyz, 
        volx_dim_size
    ) = get_voxel_centres_cube_vol_for_sphr(r_continuous, n_cubes_per_dim)
    (
        df_xyz_sphere_voxl_centre, 
        cols_coords
    ) = keep_voxel_centres_sphere_vol(xyz_all_voxl_centre, centre_xyz, volx_dim_size)
    return volx_dim_size, df_xyz_sphere_voxl_centre, cols_coords


class VoxelizedSphereTumour:
    def __init__(self, n_cubes_per_dim):
        self.n_cubes_per_dim = n_cubes_per_dim
        self.r_continuous = 1
        (
            self.volx_dim_size, 
            self.df_xyz_sphere_voxl_centre, 
            self.cols_coords
        ) = get_voxel_centres_sphere_vol(self.r_continuous, self.n_cubes_per_dim)
        self.n_voxl_in_sphere = self.df_xyz_sphere_voxl_centre.shape[0]

    def grow_viable_area(self, prop_vol_viable:float, volx_neighbourhood_bound=None, seed=None):
        rng = np.random.default_rng(seed=seed)
        assert prop_vol_viable <= 1
        n_cubes_select = int(self.n_voxl_in_sphere*prop_vol_viable)
        if volx_neighbourhood_bound is None:
            single_dim_dist = (self.volx_dim_size + self.volx_dim_size/2)
            neighbourhood_bound = ((single_dim_dist**2)*2)**0.5
        neighbourhood_bound = neighbourhood_bound # prevent rounding issues

        is_voxl_viable = np.zeros(self.n_voxl_in_sphere).astype(bool)
        if n_cubes_select == 0:
            return is_voxl_viable

        idx_selected = []
        idx_to_select = None
        all_nodes = [i for i in range(self.n_voxl_in_sphere)]
        for i in range(n_cubes_select):
            if not idx_to_select:
                idx_avail = np.array(all_nodes)
                idx_to_select = rng.choice(idx_avail, size=1)[0]
                coords_selected = self.df_xyz_sphere_voxl_centre.iloc[idx_to_select,:][self.cols_coords]
                all_nodes.remove(idx_to_select)
            else:
                idx_avail = np.array(all_nodes)
                coords_candidate = self.df_xyz_sphere_voxl_centre.iloc[idx_avail,:][self.cols_coords]
                dist = np.sqrt(np.square(coords_candidate - coords_selected.values).sum(axis=1))
                idx_avail = idx_avail[dist <= neighbourhood_bound]
                if len(idx_avail):
                    idx_to_select = rng.choice(idx_avail, size=1)[0]
                    coords_selected = self.df_xyz_sphere_voxl_centre.iloc[idx_to_select,:][self.cols_coords]
                    all_nodes.remove(idx_to_select)
                else: # if grown into a deadend with no further space to grow, start growing a separate volume
                    idx_avail = np.array(all_nodes)
                    idx_to_select = rng.choice(idx_avail, size=1)[0]
                    coords_selected = self.df_xyz_sphere_voxl_centre.iloc[idx_to_select,:][self.cols_coords]
                    all_nodes.remove(idx_to_select)
            idx_selected.append(idx_to_select)
        is_voxl_viable[idx_selected] = True
        return is_voxl_viable
    
    def evenly_slice_tumour(self, n_slices):
        min_max_dim = (self.df_xyz_sphere_voxl_centre[STR_Z_LOWER].min(), self.df_xyz_sphere_voxl_centre[STR_Z_UPPER].max())
        ends = ((min_max_dim[1] - min_max_dim[0])/n_slices)/2
        slice_loc_z = np.linspace(ends, min_max_dim[1]-ends, n_slices)
        is_voxl_in_slices = np.zeros(self.n_voxl_in_sphere).astype(bool)
        for i in slice_loc_z:
            selector = (
                i < self.df_xyz_sphere_voxl_centre[STR_Z_UPPER]
            ) & (
                i >= self.df_xyz_sphere_voxl_centre[STR_Z_LOWER]
            )
            is_voxl_in_slices = is_voxl_in_slices | selector
        return is_voxl_in_slices

    @staticmethod
    def est_percent_vol(is_voxl_viable, is_voxl_in_slices):
        subset = is_voxl_viable[is_voxl_in_slices]
        pred = subset.mean()
        return pred
    
    @staticmethod
    def true_percent_vol(is_voxl_viable):
        return is_voxl_viable.mean()