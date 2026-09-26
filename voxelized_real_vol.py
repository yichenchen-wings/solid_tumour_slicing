import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
import SimpleITK as sitk
from copy import deepcopy

import open3d as o3d
import plotly.graph_objects as go
from scipy.ndimage import  binary_fill_holes, label
from matplotlib import pyplot as plt

from voxelize_vol_utils import STR_XP, STR_YP, STR_Z_LOWER, STR_Z_UPPER, STR_ZP
from voxelize_vol_utils import select_edge_in_vol


def load_nii_mask_with_sitk(path_niigz):
    image = sitk.ReadImage(path_niigz)
    d_spacing, h_spacing, w_spacing = image.GetSpacing()
    img_arr = sitk.GetArrayFromImage(image) # h, w, d
    return img_arr, (h_spacing, w_spacing, d_spacing)

def get_edge_coords_from_mask(mask_arr, x_spacing, y_spacing, z_spacing):
    X, Y, Z = np.mgrid[:mask_arr.shape[0], :mask_arr.shape[1], :mask_arr.shape[2]]
    X = X*x_spacing
    Y = Y*y_spacing
    Z = Z*z_spacing


    img_arr_edge_in_vol = select_edge_in_vol(mask_arr).astype(bool)
    X_edge_points = X[img_arr_edge_in_vol].flatten()
    Y_edge_points = Y[img_arr_edge_in_vol].flatten()
    Z_edge_points = Z[img_arr_edge_in_vol].flatten()

    edge_points_coord = np.stack((X_edge_points, Y_edge_points, Z_edge_points), axis=-1) # N x 3
    return edge_points_coord

def downsample_edge_coords(edge_points_coord, max_order=3):
    magnitude = np.floor(np.log10(edge_points_coord.shape[0]))
    if magnitude > max_order:
        down_sample = int(10**(magnitude-max_order))
    else:
        down_sample = 1
    edge_points_coord = edge_points_coord[::down_sample,:] 
    return edge_points_coord

class MaskToVolVoxlIntrpltor:
    def __init__(self, mask_arr, h_spacing, w_spacing, d_spacing, max_order_intrp_in=3):
        self.mask_arr = mask_arr # binary array with shape H, W, D
        self.is_shape_variable = self.prep_is_shape_variable()
        self.mask_arr_h_spacing = h_spacing
        self.mask_arr_w_spacing = w_spacing
        self.mask_arr_d_spacing = d_spacing

        edge_points_coord = self.prep_mask_surf_coords()

        self.max_order_intrp_in = max_order_intrp_in
        self.pcd_mask_surf = o3d.geometry.PointCloud()
        self.pcd_mask_surf.points = o3d.utility.Vector3dVector(edge_points_coord)

        df_xyz_load = pd.DataFrame(np.asarray(self.pcd_mask_surf.points), columns=['x', 'y', 'z'])
        if df_xyz_load.nunique().min() < 30:
            self.surf_reconstr_depth = 3
        else:
            self.surf_reconstr_depth = min(df_xyz_load.nunique().min()//4, 9) - 2*int(self.is_shape_variable)
            self.surf_reconstr_depth = max(self.surf_reconstr_depth, 3)

    def prep_is_shape_variable(self):
        frac_ave_per_slice_var = []

        mask_where_coords = np.array(np.where(self.mask_arr)).T
        h_nunique = len(np.unique(mask_where_coords[:,0]))
        w_nunique = len(np.unique(mask_where_coords[:,1]))
        d_nunique = len(np.unique(mask_where_coords[:,2]))

        which_axis_least_slices = np.argmin([h_nunique, w_nunique, d_nunique])
        if which_axis_least_slices == 0:
            axis_order = [0, 1, 2]
        elif which_axis_least_slices == 1:
            axis_order = [1, 0, 2]
        else:
            axis_order = [2, 0, 1]

        mask_arr = np.permute_dims(self.mask_arr, axis_order)

        for i, j in zip(
            range(mask_arr.shape[0]-1), 
            range(1, self.mask_arr.shape[0])
        ):
            ave_arr_slices = (self.mask_arr[j,:,:].sum() + self.mask_arr[i,:,:].sum())/2
            frac_ave_per_slice_var.append(
                (self.mask_arr[j,:,:]  != self.mask_arr[i,:,:]).sum()/ave_arr_slices
            )
        frac_ave_per_slice_var = np.array(frac_ave_per_slice_var)

        is_shape_variable = np.mean(frac_ave_per_slice_var) > 0.2
        return is_shape_variable


    def prep_mask_surf_coords(self):
        edge_points_coord = get_edge_coords_from_mask(
            self.mask_arr, 
            self.mask_arr_h_spacing, 
            self.mask_arr_w_spacing, 
            self.mask_arr_d_spacing
        )
        edge_points_coord = downsample_edge_coords(edge_points_coord, max_order=3)
        return edge_points_coord

    def plot_pcd_mask_surf(self):
        df_xyz_load = pd.DataFrame(np.asarray(self.pcd_mask_surf.points), columns=['x', 'y', 'z'])
        fig = go.Figure(data=[
            go.Scatter3d(
                x=df_xyz_load['x'],
                y=df_xyz_load['y'],
                z=df_xyz_load['z'],
                mode='markers', 
                marker_size=1, 
                marker_color='grey'
            ),
        ])
        return fig

    def get_surface(self):
        # Estimate normals
        self.pcd_mask_surf.estimate_normals()
        self.pcd_mask_surf.orient_normals_consistent_tangent_plane(30)

        # Poisson reconstruction
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            self.pcd_mask_surf, depth=self.surf_reconstr_depth
        )
        return mesh
    
    def plot_surface_unsmoothed(self, surf_mesh):
        df_xyz_load = pd.DataFrame(np.asarray(self.pcd_mask_surf.points), columns=['x', 'y', 'z'])
    
        vertices = np.asarray(surf_mesh.vertices)
        triangles = np.asarray(surf_mesh.triangles)

        # Create Plotly mesh
        fig = go.Figure(data=[
            go.Mesh3d(
                x=vertices[:, 0],
                y=vertices[:, 1],
                z=vertices[:, 2],
                i=triangles[:, 0],
                j=triangles[:, 1],
                k=triangles[:, 2],
                color='lightblue',
                opacity=1.0,
                lighting=dict(ambient=0.5, diffuse=0.8, specular=0.5),
                lightposition=dict(x=100, y=100, z=100)
            )
        ])

        fig = fig.add_scatter3d(x=df_xyz_load['x'], y=df_xyz_load['y'], z=df_xyz_load['z'], mode='markers', 
                marker_size=1, marker_color='grey')

        fig.update_layout(scene_aspectmode='data')
        return fig

    def get_smooth_surface_unitscale(self, surf_mesh):
        mesh_smoothed = deepcopy(surf_mesh)
        # convert to unit scale
        mesh_smoothed.scale(
            1 / np.max(mesh_smoothed.get_max_bound() - mesh_smoothed.get_min_bound()),
            center=mesh_smoothed.get_center()
        )

        # smooth the surface
        mesh_smoothed = mesh_smoothed.filter_smooth_simple(number_of_iterations=1)
        mesh_smoothed.compute_vertex_normals()
        return mesh_smoothed
    
    def plot_surface_smooth_unitscale(self, surf_mesh):
    
        vertices = np.asarray(surf_mesh.vertices)
        triangles = np.asarray(surf_mesh.triangles)

        # Create Plotly mesh
        fig = go.Figure(data=[
            go.Mesh3d(
                x=vertices[:, 0],
                y=vertices[:, 1],
                z=vertices[:, 2],
                i=triangles[:, 0],
                j=triangles[:, 1],
                k=triangles[:, 2],
                color='lightblue',
                opacity=1.0,
                lighting=dict(ambient=0.5, diffuse=0.8, specular=0.5),
                lightposition=dict(x=100, y=100, z=100)
            )
        ])

        fig.update_layout(scene_aspectmode='data')
        return fig
    
    def get_grid_coords_surface(self, surf_mesh, n_voxel_max_dim):
        surface_voxels = o3d.geometry.VoxelGrid.create_from_triangle_mesh(surf_mesh, voxel_size=1/n_voxel_max_dim)
        surface_voxels = surface_voxels.get_voxels()
        surf_grid_coords = np.array([i.grid_index for i in surface_voxels])
        return surf_grid_coords
    
    def get_vol_from_surf_coords(self, surf_grid_coords):
        cuboid_size = int(np.ceil(np.max(surf_grid_coords)))+1
        cuboid = np.zeros((cuboid_size, cuboid_size, cuboid_size))
        cuboid[tuple(surf_grid_coords.T)] = 1
        for slice_idx in range(cuboid.shape[-1]):
            x = cuboid[:,:,slice_idx]
            x = binary_fill_holes(x).astype(int)
            cuboid[:,:,slice_idx] = x

        # sometimes surface reconstruction creates tiny detached volumnes
        # remove them from the final mask by selecting only the biggest continuous volume
        structure = np.ones((3, 3, 3)) 
        labeled, ncomponents = label(cuboid, structure)

        max_size = -np.inf
        max_size_component = None
        for i in range(1, ncomponents+1):
            size = (labeled == i).sum()
            if size > max_size:
                max_size = size
                max_size_component = i
            else:
                continue

        cuboid = labeled == max_size_component
        selected_vol_idx = np.where(cuboid)
        selected_vol_idx = np.array(selected_vol_idx).T

        cols_coords = [STR_XP, STR_YP, STR_ZP]
        df_xyz_tumour_voxl_centre = pd.DataFrame(selected_vol_idx, columns=cols_coords)
        df_xyz_tumour_voxl_centre[STR_Z_UPPER] = df_xyz_tumour_voxl_centre[STR_ZP] + 1/2
        df_xyz_tumour_voxl_centre[STR_Z_LOWER] = df_xyz_tumour_voxl_centre[STR_ZP] - 1/2
        return cuboid, df_xyz_tumour_voxl_centre
    
    def plot_crosssec_vol_from_interp_cuboid(self, cuboid):
        cuboid_dim = cuboid.shape[-1]

        grid_dim = int(np.round(np.sqrt(cuboid_dim)))
        fig, axes = plt.subplots(grid_dim,grid_dim, figsize=(10,10))
        axes = axes.flatten()

        for slice, ax in zip(
            np.permute_dims(cuboid[:,:,::], (2, 0, 1)),
            axes
        ):
            ax.imshow(slice, vmin=0, vmax=1)
            ax.axis('off')
        return fig


class VoxelizedRealTumour:
    def __init__(self, df_xyz_tumour_voxl_centre):
        self.df_xyz_tumour_voxl_centre = df_xyz_tumour_voxl_centre
        self.n_voxl_in_tumour = self.df_xyz_tumour_voxl_centre.shape[0]
        self.cols_coords = [STR_XP, STR_YP, STR_ZP]
        
        h_nunique = self.df_xyz_tumour_voxl_centre[STR_XP].nunique()
        w_nunique = self.df_xyz_tumour_voxl_centre[STR_YP].nunique()
        d_nunique = self.df_xyz_tumour_voxl_centre[STR_ZP].nunique()
        which_axis_max_slices = np.argmax([h_nunique, w_nunique, d_nunique])
        if which_axis_max_slices == 0:
            self.axis_order = [0, 1, 2]
        elif which_axis_max_slices == 1:
            self.axis_order = [1, 0, 2]
        else:
            self.axis_order = [2, 0, 1]
        self.col_longest_dim_lower = 'longest_dim_low'
        self.df_xyz_tumour_voxl_centre[self.col_longest_dim_lower] = self.df_xyz_tumour_voxl_centre[
            self.cols_coords[self.axis_order[0]]
        ] - 0.5
        self.col_longest_dim_upper = 'longest_dim_upper'
        self.df_xyz_tumour_voxl_centre[self.col_longest_dim_upper] = self.df_xyz_tumour_voxl_centre[
            self.cols_coords[self.axis_order[0]]
        ] + 0.5

        self.min_max_longest_dim = (
            self.df_xyz_tumour_voxl_centre[self.col_longest_dim_lower].min(), 
            self.df_xyz_tumour_voxl_centre[self.col_longest_dim_upper].max()
        )


        self.df_xyz_tumour_voxl_centre

    def grow_viable_area(
        self,
        prop_vol_viable: float,
        volx_neighbourhood_bound=None,
        seed=None,
    ):
        rng = np.random.default_rng(seed)

        assert 0 <= prop_vol_viable <= 1

        n_voxels = self.n_voxl_in_tumour
        n_select = int(n_voxels * prop_vol_viable)

        is_voxl_viable = np.zeros(n_voxels, dtype=bool)

        if n_select == 0:
            return is_voxl_viable

        neighbourhood_bound = (
            1
            if volx_neighbourhood_bound is None
            else volx_neighbourhood_bound
        )

        # Convert coordinates to NumPy once
        coords = self.df_xyz_tumour_voxl_centre[
            self.cols_coords
        ].to_numpy()

        # p=np.inf corresponds to your original:
        # max(abs(coord difference)) <= neighbourhood_bound
        tree = cKDTree(coords)

        available = np.ones(n_voxels, dtype=bool)
        selected = np.empty(n_select, dtype=np.int64)

        current_idx = None

        for i in range(n_select):

            if current_idx is None:
                candidates = np.flatnonzero(available)
                new_idx = rng.choice(candidates)

            else:
                # Find only spatial neighbours of current voxel
                candidates = np.asarray(
                    tree.query_ball_point(
                        coords[current_idx],
                        r=neighbourhood_bound,
                        p=np.inf,
                    ),
                    dtype=np.int64,
                )

                # Remove already-selected voxels
                candidates = candidates[available[candidates]]

                if candidates.size == 0:
                    # Dead end: start a separate region
                    candidates = np.flatnonzero(available)

                new_idx = rng.choice(candidates)

            selected[i] = new_idx
            available[new_idx] = False
            current_idx = new_idx

        is_voxl_viable[selected] = True

        return is_voxl_viable

    def grow_viable_area_focal(
        self,
        prop_vol_viable: float,
        volx_neighbourhood_bound=None,
        preference_bound=1,
        cluster_strength=0,
        seed=None,
    ):
        rng = np.random.default_rng(seed)

        assert 0 <= prop_vol_viable <= 1
        assert 0 <= cluster_strength <= 1

        n_voxels = self.n_voxl_in_tumour
        n_select = int(n_voxels * prop_vol_viable)

        is_voxl_viable = np.zeros(n_voxels, dtype=bool)

        if n_select == 0:
            return is_voxl_viable

        neighbourhood_bound = (
            1.5
            if volx_neighbourhood_bound is None
            else volx_neighbourhood_bound
        )

        # ------------------------------------------------------------
        # 1. Coordinates + spatial tree
        # ------------------------------------------------------------
        coords = self.df_xyz_tumour_voxl_centre[
            self.cols_coords
        ].to_numpy()

        tree = cKDTree(coords)

        # ------------------------------------------------------------
        # 2. Preference-region information
        # ------------------------------------------------------------
        pref_total = tree.query_ball_point(
            coords,
            r=preference_bound,
            p=np.inf,
            return_length=True,
        )

        pref_selected = np.zeros(
            n_voxels,
            dtype=np.int32,
        )

        # ------------------------------------------------------------
        # 3. Neighbourhood information
        # ------------------------------------------------------------
        neighbourhood_total = tree.query_ball_point(
            coords,
            r=neighbourhood_bound,
            p=np.inf,
            return_length=True,
        )

        neighbourhood_selected = np.zeros(
            n_voxels,
            dtype=np.int32,
        )

        # ------------------------------------------------------------
        # 4. State
        # ------------------------------------------------------------
        available = np.ones(n_voxels, dtype=bool,)

        selected_indices = np.empty(
            n_select,
            dtype=np.int64,
        )

        current_idx = None

        # ------------------------------------------------------------
        # Helper: choose candidate according to focal preference
        # ------------------------------------------------------------
        def choose_candidate(candidates):
            power = 3*cluster_strength + 1

            weights = (
                pref_selected[candidates] / pref_total[candidates]
            )**power
            weight_sum = weights.sum()

            if weight_sum > 0:
                return rng.choice(candidates,p=weights / weight_sum)

            return rng.choice(candidates)

        # ------------------------------------------------------------
        # 5. Grow region
        # ------------------------------------------------------------
        for i in range(n_select):

            if current_idx is None:

                candidates = np.flatnonzero(available)
                new_idx = rng.choice(candidates)

            else:

                # ----------------------------------------------------
                # Continue current random walk
                # ----------------------------------------------------
                candidates = np.asarray(
                    tree.query_ball_point(
                        coords[current_idx],
                        r=neighbourhood_bound,
                        p=np.inf,
                    ),
                    dtype=np.int64,
                )

                candidates = candidates[
                    available[candidates]
                ]

                if candidates.size > 0:

                    new_idx = choose_candidate(candidates)

                else:

                    # ------------------------------------------------
                    # DEAD END
                    #
                    # 1. First try to fill enclosed holes.
                    # ------------------------------------------------
                    holes = np.flatnonzero(
                        available
                        & (
                            neighbourhood_selected == (neighbourhood_total - 1)
                        )
                    )

                    if holes.size > 0:

                        new_idx = rng.choice(holes)

                    else:

                        # --------------------------------------------
                        # 2. Decide whether to restart from the
                        #    existing growth boundary.
                        #
                        # Selected boundary voxels satisfy:
                        #
                        # neighbourhood_selected < neighbourhood_total
                        #
                        # because at least one voxel in their local
                        # neighbourhood is still unselected.
                        # --------------------------------------------
                        selected_mask = ~available

                        boundary = np.flatnonzero(
                            selected_mask
                            & (
                                neighbourhood_selected< neighbourhood_total
                            )
                        )

                        restart_from_boundary = (
                            (boundary.size > 0) and (rng.random() <= cluster_strength)
                        )

                        if restart_from_boundary:

                            # Pick an existing boundary point from which
                            # to initiate the new random walk.
                            restart_idx = rng.choice(boundary)

                            candidates = np.asarray(
                                tree.query_ball_point(
                                    coords[restart_idx],
                                    r=neighbourhood_bound,
                                    p=np.inf,
                                ),
                                dtype=np.int64,
                            )

                            candidates = candidates[
                                available[candidates]
                            ]

                            new_idx = choose_candidate(candidates)

                        else:

                            # ----------------------------------------
                            # Start a genuinely disconnected focus.
                            # ----------------------------------------
                            candidates = np.flatnonzero(available)
                            new_idx = rng.choice(candidates)

            # --------------------------------------------------------
            # 6. Mark selected
            # --------------------------------------------------------
            selected_indices[i] = new_idx
            available[new_idx] = False

            # --------------------------------------------------------
            # 7. Update focal-preference counts
            # --------------------------------------------------------
            affected_pref = tree.query_ball_point(
                coords[new_idx],
                r=preference_bound,
                p=np.inf,
            )

            pref_selected[affected_pref] += 1

            # --------------------------------------------------------
            # 8. Update neighbourhood counts
            # --------------------------------------------------------
            affected_neighbours = tree.query_ball_point(
                coords[new_idx],
                r=neighbourhood_bound,
                p=np.inf,
            )

            neighbourhood_selected[
                affected_neighbours
            ] += 1

            current_idx = new_idx

        is_voxl_viable[selected_indices] = True

        return is_voxl_viable
    
    def evenly_slice_tumour(self, n_slices):
        ends = ((self.min_max_longest_dim [1] - self.min_max_longest_dim[0])/n_slices)/2
        slice_loc_xyz_longest = np.linspace(ends, self.min_max_longest_dim[1]-ends, n_slices)
        is_voxl_in_slices = np.zeros(self.n_voxl_in_tumour).astype(bool)
        for i in slice_loc_xyz_longest:
            selector = (
                i < self.df_xyz_tumour_voxl_centre[self.col_longest_dim_upper]
            ) & (
                i >= self.df_xyz_tumour_voxl_centre[self.col_longest_dim_lower]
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
