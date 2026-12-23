import copy
import logging
import numpy as np
import pandas as pd
import scipy.linalg
import scipy.optimize
import scipy.integrate
import scipy.sparse
import scipy.sparse.linalg
from numba import njit, prange
from numba.types import float64, int64, uint32, uint16, uint8, boolean, UniTuple, Tuple, List, DictType, void
import pipedream_solver.geometry
import pipedream_solver.ngeometry
import pipedream_solver.storage
import pipedream_solver.visualization
from pipedream_solver.callbacks import BaseCallback
#from pipedream_solver.nsuperlink import nSuperLink
from pipedream_solver._vsuperlink import *
from pipedream_solver.vdiagnostics import ErrorTracker, ConvergenceTracker, VolumeTracker

console = logging.StreamHandler()
console.setLevel(logging.WARNING)

class vSuperLink():
    """
    Numba implementation of SUPERLINK hydraulic solver, as described in:

    Ji, Z. (1998). General Hydrodynamic Model for Sewer/Channel Network Systems.
    Journal of Hydraulic Engineering, 124(3), 307–315.
    doi: 10.1061/(asce)0733-9429(1998)124:3(307)

    Inputs:
    -----------
    superlinks: pd.DataFrame
        Table containing all superlinks in the network along with their attributes.
        The following fields are required:

        |------------+-------+------+-----------------------------------------------------------|
        | Field      | Type  | Unit | Description                                               |
        |------------+-------+------+-----------------------------------------------------------|
        | id         | int   |      | Integer id for the superlink                              |
        | name       | str   |      | Name of the superlink                                     |
        | sj_0       | int   |      | Index of the upstream superjunction                       |
        | sj_1       | int   |      | Index of the downstream superjunction                     |
        | in_offset  | float | m    | Offset of superlink invert above upstream superjunction   |
        | out_offset | float | m    | Offset of superlink invert above downstream superjunction |
        | C_uk       | float | -    | Upstream discharge coefficient                            |
        | C_dk       | float | -    | Downstream discharge coefficient                          |
        |------------+-------+------+-----------------------------------------------------------|

        If internal links and junctions are provided (arguments 3 and 4), the following
        fields are required:

        |-------+------+------+------------------------------------------|
        | Field | Type | Unit | Description                              |
        |-------+------+------+------------------------------------------|
        | j_0   | int  |      | Index of first junction inside superlink |
        | j_1   | int  |      | Index of last junction inside superlink  |
        |-------+------+------+------------------------------------------|

        If internal links and junctions are not provided (arguments 3 and 4), the following
        fields are required:

        |-------+-------+-------+------------------------------------------------------|
        | Field | Type  | Unit  | Description                                          |
        |-------+-------+-------+------------------------------------------------------|
        | dx    | float | m     | Length of superlink                                  |
        | n     | float | -     | Manning's roughness coefficient for superlink        |
        | shape | str   |       | Cross-sectional geometry type (see geometry module)  |
        | g1    | float | m     | First dimension of cross-sectional geometry          |
        | g2    | float | m     | Second dimension of cross-sectional geometry         |
        | g3    | float | m     | Third dimension of cross-sectional geometry          |
        | g4    | float | m     | Fourth dimension of cross-sectional geometry         |
        | Q_0   | float | m^3/s | Initial flow in internal links                       |
        | h_0   | float | m     | Initial depth in internal junctions                  |
        | A_s   | float | m     | Surface area of internal junctions                   |
        | ctrl  | bool  |       | Indicates presence of control structure in superlink |
        | A_c   | float | m^2   | Cross-sectional area of internal control structure   |
        | C     | float | -     | Discharge coefficient of internal control structure  |
        |-------+-------+-------+------------------------------------------------------|

    superjunctions: pd.DataFrame
        Table containing all superjunctions in the network along with their attributes.
        The following fields are required:

        |-----------+-------+------+-------------------------------------------------------|
        | Field     | Type  | Unit | Description                                           |
        |-----------+-------+------+-------------------------------------------------------|
        | id        | int   |      | Integer id for superjunction                          |
        | name      | str   |      | Name of superjunction                                 |
        | z_inv     | float | m    | Elevation of bottom of superjunction                  |
        | h_0       | float | m    | Initial depth in superjunction                        |
        | bc        | bool  |      | Indicates boundary condition at superjunction         |
        | storage   | str   |      | Storage type: `functional` or `tabular`               |
        | a         | float | m    | `a` value in function relating surface area and depth |
        | b         | float | -    | `b` value in function relating surface area and depth |
        | c         | float | m^2  | `c` value in function relating surface area and depth |
        | max_depth | float | m    | Maximum depth allowed at superjunction                |
        |-----------+-------+------+-------------------------------------------------------|

    links: pd.DataFrame (optional)
        Table containing all links in the network along with their attributes.
        Note that if links and junction are not supplied, they will automatically be
        generated at even intervals within each superlink.
        The following fields are required:

        |-------+-------+-------+-----------------------------------------------------|
        | Field | Type  | Unit  | Description                                         |
        |-------+-------+-------+-----------------------------------------------------|
        | j_0   | int   |       | Index of upstream junction                          |
        | j_1   | int   |       | Index of downstream junction                        |
        | k     | int   |       | Index of containing superlink                       |
        | dx    | float | m     | Length of link                                      |
        | n     | float | -     | Manning's roughness coefficient for link            |
        | shape | str   |       | Cross-sectional geometry type (see geometry module) |
        | g1    | float | m     | First dimension of cross-sectional geometry         |
        | g2    | float | m     | Second dimension of cross-sectional geometry        |
        | g3    | float | m     | Third dimension of cross-sectional geometry         |
        | g4    | float | m     | Fourth dimension of cross-sectional geometry        |
        | Q_0   | float | m^3/s | Initial flow in internal links                      |
        | h_0   | float | m     | Initial depth in internal junctions                 |
        | A_s   | float | m     | Surface area of internal junctions                  |
        | ctrl  | bool  |       | Indicates presence of control structure in link     |
        | A_c   | float | m^2   | Cross-sectional area of internal control structure  |
        | C     | float | -     | Discharge coefficient of internal control structure |
        |-------+-------+-------+-----------------------------------------------------|

    junctions: pd.DataFrame (optional)
        Table containing all junctions in the network along with their attributes.
        Note that if links and junction are not supplied, they will automatically be
        generated at even intervals within each superlink.
        The following fields are required:

        |-------+-------+------+-------------------------------|
        | Field | Type  | Unit | Description                   |
        |-------+-------+------+-------------------------------|
        | id    | int   |      | Integer id for junction       |
        | k     | int   |      | Index of containing superlink |
        | h_0   | float | m    | Initial depth at junction     |
        | A_s   | float | m^2  | Surface area of junction      |
        | z_inv | float | m    | Invert elevation of junction  |
        |-------+-------+------+-------------------------------|

    transects: dict (optional)
        Dictionary describing nonfunctional channel cross-sectional geometries.
        Takes the following structure:

        {
            <transect_name> :
                {
                    'x' : <x-coordinates of cross-section (list of floats)>,
                    'y' : <y-coordinates of cross-section (list of floats)>,
                    'horiz_points' : <Number of horizontal sampling points (int)>
                    'vert_points' : <Number of vertical sampling points (int)>
                }
            ...
        }

    storages: dict (optional)
        Dictionary describing tabular storages for superjunctions.
        Takes the following structure:

        {
            <storage_name> :
                {
                    'h' : <Depths (list of floats)>,
                    'A' : <Surface areas associated with depths (list of floats)>,
                }
            ...
        }

    orifices: pd.DataFrame (optional)
        Table containing orifice control structures, and their attributes.
        The following fields are required:

        |-------------+-------+------+------------------------------------------------------|
        | Field       | Type  | Unit | Description                                          |
        |-------------+-------+------+------------------------------------------------------|
        | id          | int   |      | Integer id for the orifice                           |
        | name        | str   |      | Name of the orifice                                  |
        | sj_0        | int   |      | Index of the upstream superjunction                  |
        | sj_1        | int   |      | Index of the downstream superjunction                |
        | orientation | str   |      | Orifice orientation: `bottom` or `side`              |
        | C           | float | -    | Discharge coefficient for orifice                    |
        | A           | float | m^2  | Full area of orifice                                 |
        | y_max       | float | m    | Full height of orifice                               |
        | z_o         | float | m    | Offset of bottom above upstream superjunction invert |
        |-------------+-------+------+------------------------------------------------------|

    weirs: pd.DataFrame (optional)
        Table containing weir control structures, and their attributes.
        The following fields are required:

        |-------+-------+------+------------------------------------------------------|
        | Field | Type  | Unit | Description                                          |
        |-------+-------+------+------------------------------------------------------|
        | id    | int   |      | Integer id for the weir                              |
        | name  | str   |      | Name of the weir                                     |
        | sj_0  | int   |      | Index of the upstream superjunction                  |
        | sj_1  | int   |      | Index of the downstream superjunction                |
        | z_w   | float | m    | Offset of bottom above upstream superjunction invert |
        | y_max | float | m    | Full height of weir                                  |
        | C_r   | float | -    | Discharge coefficient for rectangular portion        |
        | C_t   | float | -    | Discharge coefficient for triangular portions        |
        | L     | float | m    | Length of rectangular portion of weir                |
        | s     | float | -    | Inverse slope of triangular portion of weir          |
        |-------+-------+------+------------------------------------------------------|

    pumps: pd.DataFrame (optional)
        Table containing pump control structures and their attributes.
        The following fields are required:

        |--------+-------+------+------------------------------------------------------|
        | Field  | Type  | Unit | Description                                          |
        |--------+-------+------+------------------------------------------------------|
        | id     | int   |      | Integer id for the pump                              |
        | name   | str   |      | Name of the pump                                     |
        | sj_0   | int   |      | Index of the upstream superjunction                  |
        | sj_1   | int   |      | Index of the downstream superjunction                |
        | z_p    | float | m    | Offset of bottom above upstream superjunction invert |
        | a_q    | float |      | Vertical coefficient of pump ellipse                 |
        | a_h    | float |      | Horizontal coefficient of pump ellipse               |
        | dH_min | float | m    | Minimum pump head                                    |
        | dH_max | float | m    | Maximum pump head                                    |
        |--------+-------+------+------------------------------------------------------|

    dt: float
        Default timestep of model (in seconds).

    min_depth: float
        Minimum depth allowed at junctions and superjunctions (in meters).

    method: str
        Method for computing internal states in superlinks. Must be one of the following:
        - `b`   : Backwards (default)
        - `f`   : Forwards
        - `lsq` : Least-squares

    auto_permute: bool
        If True, permute the superjunctions to enable use of a banded matrix solver and
        increase solver speed. Superjunctions are permuted using the Reverse
        Cuthill-McKee algorithm.

    internal_links: int
        If junctions/links are not provided, this gives the number of internal
        links that will be generated inside each superlink.

    sparse: bool
        (Deprecated)

    bc_method: str
        (Deprecated)

    exit_hydraulics: bool
        (Deprecated)

    end_length: float
        (Deprecated)

    bc_method: str
        (Deprecated)

    end_method: str
        (Deprecated)

    Methods:
    -----------
    step : Advance model to next time step, computing hydraulic states
    save_state : Save current model state
    load_state : Load model state

    Attributes:
    -----------
    t        : Current time (s)
    H_j      : Superjunction heads (m)
    h_Ik     : Junction depths (m)
    Q_ik     : Link flows (m^3/s)
    Q_uk     : Flows into upstream ends of superlinks (m^3/s)
    Q_dk     : Flows into downstream ends of superlinks (m^3/s)
    Q_o      : Orifice flows (m^3/s)
    Q_w      : Weir flows (m^3/s)
    Q_p      : Pump flows (m^3/s)
    A_ik     : Cross-sectional area of flow in links (m^2)
    Pe_ik    : Wetted perimeter in links (m)
    R_ik     : Hydraulic radius in links (m)
    B_ik     : Top width of flow in links (m)
    A_sj     : Superjunction surface areas (m^2)
    V_sj     : Superjunction stored volumes (m^3)
    z_inv_j  : Superjunction invert elevation (m)
    z_inv_uk : Offset of superlink upstream invert above superjunction (m)
    z_inv_dk : Offset of superlink downstream invert above superjunction (m)
    """
    def __init__(self, superlinks, superjunctions,
                 links=None, junctions=None,
                 transects={}, storages={},
                 orifices=None, weirs=None, pumps=None,
                 dt=60, sparse=False, min_depth=1e-5, method='b',
                 inertial_damping=False, bc_method='z',
                 exit_hydraulics=False, auto_permute=False,
                 end_length=None, end_method='b', internal_links=4, mobile_elements=False):
        # Initialize callbacks
        self.callbacks = {}
        # Copy input tables to prevent modification
        superjunctions = copy.deepcopy(superjunctions)
        superlinks = copy.deepcopy(superlinks)
        junctions = copy.deepcopy(junctions)
        links = copy.deepcopy(links)
        orifices = copy.deepcopy(orifices)
        weirs = copy.deepcopy(weirs)
        pumps = copy.deepcopy(pumps)
        storages = copy.deepcopy(storages)
        transects = copy.deepcopy(transects)
        # Save copied input tables to class instance
        self.superjunctions = superjunctions
        self.superlinks = superlinks
        self.junctions = junctions
        self.links = links
        self.orifices = orifices
        self.weirs = weirs
        self.pumps = pumps
        self.storages = storages
        self.transects = transects
        # Set other instance parameters
        self.iter_count = 0
        self.t = 0
        self.min_depth = min_depth
        # Fill in missing table columns with defaults
        self._set_defaults()
        # Create internal links and junctions
        self._set_junctions_and_links(internal_links, mobile_elements)
        # TODO: DID NOT SWITCH NOMINAL DIRECTION OF SUPERLINKS
        # TODO: DID NOT APPLY PERMUTATIONS TO COLUMNS
        # Get dimensions
        self.M = len(self.superjunctions)
        self.NK = len(self.superlinks) if self.superlinks is not None else 0
        self.NIk = len(self.junctions) if self.junctions is not None else 0
        self.Nik = len(self.links) if self.links is not None else 0
        self.n_o = len(self.orifices) if self.orifices is not None else 0
        self.n_w = len(self.weirs) if self.weirs is not None else 0
        self.n_p = len(self.pumps) if self.pumps is not None else 0
        # TODO: Temporary
        if transects:
            self._transect_ik = links['transect']
            self.num_transect_points = sum([transects[transect].get('sample_points', 100) for transect in transects])
        else:
            self._transect_ik = None
            self.num_transect_points = 0
        # TODO: Temporary
        if storages:
            self._storage_table = superjunctions['table']
            self.num_storages = len(storages)
            self.num_storage_points = sum([len(storages[storage]['h']) for storage in storages])
        else:
            self._storage_table = None
            self.num_storages = 0
            self.num_storage_points = 0
        # Define structs
        self.state_struct = np.dtype([
                                      ('H_j', np.float64, (self.M,)),
                                      ('Q_uk', np.float64, (self.NK,)),
                                      ('Q_dk', np.float64, (self.NK,)),
                                      ('h_Ik', np.float64, (self.NIk,)), 
                                      ('Q_ik', np.float64, (self.Nik,)),
                                      ('Q_o', np.float64, (self.n_o,)),
                                      ('Q_w', np.float64, (self.n_w,)),
                                      ('Q_p', np.float64, (self.n_p,))
                                      ], align=False)
        self.param_static_struct = np.dtype([
                                      # Static superjunction parameters
                                      ('z_inv_j', np.float64, (self.M,)),
                                      ('storage_a', np.float64, (self.M,)),
                                      ('storage_b', np.float64, (self.M,)),
                                      ('storage_c', np.float64, (self.M,)),
                                      ('tabular', np.uint8, (self.M,)),
                                      ('functional', np.uint8, (self.M,)),
                                      # Static link parameters
                                      ('g1_ik', np.float64, (self.Nik,)),
                                      ('g2_ik', np.float64, (self.Nik,)),
                                      ('g3_ik', np.float64, (self.Nik,)),
                                      ('g4_ik', np.float64, (self.Nik,)),
                                      ('g5_ik', np.float64, (self.Nik,)),
                                      ('g6_ik', np.float64, (self.Nik,)),
                                      ('g7_ik', np.float64, (self.Nik,)),
                                      ('geom_codes', np.int64, (self.Nik,)),    # <- End with ik
                                      ('is_irregular', np.uint8, (self.Nik,)),    # <- End with ik / this should be bool
                                      ('dx_ik', np.float64, (self.Nik,)),
                                      ('n_ik', np.float64, (self.Nik,)),
                                      ('Sf_method_ik', np.int64, (self.Nik,)),
                                      ('S_o_ik', np.float64, (self.Nik,)),
                                      ('ctrl', np.float64, (self.Nik,)),       # Should thus be bool?
                                      ('A_c_ik', np.float64, (self.Nik,)),
                                      ('C_ik', np.float64, (self.Nik,)),
                                      ('A_ik_min', np.float64, (self.Nik,)),    # <- End with ik
                                      # Static link upstream end parameters
                                      ('z_inv_uk', np.float64, (self.NK,)),
                                      ('A_uk_min', np.float64, (self.NK,)),    # <- End with uk
                                      ('dx_uk', np.float64, (self.NK,)),
                                      ('n_uk', np.float64, (self.NK,)),
                                      ('Sf_method_uk', np.int64, (self.NK,)),
                                      ('S_o_uk', np.float64, (self.NK,)),
                                      ('C_uk', np.float64, (self.NK,)),
                                      # Static link downstream end parameters
                                      ('z_inv_dk', np.float64, (self.NK,)),
                                      ('A_dk_min', np.float64, (self.NK,)),    # <- End with dk
                                      ('dx_dk', np.float64, (self.NK,)),
                                      ('n_dk', np.float64, (self.NK,)),
                                      ('Sf_method_dk', np.int64, (self.NK,)),
                                      ('S_o_dk', np.float64, (self.NK,)),
                                      ('C_dk', np.float64, (self.NK,)),
                                      # Static junction parameters
                                      ('A_SIk', np.float64, (self.NIk,)),    # Naming convention is off
                                      ('z_inv_Ik', np.float64, (self.NIk,)),
                                      ('h_Ik_min', np.float64, (self.NIk,)), # <- End with Ik
                                      # Static orifice parameters
                                      ('Co', np.float64, (self.n_o,)),  # Naming convention is off
                                      ('g1_o', np.float64, (self.n_o,)),
                                      ('g2_o', np.float64, (self.n_o,)),
                                      ('g3_o', np.float64, (self.n_o,)),
                                      ('z_o', np.float64, (self.n_o,)),
                                      ('tau_o', np.float64, (self.n_o,)),
                                      ('y_max_o', np.float64, (self.n_o,)),
                                      ('geom_codes_o', np.int64, (self.n_o,)),
                                      ('unidir_o', np.uint8, (self.n_o,)),
                                      # Static weir parameters
                                      ('z_w', np.float64, (self.n_w,)),
                                      ('y_max_w', np.float64, (self.n_w,)),
                                      ('Cwt', np.float64, (self.n_w,)),    # Naming convention is off
                                      ('Cwr', np.float64, (self.n_w,)),    # Naming convention is off
                                      ('s_w', np.float64, (self.n_w,)),
                                      ('L_w', np.float64, (self.n_w,)),
                                      # Static pump parameters
                                      ('z_p', np.float64, (self.n_p,)),
                                      ('dHp_max', np.float64, (self.n_p,)),
                                      ('dHp_min', np.float64, (self.n_p,)),
                                      ('a_p', np.float64, (self.n_p,)),
                                      ('b_p', np.float64, (self.n_p,)),
                                      ('c_p', np.float64, (self.n_p,)),
                                      # Transect parameters
                                      ('transect_zs', np.float64, (self.num_transect_points,)),
                                      ('transect_As', np.float64, (self.num_transect_points,)),
                                      ('transect_Bs', np.float64, (self.num_transect_points,)),
                                      ('transect_Pes', np.float64, (self.num_transect_points,)),
                                      ('transect_Rs', np.float64, (self.num_transect_points,)),
                                      ('transect_inds', np.int64, (self.num_transect_points,)),
                                      ('transect_codes', np.int64, (self.num_transect_points,)),
                                      ('transect_lens', np.int64, (self.num_transect_points,)),
                                      # Storage parameters
                                      ('storage_hs', np.float64, (self.num_storage_points,)),
                                      ('storage_As', np.float64, (self.num_storage_points,)),
                                      ('storage_Vs', np.float64, (self.num_storage_points,)),
                                      ('storage_inds', np.int64,(self.num_storages,)),
                                      ('storage_lens', np.int64, (self.num_storages,)),
                                      ('storage_js', np.int64, (self.num_storages,)),
                                      ('storage_codes', np.int64, (self.num_storages,)),
                                      ], align=False)
        self.param_dynamic_struct = np.dtype([
                                      # Dynamic junction parameters
                                      ('A_sj', np.float64, (self.M,)),  # Naming convention
                                      ('V_sj', np.float64, (self.M,)),  # Naming convention
                                      ('Q_bc', np.float64, (self.M,)),  # Naming convention
                                      ('u_j', np.float64, (self.M,)),
                                      # Dynamic link parameters
                                      ('u_ik', np.float64, (self.Nik,)),
                                      ('u_Im1k', np.float64, (self.Nik,)), # Delete?
                                      ('u_Ip1k', np.float64, (self.Nik,)), # Delete?
                                      ('h_ik', np.float64, (self.Nik,)),
                                      ('A_ik', np.float64, (self.Nik,)),
                                      ('Pe_ik', np.float64, (self.Nik,)),
                                      ('R_ik', np.float64, (self.Nik,)),
                                      ('B_ik', np.float64, (self.Nik,)),
                                      ('A_uik', np.float64, (self.Nik,)),
                                      ('Pe_uik', np.float64, (self.Nik,)),
                                      ('R_uik', np.float64, (self.Nik,)),
                                      ('B_uik', np.float64, (self.Nik,)),
                                      ('V_uik', np.float64, (self.Nik,)),
                                      ('A_dik', np.float64, (self.Nik,)),
                                      ('Pe_dik', np.float64, (self.Nik,)),
                                      ('R_dik', np.float64, (self.Nik,)),
                                      ('B_dik', np.float64, (self.Nik,)),
                                      ('V_dik', np.float64, (self.Nik,)),
                                      ('Fr_ik', np.float64, (self.Nik,)),
                                      ('sigma_ik', np.float64, (self.Nik,)),
                                      # Dynamic link upstream end parameters
                                      ('theta_uk', np.float64, (self.NK,)),
                                      ('u_uk', np.float64, (self.NK,)),
                                      ('h_uik', np.float64, (self.NK,)),
                                      ('h_uk', np.float64, (self.NK,)),    # Remove this variables
                                      ('A_uk', np.float64, (self.NK,)),
                                      ('Pe_uk', np.float64, (self.NK,)),
                                      ('R_uk', np.float64, (self.NK,)),
                                      ('B_uk', np.float64, (self.NK,)),
                                      ('A_uuk', np.float64, (self.NK,)),
                                      ('Pe_uuk', np.float64, (self.NK,)),
                                      ('R_uuk', np.float64, (self.NK,)),
                                      ('B_uuk', np.float64, (self.NK,)),
                                      ('V_uuk', np.float64, (self.NK,)),
                                      ('A_duk', np.float64, (self.NK,)),
                                      ('Pe_duk', np.float64, (self.NK,)),
                                      ('R_duk', np.float64, (self.NK,)),
                                      ('B_duk', np.float64, (self.NK,)),
                                      ('V_duk', np.float64, (self.NK,)),
                                      ('Fr_uk', np.float64, (self.NK,)),
                                      ('sigma_uk', np.float64, (self.NK,)),
                                      # Dynamic link downstream end parameters
                                      ('theta_dk', np.float64, (self.NK,)),
                                      ('u_dk', np.float64, (self.NK,)),
                                      ('h_dik', np.float64, (self.NK,)),
                                      ('h_dk', np.float64, (self.NK,)),    # Remove this variables
                                      ('A_dk', np.float64, (self.NK,)),
                                      ('Pe_dk', np.float64, (self.NK,)),
                                      ('R_dk', np.float64, (self.NK,)),
                                      ('B_dk', np.float64, (self.NK,)),
                                      ('A_udk', np.float64, (self.NK,)),
                                      ('Pe_udk', np.float64, (self.NK,)),
                                      ('R_udk', np.float64, (self.NK,)),
                                      ('B_udk', np.float64, (self.NK,)),
                                      ('V_udk', np.float64, (self.NK,)),
                                      ('A_ddk', np.float64, (self.NK,)),
                                      ('Pe_ddk', np.float64, (self.NK,)),
                                      ('R_ddk', np.float64, (self.NK,)),
                                      ('B_ddk', np.float64, (self.NK,)),
                                      ('V_ddk', np.float64, (self.NK,)),
                                      ('Fr_dk', np.float64, (self.NK,)),
                                      ('sigma_dk', np.float64, (self.NK,)),
                                      # Dynamic junction parameters
                                      ('u_Ik', np.float64, (self.NIk,)),
                                      ('A_Ik', np.float64, (self.NIk,)),
                                      ('B_Ik', np.float64, (self.NIk,)),
                                      ('Fr_Ik', np.float64, (self.NIk,)),
                                      # Dynamic orifice parameters
                                      ('A_o', np.float64, (self.n_o,)),
                                      # Dynamic weir parameters
                                      ('H_w', np.float64, (self.n_w,)),
                                      ], align=False)
        self.coeff_struct = np.dtype([
                                      # Momentum coefficients in links
                                      ('a_ik', np.float64, (self.Nik,)),
                                      ('b_ik', np.float64, (self.Nik,)),
                                      ('c_ik', np.float64, (self.Nik,)),
                                      ('P_ik', np.float64, (self.Nik,)), 
                                      # Momentum coefficients at upstream end of links
                                      ('a_uk', np.float64, (self.NK,)),
                                      ('b_uk', np.float64, (self.NK,)),
                                      ('c_uk', np.float64, (self.NK,)),
                                      ('P_uk', np.float64, (self.NK,)), 
                                      # Momentum coefficients at downstream end of links
                                      ('a_dk', np.float64, (self.NK,)),
                                      ('b_dk', np.float64, (self.NK,)),
                                      ('c_dk', np.float64, (self.NK,)),
                                      ('P_dk', np.float64, (self.NK,)), 
                                      # Continuity coefficients at junctions
                                      ('E_Ik', np.float64, (self.NIk,)), 
                                      ('D_Ik', np.float64, (self.NIk,)),
                                      # Forward recurrence coefficients
                                      ('U_Ik', np.float64, (self.NIk,)),
                                      ('V_Ik', np.float64, (self.NIk,)),
                                      ('W_Ik', np.float64, (self.NIk,)),
                                      ('T_ik', np.float64, (self.Nik,)),
                                      # Backward recurrence coefficients
                                      ('X_Ik', np.float64, (self.NIk,)),
                                      ('Y_Ik', np.float64, (self.NIk,)),
                                      ('Z_Ik', np.float64, (self.NIk,)),
                                      ('O_ik', np.float64, (self.Nik,)),
                                      # Superlink boundary coefficients
                                      ('kappa_uk', np.float64, (self.NK,)), 
                                      ('lambda_uk', np.float64, (self.NK,)), 
                                      ('mu_uk', np.float64, (self.NK,)), 
                                      ('kappa_dk', np.float64, (self.NK,)), 
                                      ('lambda_dk', np.float64, (self.NK,)), 
                                      ('mu_dk', np.float64, (self.NK,)), 
                                      # Superlink matrix coefficients
                                      ('alpha_uk', np.float64, (self.NK,)), 
                                      ('beta_uk', np.float64, (self.NK,)), 
                                      ('chi_uk', np.float64, (self.NK,)), 
                                      ('alpha_dk', np.float64, (self.NK,)), 
                                      ('beta_dk', np.float64, (self.NK,)), 
                                      ('chi_dk', np.float64, (self.NK,)), 
                                      # Superlink volume contribution coefficients
                                      ('xi_uk', np.float64, (self.NK,)), 
                                      ('xi_dk', np.float64, (self.NK,)), 
                                      # Weir matrix coefficients
                                      ('alpha_w', np.float64, (self.n_w,)), 
                                      ('beta_w', np.float64, (self.n_w,)), 
                                      ('chi_w', np.float64, (self.n_w,)), 
                                      # Orifice matrix coefficients
                                      ('alpha_o', np.float64, (self.n_o,)), 
                                      ('beta_o', np.float64, (self.n_o,)), 
                                      ('chi_o', np.float64, (self.n_o,)), 
                                      # Pump matrix coefficients
                                      ('alpha_p', np.float64, (self.n_p,)), 
                                      ('beta_p', np.float64, (self.n_p,)), 
                                      ('chi_p', np.float64, (self.n_p,)), 
                                      # Other matrix coefficients
                                      ('F_jj', np.float64, (self.M,)), 
                                      ('O_diag', np.float64, (self.M,)), 
                                      ('W_diag', np.float64, (self.M,)), 
                                      ('P_diag', np.float64, (self.M,)), 
                                      ('G_jh', np.float64, (self.M,)), 
                                      ('G_je', np.float64, (self.M,)), 
                                      ('G_jhj', np.float64, (self.M,)), 
                                      ('G_jej', np.float64, (self.M,)), 
                                      ('G_jhk', np.float64, (self.M,)), 
                                      ('G_jek', np.float64, (self.M,)), 
                                      ('G_jho', np.float64, (self.M,)), 
                                      ('G_jeo', np.float64, (self.M,)), 
                                      ('G_jhw', np.float64, (self.M,)), 
                                      ('G_jew', np.float64, (self.M,)), 
                                      ('G_jhp', np.float64, (self.M,)), 
                                      ('G_jep', np.float64, (self.M,)), 
                                      ], align=False)
        self.indexer_struct = np.dtype([
                                      ('J_uk', np.int64, (self.NK,)),
                                      ('J_dk', np.int64, (self.NK,)),
                                      ('J_uo', np.int64, (self.n_o,)),
                                      ('J_do', np.int64, (self.n_o,)),
                                      ('J_uw', np.int64, (self.n_w,)),
                                      ('J_dw', np.int64, (self.n_w,)),
                                      ('J_up', np.int64, (self.n_p,)),
                                      ('J_dp', np.int64, (self.n_p,)),
                                      ('ik', np.int64, (self.Nik,)),
                                      ('I', np.int64, (self.NIk,)),  # NOTE: Rename this to Ik? # Not strictly needed in step
                                      ('Ik', np.int64, (self.Nik,)),  # NOTE: Rename this to Im1k?
                                      ('Ip1k', np.int64, (self.Nik,)),
                                      ('link_start', np.uint8, (self.Nik,)), # NOTE: Changed from bool
                                      ('link_end', np.uint8, (self.Nik,)), # NOTE: Changed from bool
                                      ('is_start', np.uint8, (self.NIk,)), # NOTE: Changed from bool
                                      ('is_end', np.uint8, (self.NIk,)), # NOTE: Changed from bool
                                      ('ki', np.int64, (self.Nik,)),
                                      ('kI', np.int64, (self.NIk,)),
                                      ('nk', np.int64, (self.NK,)),
                                      ('forward_I_i', np.int64, (self.NIk,)),
                                      ('backward_I_i', np.int64, (self.NIk,)),
                                      ('forward_I_I', np.int64, (self.NIk,)), # NOTE: Not strictly needed in step
                                      ('backward_I_I', np.int64, (self.NIk,)), # NOTE: Not strictly needed in step
                                      ('I_1k', np.int64, (self.NK,)),
                                      ('I_2k', np.int64, (self.NK,)), # NOTE: Not strictly needed in step
                                      ('i_1k', np.int64, (self.NK,)),
                                      ('I_Nk', np.int64, (self.NK,)),
                                      ('i_nk', np.int64, (self.NK,)),
                                      ('I_Np1k', np.int64, (self.NK,)),
                                      ], align=False)
        self.inputs_struct = np.dtype([
                                      ('Q_in', np.float64, (self.M,)),
                                      ('bc', np.uint8, (self.M,)),
                                      ('H_bc', np.float64, (self.M,)),
                                      ('Q_0Ik', np.float64, (self.NIk,)),
                                      ('u_o', np.float64, (self.n_o,)),
                                      ('u_w', np.float64, (self.n_w,)),
                                      ('u_p', np.float64, (self.n_p,)),
                                      ], align=False)
        self.matrix_struct = np.dtype([
                                      ('A', np.float64, (self.M, self.M)),
                                      ('J', np.float64, (self.M, self.M)),
                                      ('K', np.float64, (self.M, self.M)),
                                      ('O', np.float64, (self.M, self.M)),
                                      ('W', np.float64, (self.M, self.M)),
                                      ('P', np.float64, (self.M, self.M)),
                                      ('b', np.float64, (self.M,)),
                                      ], align=False)
        self.state = np.zeros(1, dtype=self.state_struct)
        self.indexers = np.zeros(1, dtype=self.indexer_struct)
        self.params_static = np.zeros(1, dtype=self.param_static_struct)
        self.params_dynamic = np.zeros(1, dtype=self.param_dynamic_struct)
        self.coefficients = np.zeros(1, dtype=self.coeff_struct)
        self.inputs = np.zeros(1, dtype=self.inputs_struct)
        self.matrices = np.zeros(1, dtype=self.matrix_struct)
        # Set instance attributes
        for state_name in self.state.dtype.names:
            setattr(self, state_name, self.state[0][state_name])
        for input_name in self.inputs.dtype.names:
            setattr(self, f'{input_name}', self.inputs[0][input_name])
        for sparam_name in self.params_static.dtype.names:
            setattr(self, f'_{sparam_name}', self.params_static[0][sparam_name])
        for dparam_name in self.params_dynamic.dtype.names:
            setattr(self, f'_{dparam_name}', self.params_dynamic[0][dparam_name])
        for indexer_name in self.indexers.dtype.names:
            setattr(self, f'_{indexer_name}', self.indexers[0][indexer_name])
        # Populate structs
        self._set_indexers()
        self._set_static_params()
        self._set_initial_states()
        self._configure_storages()
        self._configure_hydraulic_geometry()
        self._min_hydraulic_geometry()
        #################
        # TODO: Temporary
        #################
        self.state_prev = self.state.copy()
        self.inputs[0]['bc'][:] = self.superjunctions['bc'].astype(np.uint8)
        self.permutations = np.arange(self.M)
        self._map_x_j = self.superjunctions['map_x'].values.astype(np.float64)
        self._map_y_j = self.superjunctions['map_y'].values.astype(np.float64)
        if 'name' in self.superjunctions.columns:
            self.superjunction_names = self.superjunctions['name'].values
        else:
            self.superjunction_names = self.superjunctions.index.values
        if 'name' in self.superlinks.columns:
            self.superlink_names = self.superlinks['name'].values
        else:
            self.superlink_names = self.superlinks.index.values
        self.banded = False
        self._x_Ik = np.zeros(self.NIk, dtype=np.float64)
        self._x_Ik[~self.indexers[0]['is_start'].astype(np.bool_)] = self.links.groupby('k')['dx'].cumsum().values + self.params_static[0]['dx_uk'][self.indexers[0]['ki']]
        self._x_Ik[self.indexers[0]['is_start'].astype(np.bool_)] = self.params_static[0]['dx_uk']
        self._dx_k = np.zeros(self.NK, dtype=np.float64)
        np.add.at(self._dx_k, self.indexers[0]['ki'], self.params_static[0]['dx_ik'])
        self._dx_k += self._dx_uk
        self._dx_k += self._dx_dk
        ###############
        # Bind logging
        self.logger = logging.getLogger('solver')
        self.logger.setLevel(logging.WARNING)
        self.logger.addHandler(console)
        self.logger.propagate = False
        # Bind trackers
        self.convergence_tracker = ConvergenceTracker(self)
        self.bind_callback(self.convergence_tracker, 'convergence_tracker')
        self.volume_tracker = VolumeTracker(self)
        self.bind_callback(self.volume_tracker, 'volume_tracker')
        self.error_tracker = ErrorTracker(self)
        self.bind_callback(self.error_tracker, 'error_tracker')
        self.step(dt=1e-6)
        # Reset iteration counter
        self.iter_count = 0
        self.t = 0

    @property
    def states(self):
        # TODO: Remove this attribute
        return {name: self.state[0][name] for name in self.state.dtype.names} 

    def bind_callback(self, callback, key):
        assert isinstance(callback, BaseCallback)
        self.callbacks[key] = callback

    def unbind_callback(self, key):
        return self.callbacks.pop(key)

    def _set_defaults(self):
        superjunctions = self.superjunctions
        superlinks = self.superlinks
        orifices = self.orifices
        weirs = self.weirs
        pumps = self.pumps
        # Set default parameters for superjunctions
        if superjunctions is not None:
            # Set default map coordinates to zero
            if not 'map_x' in superjunctions.columns:
                superjunctions['map_x'] = 0.
            if not 'map_y' in superjunctions.columns:
                superjunctions['map_y'] = 0.
            # Set default superjunction and superlink names to integer indices
            if not 'name' in superjunctions.columns:
                superjunctions['name'] = superjunctions.index.values
            if not 'tabular' in superjunctions.columns:
                superjunctions['tabular'] = (superjunctions['storage'].str.lower() == 'tabular')
            if not 'functional' in superjunctions.columns:
                superjunctions['functional'] = (superjunctions['storage'].str.lower() == 'functional')
            if not 'table' in superjunctions.columns:
                superjunctions['table'] = ''
            if not 'H_0' in superjunctions.columns:
                superjunctions['H_0'] = superjunctions['h_0'] + superjunctions['z_inv']
        # Set default parameters for superlinks
        if superlinks is not None:
            if not 'name' in superlinks.columns:
                superlinks['name'] = superlinks.index.values
            # Set default transect name to null string
            if not 'transect' in superlinks.columns:
                superlinks['transect'] = ''
            # Set default friction method to Chezy-Manning
            if not 'friction_method' in superlinks.columns:
                superlinks['friction_method'] = 'cm'
            # Rename 'n' to 'roughness'
            if 'n' in superlinks.columns:
                if not 'roughness' in superlinks.columns:
                    superlinks = superlinks.rename(columns={'n' : 'roughness'})
            # Set default start and end lengths to zero
            if not 'dx_uk' in superlinks.columns:
                superlinks['dx_uk'] = 0.
            if not 'dx_dk' in superlinks.columns:
                superlinks['dx_dk'] = 0.
            # Set default minor losses and boundaries
            # TODO: This should be 0.6 not 0.67
            if not 'C_uk' in superlinks.columns:
                superlinks['C_uk'] = (1 / (0.67**2))
            if not 'C_dk' in superlinks.columns:
                superlinks['C_dk'] = (1 / (0.67**2))
            # Set upstream and downstream invert elevation of superlinks
            _z_inv_j = superjunctions['z_inv'].values.astype(np.float64)
            _J_uk = superlinks['sj_0'].values.astype(np.int64)
            _J_dk = superlinks['sj_1'].values.astype(np.int64)
            _in_offset = superlinks['in_offset'].values.astype(np.float64)
            _out_offset = superlinks['out_offset'].values.astype(np.float64)
            superlinks['z_inv_uk'] = _z_inv_j[_J_uk] + _in_offset
            superlinks['z_inv_dk'] = _z_inv_j[_J_dk] + _out_offset
        # Set default parameters for orifices
        if orifices is not None:
            # Set default orifice shape to a square
            if not 'shape' in orifices.columns:
                orifices['shape'] = 'rect_open'
                orifices['g1'] = np.sqrt(orifices['A'].values)
                orifices['g2'] = np.sqrt(orifices['A'].values)
                orifices['g3'] = 0.
            if not 'oneway' in orifices.columns:
                orifices['oneway'] = False
            if not 'tau' in orifices.columns:
                orifices['tau'] = (orifices['orientation'] == 'side')
            if not 'geom_codes' in orifices.columns:
                orifices['geom_codes'] = np.array([pipedream_solver.geometry.geom_code.get(shape, 0) 
                                                   for shape in orifices['shape'].str.lower().values], 
                                                   dtype=np.int64)
        self.superjunctions = superjunctions
        self.superlinks = superlinks
        self.orifices = orifices
        self.weirs = weirs
        self.pumps = pumps

    def _set_junctions_and_links(self, internal_links, mobile_elements):
        superlinks = self.superlinks
        junctions = self.junctions
        links = self.links
        min_depth = self.min_depth
        if (superlinks is None):
            junctions = None
            links = None
        elif (superlinks is not None) and ((junctions is None) or (links is None)):
            self._configure_internals_variable(superlinks,
                                               internal_links=internal_links,
                                               mobile_elements=mobile_elements)
            junctions = self.junctions
            links = self.links
        else:
            if mobile_elements:
                raise ValueError('Cannot use mobile elements if supplying link and junction tables.')
            junctions = copy.deepcopy(junctions)
            links = copy.deepcopy(links)
        # Set derived link parameters
        links['geom_codes'] = np.array([pipedream_solver.geometry.geom_code.get(shape, 0) 
                                        for shape in links['shape'].str.lower().values], 
                                        dtype=np.int64)
        links['friction_codes'] = links['friction_method'].map({'cm' : 0, 'hw' : 1, 'dw' : 2})
        links['is_irregular'] = links['shape'].str.lower() == 'irregular'
        links['S_o_ik'] = ((junctions.loc[links['j_0'].values, 'z_inv'].values 
                            - junctions.loc[links['j_1'].values, 'z_inv'].values)
                            / links['dx'].values)
        # Set derived superlink parameters
        superlinks['n_uk'] = links.set_index('j_0').loc[superlinks['j_0'], 'roughness'].values
        superlinks['n_dk'] = links.set_index('j_1').loc[superlinks['j_1'], 'roughness'].values
        superlinks['friction_codes_uk'] = links.set_index('j_0').loc[superlinks['j_0'], 'friction_codes'].values
        superlinks['friction_codes_dk'] = links.set_index('j_1').loc[superlinks['j_1'], 'friction_codes'].values
        # Set junction parameters
        junctions['h_min'] = min_depth
        # Export instance variables
        self.superlinks = superlinks
        self.junctions = junctions
        self.links = links

    def _configure_internals_variable(self, superlinks, internal_links=4, mobile_elements=True):
        # Set parameters
        njunctions = internal_links + 1
        nlinks = njunctions - 1
        link_columns = ['A_c', 'C', 'Q_0', 'ctrl', 'dx', 'g1', 'g2', 'g3',
                         'g4', 'g5', 'g6', 'g7', 'id', 'j_0', 'j_1', 'k', 'n',
                        'shape', 'friction_method', 'transect']
        junction_columns = ['A_s', 'h_0', 'id', 'k', 'z_inv']
        link_ncols = len(link_columns)
        junction_ncols = len(junction_columns)
        n_superlinks = len(superlinks)
        NJ = njunctions * n_superlinks
        NL = nlinks * n_superlinks
        elems = np.repeat(internal_links, n_superlinks)
        total_elems = elems + 1
        upstream_nodes = np.cumsum(total_elems) - total_elems
        downstream_nodes = np.cumsum(total_elems) - 2
        # Configure links
        links = pd.DataFrame(np.zeros((NL, link_ncols)))
        links.columns = link_columns
        links['A_c'] = np.repeat(superlinks['A_c'].values, nlinks)
        links['C'] = np.repeat(superlinks['C'].values, nlinks)
        links['Q_0'] = np.repeat(superlinks['Q_0'].values, nlinks)
        links['ctrl'] = np.repeat(superlinks['ctrl'].values, nlinks)
        links['k'] = np.repeat(superlinks.index.values, nlinks)
        links['shape'] = np.repeat(superlinks['shape'].values, nlinks)
        links['roughness'] = np.repeat(superlinks['roughness'].values, nlinks)
        links['friction_method'] = np.repeat(superlinks['friction_method'].values, nlinks)
        links['transect'] = np.repeat(superlinks['transect'].values, nlinks)
        for i in range(1, 8):
            geom_number = f'g{i}'
            if geom_number in superlinks.columns:
                links[geom_number] = np.repeat(superlinks[geom_number].values, nlinks)
        links['id'] = links.index.values
        j = np.arange(NJ)
        links['j_0'] = np.delete(j, downstream_nodes + 1)
        links['j_1'] = np.delete(j, upstream_nodes)
        # Configure junctions
        junctions = pd.DataFrame(np.zeros((NJ, junction_ncols)))
        junctions.columns = junction_columns
        junctions['A_s'] = np.repeat(superlinks['A_s'].values, njunctions)
        junctions['h_0'] = np.repeat(superlinks['h_0'].values, njunctions)
        junctions['k'] = np.repeat(superlinks.index.values, njunctions)
        junctions['id'] = junctions.index.values
        # Configure internal variables
        x = np.zeros(NJ)
        z = np.zeros(NJ)
        dx = np.zeros(NL)
        h = junctions['h_0'].values
        Q = links['Q_0'].values
        xx = x.reshape(-1, njunctions)
        zz = z.reshape(-1, njunctions)
        dxdx = dx.reshape(-1, nlinks)
        hh = h.reshape(-1, njunctions)
        QQ = Q.reshape(-1, nlinks)
        dx_j = superlinks['dx'].values
        #_z_inv_uk = self._z_inv_uk
        #_z_inv_dk = self._z_inv_dk
        #_dx_uk = self._dx_uk
        #_dx_dk = self._dx_dk
        _z_inv_uk = superlinks['z_inv_uk'].values.astype(np.float64)
        _z_inv_dk = superlinks['z_inv_dk'].values.astype(np.float64)
        _dx_uk = superlinks['dx_uk'].values.astype(np.float64)
        _dx_dk = superlinks['dx_dk'].values.astype(np.float64)
        # TODO: Should dx_uk, dx_dk be generated instead? Probably no, because then orifice cannot be represented.
        _m = (_z_inv_dk - _z_inv_uk) / (dx_j + _dx_uk + _dx_dk)
        _b0 = _z_inv_uk + _m * _dx_uk
        _b1 = _z_inv_dk - _m * _dx_dk
        if mobile_elements:
            try:
                assert (internal_links > 1)
            except:
                raise ValueError('If using mobile elements, must have more than one internal link.')
            if (njunctions % 2):
                _xc = (dx_j / 2)
            else:
                _xc = (dx_j / 2) + (dx_j / nlinks / 2)
            xx[:, :-1] = np.vstack([np.linspace(0, i, njunctions - 1)
                                    for i in dx_j])
            xx[:, -1] = _xc
            _zc = _m * _xc + _b0
            zz[:] = xx * _m.reshape(-1, 1) + _b0.reshape(-1, 1)
            ix = np.argsort(xx)
            _fixed = (ix < nlinks)
            r, c = np.where(~_fixed)
            cm1 = ix[r, c - 1]
            cp1 = ix[r, c + 1]
            frac = (xx[r, xx.shape[1] - 1] - xx[r, cm1]) / (xx[r, cp1] - xx[r, cm1])
            # Set depths and flows
            hh[:, -1] = (1 - frac) * hh[r, cm1] + (frac) * hh[r, cp1]
            QQ[:, -1] = QQ[r, cm1]
            # Write new variables
            xx = np.take_along_axis(xx, ix, axis=-1)
            zz = np.take_along_axis(zz, ix, axis=-1)
            hh = np.take_along_axis(hh, ix, axis=-1)
        else:
            xx[:, :] = np.vstack([np.linspace(0, i, njunctions)
                                  for i in dx_j])
            zz[:] = xx * _m.reshape(-1, 1) + _b0.reshape(-1, 1)
            _fixed = np.ones(xx.shape, dtype=np.bool_)
            _xc = None
            _zc = None
            c = None
        dxdx = np.diff(xx)
        junctions['z_inv'] = zz.ravel()
        junctions['h_0'] = hh.ravel()
        links['dx'] = dxdx.ravel()
        links['Q_0'] = QQ.ravel()
        # Set start and end junctions on superlinks
        superlinks['j_0'] = links.groupby('k')['j_0'].min()
        superlinks['j_1'] = links.groupby('k')['j_1'].max()
        # Export instance variables
        self.junctions = junctions
        self.links = links
        self.superlinks = superlinks
        self._fixed = _fixed
        self._elem_pos = c
        self._b0 = _b0
        self._b1 = _b1
        self._m = _m
        self._xc = _xc
        self._zc = _zc

    def _set_indexers(self):
        indexers = self.indexers[0]
        if self.superlinks is not None:
            indexers['J_uk'][:] = self.superlinks['sj_0'].values.astype(np.int64)
            indexers['J_dk'][:] = self.superlinks['sj_1'].values.astype(np.int64)
            indexers['I'][:] = self.junctions.index.values.astype(np.int64)
            indexers['ik'][:] = self.links.index.values.astype(np.int64)
            indexers['Ik'][:] = self.links['j_0'].values.astype(np.int64)
            indexers['Ip1k'][:] = self.links['j_1'].values.astype(np.int64)
            indexers['kI'][:] = self.junctions['k'].values.astype(np.int64)
            indexers['ki'][:] = self.links['k'].values.astype(np.int64)
            indexers['nk'][:] = np.bincount(indexers['ki']).astype(np.int64)
            indexers['I_1k'][:] = self.superlinks['j_0'].values.astype(np.int64)
            indexers['I_Np1k'][:] = self.superlinks['j_1'].values.astype(np.int64)
            # TODO: Check if these are correct for single link
            indexers['forward_I_I'][:] = indexers['I'] #TODO: Is this correct?
            indexers['forward_I_I'][indexers['Ik']] = indexers['Ip1k']
            indexers['backward_I_I'][:] = indexers['I'] #TODO: Is this correct?
            indexers['backward_I_I'][indexers['Ip1k']] = indexers['Ik']
            indexers['forward_I_i'][:] = indexers['I'] #TODO: Is this correct?
            indexers['forward_I_i'][indexers['Ik']] = indexers['ik']
            indexers['backward_I_i'][:] = indexers['I'] #TODO: Is this correct?
            indexers['backward_I_i'][indexers['Ip1k']] = indexers['ik']
            indexers['forward_I_i'][indexers['I_Np1k']] = indexers['backward_I_i'][indexers['I_1k']] #TODO: Is this correct?
            indexers['backward_I_i'][indexers['I_1k']] = indexers['forward_I_i'][indexers['I_1k']] #TODO: Is this correct?
            indexers['I_2k'][:] = indexers['forward_I_I'][indexers['I_1k']]
            indexers['i_1k'][:] = indexers['forward_I_i'][indexers['I_1k']]
            indexers['I_Nk'][:] = indexers['backward_I_I'][indexers['I_Np1k']]
            indexers['i_nk'][:] = indexers['backward_I_i'][indexers['I_Np1k']]
            indexers['is_start'][indexers['I_1k']] = True
            indexers['is_end'][indexers['I_Np1k']] = True
            indexers['link_start'][indexers['i_1k']] = True
            indexers['link_end'][indexers['i_nk']] = True
        if self.orifices is not None:
            indexers['J_uo'][:] = self.orifices['sj_0'].values.astype(np.int64)
            indexers['J_do'][:] = self.orifices['sj_1'].values.astype(np.int64)
        if self.weirs is not None:
            indexers['J_uw'][:] = self.weirs['sj_0'].values.astype(np.int64)
            indexers['J_dw'][:] = self.weirs['sj_1'].values.astype(np.int64)
        if self.pumps is not None:
            indexers['J_up'][:] = self.pumps['sj_0'].values.astype(np.int64)
            indexers['J_dp'][:] = self.pumps['sj_1'].values.astype(np.int64)
        # TODO:
        #self._i = self._ik
        #self.middle_nodes = self._I[(~self._is_start) & (~self._is_end)]
        #self._is_penult = np.roll(self._is_end, -1)

    def _set_initial_states(self):
        state = self.state[0]
        indexers = self.indexers[0]
        superjunctions = self.superjunctions
        junctions = self.junctions
        links = self.links
        state['H_j'][:] = superjunctions['H_0'].values.astype(np.float64)
        state['Q_ik'][:] = links['Q_0'].values.astype(np.float64)
        state['Q_uk'][:] = state['Q_ik'][indexers['i_1k']]
        state['Q_dk'][:] = state['Q_ik'][indexers['i_nk']]
        state['h_Ik'][:] = junctions.loc[indexers['I'], 'h_0'].values.astype(np.float64) #TODO: is I indexer needed?
        state['Q_o'][:] = 0.
        state['Q_w'][:] = 0.
        state['Q_p'][:] = 0.
    
    def _set_static_params(self):
        params_static = self.params_static[0]
        superjunctions = self.superjunctions
        superlinks = self.superlinks
        junctions = self.junctions
        links = self.links
        orifices = self.orifices
        weirs = self.weirs
        pumps = self.pumps
        # Static superjunction parameters
        if superjunctions is not None:
            params_static['z_inv_j'][:] = superjunctions['z_inv'].values.astype(np.float64)
            params_static['storage_a'][:] = superjunctions['a'].values.astype(np.float64)
            params_static['storage_b'][:] = superjunctions['b'].values.astype(np.float64)
            params_static['storage_c'][:] = superjunctions['c'].values.astype(np.float64)
            params_static['tabular'][:] = superjunctions['tabular'].values.astype(np.uint8)
            params_static['functional'][:] = superjunctions['functional'].values.astype(np.uint8)
        # Static link parameters
        if links is not None:
            params_static['g1_ik'][:] = links['g1'].values.astype(np.float64)
            params_static['g2_ik'][:] = links['g2'].values.astype(np.float64)
            params_static['g3_ik'][:] = links['g3'].values.astype(np.float64)
            params_static['g4_ik'][:] = links['g4'].values.astype(np.float64)
            params_static['g5_ik'][:] = links['g5'].values.astype(np.float64)
            params_static['g6_ik'][:] = links['g6'].values.astype(np.float64)
            params_static['g7_ik'][:] = links['g7'].values.astype(np.float64)
            params_static['geom_codes'][:] = links['geom_codes'].values.astype(np.int64)
            params_static['is_irregular'][:] = links['is_irregular'].values.astype(np.uint8)
            params_static['dx_ik'][:] = links['dx'].values.astype(np.float64)
            params_static['n_ik'][:] = links['roughness'].values.astype(np.float64)
            params_static['Sf_method_ik'][:] = links['friction_codes'].values.astype(np.int64)
            params_static['S_o_ik'][:] = links['S_o_ik'].values.astype(np.float64)
            params_static['ctrl'][:] = links['ctrl'].values.astype(np.uint8)
            params_static['A_c_ik'][:] = links['A_c'].values.astype(np.float64)
            params_static['C_ik'][:] = links['C'].values.astype(np.float64)
            params_static['A_ik_min'][:] = 0.
        # Static link upstream end parameters
        if superlinks is not None:
            params_static['z_inv_uk'][:] = superlinks['z_inv_uk'].values.astype(np.float64)
            params_static['A_uk_min'][:] = 0.
            params_static['dx_uk'][:] = superlinks['dx_uk'].values.astype(np.float64)
            params_static['n_uk'][:] = superlinks['n_uk'].values.astype(np.float64)
            params_static['Sf_method_uk'][:] = superlinks['friction_codes_uk'].values.astype(np.int64)
            params_static['S_o_uk'][:] = 0. #TODO: Not consistent with previous behavior
            params_static['C_uk'][:] = superlinks['C_uk'].values.astype(np.float64)
        # Static link downstream end parameters
        if superlinks is not None:
            params_static['z_inv_dk'][:] = superlinks['z_inv_dk'].values.astype(np.float64)
            params_static['A_dk_min'][:] = 0.
            params_static['dx_dk'][:] = superlinks['dx_dk'].values.astype(np.float64)
            params_static['n_dk'][:] = superlinks['n_dk'].values.astype(np.float64)
            params_static['Sf_method_dk'][:] = superlinks['friction_codes_dk'].values.astype(np.int64)
            params_static['S_o_dk'][:] = 0. #TODO: Not consistent with previous behavior
            params_static['C_dk'][:] = superlinks['C_dk'].values.astype(np.float64)
        # Static junction parameters
        # TODO: Why does the original superlink code use junctions.loc[self._I]?
        if junctions is not None:
            params_static['A_SIk'][:] = junctions['A_s'].values.astype(np.float64)
            params_static['z_inv_Ik'][:] = junctions['z_inv'].values.astype(np.float64)
            params_static['h_Ik_min'][:] = junctions['h_min'].values.astype(np.float64)
        # Static orifice parameters
        if orifices is not None:
            params_static['Co'][:] = orifices['C'].values.astype(np.float64)
            params_static['g1_o'][:] = orifices['g1'].values.astype(np.float64)
            params_static['g2_o'][:] = orifices['g2'].values.astype(np.float64)
            params_static['g3_o'][:] = orifices['g3'].values.astype(np.float64)
            params_static['z_o'][:] = orifices['z_o'].values.astype(np.float64)
            params_static['tau_o'][:] = orifices['tau'].values.astype(np.float64)  #TODO: Right type?
            params_static['y_max_o'][:] = orifices['y_max'].values.astype(np.float64)
            params_static['geom_codes_o'][:] = orifices['geom_codes'].values.astype(np.int64)
            params_static['unidir_o'][:] = orifices['oneway'].values.astype(np.uint8)
        # Static weir parameters
        if weirs is not None:
            params_static['z_w'][:] = weirs['z_w'].values.astype(np.float64)
            params_static['y_max_w'][:] = weirs['y_max'].values.astype(np.float64)
            params_static['Cwt'][:] = weirs['Ct'].values.astype(np.float64)
            params_static['Cwr'][:] = weirs['Cr'].values.astype(np.float64)
            params_static['s_w'][:] = weirs['s'].values.astype(np.float64)
            params_static['L_w'][:] = weirs['L'].values.astype(np.float64)
        # Static pump parameters
        if pumps is not None:
            params_static['z_p'][:] = pumps['z_p'].values.astype(np.float64)
            params_static['dHp_max'][:] = pumps['dH_max'].values.astype(np.float64)
            params_static['dHp_min'][:] = pumps['dH_min'].values.astype(np.float64)
            params_static['a_p'][:] = pumps['a_p'].values.astype(np.float64)
            params_static['b_p'][:] = pumps['b_p'].values.astype(np.float64)
            params_static['c_p'][:] = pumps['c_p'].values.astype(np.float64)

    def _configure_hydraulic_geometry(self):
        """
        Prepare data structures for hydraulic geometry computations.
        """
        # Import instance variables
        transects = self.transects          # Table of transects
        _transect_ik = self._transect_ik
        params_static = self.params_static
        indexers = self.indexers
        # TODO: Eventually remove these
        _link_start = indexers[0]['link_start'].astype(np.bool_)
        _link_end = indexers[0]['link_end'].astype(np.bool_)
        _is_irregular = params_static[0]['is_irregular'].astype(np.bool_)
        _has_irregular = _is_irregular.any()
        _uk_has_irregular = (_link_start & _is_irregular).any()
        _dk_has_irregular = (_link_end & _is_irregular).any()
        _g2_ik = params_static['g2_ik']
        _g3_ik = params_static['g3_ik']
        _geom_codes = params_static['geom_codes']
        # Add default Preissman slot for circular
        _g2_ik[(_geom_codes == 1) & (_g2_ik == 0.)] = 0.001
        # Add default Preissman slot for rect_closed
        _g3_ik[(_geom_codes == 2) & (_g3_ik == 0.)] = 0.001
        # Add default Preissman slot for force_main
        _g2_ik[(_geom_codes == 9) & (_g2_ik == 0.)] = 0.001
        # Handle irregular geometries
        if transects:
            transect_name_to_ind = {transect : index for index, transect in enumerate(transects)}
            _transect_inds = []
            _transect_lens = []
            _transect_As = []
            _transect_Bs = []
            _transect_Pes = []
            _transect_Rs = []
            _transect_zs = []
            order = []
            ix = 0
            for name, transect in transects.items():
                x = transect['x']
                y = transect['y']
                sample_points = transect.setdefault('sample_points', 100)
                w = np.linspace(0., y.max(), sample_points)
                A = np.array([pipedream_solver.ngeometry.Transect_A_ik(w_i, x, y) for w_i in w])
                B = np.array([pipedream_solver.ngeometry.Transect_B_ik(w_i, x, y) for w_i in w])
                Pe = np.array([pipedream_solver.ngeometry.Transect_Pe_ik(w_i, x, y) for w_i in w])
                # TODO: See if this is affected by change in definition of safe_divide_vec
                # NOTE: R will always tend towards zero from l'hopital's rule
                R = safe_divide_vec(A, Pe)
                _transect_As.append(A)
                _transect_Bs.append(B)
                _transect_Pes.append(Pe)
                _transect_Rs.append(R)
                _transect_zs.append(w)
                _transect_inds.append(ix)
                order.append(transect_name_to_ind[name])
                ix += len(w)
                _transect_lens.append(len(w))
            order = np.argsort(order)
            params_static['transect_zs'][:] = np.concatenate([_transect_zs[i] for i in order]).astype(np.float64)
            params_static['transect_As'][:] = np.concatenate([_transect_As[i] for i in order]).astype(np.float64)
            params_static['transect_Bs'][:] = np.concatenate([_transect_Bs[i] for i in order]).astype(np.float64)
            params_static['transect_Pes'][:] = np.concatenate([_transect_Pes[i] for i in order]).astype(np.float64)
            params_static['transect_Rs'][:] = np.concatenate([_transect_Rs[i] for i in order]).astype(np.float64)
            params_static['transect_inds'][:] = np.asarray(_transect_inds)[order].astype(np.int64)
            params_static['transect_codes'][:] = np.array([transect_name_to_ind.setdefault(transect, 0)
                                                           for transect in _transect_ik.values], 
                                                           dtype=np.int64)
            params_static['transect_lens'][:] = np.asarray(_transect_lens)[order].astype(np.int64)
        # Export instance variables
        # TODO: Remove these eventually
        self._is_irregular = _is_irregular
        self._has_irregular = _has_irregular
        self._uk_has_irregular = _uk_has_irregular
        self._dk_has_irregular = _dk_has_irregular

    def _configure_storages(self):
        """
        Prepare data structures for computation of superjunction storage.
        """
        # Import instance variables
        params_static = self.params_static
        storages = self.storages                # Table of storages
        superjunctions = self.superjunctions
        _storage_table = superjunctions['table']
        # Separate storages into functional and tabular
        _functional = params_static['functional'].astype(np.bool_)
        _tabular = params_static['tabular'].astype(np.bool_)
        # All entries must either be function or tabular
        assert (_tabular.sum() + _functional.sum()) == _functional.size
        # Configure tabular storages
        if storages:
            _tabular_storages = _storage_table[_tabular]
            _storage_indices = pd.Series(_tabular_storages.index, _tabular_storages.values)
            unique_storage_names = np.unique(_storage_indices.index.values)
            storage_name_to_ind = pd.Series(np.arange(unique_storage_names.size),
                                            index=unique_storage_names)
            sj_to_storage_ind = _storage_table.dropna().map(storage_name_to_ind)
            _storage_inds = []
            _storage_lens = []
            _storage_As = []
            _storage_Vs = []
            _storage_hs = []
            order = []
            ix = 0
            for name, storage in storages.items():
                A = storage['A']
                h = storage['h']
                V = scipy.integrate.cumtrapz(A, h, initial=0.)
                _storage_As.append(A)
                _storage_Vs.append(V)
                _storage_hs.append(h)
                _storage_inds.append(ix)
                order.append(storage_name_to_ind[name])
                ix += len(h)
                _storage_lens.append(len(h))
            order = np.argsort(order)
            params_static['storage_hs'][:] = np.concatenate([_storage_hs[i] for i in order]).astype(np.float64)
            params_static['storage_As'][:] = np.concatenate([_storage_As[i] for i in order]).astype(np.float64)
            params_static['storage_Vs'][:] = np.concatenate([_storage_Vs[i] for i in order]).astype(np.float64)
            params_static['storage_inds'][:] = np.asarray(_storage_inds)[order].astype(np.int64)
            params_static['storage_lens'][:] = np.asarray(_storage_lens)[order].astype(np.int64)
            params_static['storage_js'][:] = sj_to_storage_ind.index.values.astype(np.int64)
            params_static['storage_codes'][:] = sj_to_storage_ind.values.astype(np.int64)

    def _min_hydraulic_geometry(self):
        # Import instance variables
        params_static = self.params_static
        indexers = self.indexers
        # TODO: Remove these
        _h_Ik_min = params_static[0]['h_Ik_min']
        _A_ik_min = params_static[0]['A_ik_min']
        _B_ik_min = np.zeros_like(_A_ik_min)
        _Pe_ik_min = np.zeros_like(_A_ik_min)
        _R_ik_min = np.zeros_like(_A_ik_min)
        _A_uk_min = params_static[0]['A_uk_min']
        _B_uk_min = np.zeros_like(_A_uk_min)
        _Pe_uk_min = np.zeros_like(_A_uk_min)
        _R_uk_min = np.zeros_like(_A_uk_min)
        _A_dk_min = params_static[0]['A_dk_min']
        _B_dk_min = np.zeros_like(_A_dk_min)
        _Pe_dk_min = np.zeros_like(_A_dk_min)
        _R_dk_min = np.zeros_like(_A_dk_min)
        _g1_ik = params_static[0]['g1_ik']
        _g2_ik = params_static[0]['g2_ik']
        _g3_ik = params_static[0]['g3_ik']
        _g4_ik = params_static[0]['g4_ik']
        _g5_ik = params_static[0]['g5_ik']
        _g6_ik = params_static[0]['g6_ik']
        _g7_ik = params_static[0]['g7_ik']
        _geom_codes = params_static[0]['geom_codes']
        _transect_zs = params_static[0]['transect_zs']
        _transect_As = params_static[0]['transect_As']
        _transect_Bs = params_static[0]['transect_Bs']
        _transect_Pes = params_static[0]['transect_Pes']
        _transect_Rs = params_static[0]['transect_Rs']
        _transect_codes = params_static[0]['transect_codes']
        _transect_inds = params_static[0]['transect_inds']
        _transect_lens = params_static[0]['transect_lens']
        _Ik = indexers[0]['Ik']
        _ik = indexers[0]['ik']
        _I_1k = indexers[0]['I_1k']
        _I_Np1k = indexers[0]['I_Np1k']
        _i_1k = indexers[0]['i_1k']
        _i_nk = indexers[0]['i_nk']
        _is_irregular = self._is_irregular
        _has_irregular = self._has_irregular
        _uk_has_irregular = self._uk_has_irregular
        _dk_has_irregular = self._dk_has_irregular
        # Compute hydraulic geometry for regular geometries
        _h_uk_min = _h_Ik_min[_I_1k]
        _h_dk_min = _h_Ik_min[_I_Np1k]
        # Compute hydraulic geometries for all other regular geometries
        numba_hydraulic_geometry(_A_ik_min, _Pe_ik_min, _R_ik_min, _B_ik_min, _h_Ik_min,
                                 _g1_ik, _g2_ik, _g3_ik, _g4_ik, _g5_ik, _g6_ik, _g7_ik,
                                 _geom_codes, _Ik, _ik)
        # Compute hydraulic geometry for irregular geometries
        if _has_irregular:
            numba_transect_geometry(_A_ik_min, _Pe_ik_min, _R_ik_min, _B_ik_min, _h_Ik_min, _is_irregular,
                                    _transect_zs, _transect_As, _transect_Bs, _transect_Pes,
                                    _transect_Rs, _transect_codes, _transect_inds,
                                    _transect_lens, _Ik, _ik)
        # Compute hydraulic geometry for regular geometries
        numba_boundary_geometry(_A_uk_min, _Pe_uk_min, _R_uk_min, _B_uk_min, _h_uk_min,
                                _g1_ik, _g2_ik, _g3_ik, _g4_ik, _g5_ik, _g6_ik, _g7_ik,
                                _geom_codes, _i_1k)
        # Compute hydraulic geometry for irregular geometries
        if _uk_has_irregular:
            numba_boundary_transect(_A_uk_min, _Pe_uk_min, _R_uk_min, _B_uk_min, _h_uk_min,
                                    _is_irregular, _transect_zs, _transect_As, _transect_Bs,
                                    _transect_Pes, _transect_Rs, _transect_codes, _transect_inds,
                                    _transect_lens, _i_1k)
        # Compute hydraulic geometry for regular geometries
        numba_boundary_geometry(_A_dk_min, _Pe_dk_min, _R_dk_min, _B_dk_min, _h_dk_min,
                                _g1_ik, _g2_ik, _g3_ik, _g4_ik, _g5_ik, _g6_ik, _g7_ik,
                                _geom_codes, _i_nk)
        # Compute hydraulic geometry for irregular geometries
        if _dk_has_irregular:
            numba_boundary_transect(_A_dk_min, _Pe_dk_min, _R_dk_min, _B_dk_min, _h_dk_min,
                                    _is_irregular, _transect_zs, _transect_As, _transect_Bs,
                                    _transect_Pes, _transect_Rs, _transect_codes, _transect_inds,
                                    _transect_lens, _i_nk)
        # Export to instance variables
        self._A_ik_min = _A_ik_min
        self._Pe_ik_min = _Pe_ik_min
        self._R_ik_min = _R_ik_min
        self._B_ik_min = _B_ik_min

    def _link_hydraulic_geometry(self):
        """
        Compute hydraulic geometry for each link.
        """
        # Import instance variables
        state = self.state
        params_static = self.params_static
        params_dynamic = self.params_dynamic
        indexers = self.indexers
        # TODO: These should be brought into params_static
        _is_irregular = self._is_irregular
        _has_irregular = self._has_irregular
        # TODO: Pre-compute h_ik
        link_hydraulic_geometry(state, params_static, params_dynamic, 
                                indexers, _is_irregular, _has_irregular)

    def _boundary_hydraulic_geometry(self):
        """
        Compute hydraulic geometry for each link boundary.
        """
        # Import instance variables
        state = self.state
        params_static = self.params_static
        params_dynamic = self.params_dynamic
        indexers = self.indexers
        # TODO: These should be brought into params_static
        _is_irregular = self._is_irregular
        _uk_has_irregular = self._uk_has_irregular
        _dk_has_irregular = self._dk_has_irregular
        # TODO: Pre-compute h_ik
        boundary_hydraulic_geometry(state, params_static, params_dynamic, indexers, 
                                    _is_irregular, _uk_has_irregular, _dk_has_irregular)

    def _orifice_hydraulic_geometry(self):
        """
        Compute hydraulic geometry for each orifice.
        """
        # Import instance variables
        state = self.state
        inputs = self.inputs
        params_static = self.params_static
        params_dynamic = self.params_dynamic
        indexers = self.indexers
        # TODO: Remove these
        u_o = inputs[0]['u_o']
        n_o = self.n_o
        # Compute orifice hydraulic geometry
        orifice_hydraulic_geometry(state, params_static, params_dynamic, indexers, u_o, n_o)
    
    def _compute_boundary_indicator_variables(self):
        # Import instance variables
        state = self.state
        params_static = self.params_static
        params_dynamic = self.params_dynamic
        indexers = self.indexers
        # Compute boundary indicator variables
        compute_boundary_indicator_variables(state, params_static, params_dynamic, indexers)

    def _interpolate_junction_geometries(self):
        # Import instance variables
        params_dyn = self.params_dynamic
        indexers = self.indexers
        # TODO: Remove this
        _is_start = indexers[0]['is_start'].astype(np.bool_)
        _is_end = indexers[0]['is_end'].astype(np.bool_)
        # Interpolate geometries at junctions
        interpolate_junction_geometries(params_dyn, indexers, _is_start, _is_end)

    def _compute_froude_numbers(self):
        # Import instance variables
        state = self.state
        inputs = self.inputs
        params_stat = self.params_static
        params_dyn = self.params_dynamic
        indexers = self.indexers
        # TODO: Remove
        bc = inputs[0]['bc'].astype(np.bool_)
        # Compute Froude number at junctions and links
        compute_froude_numbers(state, inputs, params_stat, params_dyn, indexers, bc)
        compute_inertial_damping(params_dyn)

    def _interpolate_depths_at_links(self):
        # Import instance variables
        state = self.state
        params_stat = self.params_static
        params_dyn = self.params_dynamic
        indexers = self.indexers
        # Interpolate depths at links
        interpolate_depths_at_links(state, params_stat, params_dyn, indexers)
        interpolate_depths_at_superlink_ends(state, params_stat, params_dyn, indexers)

    def _interpolate_velocities_at_junctions(self):
        # Import instance variables
        state = self.state
        params_stat = self.params_static
        params_dyn = self.params_dynamic
        indexers = self.indexers
        # TODO: Remove
        _is_start = indexers[0]['is_start'].astype(np.bool_)
        _is_end = indexers[0]['is_end'].astype(np.bool_)
        # Interpolate depths at links
        interpolate_velocities_at_junctions(state, params_stat, params_dyn, indexers,
                                            _is_start, _is_end)

    def _compute_storage_areas(self):
        """
        Compute surface area of superjunctions at current time step.
        """
        # Import instance variables
        state = self.state
        params_static = self.params_static
        params_dynamic = self.params_dynamic
        indexers = self.indexers
        # TODO: Remove these
        _functional = params_static[0]['functional'].astype(np.bool_)
        _tabular = params_static[0]['tabular'].astype(np.bool_)
        min_depth = self.min_depth
        # Compute storage areas
        compute_storage_areas(state, params_static, params_dynamic, indexers,
                              _functional, _tabular, min_depth)

    def _compute_storage_volumes(self):
        """
        Compute storage volume of superjunctions at current time step.
        """
        # Import instance variables
        state = self.state
        params_static = self.params_static
        params_dynamic = self.params_dynamic
        indexers = self.indexers
        # TODO: Remove these
        _functional = params_static[0]['functional'].astype(np.bool_)
        _tabular = params_static[0]['tabular'].astype(np.bool_)
        min_depth = self.min_depth
        # Compute storage areas
        compute_storage_volumes(state, params_static, params_dynamic, indexers, 
                                _functional, _tabular, min_depth)
        #compute_link_storage_volumes(params_static, params_dynamic)
        # TODO: Temporary to maintain compatibility
        #return _V_sj

    def _link_velocities(self):
        """
        Compute velocity of flow at each link and junction.
        """
        # Import instance variables
        state = self.state
        params_static = self.params_static
        params_dynamic = self.params_dynamic
        indexers = self.indexers
        # Compute link and node velocities
        link_velocities(state, params_static, params_dynamic, indexers)

    def _link_coeffs(self):
        """
        Compute link momentum coefficients: a_ik, b_ik, c_ik and P_ik.
        """
        # Import instance variables
        state = self.state
        state_prev = self.state_prev
        params_static = self.params_static
        params_dynamic = self.params_dynamic
        coefficients = self.coefficients
        indexers = self.indexers
        # TODO: Remove these
        _dt = self._dt
        _ctrl = params_static[0]['ctrl'].astype(np.bool_)
        _link_start = indexers[0]['link_start'].astype(np.bool_)
        _link_end = indexers[0]['link_end'].astype(np.bool_)
        NK = self.NK
        # Compute link momentum coefficients
        link_coeffs(state, state_prev, params_static, params_dynamic, coefficients, 
                    indexers, _link_start, _link_end, _ctrl, _dt, NK)

    def _node_coeffs(self):
        """
        Compute nodal continuity coefficients: D_Ik and E_Ik.
        """
        # Import instance variables
        state = self.state
        state_prev = self.state_prev
        inputs = self.inputs
        params_static = self.params_static
        params_dynamic = self.params_dynamic
        coefficients = self.coefficients
        indexers = self.indexers
        # TODO: Remove these
        _dt = self._dt
        _is_start = indexers[0]['is_start'].astype(np.bool_)
        _is_end = indexers[0]['is_end'].astype(np.bool_)
        # Compute nodal continuity coefficients
        node_coeffs(state, state_prev, inputs, params_static, params_dynamic, 
                    coefficients, indexers, _is_start, _is_end, _dt)

    def _forward_recurrence(self):
        """
        Compute forward recurrence coefficients: T_ik, U_Ik, V_Ik, and W_Ik.
        """
        # Import instance variables
        params_dynamic = self.params_dynamic
        coefficients = self.coefficients
        indexers = self.indexers
        # TODO: Remove these
        NK = self.NK
        nk = self.indexers[0]['nk']
        # Compute forward recurrence coefficients
        forward_recurrence(params_dynamic, coefficients, indexers, NK, nk)

    def _backward_recurrence(self):
        """
        Compute backward recurrence coefficients: O_ik, X_Ik, Y_Ik, and Z_Ik.
        """
        # Import instance variables
        params_dynamic = self.params_dynamic
        coefficients = self.coefficients
        indexers = self.indexers
        # TODO: Remove these
        NK = self.NK
        nk = self.indexers[0]['nk']
        # Compute backward recurrence coefficients
        backward_recurrence(params_dynamic, coefficients, indexers, NK, nk)

    def _superlink_boundary_depth_coefficients(self):
        # Import instance variables
        coefficients = self.coefficients
        indexers = self.indexers
        # Compute superlink boundary depth coefficients
        superlink_boundary_depth_coefficients(coefficients, indexers)

    def _superlink_boundary_flow_coefficients(self):
        # Import instance variables
        params_dynamic = self.params_dynamic
        coefficients = self.coefficients
        indexers = self.indexers
        # Compute superlink boundary depth coefficients
        superlink_boundary_flow_coefficients(params_dynamic, coefficients, indexers)

    def _orifice_flow_coefficients(self):
        """
        Compute orifice flow coefficients: alpha_uo, beta_uo, chi_uo,
        alpha_do, beta_do, chi_do.
        """
        # Import instance variables
        state = self.state
        inputs = self.inputs
        params_static = self.params_static
        params_dynamic = self.params_dynamic
        coefficients = self.coefficients
        indexers = self.indexers
        # TODO: Remove
        u_o = inputs[0]['u_o'].astype(np.float64)
        _unidir_o = params_static[0]['unidir_o'].astype(np.bool_)
        # Compute orifice flow coefficients
        orifice_flow_coefficients(state, params_static, params_dynamic, coefficients, indexers, u_o, _unidir_o)

    def _weir_flow_coefficients(self):
        """
        Compute weir flow coefficients: alpha_uw, beta_uw, chi_uw,
        alpha_dw, beta_dw, chi_dw.
        """
        # Import instance variables
        state = self.state
        inputs = self.inputs
        params_static = self.params_static
        params_dynamic = self.params_dynamic
        coefficients = self.coefficients
        indexers = self.indexers
        # TODO: Remove
        u_w = inputs[0]['u_w'].astype(np.float64)
        # Compute weir flow coefficients
        weir_flow_coefficients(state, params_static, params_dynamic, coefficients, indexers, u_w)

    def _pump_flow_coefficients(self):
        """
        Compute pump flow coefficients: alpha_up, beta_up, chi_up,
        alpha_dp, beta_dp, chi_dp.
        """
        # Import instance variables
        state = self.state
        inputs = self.inputs
        params_static = self.params_static
        params_dynamic = self.params_dynamic
        coefficients = self.coefficients
        indexers = self.indexers
        # TODO: Remove
        u_p = inputs[0]['u_p'].astype(np.float64)
        # Compute pump flow coefficients
        pump_flow_coefficients(state, params_static, params_dynamic, coefficients, indexers, u_p)

    def _sparse_matrix_equations(self):
        """
        Construct sparse matrices A, O, W, P and b.
        """
        # Import instance variables
        state_prev = self.state_prev
        inputs = self.inputs
        params_static = self.params_static
        params_dynamic = self.params_dynamic
        indexers = self.indexers
        coefficients = self.coefficients
        matrices = self.matrices
        # TODO: Remove
        M = self.M
        NK = self.NK
        n_o = self.n_o
        n_w = self.n_w
        n_p = self.n_p
        bc = inputs[0]['bc'].astype(np.bool_)
        _dt = self._dt
        # Construct sparse matrices
        sparse_matrix_equations(state_prev, inputs, params_static, params_dynamic, indexers,
                                coefficients, matrices, M, NK, n_o, n_w, n_p, bc, _dt)

    def _solve_sparse_matrix(self):
        """
        Solve sparse system Ax = b for superjunction heads at time t + dt.
        """
        # Import instance variables
        state = self.state
        matrices = self.matrices
        # Solve sparse matrix
        solve_sparse_matrix(state, matrices)

    def solve_banded_matrix(self, u=None, implicit=True):
        raise NotImplementedError
        # Import instance variables
        A = self.A                    # Superlink/superjunction matrix
        b = self.b                    # Right-hand side vector
        bandwidth = self.bandwidth
        M = self.M
        AB = numba_create_banded(A, bandwidth, M)
        H_j_next = scipy.linalg.solve_banded((bandwidth, bandwidth), AB, b,
                                             check_finite=False, overwrite_ab=True)
        assert np.isfinite(H_j_next).all()
        # Export instance variables
        self.H_j = H_j_next

    def _solve_superlink_internals(self):
        """
        Solve for internal states of each superlink in the backward direction.
        """
        # Import instance variables
        state = self.state
        params_dynamic = self.params_dynamic
        coefficients = self.coefficients
        indexers = self.indexers
        # TODO: Remove
        NK = self.NK
        min_depth = self.min_depth
        # Solve internals
        solve_internals_backwards(state, params_dynamic, coefficients, indexers, NK, min_depth)

    def _solve_superlink_boundary_flows(self):
        """
        Solve for superlink boundary discharges given superjunction
        heads at time t + dt.
        """
        # Import instance variables
        state = self.state
        coefficients = self.coefficients
        indexers = self.indexers
        # Compute superlink boundary flows
        solve_superlink_boundary_flows(state, coefficients, indexers)

    def _solve_orifice_flows(self):
        """
        Solve for orifice discharges given superjunction heads at time t + dt.
        """
        # Import instance variables
        state = self.state
        inputs = self.inputs
        params_static = self.params_static
        params_dynamic = self.params_dynamic
        indexers = self.indexers
        # TODO: Remove
        u_o = inputs[0]['u_o'].astype(np.float64)
        _unidir_o = params_static[0]['unidir_o'].astype(np.bool_)
        # Compute orifice flows
        solve_orifice_flows(state, params_static, params_dynamic, indexers, _unidir_o, u_o)

    def _solve_weir_flows(self):
        """
        Solve for weir discharges given superjunction heads at time t + dt.
        """
        # Import instance variables
        state = self.state
        inputs = self.inputs
        params_static = self.params_static
        params_dynamic = self.params_dynamic
        indexers = self.indexers
        # TODO: Remove
        u_w = inputs[0]['u_w'].astype(np.float64)
        # Compute weir flows
        solve_weir_flows(state, params_static, params_dynamic, indexers, u_w)

    def _solve_pump_flows(self):
        """
        Solve for pump discharges given superjunction heads at time t + dt.
        """
        # Import instance variables
        state = self.state
        inputs = self.inputs
        params_static = self.params_static
        params_dynamic = self.params_dynamic
        indexers = self.indexers
        # TODO: Remove
        u_p = inputs[0]['u_p'].astype(np.float64)
        # Compute pump flows
        solve_pump_flows(state, params_static, params_dynamic, indexers, u_p)
    
    def _solve_superlink_boundary_depths(self):
        """
        Solve for superlink boundary depths given superjunction
        heads at time t + dt.
        """
        # Import instance variables
        state = self.state
        params_dynamic = self.params_dynamic
        coefficients = self.coefficients
        # Solve superlink boundary depths
        solve_superlink_boundary_depths(state, params_dynamic, coefficients)

    def _compute_boundary_flows(self):
        """
        Compute the inflow or outflow at superjunctions with boundary conditions
        """
        # Import instance variables
        state = self.state
        state_prev = self.state_prev
        inputs = self.inputs
        params_dynamic = self.params_dynamic
        indexers = self.indexers
        # TODO: Remove
        bc = inputs[0]['bc'].astype(np.bool_)
        dt = self._dt
        # Compute boundary flows
        compute_boundary_flows(state, state_prev, inputs, params_dynamic, indexers, bc, dt)

    def save_state(self):
        """
        Save current model state
        """
        state = self.state
        saved_states = self.state_prev
        # Write states to 
        saved_states[:] = state[:]
        for _, callback in self.callbacks.items():
            callback.__on_save_state__()

    def _set_default_inputs(self, H_bc, Q_in, Q_0Ik, u_o, u_w, u_p):
        inputs = self.inputs
        if H_bc is None:
            H_bc = inputs[0]['H_bc']
        if Q_in is None:
            Q_in = np.zeros(self.M, dtype=np.float64)
        if Q_0Ik is None:
            Q_0Ik = np.zeros(self.NIk, dtype=np.float64)
        if u_o is None:
            u_o = np.zeros(self.n_o, dtype=np.float64) 
        if u_w is None:
            u_w = np.zeros(self.n_w, dtype=np.float64) 
        if u_p is None:
            u_p = np.zeros(self.n_p, dtype=np.float64) 
        inputs['H_bc'][:] = H_bc
        inputs['Q_in'][:] = Q_in
        inputs['Q_0Ik'][:] = Q_0Ik
        inputs['u_o'][:] = u_o
        inputs['u_w'][:] = u_w
        inputs['u_p'][:] = u_p

    def _set_positive_depths(self):
        state = self.state[0]
        params_static = self.params_static[0]
        min_depth = self.min_depth
        H_j = state['H_j']
        h_Ik = state['h_Ik']
        z_inv_j = params_static['z_inv_j']
        min_depth_exceeded_j = H_j < z_inv_j + min_depth
        min_depth_exceeded_Ik = h_Ik < min_depth
        if min_depth_exceeded_j.any() or min_depth_exceeded_Ik.any():
            self.logger.info(f'Minimum depth exceeded (t={self.t}, iter={self.iter_elapsed}).')
            H_j[:] = np.maximum(H_j, z_inv_j + min_depth)
            h_Ik[:] = np.maximum(h_Ik, min_depth)

    def plot_profile(self, js, ax=None, width=1, superlink_kwargs={},
                     superjunction_kwargs={}):
        return (pipedream_solver
                .visualization
                .plot_profile(self, js=js, ax=ax, width=width,
                              superlink_kwargs=superlink_kwargs,
                              superjunction_kwargs=superjunction_kwargs))

    def plot_network_2d(self, ax=None, superjunction_kwargs={}, junction_kwargs={},
                    link_kwargs={}, orifice_kwargs={}, weir_kwargs={}, pump_kwargs={}):
        return (pipedream_solver
                .visualization
                .plot_network_2d(self, ax=ax,
                                 superjunction_kwargs=superjunction_kwargs,
                                 junction_kwargs=junction_kwargs,
                                 link_kwargs=link_kwargs,
                                 orifice_kwargs=orifice_kwargs,
                                 weir_kwargs=weir_kwargs,
                                 pump_kwargs=pump_kwargs))

    def plot_network_3d(self, ax=None, superjunction_signal=None, junction_signal=None,
                        superjunction_stems=True, junction_stems=True,
                        border=True, fill=True, base_line_kwargs={}, superjunction_stem_kwargs={},
                        junction_stem_kwargs={}, border_kwargs={}, fill_kwargs={},
                        orifice_kwargs={}, weir_kwargs={}, pump_kwargs={}):
        return (pipedream_solver
                .visualization
                .plot_network_3d(self, ax=ax,
                                 superjunction_signal=superjunction_signal,
                                 junction_signal=junction_signal,
                                 superjunction_stems=superjunction_stems,
                                 junction_stems=junction_stems,
                                 border=border,
                                 fill=fill,
                                 base_line_kwargs=base_line_kwargs,
                                 superjunction_stem_kwargs=superjunction_stem_kwargs,
                                 junction_stem_kwargs=junction_stem_kwargs,
                                 border_kwargs=border_kwargs,
                                 fill_kwargs=fill_kwargs,
                                 orifice_kwargs=orifice_kwargs,
                                 weir_kwargs=weir_kwargs,
                                 pump_kwargs=pump_kwargs))

    def spinup(self, n_steps=100, dt=10, Q_in=None, Q_0Ik=None, reset_counters=True, **kwargs):
        """
        Spin up solver for a given number of steps to avoid running a completely dry model.
        """
        if Q_in is None:
            Q_in = 1e-6 * np.ones(self.M)
        if Q_0Ik is None:
            Q_0Ik = 1e-6 * np.ones(self.NIk)
        for _ in range(n_steps):
            self.step(dt=dt, Q_in=Q_in, Q_0Ik=Q_0Ik, **kwargs)
        if reset_counters:
            self.t = 0.
            self.iter_count = 0

    def _setup_step(self):
        self._compute_boundary_indicator_variables()
        self._interpolate_depths_at_links()
        self._link_hydraulic_geometry()
        self._boundary_hydraulic_geometry()
        if self.orifices is not None:
            self._orifice_hydraulic_geometry()
        self._interpolate_junction_geometries()
        self._compute_storage_areas()
        self._compute_storage_volumes()
        self._link_velocities()
        self._interpolate_velocities_at_junctions()
        self._compute_froude_numbers()
        self._link_coeffs()
        self._node_coeffs()
        self._forward_recurrence()
        self._backward_recurrence()
        self._superlink_boundary_depth_coefficients()
        self._superlink_boundary_flow_coefficients()
        if self.orifices is not None:
            self._orifice_flow_coefficients()
        if self.weirs is not None:
            self._weir_flow_coefficients()
        if self.pumps is not None:
            self._pump_flow_coefficients()
        self._sparse_matrix_equations()

    def _solve_step(self):
        dt = self._dt
        #if banded:
        #    self.solve_banded_matrix(implicit=implicit)
        #else:
        #    self.solve_sparse_matrix(implicit=implicit)
        self._solve_sparse_matrix()
        self._solve_superlink_boundary_flows()
        if self.orifices is not None:
            self._solve_orifice_flows()
        if self.weirs is not None:
            self._solve_weir_flows()
        if self.pumps is not None:
            self._solve_pump_flows()
        self._solve_superlink_boundary_depths()
        self._solve_superlink_internals()
        self._compute_boundary_flows()
        self.iter_count += 1
        self.t += dt

    def step(self, H_bc=None, Q_in=None, Q_0Ik=None, u_o=None, u_w=None, u_p=None, dt=None,
             num_iter=1, banded=False):
        """
        Advance model forward to next time step, computing hydraulic states.

        Inputs:
        -------
        H_bc : np.ndarray (M)
            Boundary stage at each superjunction (m)
        Q_in : np.ndarray (M)
            Direct inflow at each superjunction (m^3/s)
        Q_0Ik : np.ndarray (MK)
            Direct inflow at each junction (m^3/s)
        u_o : np.ndarray (o)
            Orifice control signal. Represents fraction of orifice open (0-1).
        u_w : np.ndarray (w)
            Weir control signal. Represents fraction of weir open (0-1).
        u_p : np.ndarray (p)
            Pump control signal. Represents fraction of maximum pump flow (0-1).
        dt : float
            Time step to advance (s)
        first_time : bool
            Set True if this is the first step the model has performed.
        banded : bool
            If True, use banded matrix solver. Set to value of `self.banded` by default.
        first_iter : bool
            True if this is the first iteration when iterating towards convergence.
        num_iter : int
            Number of iterations to perform when iterating towards convergence.
        head_tol : float
            Maximum allowable head tolerance when iterating towards convergence (m).
        implicit : bool
            (Deprecated)
        """
        for _, callback in self.callbacks.items():
            callback.__on_step_start__(H_bc=H_bc, Q_in=Q_in, Q_0Ik=Q_0Ik, u_o=u_o, u_w=u_w, u_p=u_p, 
                                       dt=dt, num_iter=num_iter)
        self._dt = dt
        self.save_state()
        self._set_default_inputs(H_bc=H_bc, Q_in=Q_in, Q_0Ik=Q_0Ik,
                                 u_o=u_o, u_w=u_w, u_p=u_p)
        self.iter_elapsed = 0
        self._set_positive_depths()
        self._setup_step()
        for _, callback in self.callbacks.items():
            callback.__on_step_end__(H_bc=H_bc, Q_in=Q_in, Q_0Ik=Q_0Ik, u_o=u_o, u_w=u_w, u_p=u_p, 
                                     dt=dt, num_iter=num_iter)

