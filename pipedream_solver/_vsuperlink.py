import numpy as np
from numba import njit, prange
from numba.types import float64, int64, uint32, uint16, uint8, boolean, UniTuple, Tuple, List, DictType, void
import pipedream_solver.ngeometry

SMALLEST_NORMAL = np.finfo(np.float64).smallest_normal

MIN_SJ_AREA = 1e-8

CIRCULAR = 1
RECT_CLOSED = 2
RECT_OPEN = 3
TRIANGULAR = 4
TRAPEZOIDAL = 5
PARABOLIC = 6
ELLIPTICAL = 7
WIDE = 8
FORCE_MAIN = 9
FLOODPLAIN = 10

@njit
def sigmoid(x, loc=0, scale=1):
    return 1 / (1 + np.exp(-(x - loc) / scale))

@njit
def softplus(x, loc=0., scale=1., a=10.):
    return np.log(1 + np.exp(a * scale * (x - loc))) / a

@njit
def scaling_function(x, c, n):
    a = c**n * (n + 1) / (n - 1)
    return 1 + a / x**n

@njit(int64(float64[:], float64[:], float64[:], float64[:], float64[:],
            float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
            int64[:], int64[:], int64[:]),
      cache=True)
def numba_hydraulic_geometry(_A_ik, _Pe_ik, _R_ik, _B_ik, _h_Ik,
                             _g1_ik, _g2_ik, _g3_ik, _g4_ik, _g5_ik, _g6_ik, _g7_ik,
                             _geom_codes, _Ik, _ik):
    n = len(_ik)
    for i in range(n):
        I = _Ik[i]
        geom_code = _geom_codes[i]
        h_i = _h_Ik[I]
        g1_i = _g1_ik[i]
        g2_i = _g2_ik[i]
        g3_i = _g3_ik[i]
        g4_i = _g4_ik[i]
        g5_i = _g5_ik[i]
        g6_i = _g6_ik[i]
        g7_i = _g7_ik[i]
        if geom_code:
            if geom_code == CIRCULAR:
                _A_ik[i] = pipedream_solver.ngeometry.Circular_A_ik(h_i, g1_i, g2_i)
                _Pe_ik[i] = pipedream_solver.ngeometry.Circular_Pe_ik(h_i, g1_i, g2_i)
                _R_ik[i] = pipedream_solver.ngeometry.Circular_R_ik(_A_ik[i], _Pe_ik[i])
                _B_ik[i] = pipedream_solver.ngeometry.Circular_B_ik(h_i, g1_i, g2_i)
            elif geom_code == RECT_CLOSED:
                _A_ik[i] = pipedream_solver.ngeometry.Rect_Closed_A_ik(h_i, g1_i, g2_i)
                _Pe_ik[i] = pipedream_solver.ngeometry.Rect_Closed_Pe_ik(h_i, g1_i, g2_i)
                _R_ik[i] = pipedream_solver.ngeometry.Rect_Closed_R_ik(_A_ik[i], _Pe_ik[i])
                _B_ik[i] = pipedream_solver.ngeometry.Rect_Closed_B_ik(h_i, g1_i, g2_i, g3_i)
            elif geom_code == RECT_OPEN:
                _A_ik[i] = pipedream_solver.ngeometry.Rect_Open_A_ik(h_i, g1_i, g2_i)
                _Pe_ik[i] = pipedream_solver.ngeometry.Rect_Open_Pe_ik(h_i, g1_i, g2_i)
                _R_ik[i] = pipedream_solver.ngeometry.Rect_Open_R_ik(_A_ik[i], _Pe_ik[i])
                _B_ik[i] = pipedream_solver.ngeometry.Rect_Open_B_ik(h_i, g1_i, g2_i)
            elif geom_code == TRIANGULAR:
                _A_ik[i] = pipedream_solver.ngeometry.Triangular_A_ik(h_i, g1_i, g2_i)
                _Pe_ik[i] = pipedream_solver.ngeometry.Triangular_Pe_ik(h_i, g1_i, g2_i)
                _R_ik[i] = pipedream_solver.ngeometry.Triangular_R_ik(_A_ik[i], _Pe_ik[i])
                _B_ik[i] = pipedream_solver.ngeometry.Triangular_B_ik(h_i, g1_i, g2_i)
            elif geom_code == TRAPEZOIDAL:
                _A_ik[i] = pipedream_solver.ngeometry.Trapezoidal_A_ik(h_i, g1_i, g2_i, g3_i)
                _Pe_ik[i] = pipedream_solver.ngeometry.Trapezoidal_Pe_ik(h_i, g1_i, g2_i, g3_i)
                _R_ik[i] = pipedream_solver.ngeometry.Trapezoidal_R_ik(_A_ik[i], _Pe_ik[i])
                _B_ik[i] = pipedream_solver.ngeometry.Trapezoidal_B_ik(h_i, g1_i, g2_i, g3_i)
            elif geom_code == PARABOLIC:
                _A_ik[i] = pipedream_solver.ngeometry.Parabolic_A_ik(h_i, g1_i, g2_i)
                _Pe_ik[i] = pipedream_solver.ngeometry.Parabolic_Pe_ik(h_i, g1_i, g2_i)
                _R_ik[i] = pipedream_solver.ngeometry.Parabolic_R_ik(_A_ik[i], _Pe_ik[i])
                _B_ik[i] = pipedream_solver.ngeometry.Parabolic_B_ik(h_i, g1_i, g2_i)
            elif geom_code == ELLIPTICAL:
                raise NotImplementedError
            elif geom_code == WIDE:
                _A_ik[i] = pipedream_solver.ngeometry.Wide_A_ik(h_i, g1_i, g2_i)
                _Pe_ik[i] = pipedream_solver.ngeometry.Wide_Pe_ik(h_i, g1_i, g2_i)
                _R_ik[i] = pipedream_solver.ngeometry.Wide_R_ik(_A_ik[i], _Pe_ik[i])
                _B_ik[i] = pipedream_solver.ngeometry.Wide_B_ik(h_i, g1_i, g2_i)
            elif geom_code == FORCE_MAIN:
                _A_ik[i] = pipedream_solver.ngeometry.Force_Main_A_ik(h_i, g1_i, g2_i)
                _Pe_ik[i] = pipedream_solver.ngeometry.Force_Main_Pe_ik(h_i, g1_i, g2_i)
                _R_ik[i] = pipedream_solver.ngeometry.Force_Main_R_ik(_A_ik[i], _Pe_ik[i])
                _B_ik[i] = pipedream_solver.ngeometry.Force_Main_B_ik(h_i, g1_i, g2_i)
            elif geom_code == FLOODPLAIN:
                _A_ik[i] = pipedream_solver.ngeometry.Floodplain_A_ik(h_i, g1_i, g2_i,
                                                                      g3_i, g4_i, g5_i, g6_i, g7_i)
                _Pe_ik[i] = pipedream_solver.ngeometry.Floodplain_Pe_ik(h_i, g1_i, g2_i,
                                                                        g3_i, g4_i, g5_i, g6_i, g7_i)
                _R_ik[i] = pipedream_solver.ngeometry.Floodplain_R_ik(_A_ik[i], _Pe_ik[i])
                _B_ik[i] = pipedream_solver.ngeometry.Floodplain_B_ik(h_i, g1_i, g2_i,
                                                                      g3_i, g4_i, g5_i, g6_i, g7_i)
    return 1

@njit(int64(float64[:], float64[:], float64[:], float64[:], float64[:],
            float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
            int64[:], int64[:]),
      cache=True)
def numba_boundary_geometry(_A_bk, _Pe_bk, _R_bk, _B_bk, _h_Ik,
                            _g1_ik, _g2_ik, _g3_ik, _g4_ik, _g5_ik, _g6_ik, _g7_ik,
                            _geom_codes, _i_bk):
    n = len(_i_bk)
    for k in range(n):
        i = _i_bk[k]
        #I = _I_bk[k]
        #j = _J_bk[k]
        # TODO: If theta is zero, should return critical depth
        h_i = _h_Ik[k]
        #h_Ip1 = _theta_bk[k] * (_H_j[j] - _z_inv_bk[k])
        #h_i = (h_I + h_Ip1) / 2
        geom_code = _geom_codes[i]
        g1_i = _g1_ik[i]
        g2_i = _g2_ik[i]
        g3_i = _g3_ik[i]
        g4_i = _g4_ik[i]
        g5_i = _g5_ik[i]
        g6_i = _g6_ik[i]
        g7_i = _g7_ik[i]
        if geom_code:
            if geom_code == CIRCULAR:
                _A_bk[k] = pipedream_solver.ngeometry.Circular_A_ik(h_i, g1_i, g2_i)
                _Pe_bk[k] = pipedream_solver.ngeometry.Circular_Pe_ik(h_i, g1_i, g2_i)
                _R_bk[k] = pipedream_solver.ngeometry.Circular_R_ik(_A_bk[k], _Pe_bk[k])
                _B_bk[k] = pipedream_solver.ngeometry.Circular_B_ik(h_i, g1_i, g2_i)
            elif geom_code == RECT_CLOSED:
                _A_bk[k] = pipedream_solver.ngeometry.Rect_Closed_A_ik(h_i, g1_i, g2_i)
                _Pe_bk[k] = pipedream_solver.ngeometry.Rect_Closed_Pe_ik(h_i, g1_i, g2_i)
                _R_bk[k] = pipedream_solver.ngeometry.Rect_Closed_R_ik(_A_bk[k], _Pe_bk[k])
                _B_bk[k] = pipedream_solver.ngeometry.Rect_Closed_B_ik(h_i, g1_i, g2_i, g3_i)
            elif geom_code == RECT_OPEN:
                _A_bk[k] = pipedream_solver.ngeometry.Rect_Open_A_ik(h_i, g1_i, g2_i)
                _Pe_bk[k] = pipedream_solver.ngeometry.Rect_Open_Pe_ik(h_i, g1_i, g2_i)
                _R_bk[k] = pipedream_solver.ngeometry.Rect_Open_R_ik(_A_bk[k], _Pe_bk[k])
                _B_bk[k] = pipedream_solver.ngeometry.Rect_Open_B_ik(h_i, g1_i, g2_i)
            elif geom_code == TRIANGULAR:
                _A_bk[k] = pipedream_solver.ngeometry.Triangular_A_ik(h_i, g1_i, g2_i)
                _Pe_bk[k] = pipedream_solver.ngeometry.Triangular_Pe_ik(h_i, g1_i, g2_i)
                _R_bk[k] = pipedream_solver.ngeometry.Triangular_R_ik(_A_bk[k], _Pe_bk[k])
                _B_bk[k] = pipedream_solver.ngeometry.Triangular_B_ik(h_i, g1_i, g2_i)
            elif geom_code == TRAPEZOIDAL:
                _A_bk[k] = pipedream_solver.ngeometry.Trapezoidal_A_ik(h_i, g1_i, g2_i, g3_i)
                _Pe_bk[k] = pipedream_solver.ngeometry.Trapezoidal_Pe_ik(h_i, g1_i, g2_i, g3_i)
                _R_bk[k] = pipedream_solver.ngeometry.Trapezoidal_R_ik(_A_bk[k], _Pe_bk[k])
                _B_bk[k] = pipedream_solver.ngeometry.Trapezoidal_B_ik(h_i, g1_i, g2_i, g3_i)
            elif geom_code == PARABOLIC:
                _A_bk[k] = pipedream_solver.ngeometry.Parabolic_A_ik(h_i, g1_i, g2_i)
                _Pe_bk[k] = pipedream_solver.ngeometry.Parabolic_Pe_ik(h_i, g1_i, g2_i)
                _R_bk[k] = pipedream_solver.ngeometry.Parabolic_R_ik(_A_bk[k], _Pe_bk[k])
                _B_bk[k] = pipedream_solver.ngeometry.Parabolic_B_ik(h_i, g1_i, g2_i)
            elif geom_code == ELLIPTICAL:
                raise NotImplementedError
            elif geom_code == WIDE:
                _A_bk[k] = pipedream_solver.ngeometry.Wide_A_ik(h_i, g1_i, g2_i)
                _Pe_bk[k] = pipedream_solver.ngeometry.Wide_Pe_ik(h_i, g1_i, g2_i)
                _R_bk[k] = pipedream_solver.ngeometry.Wide_R_ik(_A_bk[k], _Pe_bk[k])
                _B_bk[k] = pipedream_solver.ngeometry.Wide_B_ik(h_i, g1_i, g2_i)
            elif geom_code == FORCE_MAIN:
                _A_bk[k] = pipedream_solver.ngeometry.Force_Main_A_ik(h_i, g1_i, g2_i)
                _Pe_bk[k] = pipedream_solver.ngeometry.Force_Main_Pe_ik(h_i, g1_i, g2_i)
                _R_bk[k] = pipedream_solver.ngeometry.Force_Main_R_ik(_A_bk[k], _Pe_bk[k])
                _B_bk[k] = pipedream_solver.ngeometry.Force_Main_B_ik(h_i, g1_i, g2_i)
            elif geom_code == FLOODPLAIN:
                _A_bk[k] = pipedream_solver.ngeometry.Floodplain_A_ik(h_i, g1_i, g2_i,
                                                                      g3_i, g4_i, g5_i, g6_i, g7_i)
                _Pe_bk[k] = pipedream_solver.ngeometry.Floodplain_Pe_ik(h_i, g1_i, g2_i,
                                                                        g3_i, g4_i, g5_i, g6_i, g7_i)
                _R_bk[k] = pipedream_solver.ngeometry.Floodplain_R_ik(_A_bk[k], _Pe_bk[k])
                _B_bk[k] = pipedream_solver.ngeometry.Floodplain_B_ik(h_i, g1_i, g2_i,
                                                                      g3_i, g4_i, g5_i, g6_i, g7_i)
    return 1

@njit(int64(float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
            int64[:], int64),
      cache=True)
def numba_orifice_geometry(_Ao, h_eo, u_o, _g1_o, _g2_o, _g3_o, _geom_codes_o, n_o):
    for i in range(n_o):
        geom_code = _geom_codes_o[i]
        g1 = _g1_o[i]
        g2 = _g2_o[i]
        g3 = _g3_o[i]
        u = u_o[i]
        h_e = h_eo[i]
        if geom_code:
            if geom_code == CIRCULAR:
                _Ao[i] = pipedream_solver.ngeometry.Circular_A_ik(h_e, g1 * u, g2)
            elif geom_code == RECT_CLOSED:
                _Ao[i] = pipedream_solver.ngeometry.Rect_Closed_A_ik(h_e, g1 * u, g2)
            elif geom_code == RECT_OPEN:
                _Ao[i] = pipedream_solver.ngeometry.Rect_Open_A_ik(h_e, g1 * u, g2)
            elif geom_code == TRIANGULAR:
                _Ao[i] = pipedream_solver.ngeometry.Triangular_A_ik(h_e, g1 * u, g2)
            elif geom_code == TRAPEZOIDAL:
                _Ao[i] = pipedream_solver.ngeometry.Trapezoidal_A_ik(h_e, g1 * u, g2, g3)
            elif geom_code == PARABOLIC:
                _Ao[i] = pipedream_solver.ngeometry.Parabolic_A_ik(h_e, g1 * u, g2)
            elif geom_code == ELLIPTICAL:
                raise NotImplementedError
            elif geom_code == WIDE:
                _Ao[i] = pipedream_solver.ngeometry.Wide_A_ik(h_e, g1 * u, g2)
            elif geom_code == FORCE_MAIN:
                _Ao[i] = pipedream_solver.ngeometry.Force_Main_A_ik(h_e, g1 * u, g2)
            elif geom_code == FLOODPLAIN:
                # TODO: This can be implemented
                raise NotImplementedError
    return 1

@njit(int64(float64[:], float64[:], float64[:], float64[:], float64[:], boolean[:], float64[:],
            float64[:], float64[:], float64[:], float64[:],
            int64[:], int64[:], int64[:], int64[:], int64[:]),
      cache=True)
def numba_transect_geometry(_A_ik, _Pe_ik, _R_ik, _B_ik, _h_Ik, _is_irregular, _transect_zs,
                            _transect_As, _transect_Bs, _transect_Pes, _transect_Rs,
                            _transect_codes, _transect_inds, _transect_lens, _Ik, _ik):
    n = len(_ik)
    for i in range(n):
        is_irregular = _is_irregular[i]
        if is_irregular:
            I = _Ik[i]
            #Ip1 = I + 1
            transect_code = _transect_codes[i]
            h_i = _h_Ik[I]
            #h_Ip1 = _h_Ik[Ip1]
            #h_i = (h_I + h_Ip1) / 2
            start = _transect_inds[transect_code]
            size = _transect_lens[transect_code]
            end = start + size
            _z_range = _transect_zs[start:end]
            _A_range = _transect_As[start:end]
            _B_range = _transect_Bs[start:end]
            _Pe_range = _transect_Pes[start:end]
            _R_range = _transect_Rs[start:end]
            _A_ik[i] = pipedream_solver.ngeometry.interpolate_geometry(h_i, _z_range, _A_range, 1)
            _B_ik[i] = pipedream_solver.ngeometry.interpolate_geometry(h_i, _z_range, _B_range, 1)
            _Pe_ik[i] = pipedream_solver.ngeometry.interpolate_geometry(h_i, _z_range, _Pe_range, 1)
            _R_ik[i] = pipedream_solver.ngeometry.interpolate_geometry(h_i, _z_range, _R_range, 1)
    return 1

@njit(int64(float64[:], float64[:], float64[:], float64[:], float64[:],
            boolean[:], float64[:], float64[:], float64[:],
            float64[:], float64[:], int64[:], int64[:],
            int64[:], int64[:]),
      cache=True)
def numba_boundary_transect(_A_bk, _Pe_bk, _R_bk, _B_bk, _h_Ik,
                            _is_irregular, _transect_zs, _transect_As, _transect_Bs,
                            _transect_Pes, _transect_Rs, _transect_codes, _transect_inds,
                            _transect_lens, _i_bk):
    n = len(_i_bk)
    for k in range(n):
        i = _i_bk[k]
        #I = _I_bk[k]
        #j = _J_bk[k]
        is_irregular_bk = _is_irregular[i]
        if is_irregular_bk:
            h_i = _h_Ik[k]
            # TODO: This should incorporate theta
            #h_Ip1 = _theta_bk[k] * (_H_j[j] - _z_inv_bk[k])
            transect_code = _transect_codes[i]
            #h_i = (h_I + h_Ip1) / 2
            start = _transect_inds[transect_code]
            size = _transect_lens[transect_code]
            end = start + size
            _z_range = _transect_zs[start:end]
            _A_range = _transect_As[start:end]
            _B_range = _transect_Bs[start:end]
            _Pe_range = _transect_Pes[start:end]
            _R_range = _transect_Rs[start:end]
            _A_bk[k] = pipedream_solver.ngeometry.interpolate_geometry(h_i, _z_range, _A_range, 1)
            _B_bk[k] = pipedream_solver.ngeometry.interpolate_geometry(h_i, _z_range, _B_range, 1)
            _Pe_bk[k] = pipedream_solver.ngeometry.interpolate_geometry(h_i, _z_range, _Pe_range, 1)
            _R_bk[k] = pipedream_solver.ngeometry.interpolate_geometry(h_i, _z_range, _R_range, 1)
    return 1

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], boolean[:]),
      cache=True)
def numba_compute_functional_storage_areas(h, A, a, b, c, _functional):
    M = h.size
    for j in range(M):
        if _functional[j]:
            if h[j] < 0:
                A[j] = 0
            else:
                A[j] = max(a[j] * (h[j]**b[j]) + c[j], MIN_SJ_AREA)
    return A

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], boolean[:]),
      cache=True)
def numba_compute_functional_storage_volumes(h, V, a, b, c, _functional):
    M = h.size
    for j in range(M):
        if _functional[j]:
            if h[j] < 0:
                V[j] = 0
            else:
                # TODO: Ensure this works when functional storage area is negative
                V[j] = (a[j] / (b[j] + 1)) * h[j] ** (b[j] + 1) + c[j] * h[j]
    return V

@njit
def numba_compute_tabular_storage_areas(h_j, A_sj, hs, As, sjs, sts, inds, lens):
    n = sjs.size
    for i in range(n):
        sj = sjs[i]
        st = sts[i]
        ind = inds[st]
        size = lens[st]
        h_range = hs[ind:ind+size]
        A_range = As[ind:ind+size]
        Amin = A_range.min()
        Amax = A_range.max()
        h_search = h_j[sj]
        ix = np.searchsorted(h_range, h_search)
        # NOTE: np.interp not supported in this version of numba
        # A_result = np.interp(h_search, h_range, A_range)
        # A_out[i] = A_result
        if (ix == 0):
            A_sj[sj] = Amin
        elif (ix >= size):
            A_sj[sj] = Amax
        else:
            dx_0 = h_search - h_range[ix - 1]
            dx_1 = h_range[ix] - h_search
            frac = dx_0 / (dx_0 + dx_1)
            A_sj[sj] = (1 - frac) * A_range[ix - 1] + (frac) * A_range[ix]
    return A_sj

@njit
def numba_compute_tabular_storage_volumes(h_j, V_sj, hs, As, Vs, sjs, sts, inds, lens):
    n = sjs.size
    for i in range(n):
        sj = sjs[i]
        st = sts[i]
        ind = inds[st]
        size = lens[st]
        h_range = hs[ind:ind+size]
        A_range = As[ind:ind+size]
        V_range = Vs[ind:ind+size]
        hmax = h_range.max()
        Vmin = V_range.min()
        Vmax = V_range.max()
        Amax = A_range.max()
        h_search = h_j[sj]
        ix = np.searchsorted(h_range, h_search)
        # NOTE: np.interp not supported in this version of numba
        # A_result = np.interp(h_search, h_range, A_range)
        # A_out[i] = A_result
        if (ix == 0):
            V_sj[sj] = Vmin
        elif (ix >= size):
            V_sj[sj] = Vmax + Amax * (h_search - hmax)
        else:
            dx_0 = h_search - h_range[ix - 1]
            dx_1 = h_range[ix] - h_search
            frac = dx_0 / (dx_0 + dx_1)
            V_sj[sj] = (1 - frac) * V_range[ix - 1] + (frac) * V_range[ix]
    return V_sj

@njit
def compute_link_storage_volumes(params_stat, params_dyn):
    # Import instance variables
    params_stat = params_stat[0]
    params_dyn = params_dyn[0]
    dx_ik = params_stat.dx_ik
    dx_uk = params_stat.dx_uk
    dx_dk = params_stat.dx_dk
    A_ik = params_dyn.A_ik
    A_uik = params_dyn.A_uik
    A_dik = params_dyn.A_dik
    A_uk = params_dyn.A_uk
    A_uuk = params_dyn.A_uuk
    A_duk = params_dyn.A_duk
    A_dk = params_dyn.A_dk
    A_udk = params_dyn.A_udk
    A_ddk = params_dyn.A_ddk
    # Output variables
    V_uik = params_dyn.V_uik
    V_dik = params_dyn.V_dik
    V_uuk = params_dyn.V_uuk
    V_duk = params_dyn.V_duk
    V_udk = params_dyn.V_udk
    V_ddk = params_dyn.V_ddk
    # Compute upstream frustum
    V_uik[:] = (1. / 3.) * (dx_ik / 2.) * (A_uik + A_ik + np.sqrt(A_uik * A_ik))
    V_dik[:] = (1. / 3.) * (dx_ik / 2.) * (A_dik + A_ik + np.sqrt(A_dik * A_ik))
    V_uuk[:] = (1. / 3.) * (dx_uk / 2.) * (A_uuk + A_uk + np.sqrt(A_uuk * A_uk))
    V_duk[:] = (1. / 3.) * (dx_uk / 2.) * (A_duk + A_uk + np.sqrt(A_duk * A_uk))
    V_udk[:] = (1. / 3.) * (dx_dk / 2.) * (A_udk + A_dk + np.sqrt(A_udk * A_dk))
    V_ddk[:] = (1. / 3.) * (dx_dk / 2.) * (A_ddk + A_dk + np.sqrt(A_ddk * A_dk))

@njit(float64(float64, float64, float64, float64, float64, float64, float64))
def friction_slope(Q_ik_t, dx_ik, A_ik, R_ik, n_ik, Sf_method_ik, g=9.81):
    if A_ik > 0:
        # Chezy-Manning eq.
        if Sf_method_ik == 0:
            t_1 = (g * n_ik**2 * np.abs(Q_ik_t) * dx_ik
                   / A_ik / R_ik**(4/3))
        # Hazen-Williams eq.
        elif Sf_method_ik == 1:
            t_1 = (1.354 * g * np.abs(Q_ik_t)**0.85 * dx_ik
                   / A_ik**0.85 / n_ik**1.85 / R_ik**1.1655)
        # Darcy-Weisbach eq.
        elif Sf_method_ik == 2:
            # kinematic viscosity(meter^2/sec), we can consider this is constant.
            nu = 0.0000010034
            Re = (np.abs(Q_ik_t) / A_ik) * 4 * R_ik / nu
            if Re > 2000:
                f = 0.25 / (np.log10(n_ik / (3.7 * 4 * R_ik) + 5.74 / (Re**0.9)))**2
            elif (Re > 0) and (Re <= 2000):
                f = 64 / Re
            elif (Re == 0):
                f = 0.1
            else:
                raise ValueError('Reynolds number outside allowable range')
            t_1 = (0.01274 * g * f * np.abs(Q_ik_t) * dx_ik
                   / (A_ik * R_ik))
        else:
            raise ValueError('Invalid friction method.')
        return t_1
    else:
        return 0.

@njit(float64[:](float64[:], float64[:]),
      cache=True)
def numba_a_ik(u_Im1k, sigma_ik):
    """
    Compute link coefficient 'a' for link i, superlink k.
    """
    return -np.maximum(u_Im1k, 0) * sigma_ik
    #return -softplus(u_Ik, a=10) * sigma_ik

@njit(float64[:](float64[:], float64[:]),
      cache=True)
def numba_c_ik(u_Ip1k, sigma_ik):
    """
    Compute link coefficient 'c' for link i, superlink k.
    """
    return -np.maximum(-u_Ip1k, 0) * sigma_ik
    #return -softplus(-u_Ip1k, a=10) * sigma_ik

@njit(float64[:](float64[:], float64, float64[:], float64[:], float64[:], float64[:], float64[:],
                 float64[:], float64[:], float64[:], float64[:], boolean[:], float64[:], int64[:], float64),
      cache=True)
def numba_b_ik(dx_ik, dt, n_ik, Q_ik_t, h_ik, A_ik, R_ik,
               A_c_ik, C_ik, a_ik, c_ik, ctrl, sigma_ik, Sf_method_ik, g=9.81):
    """
    Compute link coefficient 'b' for link i, superlink k.
    """
    # TODO: Clean up
    t_0 = (dx_ik / dt)
    t_1 = np.zeros(Q_ik_t.size)
    k = len(Sf_method_ik)
    for n in range(k):
        S_f = friction_slope(Q_ik_t[n], dx_ik[n], A_ik[n], R_ik[n],
                                n_ik[n], Sf_method_ik[n], g)
        #t_1[n] = S_f * scaling_function(h_ik[n], 1e-3, 2.)
        t_1[n] = S_f
    t_2 = np.zeros(ctrl.size)
    cond = ctrl
    t_2[cond] = C_ik[cond] * np.abs(Q_ik_t[cond]) / 2 / g / A_c_ik[cond]**2
    t_3 = a_ik * sigma_ik
    t_4 = c_ik * sigma_ik
    return t_0 + t_1 + t_2 - t_3 - t_4

#@njit(float64[:](float64[:], float64, float64[:], float64[:], float64[:], float64[:],
#                 float64[:], float64[:], float64[:], boolean[:], float64[:], int64[:], float64),
#      cache=True)
#def numba_b_ik(dx_ik, dt, n_ik, Q_ik_t, A_ik, R_ik,
#               A_c_ik, C_ik, u_ik, ctrl, sigma_ik, Sf_method_ik, g=9.81):
#    """
#    Compute link coefficient 'b' for link i, superlink k.
#    """
#    # TODO: Clean up
#    t_0 = (dx_ik / dt)
#    t_1 = np.zeros(Q_ik_t.size)
#    k = len(Sf_method_ik)
#    for n in range(k):
#        t_1[n] = friction_slope(Q_ik_t[n], dx_ik[n], A_ik[n], R_ik[n],
#                                n_ik[n], Sf_method_ik[n], g)
#    t_2 = np.zeros(ctrl.size)
#    cond = ctrl
#    t_2[cond] = C_ik[cond] * np.abs(Q_ik_t[cond]) / 2 / g / A_c_ik[cond]**2
#    t_3 = u_ik * sigma_ik
#    return t_0 + t_1 + t_2 + t_3

#@njit(float64[:](float64[:], float64[:], float64, float64[:], float64[:], float64[:], float64[:], float64),
#      cache=True)
#def numba_P_ik(Q_ik_t, dx_ik, dt, V_uik, V_dik, S_o_ik, sigma_ik, g=9.81):
#    """
#    Compute link coefficient 'P' for link i, superlink k.
#    """
#    t_0 = (Q_ik_t * dx_ik / dt) * sigma_ik
#    # TODO: Doubling gravitational force fixes backwater problem? Why?
#    t_1 = 2 * g * S_o_ik * V_uik
#    t_2 = 2 * g * S_o_ik * V_dik
#    return t_0 + t_1 + t_2

@njit(float64[:](float64[:], float64[:], float64, float64[:], float64[:], float64[:], float64[:], float64),
      cache=True)
def numba_P_ik(Q_ik_t, dx_ik, dt, A_ik, A_min_ik, S_o_ik, sigma_ik, g=9.81):
    """
    Compute link coefficient 'P' for link i, superlink k.
    """
    t_0 = (Q_ik_t * dx_ik / dt) * sigma_ik
    t_1 = g * (A_ik - A_min_ik) * S_o_ik * dx_ik
    return t_0 + t_1

@njit(float64(float64, float64, float64, float64, float64, float64),
      cache=True)
def E_Ik(B_ik, dx_ik, B_im1k, dx_im1k, A_SIk, dt):
    """
    Compute node coefficient 'E' for node I, superlink k.
    """
    t_0 = B_ik * dx_ik / 2
    t_1 = B_im1k * dx_im1k / 2
    t_2 = A_SIk
    t_3 = dt
    return (t_0 + t_1 + t_2) / t_3

@njit(float64(float64, float64, float64, float64, float64, float64, float64, float64),
      cache=True)
def D_Ik(Q_0IK, B_ik, dx_ik, B_im1k, dx_im1k, A_SIk, h_Ik_t, dt):
    """
    Compute node coefficient 'D' for node I, superlink k.
    """
    t_0 = Q_0IK
    t_1 = B_ik * dx_ik / 2
    t_2 = B_im1k * dx_im1k / 2
    t_3 = A_SIk
    t_4 = h_Ik_t / dt
    return t_0 + ((t_1 + t_2 + t_3) * t_4)

@njit(int64(float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
            float64[:], float64[:], float64[:], float64[:], int64[:], float64,
            int64[:], int64[:], boolean[:], boolean[:]),
      cache=True)
def numba_node_coeffs(_D_Ik, _E_Ik, _Q_0Ik, _B_ik, _h_Ik, _dx_ik, _A_SIk,
                      _B_uk, _B_dk, _dx_uk, _dx_dk, _kI, _dt,
                      _forward_I_i, _backward_I_i, _is_start, _is_end):
    N = _h_Ik.size
    for I in range(N):
        k = _kI[I]
        if _is_start[I]:
            i = _forward_I_i[I]
            _E_Ik[I] = E_Ik(_B_ik[i], _dx_ik[i], _B_uk[k], _dx_uk[k], _A_SIk[I], _dt)
            _D_Ik[I] = D_Ik(_Q_0Ik[I], _B_ik[i], _dx_ik[i], _B_uk[k], _dx_uk[k], _A_SIk[I],
                            _h_Ik[I], _dt)
        elif _is_end[I]:
            im1 = _backward_I_i[I]
            _E_Ik[I] = E_Ik(_B_dk[k], _dx_dk[k], _B_ik[im1], _dx_ik[im1],
                            _A_SIk[I], _dt)
            _D_Ik[I] = D_Ik(_Q_0Ik[I], _B_dk[k], _dx_dk[k], _B_ik[im1],
                            _dx_ik[im1], _A_SIk[I], _h_Ik[I], _dt)
        else:
            i = _forward_I_i[I]
            im1 = i - 1
            _E_Ik[I] = E_Ik(_B_ik[i], _dx_ik[i], _B_ik[im1], _dx_ik[im1],
                            _A_SIk[I], _dt)
            _D_Ik[I] = D_Ik(_Q_0Ik[I], _B_ik[i], _dx_ik[i], _B_ik[im1],
                            _dx_ik[im1], _A_SIk[I], _h_Ik[I], _dt)
    return 1

@njit(float64(float64, float64),
      cache=True)
def safe_divide(num, den):
    #if (den == 0):
    #    return 0
    #else:
    #    return num / den
    return (num + SMALLEST_NORMAL) / (den + SMALLEST_NORMAL)

# TODO: This is really just meant for orifice, weir, and pump equations
# Where division by zero implies entire expression is zero
@njit(float64[:](float64[:], float64[:]),
      cache=True)
def safe_divide_vec(num, den):
    result = np.zeros_like(num)
    is_safe = (np.abs(den) > SMALLEST_NORMAL)
    result[is_safe] = num[is_safe] / den[is_safe]
    return result

@njit(float64(float64, float64, float64, float64, float64),
      cache=True)
def Q_i_f(h_Ip1k, h_1k, U_Ik, V_Ik, W_Ik):
    t_0 = U_Ik * h_Ip1k
    t_1 = V_Ik
    t_2 = W_Ik * h_1k
    return t_0 + t_1 + t_2

@njit(float64(float64, float64, float64, float64, float64),
      cache=True)
def Q_i_b(h_Ik, h_Np1k, X_Ik, Y_Ik, Z_Ik):
    t_0 = X_Ik * h_Ik
    t_1 = Y_Ik
    t_2 = Z_Ik * h_Np1k
    return t_0 + t_1 + t_2

@njit(float64(float64, float64, float64, float64, float64),
      cache=True)
def h_i_b(Q_ik, h_Np1k, X_Ik, Y_Ik, Z_Ik):
    num = Q_ik - Y_Ik - Z_Ik * h_Np1k
    den = X_Ik
    result = safe_divide(num, den)
    return result

@njit(int64(float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
            float64[:], float64[:], float64[:], int64[:], int64[:], int64[:], int64,
            float64, boolean),
      cache=True)
def numba_solve_internals(_h_Ik, _Q_ik, _h_uk, _h_dk, _U_Ik, _V_Ik, _W_Ik,
                          _X_Ik, _Y_Ik, _Z_Ik, _i_1k, _I_1k, nk, NK,
                          min_depth, first_link_backwards=True):
    for k in range(NK):
        n = nk[k]
        i_1 = _i_1k[k]
        I_1 = _I_1k[k]
        i_n = i_1 + n - 1
        I_Np1 = I_1 + n
        I_N = I_Np1 - 1
        # Set boundary depths
        _h_1k = _h_uk[k]
        _h_Np1k = _h_dk[k]
        _h_Ik[I_1] = _h_1k
        _h_Ik[I_Np1] = _h_Np1k
        # Compute internal depths and flows (except first link flow)
        for j in range(n - 1):
            I = I_N - j
            Ip1 = I + 1
            i = i_n - j
            _Q_ik[i] = Q_i_f(_h_Ik[Ip1], _h_1k, _U_Ik[I], _V_Ik[I], _W_Ik[I])
            _h_Ik[I] = h_i_b(_Q_ik[i], _h_Np1k, _X_Ik[I], _Y_Ik[I], _Z_Ik[I])
            # Temporary (try averaging forward and backward pass?):
            #_Q_ik[i] = (_Q_ik[i] + Q_i_b(_h_Ik[I], _h_Np1k, _X_Ik[I], _Y_Ik[I], _Z_Ik[I])) / 2.
            #if _h_Ik[I] < min_depth:
            #    _h_Ik[I] = min_depth
            #if _h_Ik[I] > max_depth:
            #    _h_Ik[I] = max_depth
        if first_link_backwards:
            _Q_ik[i_1] = Q_i_b(_h_Ik[I_1], _h_Np1k, _X_Ik[I_1], _Y_Ik[I_1],
                            _Z_Ik[I_1])
        else:
            # Not theoretically correct, but seems to be more stable sometimes
            _Q_ik[i_1] = Q_i_f(_h_Ik[I_1 + 1], _h_1k, _U_Ik[I_1], _V_Ik[I_1],
                            _W_Ik[I_1])
    return 1


@njit(int64(float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
            float64[:], float64[:], float64[:], int64[:], int64[:], int64[:], int64,
            float64, float64[:], boolean),
      cache=True)
def numba_solve_internals_matrix(_h_Ik, _Q_ik, _h_uk, _h_dk, _U_Ik, _V_Ik, _W_Ik,
                          _X_Ik, _Y_Ik, _Z_Ik, _i_1k, _I_1k, nk, NK,
                          min_depth, max_depth_k, first_link_backwards=True):
    for k in range(NK):
        n = nk[k]
        i_1 = _i_1k[k]
        I_1 = _I_1k[k]
        i_n = i_1 + n - 1
        I_2 = I_1 + 1
        I_Np1 = I_1 + n
        I_N = I_Np1 - 1
        # Set boundary depths
        _h_1k = _h_uk[k]
        _h_Np1k = _h_dk[k]
        _h_Ik[I_1] = _h_1k
        _h_Ik[I_Np1] = _h_Np1k
        # Set up matrix
        dim = 2 * n - 1
        A = np.zeros((dim, dim))
        b = np.zeros(dim)
        # Fill linear system
        #### h indices
        for j, i in enumerate(range(1, dim, 2)):
            A[i, i] = -_X_Ik[I_2+j]
            A[i, i+1] = 1.
            b[i] = _Y_Ik[I_2+j] + _h_Np1k * _Z_Ik[I_2+j]
        #### Q indices
        for j, i in enumerate(range(2, dim, 2)):
            A[i, i] = 1.
            if i < dim - 1:
                A[i, i+1] = -_U_Ik[I_2+j]
            b[i] = _V_Ik[I_2+j] + _h_1k * _W_Ik[I_2+j]
        #### Other indices
        A[0 ,0] = 1.
        A[0, 1] = -_X_Ik[I_1]
        b[0] = _Y_Ik[I_1] + _h_Np1k * _Z_Ik[I_1]
        b[-1] += _h_1k * _U_Ik[I_N]
        # Solve linear system
        x = np.linalg.solve(A, b)
        # Write to output arrays
        _Q_ik[i_1:i_1+n] = x[::2]
        _h_Ik[I_2:I_2+n-1] = x[1::2]
    return 1


@njit(float64[:](float64[:], int64, int64[:], int64[:], int64[:], int64[:], float64[:], float64[:], float64[:]),
      cache=True)
def numba_solve_internals_ls(_h_Ik, NK, nk, _k_1k, _i_1k, _I_1k, _U, _X, _b):
    for k in range(NK):
        nlinks = nk[k]
        lstart = _k_1k[k]
        rstart = _i_1k[k]
        jstart = _I_1k[k]
        _Ak = np.zeros((nlinks, nlinks - 1))
        for i in range(nlinks - 1):
            _Ak[i, i] = _U[lstart + i]
            _Ak[i + 1, i] = -_X[lstart + i]
        _AkT = _Ak.T.copy()
        _bk = _b[rstart:rstart+nlinks].copy()
        _AA = _AkT @ _Ak
        _Ab = _AkT @ _bk
        # If want to prevent singular matrix, set ( diag == 0 ) = 1
        for i in range(nlinks - 1):
            if (_AA[i, i] == 0.0):
                _AA[i, i] = 1.0
        _h_inner = np.linalg.solve(_AA, _Ab)
        _h_Ik[jstart+1:jstart+nlinks] = _h_inner
    return _h_Ik

@njit(float64[:](float64[:], float64[:], float64[:], float64[:]),
      cache=True)
def numba_u_ik(_Q_ik, _A_ik, _A_ik_min, _u_ik):
    n = _u_ik.size
    for i in range(n):
        _Q_i = _Q_ik[i]
        _A_i = _A_ik[i]
        _A_i_min = _A_ik_min[i]
        #_u_ik[i] = _Q_i / (_A_i + _A_i_min**2 / _A_i)
        if _A_i > _A_i_min:
            _u_ik[i] = _Q_i / _A_i
        else:
            _u_ik[i] = 0.
    return _u_ik

# NOTE: This writes to u_ik in place
#@njit(float64[:](float64[:], float64[:], float64[:], float64[:]),
#      cache=True)
#def numba_u_ik(_Q_ik, _A_ik, _A_ik_min, _u_ik):
#    n = _u_ik.size
#    for i in range(n):
#        _Q_i = _Q_ik[i]
#        _A_i = _A_ik[i]
#        _A_i_min = _A_ik_min[i]
#        _u_ik[i] = _Q_i / (_A_i + _A_i_min**2 / _A_i)
#    return _u_ik

#@njit(float64[:](float64[:], float64[:], float64[:]),
#      cache=True)
#def numba_u_ik(_Q_ik, _A_ik, _u_ik):
#    n = _u_ik.size
#    for i in range(n):
#        _Q_i = _Q_ik[i]
#        _A_i = _A_ik[i]
#        if _A_i > SMALLEST_NORMAL:
#            _u_ik[i] = _Q_i / _A_i
#        else:
#            _u_ik[i] = 0.
#    return _u_ik

#@njit(float64[:](float64[:], float64[:], float64[:], float64[:], boolean[:], int64[:], float64[:]),
#      cache=True)
#def numba_u_Ik(_Q_ik, _u_ik, _Q_uk, _u_uk, _link_start, _ki, _u_Ik):
#    n = _u_Ik.size
#    for i in range(n):
#        k = _ki[i]
#        if _link_start[i]:
#            if (_Q_uk[k] + _Q_ik[i]) / 2. > 0:
#                _u_Ik[i] = _u_uk[k]
#            else:
#                _u_Ik[i] = _u_ik[i]
#        else:
#            im1 = i - 1
#            if (_Q_ik[im1] + _Q_ik[i]) / 2. > 0.:
#                _u_Ik[i] = _u_ik[im1]
#            else:
#                _u_Ik[i] = _u_ik[i]
#    return _u_Ik
#
#@njit(float64[:](float64[:], float64[:], float64[:], float64[:], boolean[:], int64[:], float64[:]),
#      cache=True)
#def numba_u_Ip1k(_Q_ik, _u_ik, _Q_dk, _u_dk, _link_end, _ki, _u_Ip1k):
#    n = _u_Ip1k.size
#    for i in range(n):
#        k = _ki[i]
#        if _link_end[i]:
#            if (_Q_dk[k] + _u_ik[i]) / 2. > 0.:
#                _u_Ip1k[i] = _u_ik[i]
#            else:
#                _u_Ip1k[i] = _u_dk[k]
#        else:
#            ip1 = i + 1
#            if (_Q_ik[i] + _Q_ik[ip1]) / 2. > 0.:
#                _u_Ip1k[i] = _u_ik[i]
#            else:
#                _u_Ip1k[i] = _u_ik[ip1]
#    return _u_Ip1k

# NOTE: This writes to u_Ik in place
#@njit(float64[:](float64[:], float64[:], float64[:], float64[:], boolean[:], int64[:], float64[:]),
#      cache=True)
#def numba_u_Ik(_dx_ik, _u_ik, _dx_uk, _u_uk, _link_start, _ki, _u_Ik):
#    n = _u_Ik.size
#    for i in range(n):
#        k = _ki[i]
#        if _link_start[i]:
#            num = _dx_ik[i] * _u_uk[k] + _dx_uk[k] * _u_ik[i]
#            den = _dx_ik[i] + _dx_uk[k]
#            if den > SMALLEST_NORMAL:
#                _u_Ik[i] = num / den
#            else:
#                _u_Ik[i] = 0.
#        else:
#            im1 = i - 1
#            num = _dx_ik[i] * _u_ik[im1] + _dx_ik[im1] * _u_ik[i]
#            den = _dx_ik[i] + _dx_ik[im1]
#            if den > SMALLEST_NORMAL:
#                _u_Ik[i] = num / den
#            else:
#                _u_Ik[i] = 0.
#    return _u_Ik

# NOTE: This writes to u_Ip1k in place
#@njit(float64[:](float64[:], float64[:], float64[:], float64[:], boolean[:], int64[:], float64[:]),
#      cache=True)
#def numba_u_Ip1k(_dx_ik, _u_ik, _dx_dk, _u_dk, _link_end, _ki, _u_Ip1k):
#    n = _u_Ip1k.size
#    for i in range(n):
#        k = _ki[i]
#        if _link_end[i]:
#            num = _dx_ik[i] * _u_dk[k] + _dx_dk[k] * _u_ik[i]
#            den = _dx_ik[i] + _dx_dk[k]
#            if den > SMALLEST_NORMAL:
#                _u_Ip1k[i] = num / den
#            else:
#                _u_Ip1k[i] = 0.
#        else:
#            ip1 = i + 1
#            num = _dx_ik[i] * _u_ik[ip1] + _dx_ik[ip1] * _u_ik[i]
#            den = _dx_ik[i] + _dx_ik[ip1]
#            if den > SMALLEST_NORMAL:
#                _u_Ip1k[i] = num / den
#            else:
#                _u_Ip1k[i] = 0.
#    return _u_Ip1k

#@njit(float64[:](float64[:], float64[:], float64[:], float64[:], boolean[:], int64[:], float64[:]),
#      cache=True)
#def numba_u_Ik(_dx_ik, _u_ik, _dx_uk, _u_uk, _link_start, _ki, _u_Ik):
#    n = _u_Ik.size
#    for i in range(n):
#        k = _ki[i]
#        if _link_start[i]:
#            _u_Ik[i] = _u_uk[k]
#        else:
#            im1 = i - 1
#            _u_Ik[i] = _u_ik[im1]
#    return _u_Ik

#@njit(float64[:](float64[:], float64[:], float64[:], float64[:], boolean[:], int64[:], float64[:]),
#      cache=True)
#def numba_u_Ip1k(_dx_ik, _u_ik, _dx_dk, _u_dk, _link_end, _ki, _u_Ip1k):
#    n = _u_Ip1k.size
#    for i in range(n):
#        k = _ki[i]
#        if _link_end[i]:
#            _u_Ip1k[i] = _u_dk[k]
#        else:
#            ip1 = i + 1
#            _u_Ip1k[i] = _u_ik[ip1]
#    return _u_Ip1k


@njit(float64(float64, float64, float64, float64, float64),
      cache=True)
def U_1k(E_2k, c_1k, A_1k, T_1k, g=9.81):
    """
    Compute forward recurrence coefficient 'U' for node 1, superlink k.
    """
    num = E_2k * c_1k - g * A_1k
    den = T_1k
    result = safe_divide(num, den)
    return result

@njit(float64(float64, float64, float64, float64, float64, float64),
      cache=True)
def V_1k(P_1k, D_2k, c_1k, T_1k, a_1k=0.0, D_1k=0.0):
    """
    Compute forward recurrence coefficient 'V' for node 1, superlink k.
    """
    num = P_1k - D_2k * c_1k + D_1k * a_1k
    den = T_1k
    result = safe_divide(num, den)
    return result

@njit(float64(float64, float64, float64, float64, float64),
      cache=True)
def W_1k(A_1k, T_1k, a_1k=0.0, E_1k=0.0, g=9.81):
    """
    Compute forward recurrence coefficient 'W' for node 1, superlink k.
    """
    num = g * A_1k - E_1k * a_1k
    den = T_1k
    result = safe_divide(num, den)
    return result

@njit(float64(float64, float64, float64),
      cache=True)
def T_1k(a_1k, b_1k, c_1k):
    """
    Compute forward recurrence coefficient 'T' for link 1, superlink k.
    """
    return a_1k + b_1k + c_1k

@njit(float64(float64, float64, float64, float64, float64),
      cache=True)
def U_Ik(E_Ip1k, c_ik, A_ik, T_ik, g=9.81):
    """
    Compute forward recurrence coefficient 'U' for node I, superlink k.
    """
    num = E_Ip1k * c_ik - g * A_ik
    den = T_ik
    result = safe_divide(num, den)
    return result

@njit(float64(float64, float64, float64, float64, float64, float64, float64, float64, float64, float64, float64),
      cache=True)
def V_Ik(P_ik, a_ik, D_Ik, D_Ip1k, c_ik, A_ik, E_Ik, V_Im1k, U_Im1k, T_ik, g=9.81):
    """
    Compute forward recurrence coefficient 'V' for node I, superlink k.
    """
    t_0 = P_ik
    t_1 = a_ik * D_Ik
    t_2 = D_Ip1k * c_ik
    t_3 = (g * A_ik - E_Ik * a_ik)
    t_4 = V_Im1k + D_Ik
    t_5 = U_Im1k - E_Ik
    t_6 = T_ik
    # TODO: There is still a divide by zero here
    num = (t_0 + t_1 - t_2 - (t_3 * t_4 / t_5))
    den = t_6
    result = safe_divide(num, den)
    return  result

@njit(float64(float64, float64, float64, float64, float64, float64, float64),
      cache=True)
def W_Ik(A_ik, E_Ik, a_ik, W_Im1k, U_Im1k, T_ik, g=9.81):
    """
    Compute forward recurrence coefficient 'W' for node I, superlink k.
    """
    num = -(g * A_ik - E_Ik * a_ik) * W_Im1k
    den = (U_Im1k - E_Ik) * T_ik
    result = safe_divide(num, den)
    return result

@njit(float64(float64, float64, float64, float64, float64, float64, float64),
      cache=True)
def T_ik(a_ik, b_ik, c_ik, A_ik, E_Ik, U_Im1k, g=9.81):
    """
    Compute forward recurrence coefficient 'T' for link i, superlink k.
    """
    t_0 = a_ik + b_ik + c_ik
    t_1 = g * A_ik - E_Ik * a_ik
    t_2 = U_Im1k - E_Ik
    result = t_0 - safe_divide(t_1, t_2)
    return result

@njit(float64(float64, float64, float64, float64, float64),
      cache=True)
def X_Nk(A_nk, E_Nk, a_nk, O_nk, g=9.81):
    """
    Compute backward recurrence coefficient 'X' for node N, superlink k.
    """
    num = g * A_nk - E_Nk * a_nk
    den = O_nk
    result = safe_divide(num, den)
    return result

@njit(float64(float64, float64, float64, float64, float64, float64),
      cache=True)
def Y_Nk(P_nk, D_Nk, a_nk, O_nk, c_nk=0.0, D_Np1k=0.0):
    """
    Compute backward recurrence coefficient 'Y' for node N, superlink k.
    """
    num = P_nk + D_Nk * a_nk - D_Np1k * c_nk
    den = O_nk
    result = safe_divide(num, den)
    return result

@njit(float64(float64, float64, float64, float64, float64),
      cache=True)
def Z_Nk(A_nk, O_nk, c_nk=0.0, E_Np1k=0.0, g=9.81):
    """
    Compute backward recurrence coefficient 'Z' for node N, superlink k.
    """
    num = E_Np1k * c_nk - g * A_nk
    den = O_nk
    result = safe_divide(num, den)
    return result

@njit(float64(float64, float64, float64),
      cache=True)
def O_nk(a_nk, b_nk, c_nk):
    """
    Compute backward recurrence coefficient 'O' for link n, superlink k.
    """
    return a_nk + b_nk + c_nk

@njit(float64(float64, float64, float64, float64, float64),
      cache=True)
def X_Ik(A_ik, E_Ik, a_ik, O_ik, g=9.81):
    """
    Compute backward recurrence coefficient 'X' for node I, superlink k.
    """
    num = g * A_ik - E_Ik * a_ik
    den = O_ik
    result = safe_divide(num, den)
    return result

@njit(float64(float64, float64, float64, float64, float64, float64, float64, float64, float64, float64, float64),
      cache=True)
def Y_Ik(P_ik, a_ik, D_Ik, D_Ip1k, c_ik, A_ik, E_Ip1k, Y_Ip1k, X_Ip1k, O_ik, g=9.81):
    """
    Compute backward recurrence coefficient 'Y' for node I, superlink k.
    """
    t_0 = P_ik
    t_1 = a_ik * D_Ik
    t_2 = D_Ip1k * c_ik
    t_3 = (g * A_ik - E_Ip1k * c_ik)
    t_4 = D_Ip1k - Y_Ip1k
    t_5 = X_Ip1k + E_Ip1k
    t_6 = O_ik
    # TODO: There is still a divide by zero here
    num = (t_0 + t_1 - t_2 - (t_3 * t_4 / t_5))
    den = t_6
    result = safe_divide(num, den)
    return result

@njit(float64(float64, float64, float64, float64, float64, float64, float64),
      cache=True)
def Z_Ik(A_ik, E_Ip1k, c_ik, Z_Ip1k, X_Ip1k, O_ik, g=9.81):
    """
    Compute backward recurrence coefficient 'Z' for node I, superlink k.
    """
    num = (g * A_ik - E_Ip1k * c_ik) * Z_Ip1k
    den = (X_Ip1k + E_Ip1k) * O_ik
    result = safe_divide(num, den)
    return result

@njit(float64(float64, float64, float64, float64, float64, float64, float64),
      cache=True)
def O_ik(a_ik, b_ik, c_ik, A_ik, E_Ip1k, X_Ip1k, g=9.81):
    """
    Compute backward recurrence coefficient 'O' for link i, superlink k.
    """
    t_0 = a_ik + b_ik + c_ik
    t_1 = g * A_ik - E_Ip1k * c_ik
    t_2 = X_Ip1k + E_Ip1k
    result = t_0 + safe_divide(t_1, t_2)
    return result

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], float64[:]),
      cache=True)
def numba_D_k_star_old(X_1k, kappa_uk, U_Nk, kappa_dk, Z_1k, W_Nk):
    """
    Compute superlink boundary condition coefficient 'D_k_star'.
    """
    t_0 = (X_1k * kappa_uk - 1) * (U_Nk * kappa_dk - 1)
    t_1 = (Z_1k * kappa_dk) * (W_Nk * kappa_uk)
    result = t_0 - t_1
    return result

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:]),
      cache=True)
def numba_alpha_uk_old(U_Nk, kappa_dk, X_1k, Z_1k, W_Nk, D_k_star, lambda_uk):
    """
    Compute superlink boundary condition coefficient 'alpha' for upstream end
    of superlink k.
    """
    num = lambda_uk * ((1 - U_Nk * kappa_dk) * X_1k + (Z_1k * kappa_dk * W_Nk))
    den = D_k_star
    result = safe_divide_vec(num, den)
    return result

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], float64[:]),
      cache=True)
def numba_beta_uk_old(U_Nk, kappa_dk, Z_1k, W_Nk, D_k_star, lambda_dk):
    """
    Compute superlink boundary condition coefficient 'beta' for upstream end
    of superlink k.
    """
    num = lambda_dk * ((1 - U_Nk * kappa_dk) * Z_1k + (Z_1k * kappa_dk * U_Nk))
    den = D_k_star
    result = safe_divide_vec(num, den)
    return result

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
                 float64[:], float64[:], float64[:], float64[:]),
      cache=True)
def numba_chi_uk_old(U_Nk, kappa_dk, Y_1k, X_1k, mu_uk, Z_1k,
                 mu_dk, V_Nk, W_Nk, D_k_star):
    """
    Compute superlink boundary condition coefficient 'chi' for upstream end
    of superlink k.
    """
    t_0 = (1 - U_Nk * kappa_dk) * (Y_1k + X_1k * mu_uk + Z_1k * mu_dk)
    t_1 = (Z_1k * kappa_dk) * (V_Nk + W_Nk * mu_uk + U_Nk * mu_dk)
    num = t_0 + t_1
    den = D_k_star
    result = safe_divide_vec(num, den)
    return result

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:]),
      cache=True)
def numba_alpha_dk_old(X_1k, kappa_uk, W_Nk, D_k_star, lambda_uk):
    """
    Compute superlink boundary condition coefficient 'alpha' for downstream end
    of superlink k.
    """
    num = lambda_uk * ((1 - X_1k * kappa_uk) * W_Nk + (W_Nk * kappa_uk * X_1k))
    den = D_k_star
    result = safe_divide_vec(num, den)
    return result

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:]),
      cache=True)
def numba_beta_dk_old(X_1k, kappa_uk, U_Nk, W_Nk, Z_1k, D_k_star, lambda_dk):
    """
    Compute superlink boundary condition coefficient 'beta' for downstream end
    of superlink k.
    """
    num = lambda_dk * ((1 - X_1k * kappa_uk) * U_Nk + (W_Nk * kappa_uk * Z_1k))
    den = D_k_star
    result = safe_divide_vec(num, den)
    return result

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
                 float64[:], float64[:], float64[:], float64[:]),
      cache=True)
def numba_chi_dk_old(X_1k, kappa_uk, V_Nk, W_Nk, mu_uk, U_Nk,
                    mu_dk, Y_1k, Z_1k, D_k_star):
    """
    Compute superlink boundary condition coefficient 'chi' for downstream end
    of superlink k.
    """
    t_0 = (1 - X_1k * kappa_uk) * (V_Nk + W_Nk * mu_uk + U_Nk * mu_dk)
    t_1 = (W_Nk * kappa_uk) * (Y_1k + X_1k * mu_uk + Z_1k * mu_dk)
    num = t_0 + t_1
    den = D_k_star
    result = safe_divide_vec(num, den)
    return result

@njit(float64[:](float64[:], float64[:], float64[:], float64),
      cache=True)
def gamma_o(Q_o_t, Ao, Co, g=9.81):
    """
    Compute flow coefficient 'gamma' for orifice o.
    """
    num = 2 * g * Co**2 * Ao**2
    den = np.abs(Q_o_t)
    result = safe_divide_vec(num, den)
    return result

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], float64[:]),
      cache=True)
def gamma_w(Q_w_t, H_w_t, L_w, s_w, Cwr, Cwt):
    """
    Compute flow coefficient 'gamma' for weir w.
    """
    num = (Cwr * L_w * H_w_t + Cwt * s_w * H_w_t**2)**2
    den = np.abs(Q_w_t)
    result = safe_divide_vec(num, den)
    return result

@njit(float64[:](float64[:], float64[:], float64[:], float64[:]),
      cache=True)
def gamma_p(Q_p_t, b_p, c_p, u):
    """
    Compute flow coefficient 'gamma' for pump p.
    """
    num = u
    den = b_p * np.abs(Q_p_t)**(c_p - 1)
    result = safe_divide_vec(num, den)
    return result

@njit(float64[:](float64[:], float64[:], float64[:]),
      cache=True)
def xi_uk(dx_uk, B_uk, theta_uk):
    result = (dx_uk * B_uk * theta_uk) / 2
    return result

@njit(float64[:](float64[:], float64[:], float64[:]),
      cache=True)
def xi_dk(dx_dk, B_dk, theta_dk):
    result = (dx_dk * B_dk * theta_dk) / 2
    return result

@njit(int64(float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
            float64[:], float64[:], float64[:], float64[:], float64[:], boolean[:],
             int64[:], int64[:]),
      cache=True)
def numba_orifice_flow_coefficients(_alpha_o, _beta_o, _chi_o, H_j, _Qo, u, _z_inv_j,
                                    _z_o, _tau_o, _Co, _Ao, _y_max_o, _unidir_o,
                                     _J_uo, _J_do):
    g = 9.81
    _H_uo = H_j[_J_uo]
    _H_do = H_j[_J_do]
    _z_inv_uo = _z_inv_j[_J_uo]
    # Create indicator functions
    _omega_o = np.zeros_like(_H_uo)
    _omega_o[_H_uo >= _H_do] = 1.0
    # Compute universal coefficients
    _gamma_o = gamma_o(_Qo, _Ao, _Co, g)
    # Create conditionals
    cond_0 = (_omega_o * _H_uo + (1 - _omega_o) * _H_do >
                _z_o + _z_inv_uo + (_tau_o * _y_max_o * u))
    cond_1 = ((1 - _omega_o) * _H_uo + _omega_o * _H_do >
                _z_o + _z_inv_uo + (_tau_o * _y_max_o * u / 2))
    cond_2 = (_omega_o * _H_uo + (1 - _omega_o) * _H_do >
                _z_o + _z_inv_uo)
    cond_3 = (_H_do >= _H_uo) & _unidir_o
    # Fill coefficient arrays
    # Submerged on both sides
    a = (cond_0 & cond_1)
    _alpha_o[a] = _gamma_o[a]
    _beta_o[a] = -_gamma_o[a]
    _chi_o[a] = 0.0
    # Submerged on one side
    b = (cond_0 & ~cond_1)
    _alpha_o[b] = _gamma_o[b] * _omega_o[b] * (-1)**(1 - _omega_o[b])
    _beta_o[b] = _gamma_o[b] * (1 - _omega_o[b]) * (-1)**(1 - _omega_o[b])
    _chi_o[b] = (_gamma_o[b] * (-1)**(1 - _omega_o[b])
                                    * (- _z_inv_uo[b] - _z_o[b] -
                                        _tau_o[b] * _y_max_o[b] * u[b] / 2))
    # Weir flow
    c = (~cond_0 & cond_2)
    _alpha_o[c] = _gamma_o[c] * _omega_o[c] * (-1)**(1 - _omega_o[c])
    _beta_o[c] = _gamma_o[c] * (1 - _omega_o[c]) * (-1)**(1 - _omega_o[c])
    _chi_o[c] = (_gamma_o[c] * (-1)**(1 - _omega_o[c])
                                    * (- _z_inv_uo[c] - _z_o[c]))
    # No flow
    d = (~cond_0 & ~cond_2) | cond_3
    _alpha_o[d] = 0.0
    _beta_o[d] = 0.0
    _chi_o[d] = 0.0
    return 1

@njit(float64[:](float64[:], float64[:], float64[:], float64[:],
            float64[:], float64[:], float64[:], float64[:], boolean[:],
            int64[:], int64[:], float64),
      cache=True)
def numba_solve_orifice_flows(H_j, u, _z_inv_j, _z_o,
                              _tau_o, _y_max_o, _Co, _Ao, _unidir_o, _J_uo, _J_do, g=9.81):
    # Specify orifice heads at previous timestep
    _H_uo = H_j[_J_uo]
    _H_do = H_j[_J_do]
    _z_inv_uo = _z_inv_j[_J_uo]
    # Create indicator functions
    _omega_o = np.zeros_like(_H_uo)
    _omega_o[_H_uo >= _H_do] = 1.0
    # Create arrays to store flow coefficients for current time step
    _alpha_o = np.zeros_like(_H_uo)
    _beta_o = np.zeros_like(_H_uo)
    _chi_o = np.zeros_like(_H_uo)
    # Compute universal coefficients
    _gamma_o = 2 * g * _Co**2 * _Ao**2
    # Create conditionals
    cond_0 = (_omega_o * _H_uo + (1 - _omega_o) * _H_do >
                _z_o + _z_inv_uo + (_tau_o * _y_max_o * u))
    cond_1 = ((1 - _omega_o) * _H_uo + _omega_o * _H_do >
                _z_o + _z_inv_uo + (_tau_o * _y_max_o * u / 2))
    cond_2 = (_omega_o * _H_uo + (1 - _omega_o) * _H_do >
                _z_o + _z_inv_uo)
    cond_3 = (_H_do >= _H_uo) & _unidir_o
    # Fill coefficient arrays
    # Submerged on both sides
    a = (cond_0 & cond_1)
    _alpha_o[a] = _gamma_o[a]
    _beta_o[a] = -_gamma_o[a]
    _chi_o[a] = 0.0
    # Submerged on one side
    b = (cond_0 & ~cond_1)
    _alpha_o[b] = _gamma_o[b] * _omega_o[b] * (-1)**(1 - _omega_o[b])
    _beta_o[b] = _gamma_o[b] * (1 - _omega_o[b]) * (-1)**(1 - _omega_o[b])
    _chi_o[b] = (_gamma_o[b] * (-1)**(1 - _omega_o[b])
                                    * (- _z_inv_uo[b] - _z_o[b]
                                        - _tau_o[b] * _y_max_o[b] * u[b] / 2))
    # Weir flow on one side
    c = (~cond_0 & cond_2)
    _alpha_o[c] = _gamma_o[c] * _omega_o[c] * (-1)**(1 - _omega_o[c])
    _beta_o[c] = _gamma_o[c] * (1 - _omega_o[c]) * (-1)**(1 - _omega_o[c])
    _chi_o[c] = (_gamma_o[c] * (-1)**(1 - _omega_o[c])
                                    * (- _z_inv_uo[c] - _z_o[c]))
    # No flow
    d = (~cond_0 & ~cond_2) | cond_3
    _alpha_o[d] = 0.0
    _beta_o[d] = 0.0
    _chi_o[d] = 0.0
    # Compute flow
    _Qo_next = (-1)**(1 - _omega_o) * np.sqrt(np.abs(
               _alpha_o * _H_uo + _beta_o * _H_do + _chi_o))
    # Export instance variables
    return _Qo_next

@njit(int64(float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
            float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], int64[:], int64[:]),
      cache=True)
def numba_weir_flow_coefficients(_Hw, _Qw, _alpha_w, _beta_w, _chi_w, H_j, _z_inv_j, _z_w,
                                 _y_max_w, u, _L_w, _s_w, _Cwr, _Cwt, _J_uw, _J_dw):
    # Specify weir heads at previous timestep
    _H_uw = H_j[_J_uw]
    _H_dw = H_j[_J_dw]
    _z_inv_uw = _z_inv_j[_J_uw]
    # Create indicator functions
    _omega_w = np.zeros(_H_uw.size)
    _omega_w[_H_uw >= _H_dw] = 1.0
    # Create conditionals
    cond_0 = (_omega_w * _H_uw + (1 - _omega_w) * _H_dw >
                _z_w + _z_inv_uw + (1 - u) * _y_max_w)
    cond_1 = ((1 - _omega_w) * _H_uw + _omega_w * _H_dw >
                _z_w + _z_inv_uw + (1 - u) * _y_max_w)
    # Effective heads
    a = (cond_0 & cond_1)
    b = (cond_0 & ~cond_1)
    c = (~cond_0)
    _Hw[a] = _H_uw[a] - _H_dw[a]
    _Hw[b] = (_omega_w[b] * _H_uw[b] + (1 - _omega_w[b]) * _H_dw[b]
                    + (-_z_inv_uw[b] - _z_w[b] - (1 - u[b]) * _y_max_w[b]))
    _Hw[c] = 0.0
    _Hw = np.abs(_Hw)
    # Compute universal coefficients
    _gamma_w = gamma_w(_Qw, _Hw, _L_w, _s_w, _Cwr, _Cwt)
    # Fill coefficient arrays
    # Submerged on both sides
    a = (cond_0 & cond_1)
    _alpha_w[a] = _gamma_w[a]
    _beta_w[a] = -_gamma_w[a]
    _chi_w[a] = 0.0
    # Submerged on one side
    b = (cond_0 & ~cond_1)
    _alpha_w[b] = _gamma_w[b] * _omega_w[b] * (-1)**(1 - _omega_w[b])
    _beta_w[b] = _gamma_w[b] * (1 - _omega_w[b]) * (-1)**(1 - _omega_w[b])
    _chi_w[b] = (_gamma_w[b] * (-1)**(1 - _omega_w[b]) *
                                (- _z_inv_uw[b] - _z_w[b] - (1 - u[b]) * _y_max_w[b]))
    # No flow
    c = (~cond_0)
    _alpha_w[c] = 0.0
    _beta_w[c] = 0.0
    _chi_w[c] = 0.0
    return 1

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
            float64[:], float64[:], float64[:], int64[:], int64[:]),
      cache=True)
def numba_solve_weir_flows(_Hw, _Qw, H_j, _z_inv_j, _z_w, _y_max_w, u, _L_w,
                           _s_w, _Cwr, _Cwt, _J_uw, _J_dw):
    _H_uw = H_j[_J_uw]
    _H_dw = H_j[_J_dw]
    _z_inv_uw = _z_inv_j[_J_uw]
    # Create indicator functions
    _omega_w = np.zeros(_H_uw.size)
    _omega_w[_H_uw >= _H_dw] = 1.0
    # Create conditionals
    cond_0 = (_omega_w * _H_uw + (1 - _omega_w) * _H_dw >
                _z_w + _z_inv_uw + (1 - u) * _y_max_w)
    cond_1 = ((1 - _omega_w) * _H_uw + _omega_w * _H_dw >
                _z_w + _z_inv_uw + (1 - u) * _y_max_w)
    # TODO: Is this being recalculated for a reason?
    # Effective heads
    a = (cond_0 & cond_1)
    b = (cond_0 & ~cond_1)
    c = (~cond_0)
    _Hw[a] = _H_uw[a] - _H_dw[a]
    _Hw[b] = (_omega_w[b] * _H_uw[b] + (1 - _omega_w[b]) * _H_dw[b]
                    + (-_z_inv_uw[b] - _z_w[b] - (1 - u[b]) * _y_max_w[b]))
    _Hw[c] = 0.0
    _Hw = np.abs(_Hw)
    # Compute universal coefficient
    _gamma_ww = (_Cwr * _L_w * _Hw + _Cwt * _s_w * _Hw**2)**2
    # Compute flow
    _Qw_next = (-1)**(1 - _omega_w) * np.sqrt(_gamma_ww * _Hw)
    return _Qw_next

@njit(int64(float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
            float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
            int64[:], int64[:]),
      cache=True)
def numba_pump_flow_coefficients(_alpha_p, _beta_p, _chi_p, H_j, _z_inv_j, _Qp, u,
                                 _z_p, _dHp_max, _dHp_min, _a_p, _b_p, _c_p,
                                 _J_up, _J_dp):
    # Get upstream and downstream heads and invert elevation
    _H_up = H_j[_J_up]
    _H_dp = H_j[_J_dp]
    _z_inv_up = _z_inv_j[_J_up]
    # Compute effective head
    _dHp = _H_dp - _H_up
    # Condition 0: Upstream head is above inlet height
    cond_0 = _H_up > _z_inv_up + _z_p
    # Condition 1: Head difference is within range of pump curve
    cond_1 = (_dHp > _dHp_min) & (_dHp < _dHp_max)
    _dHp[_dHp > _dHp_max] = _dHp_max[_dHp > _dHp_max]
    _dHp[_dHp < _dHp_min] = _dHp_min[_dHp < _dHp_min]
    # Compute universal coefficients
    _gamma_p = gamma_p(_Qp, _b_p, _c_p, u)
    # Fill coefficient arrays
    # Head in pump curve range
    a = (cond_0 & cond_1)
    _alpha_p[a] = _gamma_p[a]
    _beta_p[a] = -_gamma_p[a]
    _chi_p[a] = _gamma_p[a] * _a_p[a]
    # Head outside of pump curve range
    b = (cond_0 & ~cond_1)
    _alpha_p[b] = 0.0
    _beta_p[b] = 0.0
    _chi_p[b] = _gamma_p[b] * (_a_p[b] - _dHp[b])
    # Depth below inlet
    c = (~cond_0)
    _alpha_p[c] = 0.0
    _beta_p[c] = 0.0
    _chi_p[c] = 0.0
    return 1

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
                 float64[:], float64[:], float64[:], int64[:], int64[:]),
      cache=True)
def numba_solve_pump_flows(H_j, u, _z_inv_j, _z_p, _dHp_max, _dHp_min, _a_p, _b_p, _c_p,
                           _J_up, _J_dp):
    _H_up = H_j[_J_up]
    _H_dp = H_j[_J_dp]
    _z_inv_up = _z_inv_j[_J_up]
    # Create conditionals
    _dHp = _H_dp - _H_up
    _dHp[_dHp > _dHp_max] = _dHp_max[_dHp > _dHp_max]
    _dHp[_dHp < _dHp_min] = _dHp_min[_dHp < _dHp_min]
    cond_0 = _H_up > _z_inv_up + _z_p
    # Compute universal coefficients
    _Qp_next = (u / _b_p * (_a_p - _dHp))**(1 / _c_p)
    _Qp_next[~cond_0] = 0.0
    return _Qp_next

@njit(int64(float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
            float64[:], float64[:], float64[:], float64[:], int64, int64[:], int64[:], int64[:]),
      cache=True)
def numba_forward_recurrence(_T_ik, _U_Ik, _V_Ik, _W_Ik, _a_ik, _b_ik, _c_ik,
                             _P_ik, _A_ik, _E_Ik, _D_Ik, NK, nk, _I_1k, _i_1k):
    g = 9.81
    for k in range(NK):
        # Start at junction 1
        _I_1 = _I_1k[k]
        _i_1 = _i_1k[k]
        _I_2 = _I_1 + 1
        _i_2 = _i_1 + 1
        nlinks = nk[k]
        _T_ik[_i_1] = T_1k(_a_ik[_i_1], _b_ik[_i_1], _c_ik[_i_1])
        _U_Ik[_I_1] = U_1k(_E_Ik[_I_2], _c_ik[_i_1], _A_ik[_i_1], _T_ik[_i_1], g)
        _V_Ik[_I_1] = V_1k(_P_ik[_i_1], _D_Ik[_I_2], _c_ik[_i_1], _T_ik[_i_1],
                            _a_ik[_i_1], _D_Ik[_I_1])
        _W_Ik[_I_1] = W_1k(_A_ik[_i_1], _T_ik[_i_1], _a_ik[_i_1], _E_Ik[_I_1], g)
        # Loop from junction 2 -> Nk
        for i in range(nlinks - 1):
            _i_next = _i_2 + i
            _I_next = _I_2 + i
            _Im1_next = _I_next - 1
            _Ip1_next = _I_next + 1
            _T_ik[_i_next] = T_ik(_a_ik[_i_next], _b_ik[_i_next], _c_ik[_i_next],
                                  _A_ik[_i_next], _E_Ik[_I_next], _U_Ik[_Im1_next], g)
            _U_Ik[_I_next] = U_Ik(_E_Ik[_Ip1_next], _c_ik[_i_next],
                                  _A_ik[_i_next], _T_ik[_i_next], g)
            _V_Ik[_I_next] = V_Ik(_P_ik[_i_next], _a_ik[_i_next], _D_Ik[_I_next],
                                  _D_Ik[_Ip1_next], _c_ik[_i_next], _A_ik[_i_next],
                                  _E_Ik[_I_next], _V_Ik[_Im1_next], _U_Ik[_Im1_next],
                                  _T_ik[_i_next], g)
            _W_Ik[_I_next] = W_Ik(_A_ik[_i_next], _E_Ik[_I_next], _a_ik[_i_next],
                                  _W_Ik[_Im1_next], _U_Ik[_Im1_next], _T_ik[_i_next], g)
    return 1

@njit(int64(float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
            float64[:], float64[:], float64[:], float64[:], int64, int64[:], int64[:], int64[:]),
      cache=True)
def numba_backward_recurrence(_O_ik, _X_Ik, _Y_Ik, _Z_Ik, _a_ik, _b_ik, _c_ik,
                              _P_ik, _A_ik, _E_Ik, _D_Ik, NK, nk, _I_Nk, _i_nk):
    g = 9.81
    for k in range(NK):
        _I_N = _I_Nk[k]
        _i_n = _i_nk[k]
        _I_Nm1 = _I_N - 1
        _i_nm1 = _i_n - 1
        _I_Np1 = _I_N + 1
        nlinks = nk[k]
        _O_ik[_i_n] = O_nk(_a_ik[_i_n], _b_ik[_i_n], _c_ik[_i_n])
        _X_Ik[_I_N] = X_Nk(_A_ik[_i_n], _E_Ik[_I_N], _a_ik[_i_n], _O_ik[_i_n], g)
        _Y_Ik[_I_N] = Y_Nk(_P_ik[_i_n], _D_Ik[_I_N], _a_ik[_i_n], _O_ik[_i_n],
                            _c_ik[_i_n], _D_Ik[_I_Np1])
        _Z_Ik[_I_N] = Z_Nk(_A_ik[_i_n], _O_ik[_i_n], _c_ik[_i_n], _E_Ik[_I_Np1], g)
        for i in range(nlinks - 1):
            _i_next = _i_nm1 - i
            _I_next = _I_Nm1 - i
            _Ip1_next = _I_next + 1
            _O_ik[_i_next] = O_ik(_a_ik[_i_next], _b_ik[_i_next], _c_ik[_i_next],
                                  _A_ik[_i_next], _E_Ik[_Ip1_next], _X_Ik[_Ip1_next], g)
            _X_Ik[_I_next] = X_Ik(_A_ik[_i_next], _E_Ik[_I_next], _a_ik[_i_next],
                                  _O_ik[_i_next], g)
            _Y_Ik[_I_next] = Y_Ik(_P_ik[_i_next], _a_ik[_i_next], _D_Ik[_I_next],
                                  _D_Ik[_Ip1_next], _c_ik[_i_next], _A_ik[_i_next],
                                  _E_Ik[_Ip1_next], _Y_Ik[_Ip1_next], _X_Ik[_Ip1_next],
                                  _O_ik[_i_next], g)
            _Z_Ik[_I_next] = Z_Ik(_A_ik[_i_next], _E_Ik[_Ip1_next], _c_ik[_i_next],
                                  _Z_Ik[_Ip1_next], _X_Ik[_Ip1_next], _O_ik[_i_next], g)
    return 1

@njit(float64[:,:](float64[:,:], int64, int64),
      cache=True)
def numba_create_banded(l, bandwidth, M):
    AB = np.zeros((2*bandwidth + 1, M))
    for i in range(M):
        AB[bandwidth, i] = l[i, i]
    for n in range(bandwidth):
        for j in range(M - n - 1):
            AB[bandwidth - n - 1, -j - 1] = l[-j - 2 - n, -j - 1]
            AB[bandwidth + n + 1, j] = l[j + n + 1, j]
    return AB

@njit(void(float64[:], int64[:], float64[:]),
      cache=True)
def numba_add_at(a, indices, b):
    n = len(indices)
    for k in range(n):
        i = indices[k]
        a[i] += b[k]

@njit
def numba_where(arr, cond, true, false):
    n = len(arr)
    for i in range(n):
        if cond[i]:
            arr[i] = true[i]
        else:
            arr[i] = false[i]
    return arr

@njit(void(float64[:, :], boolean[:], int64[:], int64[:], int64),
      cache=True)
def numba_clear_off_diagonals(A, bc, _J_uk, _J_dk, NK):
    for k in range(NK):
        _J_u = _J_uk[k]
        _J_d = _J_dk[k]
        _bc_u = bc[_J_u]
        _bc_d = bc[_J_d]
        if not _bc_u:
            A[_J_u, _J_d] = 0.0
        if not _bc_d:
            A[_J_d, _J_u] = 0.0

def numba_B_j(_B_j, _J_uk, _J_dk, _xi_uk, _xi_dk, _A_sj):
    numba_add_at(_B_j, _J_uk, _xi_uk)
    numba_add_at(_B_j, _J_dk, _xi_dk)
    _B_j += _A_sj
    return _B_j

@njit(void(float64[:, :], boolean[:], float64[:], float64, int64),
      cache=True)
def numba_create_J_matrix(J, bc, _A_sj, _dt, M):
    for i in range(M):
        if bc[i]:
            J[i,i] = 1.0
        else:
            J[i,i] = (_A_sj[i] / _dt)

@njit(void(float64[:, :], float64[:], boolean[:], int64[:], int64[:], float64[:],
           float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
           float64, int64, int64),
      cache=True)
def numba_create_K_matrix(K, _F_jj, bc, _J_uk, _J_dk, _alpha_uk,
                          _alpha_dk, _beta_uk, _beta_dk, _xi_uk, _xi_dk,
                          _A_sj, _dt, M, NK):
    numba_add_at(_F_jj, _J_uk, _alpha_uk)
    numba_add_at(_F_jj, _J_dk, -_beta_dk)
    numba_add_at(_F_jj, _J_uk, _xi_uk / _dt)
    numba_add_at(_F_jj, _J_dk, _xi_dk / _dt)
    # Set diagonal of K matrix
    for i in range(M):
        if bc[i]:
            K[i,i] = 0.0
        else:
            K[i,i] = _F_jj[i]
    for k in range(NK):
        _J_u = _J_uk[k]
        _J_d = _J_dk[k]
        _bc_u = bc[_J_u]
        _bc_d = bc[_J_d]
        if not _bc_u:
            K[_J_u, _J_d] += _beta_uk[k]
        if not _bc_d:
            K[_J_d, _J_u] -= _alpha_dk[k]

@njit(void(float64[:, :], float64[:], boolean[:], int64[:], int64[:], float64[:],
           float64[:], float64[:], float64[:], int64, int64),
      cache=True)
def numba_create_OWP_matrix(X, diag, bc, _J_uc, _J_dc, _alpha_uc,
                            _alpha_dc, _beta_uc, _beta_dc, M, NC):
    # Set diagonal
    numba_add_at(diag, _J_uc, _alpha_uc)
    numba_add_at(diag, _J_dc, -_beta_dc)
    for i in range(M):
        if bc[i]:
            X[i,i] = 0.0
        else:
            X[i,i] = diag[i]
    # Set off-diagonal
    for c in range(NC):
        _J_u = _J_uc[c]
        _J_d = _J_dc[c]
        _bc_u = bc[_J_u]
        _bc_d = bc[_J_d]
        if not _bc_u:
            X[_J_u, _J_d] += _beta_uc[c]
        if not _bc_d:
            X[_J_d, _J_u] -= _alpha_dc[c]

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], int64[:], int64[:], int64),
      cache=True)
def numba_Q_i_next_b(X_Ik, h_Ik, Y_Ik, Z_Ik, h_Np1k, _Ik, _ki, n):
    _Q_i = np.zeros(n)
    for i in range(n):
        I = _Ik[i]
        k = _ki[i]
        t_0 = X_Ik[I] * h_Ik[I]
        t_1 = Y_Ik[I]
        t_2 = Z_Ik[I] * h_Np1k[k]
        _Q_i[i] = t_0 + t_1 + t_2
    return _Q_i

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], int64[:], int64[:], int64),
      cache=True)
def numba_Q_im1k_next_f(U_Ik, h_Ik, V_Ik, W_Ik, h_1k, _Ik, _ki, n):
    _Q_i = np.zeros(n)
    for i in range(n):
        I = _Ik[i]
        Ip1 = I + 1
        k = _ki[i]
        t_0 = U_Ik[I] * h_Ik[Ip1]
        t_1 = V_Ik[I]
        t_2 = W_Ik[I] * h_1k[k]
        _Q_i[i] = t_0 + t_1 + t_2
    return _Q_i

@njit(void(float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
           float64[:], float64[:], float64[:], float64[:], int64[:], int64[:], int64[:],
           int64[:], int64[:], int64, boolean[:]),
      cache=True)
def numba_reposition_junctions(_x_Ik, _z_inv_Ik, _h_Ik, _dx_ik, _Q_ik, _H_dk,
                               _b0, _zc, _xc, _m, _elem_pos, _i_1k, _I_1k,
                               _I_Np1k, nk, NK, reposition):
    for k in range(NK):
        if reposition[k]:
            _i_1 = _i_1k[k]
            _I_1 = _I_1k[k]
            _I_Np1 = _I_Np1k[k]
            nlinks = nk[k]
            njunctions = nlinks + 1
            _i_end = _i_1 + nlinks
            _I_end = _I_1 + njunctions
            _H_d = _H_dk[k]
            _z_inv_1 = _z_inv_Ik[_I_1]
            _z_inv_Np1 = _z_inv_Ik[_I_Np1]
            pos_prev = _elem_pos[k]
            # Junction arrays for superlink k
            _x_I = _x_Ik[_I_1:_I_end]
            _z_inv_I = _z_inv_Ik[_I_1:_I_end]
            _h_I = _h_Ik[_I_1:_I_end]
            _dx_i = _dx_ik[_i_1:_i_end]
            # Move junction if downstream head is within range
            move_junction = (_H_d > _z_inv_Np1) & (_H_d < _z_inv_1)
            if move_junction:
                z_m = _H_d
                _x0 = _x_I[_I_1]
                x_m = (_H_d - _b0[k]) / _m[k] + _x0
            else:
                z_m = _zc[k]
                x_m = _xc[k]
            # Determine new x-position of junction
            c = np.searchsorted(_x_I, x_m)
            cm1 = c - 1
            # Compute fractional x-position along superlink k
            frac = (x_m - _x_I[cm1]) / (_x_I[c] - _x_I[cm1])
            # Interpolate depth at new position
            h_m = (1 - frac) * _h_I[cm1] + (frac) * _h_I[c]
            # Link length ratio
            r = _dx_i[pos_prev - 1] / (_dx_i[pos_prev - 1]
                                    + _dx_i[pos_prev])
            # Set new values
            _x_I[pos_prev] = x_m
            _z_inv_I[pos_prev] = z_m
            _h_I[pos_prev] = h_m
            Ix = np.argsort(_x_I)
            _dx_i = np.diff(_x_I[Ix])
            _x_Ik[_I_1:_I_end] = _x_I[Ix]
            _z_inv_Ik[_I_1:_I_end] = _z_inv_I[Ix]
            _h_Ik[_I_1:_I_end] = _h_I[Ix]
            _dx_ik[_i_1:_i_end] = _dx_i
            # Set position to new position
            pos_change = np.argsort(Ix)
            pos_next = pos_change[pos_prev]
            _elem_pos[k] = pos_next
            shifted = (pos_prev != pos_next)
            # If position has shifted interpolate flow
            if shifted:
                ix = np.arange(nlinks)
                ix[pos_prev] = pos_next
                ix.sort()
                _Q_i = _Q_ik[_i_1:_i_end]
                _Q_i[pos_prev - 1] = (1 - r) * _Q_i[pos_prev - 1] + r * _Q_i[pos_prev]
                _Q_ik[_i_1:_i_end] = _Q_i[ix]

@njit(float64[:](float64[:], float64[:], float64[:], int64[:], 
                 int64[:], int64[:], boolean[:], boolean[:]),
      cache=True)
def junction_numerator(_dQ_ik, _dQ_uk, _dQ_dk, _kI, 
                       _forward_I_i, _backward_I_i, _is_start, _is_end):
    N = _kI.size
    num = np.zeros(N, dtype=np.float64)
    for I in range(N):
        k = _kI[I]
        if _is_start[I]:
            i = _forward_I_i[I]
            num[I] = _dQ_ik[i] - _dQ_uk[k]
        elif _is_end[I]:
            im1 = _backward_I_i[I]
            num[I] = _dQ_dk[k] - _dQ_ik[im1]
        else:
            i = _forward_I_i[I]
            im1 = i - 1
            num[I] = _dQ_ik[i] - _dQ_ik[im1]
    return num

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], int64[:],
                 int64[:], int64[:], boolean[:], boolean[:]),
      cache=True)
def junction_denominator(_D_Ik, _Q_ik, _Q_uk, _Q_dk, _kI, 
                         _forward_I_i, _backward_I_i, _is_start, _is_end):
    N = _kI.size
    denom = np.zeros(N, dtype=np.float64)
    for I in range(N):
        k = _kI[I]
        if _is_start[I]:
            i = _forward_I_i[I]
            denom[I] = _D_Ik[I] + _Q_uk[k] - _Q_ik[i]
        elif _is_end[I]:
            im1 = _backward_I_i[I]
            denom[I] = _D_Ik[I] + _Q_ik[im1] - _Q_dk[k]
        else:
            i = _forward_I_i[I]
            im1 = i - 1
            denom[I] = _D_Ik[I] + _Q_ik[im1] - _Q_ik[i]
    return denom

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
                 int64[:], int64[:], int64[:], int64[:], int64[:], int64[:], int64[:], int64[:]),
      cache=True)
def superjunction_numerator(D_j, _dQ_uk, _dQ_dk, _dQ_o, _dQ_w, _dQ_p, 
                            _J_uk, _J_dk, _J_uo, _J_do, _J_uw, _J_dw, _J_up, _J_dp):
    M = D_j.size
    num = np.zeros(M, dtype=np.float64)
    numba_add_at(num, _J_uk, _dQ_uk)
    numba_add_at(num, _J_dk, -_dQ_dk)
    numba_add_at(num, _J_uo, _dQ_o)
    numba_add_at(num, _J_do, -_dQ_o)
    numba_add_at(num, _J_uw, _dQ_w)
    numba_add_at(num, _J_dw, -_dQ_w)
    numba_add_at(num, _J_up, _dQ_p)
    numba_add_at(num, _J_dp, -_dQ_p)
    return num

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
                 int64[:], int64[:], int64[:], int64[:], int64[:], int64[:], int64[:], int64[:]),
      cache=True)
def superjunction_denominator(D_j, _Q_uk, _Q_dk, _Q_o, _Q_w, _Q_p, 
                            _J_uk, _J_dk, _J_uo, _J_do, _J_uw, _J_dw, _J_up, _J_dp):
    M = D_j.size
    denom = np.zeros(M, dtype=np.float64)
    denom[:] += D_j
    numba_add_at(denom, _J_dk, _Q_dk)
    numba_add_at(denom, _J_uk, -_Q_uk)
    numba_add_at(denom, _J_do, _Q_o)
    numba_add_at(denom, _J_uo, -_Q_o)
    numba_add_at(denom, _J_dw, _Q_w)
    numba_add_at(denom, _J_uw, -_Q_w)
    numba_add_at(denom, _J_dp, _Q_p)
    numba_add_at(denom, _J_up, -_Q_p)
    return denom

@njit(cache=True)
def compute_boundary_indicator_variables(states, params_stat, params_dyn, indexers):
    states = states[0]
    params_stat = params_stat[0]
    params_dyn = params_dyn[0]
    indexers = indexers[0]
    # Input variables
    _H_j = states.H_j
    _z_inv_uk = params_stat.z_inv_uk
    _z_inv_dk = params_stat.z_inv_dk
    _J_uk = indexers.J_uk
    _J_dk = indexers.J_dk
    # Output variables
    _theta_uk = params_dyn.theta_uk
    _theta_dk = params_dyn.theta_dk
    # Compute upstream indicator variable
    _H_juk = _H_j[_J_uk]
    upstream_depth_above_invert = _H_juk > _z_inv_uk
    _theta_uk.fill(0.)
    _theta_uk[upstream_depth_above_invert] = 1.
    # Compute downstream indicator variable
    _H_jdk = _H_j[_J_dk]
    downstream_depth_above_invert = _H_jdk > _z_inv_dk
    _theta_dk.fill(0.)
    _theta_dk[downstream_depth_above_invert] = 1.

@njit(cache=True)
def link_hydraulic_geometry(states, params_stat, params_dyn, indexers, _is_irregular, _has_irregular):
        states = states[0]
        params_stat = params_stat[0]
        params_dyn = params_dyn[0]
        indexers = indexers[0]
        # Input variables
        _h_Ik = states.h_Ik
        _Q_ik = states.Q_ik
        _g1_ik = params_stat.g1_ik
        _g2_ik = params_stat.g2_ik
        _g3_ik = params_stat.g3_ik
        _g4_ik = params_stat.g4_ik
        _g5_ik = params_stat.g5_ik
        _g6_ik = params_stat.g6_ik
        _g7_ik = params_stat.g7_ik
        _geom_codes = params_stat.geom_codes
        _z_inv_Ik = params_stat.z_inv_Ik
        _ik = indexers.ik
        _Ik = indexers.Ik
        _Ip1k = indexers.Ip1k
        # Output variables
        _h_ik = params_dyn.h_ik
        _A_ik = params_dyn.A_ik
        _Pe_ik = params_dyn.Pe_ik
        _R_ik = params_dyn.R_ik
        _B_ik = params_dyn.B_ik
        _A_uik = params_dyn.A_uik           
        _Pe_uik = params_dyn.Pe_uik         
        _R_uik = params_dyn.R_uik           
        _B_uik = params_dyn.B_uik           
        _A_dik = params_dyn.A_dik           
        _Pe_dik = params_dyn.Pe_dik         
        _R_dik = params_dyn.R_dik           
        _B_dik = params_dyn.B_dik           
        #_is_irregular = self._is_irregular
        #_has_irregular = self._has_irregular
        _transect_zs = params_stat.transect_zs
        _transect_As = params_stat.transect_As
        _transect_Bs = params_stat.transect_Bs
        _transect_Pes = params_stat.transect_Pes
        _transect_Rs = params_stat.transect_Rs
        _transect_codes = params_stat.transect_codes
        _transect_inds = params_stat.transect_inds
        _transect_lens = params_stat.transect_lens
        # Compute hydraulic geometry for regular geometries
        numba_hydraulic_geometry(_A_uik, _Pe_uik, _R_uik, _B_uik, _h_Ik,
                                 _g1_ik, _g2_ik, _g3_ik, _g4_ik, _g5_ik, _g6_ik, _g7_ik,
                                 _geom_codes, _Ik, _ik)
        numba_hydraulic_geometry(_A_dik, _Pe_dik, _R_dik, _B_dik, _h_Ik,
                                 _g1_ik, _g2_ik, _g3_ik, _g4_ik, _g5_ik, _g6_ik, _g7_ik,
                                 _geom_codes, _Ip1k, _ik)
        numba_hydraulic_geometry(_A_ik, _Pe_ik, _R_ik, _B_ik, _h_ik,
                                 _g1_ik, _g2_ik, _g3_ik, _g4_ik, _g5_ik, _g6_ik, _g7_ik,
                                 _geom_codes, _ik, _ik)
        # Compute hydraulic geometry for irregular geometries
        if _has_irregular:
            numba_transect_geometry(_A_uik, _Pe_uik, _R_uik, _B_uik, _h_Ik, _is_irregular,
                                    _transect_zs, _transect_As, _transect_Bs, _transect_Pes,
                                    _transect_Rs, _transect_codes, _transect_inds,
                                    _transect_lens, _Ik, _ik)
            numba_transect_geometry(_A_dik, _Pe_dik, _R_dik, _B_dik, _h_Ik, _is_irregular,
                                    _transect_zs, _transect_As, _transect_Bs, _transect_Pes,
                                    _transect_Rs, _transect_codes, _transect_inds,
                                    _transect_lens, _Ip1k, _ik)
            # TODO: Add link hydraulic geometry for transects


@njit(cache=True)
def boundary_hydraulic_geometry(states, params_stat, params_dyn, indexers, _is_irregular, _uk_has_irregular, _dk_has_irregular):
        states = states[0]
        params_stat = params_stat[0]
        params_dyn = params_dyn[0]
        indexers = indexers[0]
        # Input variables
        _H_j = states.H_j
        _h_Ik = states.h_Ik
        _Q_uk = states.Q_uk
        _Q_dk = states.Q_dk
        _g1_ik = params_stat.g1_ik
        _g2_ik = params_stat.g2_ik
        _g3_ik = params_stat.g3_ik
        _g4_ik = params_stat.g4_ik
        _g5_ik = params_stat.g5_ik
        _g6_ik = params_stat.g6_ik
        _g7_ik = params_stat.g7_ik
        _z_inv_uk = params_stat.z_inv_uk
        _z_inv_dk = params_stat.z_inv_dk
        _z_inv_Ik = params_stat.z_inv_Ik
        _geom_codes = params_stat.geom_codes
        _theta_uk = params_dyn.theta_uk
        _theta_dk = params_dyn.theta_dk
        _J_uk = indexers.J_uk
        _J_dk = indexers.J_dk
        _i_1k = indexers.i_1k
        _I_1k = indexers.I_1k
        _i_nk = indexers.i_nk
        _I_Np1k = indexers.I_Np1k
        # Output variables
        _h_uik = params_dyn.h_uik
        _h_dik = params_dyn.h_dik
        _A_uk = params_dyn.A_uk
        _Pe_uk = params_dyn.Pe_uk
        _R_uk = params_dyn.R_uk
        _B_uk = params_dyn.B_uk
        _A_dk = params_dyn.A_dk
        _Pe_dk = params_dyn.Pe_dk
        _R_dk = params_dyn.R_dk
        _B_dk = params_dyn.B_dk
        _A_uuk = params_dyn.A_uuk           
        _Pe_uuk = params_dyn.Pe_uuk
        _R_uuk = params_dyn.R_uuk
        _B_uuk = params_dyn.B_uuk           
        _A_udk = params_dyn.A_udk           
        _Pe_udk = params_dyn.Pe_udk
        _R_udk = params_dyn.R_udk
        _B_udk = params_dyn.B_udk           
        _A_duk = params_dyn.A_duk           
        _Pe_duk = params_dyn.Pe_duk
        _R_duk = params_dyn.R_duk
        _B_duk = params_dyn.B_duk           
        _A_ddk = params_dyn.A_ddk           
        _Pe_ddk = params_dyn.Pe_ddk
        _R_ddk = params_dyn.R_ddk
        _B_ddk = params_dyn.B_ddk           
        #_is_irregular = self._is_irregular
        #_uk_has_irregular = self._uk_has_irregular
        _transect_zs = params_stat.transect_zs
        _transect_As = params_stat.transect_As
        _transect_Bs = params_stat.transect_Bs
        _transect_Pes = params_stat.transect_Pes
        _transect_Rs = params_stat.transect_Rs
        _transect_codes = params_stat.transect_codes
        _transect_inds = params_stat.transect_inds
        _transect_lens = params_stat.transect_lens
        # Compute hydraulic geometry for regular geometries
        _h_uuk = _theta_uk * (_H_j[_J_uk] - _z_inv_uk)
        _h_duk = _h_Ik[_I_1k]
#        n = len(_h_uik)
#        for k in range(n):
#            _I_1 = _I_1k[k]
#            _Q_u = _Q_uk[k]
#            if _Q_u > 0:
#                _h_uik[k] = _h_uuk[k]
#            elif _Q_u < 0:
#                _h_uik[k] = _h_duk[k]
#            else:
#                _h_uik[k] = (max(_h_uuk[k] + _z_inv_uk[k], _h_duk[k] + _z_inv_Ik[_I_1]) 
#                          + min(-_z_inv_uk[k], -_z_inv_Ik[_I_1]))
        numba_boundary_geometry(_A_uuk, _Pe_uuk, _R_uuk, _B_uuk, _h_uuk,
                                _g1_ik, _g2_ik, _g3_ik, _g4_ik, _g5_ik, _g6_ik, _g7_ik,
                                _geom_codes, _i_1k)
        numba_boundary_geometry(_A_duk, _Pe_duk, _R_duk, _B_duk, _h_duk,
                                _g1_ik, _g2_ik, _g3_ik, _g4_ik, _g5_ik, _g6_ik, _g7_ik,
                                _geom_codes, _i_1k)
        numba_boundary_geometry(_A_uk, _Pe_uk, _R_uk, _B_uk, _h_uik,
                                _g1_ik, _g2_ik, _g3_ik, _g4_ik, _g5_ik, _g6_ik, _g7_ik,
                                _geom_codes, _i_1k)
        # Compute hydraulic geometry for irregular geometries
        if _uk_has_irregular:
            numba_boundary_transect(_A_uuk, _Pe_uuk, _R_uuk, _B_uuk, _h_uuk,
                                    _is_irregular, _transect_zs, _transect_As, _transect_Bs,
                                    _transect_Pes, _transect_Rs, _transect_codes, _transect_inds,
                                    _transect_lens, _i_1k)
            numba_boundary_transect(_A_duk, _Pe_duk, _R_duk, _B_duk, _h_duk,
                                    _is_irregular, _transect_zs, _transect_As, _transect_Bs,
                                    _transect_Pes, _transect_Rs, _transect_codes, _transect_inds,
                                    _transect_lens, _i_1k)
            # TODO: Missing transect h_uik
        #_h_uik[:] = (_h_uuk + _h_duk) / 2
        #_A_uk[:] = (_A_uuk + _A_duk) / 2
        #_Pe_uk[:] = (_Pe_uuk + _Pe_duk) / 2
        #_R_uk[:] = (_R_uuk + _R_duk) / 2
        #_B_uk[:] = (_B_uuk + _B_duk) / 2
        # Compute hydraulic geometry for regular geometries
        _h_udk = _h_Ik[_I_Np1k]
        _h_ddk = _theta_dk * (_H_j[_J_dk] - _z_inv_dk)
#        for k in range(n):
#            _I_Np1 = _I_Np1k[k]
#            _Q_d = _Q_dk[k]
#            if _Q_d > 0:
#                _h_dik[k] = _h_udk[k]
#            elif _Q_d < 0:
#                _h_dik[k] = _h_ddk[k]
#            else:
#                _h_dik[k] = (max(_h_ddk[k] + _z_inv_dk[k], _h_udk[k] + _z_inv_Ik[_I_Np1]) 
#                          + min(-_z_inv_dk[k], -_z_inv_Ik[_I_Np1]))
        numba_boundary_geometry(_A_udk, _Pe_udk, _R_udk, _B_udk, _h_udk,
                                _g1_ik, _g2_ik, _g3_ik, _g4_ik, _g5_ik, _g6_ik, _g7_ik,
                                _geom_codes, _i_nk)
        numba_boundary_geometry(_A_ddk, _Pe_ddk, _R_ddk, _B_ddk, _h_ddk,
                                _g1_ik, _g2_ik, _g3_ik, _g4_ik, _g5_ik, _g6_ik, _g7_ik,
                                _geom_codes, _i_nk)
        numba_boundary_geometry(_A_dk, _Pe_dk, _R_dk, _B_dk, _h_dik,
                                _g1_ik, _g2_ik, _g3_ik, _g4_ik, _g5_ik, _g6_ik, _g7_ik,
                                _geom_codes, _i_nk)
        # Compute hydraulic geometry for irregular geometries
        if _dk_has_irregular:
            numba_boundary_transect(_A_udk, _Pe_udk, _R_udk, _B_udk, _h_udk,
                                    _is_irregular, _transect_zs, _transect_As, _transect_Bs,
                                    _transect_Pes, _transect_Rs, _transect_codes, _transect_inds,
                                    _transect_lens, _i_nk)
            numba_boundary_transect(_A_ddk, _Pe_ddk, _R_ddk, _B_ddk, _h_ddk,
                                    _is_irregular, _transect_zs, _transect_As, _transect_Bs,
                                    _transect_Pes, _transect_Rs, _transect_codes, _transect_inds,
                                    _transect_lens, _i_nk)
            # TODO: Missing transect h_dik
        # Export to instance variables
        #_h_dik[:] = (_h_udk + _h_ddk) / 2
        #_A_dk[:] = (_A_udk + _A_ddk) / 2
        #_Pe_dk[:] = (_Pe_udk + _Pe_ddk) / 2
        #_R_dk[:] = (_R_udk + _R_ddk) / 2
        #_B_dk[:] = (_B_udk + _B_ddk) / 2
        # TODO: Need to implement boundary geometries the same way

@njit(cache=True)
def orifice_hydraulic_geometry(states, params_stat, params_dyn, indexers, u, n_o):
    states = states[0]
    params_stat = params_stat[0]
    params_dyn = params_dyn[0]
    indexers = indexers[0]
    # Input variables
    H_j = states.H_j
    _g1_o = params_stat.g1_o
    _g2_o = params_stat.g2_o
    _g3_o = params_stat.g3_o
    _geom_codes_o = params_stat.geom_codes_o
    _z_o = params_stat.z_o
    _z_inv_j = params_stat.z_inv_j
    _J_uo = indexers.J_uo
    _J_do = indexers.J_do
    # Output variables
    _A_o = params_dyn.A_o
    # Compute effective head
    H_uo = H_j[_J_uo]
    H_do = H_j[_J_do]
    _z_inv_uo = _z_inv_j[_J_uo]
    h_e = np.maximum(H_uo - _z_inv_uo - _z_o, H_do - _z_inv_uo - _z_o)
    # Compute orifice geometries
    numba_orifice_geometry(_A_o, h_e, u, _g1_o, _g2_o, _g3_o, _geom_codes_o, n_o)

@njit(cache=True)
def compute_storage_areas(states, params_stat, params_dyn, indexers, _functional, _tabular, min_depth):
    """
    Compute surface area of superjunctions at current time step.
    """
    states = states[0]
    params_stat = params_stat[0]
    params_dyn = params_dyn[0]
    indexers = indexers[0]
    # Import instance variables
    #_functional = self._functional              # Superlinks with functional area curves
    #_tabular = self._tabular                    # Superlinks with tabular area curves
    #min_depth = self.min_depth                  # Minimum depth allowed at superjunctions/nodes
    _H_j = states.H_j                              # Head at superjunction j
    _storage_a = params_stat.storage_a                # Coefficient of functional storage curve
    _storage_b = params_stat.storage_b                # Exponent of functional storage curve
    _storage_c = params_stat.storage_c                # Constant of functional storage curve
    _z_inv_j = params_stat.z_inv_j                    # Invert elevation at superjunction j
    _A_sj = params_dyn.A_sj                          # Surface area at superjunction j
    _storage_hs = params_stat.storage_hs
    _storage_As = params_stat.storage_As
    _storage_inds = params_stat.storage_inds
    _storage_lens = params_stat.storage_lens
    _storage_js = params_stat.storage_js
    _storage_codes = params_stat.storage_codes
    # Compute storage areas
    _h_j = np.maximum(_H_j - _z_inv_j, min_depth)
    numba_compute_functional_storage_areas(_h_j, _A_sj, _storage_a, _storage_b,
                                            _storage_c, _functional)
    if _tabular.any():
        numba_compute_tabular_storage_areas(_h_j, _A_sj, _storage_hs, _storage_As,
                                            _storage_js, _storage_codes,
                                            _storage_inds, _storage_lens)

@njit(cache=True)
def compute_storage_volumes(states, params_stat, params_dyn, indexers, _functional, _tabular, min_depth):
    """
    Compute storage volume of superjunctions at current time step.
    """
    # Import instance variables
    states = states[0]
    params_stat = params_stat[0]
    params_dyn = params_dyn[0]
    indexers = indexers[0]
    #_functional = self._functional              # Superlinks with functional area curves
    #_tabular = self._tabular                    # Superlinks with tabular area curves
    #min_depth = self.min_depth                  # Minimum depth allowed at superjunctions/nodes
    _H_j = states.H_j                              # Head at superjunction j
    _storage_a = params_stat.storage_a                # Coefficient of functional storage curve
    _storage_b = params_stat.storage_b                # Exponent of functional storage curve
    _storage_c = params_stat.storage_c                # Constant of functional storage curve
    _z_inv_j = params_stat.z_inv_j                    # Invert elevation at superjunction j
    _storage_hs = params_stat.storage_hs
    _storage_As = params_stat.storage_As
    _storage_Vs = params_stat.storage_Vs
    _storage_inds = params_stat.storage_inds
    _storage_lens = params_stat.storage_lens
    _storage_js = params_stat.storage_js
    _storage_codes = params_stat.storage_codes
    # Output variables
    _V_sj = params_dyn.V_sj                          # Surface area at superjunction j
    # Compute storage areas
    _h_j = np.maximum(_H_j - _z_inv_j, min_depth)
    numba_compute_functional_storage_volumes(_h_j, _V_sj, _storage_a, _storage_b,
                                             _storage_c, _functional)
    if _tabular.any():
        numba_compute_tabular_storage_volumes(_h_j, _V_sj, _storage_hs, _storage_As,
                                              _storage_Vs, _storage_js, _storage_codes,
                                              _storage_inds, _storage_lens)

@njit(cache=True)
def link_velocities(states, params_stat, params_dyn, indexers):
    states = states[0]
    params_stat = params_stat[0]
    params_dyn = params_dyn[0]
    indexers = indexers[0]
    # Input variables
    _Q_ik = states.Q_ik
    _Q_uk = states.Q_uk
    _Q_dk = states.Q_dk
    #_dx_ik = params_stat.dx_ik
    #_dx_uk = params_stat.dx_uk
    #_dx_dk = params_stat.dx_dk
    _A_ik_min = params_stat.A_ik_min
    _A_uk_min = params_stat.A_uk_min
    _A_dk_min = params_stat.A_dk_min
    _A_ik = params_dyn.A_ik
    _A_uk = params_dyn.A_uk
    _A_dk = params_dyn.A_dk
    #_ki = indexers.ki
    # Output variables
    _u_ik = params_dyn.u_ik
    #_u_Ik = params_dyn.u_Ik
    #_u_Ip1k = params_dyn.u_Ip1k
    _u_uk = params_dyn.u_uk
    _u_dk = params_dyn.u_dk
    # NOTE: Numba currently can't support bool-types in structs
    #_link_start = indexers.link_start
    #_link_end = indexers.link_end
    numba_u_ik(_Q_ik, _A_ik, _A_ik_min, _u_ik)
    # Compute boundary velocities
    numba_u_ik(_Q_uk, _A_uk, _A_uk_min, _u_uk)
    numba_u_ik(_Q_dk, _A_dk, _A_dk_min, _u_dk)
    # Compute velocities for start nodes (1 -> Nk)
    #numba_u_Ik(_Q_ik, _u_ik, _Q_uk, _u_uk, _link_start, _ki, _u_Ik)
    # Compute velocities for end nodes (2 -> Nk+1)
    #numba_u_Ip1k(_Q_ik, _u_ik, _Q_dk, _u_dk, _link_end, _ki, _u_Ip1k)
    #return _u_Ik, _u_Ip1k

@njit(cache=True)
def link_coeffs(states, states_prev, params_stat, params_dyn, coeffs, indexers, _link_start, _link_end, _ctrl, _dt, NK):
    states = states[0]
    states_prev = states_prev[0]
    params_stat = params_stat[0]
    params_dyn = params_dyn[0]
    coeffs = coeffs[0]
    indexers = indexers[0]
    # Input variables
    _Q_ik_next = states.Q_ik
    _Q_uk_next = states.Q_uk
    _Q_dk_next = states.Q_dk
    _Q_ik_prev = states_prev.Q_ik
    _Q_uk_prev = states_prev.Q_uk
    _Q_dk_prev = states_prev.Q_dk
    _dx_ik = params_stat.dx_ik
    _dx_uk = params_stat.dx_uk
    _dx_dk = params_stat.dx_dk
    _n_ik = params_stat.n_ik
    _n_uk = params_stat.n_uk
    _n_dk = params_stat.n_dk
    _S_o_ik = params_stat.S_o_ik
    _S_o_uk = params_stat.S_o_uk
    _S_o_dk = params_stat.S_o_dk
    _C_ik = params_stat.C_ik
    _C_uk = params_stat.C_uk
    _C_dk = params_stat.C_dk
    _A_c_ik = params_stat.A_c_ik
    _Sf_method_ik = params_stat.Sf_method_ik
    _Sf_method_uk = params_stat.Sf_method_uk
    _Sf_method_dk = params_stat.Sf_method_dk
    _z_inv_uk = params_stat.z_inv_uk
    _z_inv_dk = params_stat.z_inv_dk
    _A_ik_min = params_stat.A_ik_min
    _A_uk_min = params_stat.A_uk_min
    _A_dk_min = params_stat.A_dk_min
    _h_ik = params_dyn.h_ik
    _h_uik = params_dyn.h_uik
    _h_dik = params_dyn.h_dik
    _u_ik = params_dyn.u_ik
    _u_Ik = params_dyn.u_Ik
    _u_j = params_dyn.u_j
    _A_ik = params_dyn.A_ik
    _A_uk = params_dyn.A_uk
    _A_dk = params_dyn.A_dk
    _R_ik = params_dyn.R_ik
    _R_uk = params_dyn.R_uk
    _R_dk = params_dyn.R_dk
    _theta_uk = params_dyn.theta_uk
    _theta_dk = params_dyn.theta_dk
    _sigma_ik = params_dyn.sigma_ik
    _sigma_uk = params_dyn.sigma_uk
    _sigma_dk = params_dyn.sigma_dk
    _Ik = indexers.Ik
    _Ip1k = indexers.Ip1k
    _I_1k = indexers.I_1k
    _I_Np1k = indexers.I_Np1k
    _J_uk = indexers.J_uk
    _J_dk = indexers.J_dk
    # Output variables
    _a_ik = coeffs.a_ik
    _b_ik = coeffs.b_ik
    _c_ik = coeffs.c_ik
    _P_ik = coeffs.P_ik
    _a_uk = coeffs.a_uk
    _b_uk = coeffs.b_uk
    _c_uk = coeffs.c_uk
    _P_uk = coeffs.P_uk
    _a_dk = coeffs.a_dk
    _b_dk = coeffs.b_dk
    _c_dk = coeffs.c_dk
    _P_dk = coeffs.P_dk
    # NOTE: Numba currently can't support bool-types in structs
    #_ctrl = params_stat.ctrl
    #_link_start = indexers.link_start
    #_link_end = indexers.link_end
    g = 9.81
    # Compute momentum coefficients for links
    _a_ik[:] = numba_a_ik(_u_Ik[_Ik], _sigma_ik)
    _c_ik[:] = numba_c_ik(_u_Ik[_Ip1k], _sigma_ik)
    _b_ik[:] = numba_b_ik(_dx_ik, _dt, _n_ik, _Q_ik_next, _h_ik, _A_ik, _R_ik, _A_c_ik,
                        _C_ik, _a_ik, _c_ik, _ctrl, _sigma_ik, _Sf_method_ik, g)
    _P_ik[:] = numba_P_ik(_Q_ik_prev, _dx_ik, _dt, _A_ik, _A_ik_min, _S_o_ik, _sigma_ik, g)
    # Compute momentum coefficients for upstream boundary
    # TODO: Use cached version
    _ctrl_uk = np.ones(NK, dtype=np.bool_)
    _a_uk[:] = numba_a_ik(_u_j[_J_uk], _sigma_uk)
    _c_uk[:] = numba_c_ik(_u_Ik[_I_1k], _sigma_uk)    # This actually seems to be more stable
    # TODO: _h_uk should be defined as the average, not just first link
    _b_uk[:] = numba_b_ik(_dx_uk, _dt, _n_uk, _Q_uk_next, _h_uik, _A_uk, _R_uk, _A_uk,
                        _C_uk, _a_uk, _c_uk, _ctrl_uk , _sigma_uk, _Sf_method_uk, g)
    _P_uk[:] = numba_P_ik(_Q_uk_prev, _dx_uk, _dt, _A_uk, _A_uk_min, _S_o_uk, _sigma_uk, g)
    _P_uk[:] -= g * _A_uk * _theta_uk * _z_inv_uk
    # Compute momentum coefficients for downstream boundary
    # TODO: Use cached version
    _ctrl_dk = np.ones(NK, dtype=np.bool_)
    _a_dk[:] = numba_a_ik(_u_Ik[_I_Np1k], _sigma_dk)    # This actually seems to be more stable
    _c_dk[:] = numba_c_ik(_u_j[_J_dk], _sigma_dk)
    _b_dk[:] = numba_b_ik(_dx_dk, _dt, _n_dk, _Q_dk_next, _h_dik, _A_dk, _R_dk, _A_dk,
                        _C_dk, _a_dk, _c_dk, _ctrl_dk , _sigma_dk, _Sf_method_dk, g)
    _P_dk[:] = numba_P_ik(_Q_dk_prev, _dx_dk, _dt, _A_dk, _A_dk_min, _S_o_dk, _sigma_dk, g)
    _P_dk[:] += g * _A_dk * _theta_dk * _z_inv_dk
    return _a_ik, _b_ik, _c_ik, _P_ik, _a_uk, _b_uk, _c_uk, _a_dk, _b_dk, _c_dk, _P_dk

@njit(cache=True)
def node_coeffs(states, states_prev, inputs, params_stat, params_dyn, coeffs, indexers, _is_start, _is_end, _dt):
    states = states[0]
    states_prev = states_prev[0]
    inputs = inputs[0]
    params_stat = params_stat[0]
    params_dyn = params_dyn[0]
    coeffs = coeffs[0]
    indexers = indexers[0]
    _h_Ik_prev = states_prev.h_Ik
    _Q_0Ik = inputs.Q_0Ik
    _dx_ik = params_stat.dx_ik
    _dx_uk = params_stat.dx_uk
    _dx_dk = params_stat.dx_dk
    _A_SIk = params_stat.A_SIk
    _B_ik = params_dyn.B_ik
    _B_uk = params_dyn.B_uk
    _B_dk = params_dyn.B_dk
    _E_Ik = coeffs.E_Ik
    _D_Ik = coeffs.D_Ik
    _forward_I_i = indexers.forward_I_i
    _backward_I_i = indexers.backward_I_i
    _kI = indexers.kI
    #_is_start = indexers.is_start
    #_is_end = indexers.is_end
    numba_node_coeffs(_D_Ik, _E_Ik, _Q_0Ik, _B_ik, _h_Ik_prev, _dx_ik, _A_SIk,
                      _B_uk, _B_dk, _dx_uk, _dx_dk, _kI,
                      _dt, _forward_I_i, _backward_I_i, _is_start, _is_end)
    return _D_Ik, _E_Ik

@njit(cache=True)
def forward_recurrence(params_dyn, coeffs, indexers, NK, nk):
    params_dyn = params_dyn[0]
    coeffs = coeffs[0]
    indexers = indexers[0]
    _A_ik = params_dyn.A_ik
    _E_Ik = coeffs.E_Ik
    _D_Ik = coeffs.D_Ik
    _a_ik = coeffs.a_ik
    _b_ik = coeffs.b_ik
    _c_ik = coeffs.c_ik
    _P_ik = coeffs.P_ik
    _T_ik = coeffs.T_ik
    _U_Ik = coeffs.U_Ik
    _V_Ik = coeffs.V_Ik
    _W_Ik = coeffs.W_Ik
    _I_1k = indexers.I_1k
    _i_1k = indexers.i_1k
    numba_forward_recurrence(_T_ik, _U_Ik, _V_Ik, _W_Ik, _a_ik, _b_ik, _c_ik,
                             _P_ik, _A_ik, _E_Ik, _D_Ik, NK, nk, _I_1k, _i_1k)
    return _T_ik, _U_Ik, _V_Ik, _W_Ik

@njit(cache=True)
def backward_recurrence(params_dyn, coeffs, indexers, NK, nk):
    params_dyn = params_dyn[0]
    coeffs = coeffs[0]
    indexers = indexers[0]
    _I_Nk = indexers.I_Nk
    _i_nk = indexers.i_nk
    _A_ik = params_dyn.A_ik
    _E_Ik = coeffs.E_Ik
    _D_Ik = coeffs.D_Ik
    _a_ik = coeffs.a_ik
    _b_ik = coeffs.b_ik
    _c_ik = coeffs.c_ik
    _P_ik = coeffs.P_ik
    _O_ik = coeffs.O_ik
    _X_Ik = coeffs.X_Ik
    _Y_Ik = coeffs.Y_Ik
    _Z_Ik = coeffs.Z_Ik
    numba_backward_recurrence(_O_ik, _X_Ik, _Y_Ik, _Z_Ik, _a_ik, _b_ik, _c_ik,
                                _P_ik, _A_ik, _E_Ik, _D_Ik, NK, nk, _I_Nk, _i_nk)
    return _O_ik, _X_Ik, _Y_Ik, _Z_Ik

@njit(cache=True)
def superlink_boundary_depth_coefficients(coeffs, indexers):
        coeffs = coeffs[0]
        indexers = indexers[0]
        _U_Ik = coeffs.U_Ik
        _V_Ik = coeffs.V_Ik
        _W_Ik = coeffs.W_Ik
        _X_Ik = coeffs.X_Ik
        _Y_Ik = coeffs.Y_Ik
        _Z_Ik = coeffs.Z_Ik
        _E_Ik = coeffs.E_Ik
        _D_Ik = coeffs.D_Ik
        _kappa_uk = coeffs.kappa_uk
        _lambda_uk = coeffs.lambda_uk
        _mu_uk = coeffs.mu_uk
        _kappa_dk = coeffs.kappa_dk
        _lambda_dk = coeffs.lambda_dk
        _mu_dk = coeffs.mu_dk
        _I_1k = indexers.I_1k
        _I_Nk = indexers.I_Nk
        _I_Np1k = indexers.I_Np1k
        # Get boundary coefficients
        U_Nk = _U_Ik[_I_Nk]
        E_Np1k = _E_Ik[_I_Np1k]
        Z_1k = _Z_Ik[_I_1k]
        W_Nk = _W_Ik[_I_Nk]
        X_1k = _X_Ik[_I_1k]
        E_1k = _E_Ik[_I_1k]
        Y_1k = _Y_Ik[_I_1k]
        D_1k = _D_Ik[_I_1k]
        D_Np1k = _D_Ik[_I_Np1k]
        V_Nk = _V_Ik[_I_Nk]
        # Formulate expressions
        a = U_Nk - E_Np1k
        b = Z_1k
        c = W_Nk
        d = X_1k + E_1k
        e = Y_1k - D_1k
        f = D_Np1k + V_Nk
        denom = a*d - b*c
        # Compute coefficients
        _kappa_uk[:] = a / denom
        _lambda_uk[:] = -b / denom
        _mu_uk[:] = (b*f - a*e) / denom
        _kappa_dk[:] = -c / denom
        _lambda_dk[:] = d / denom
        _mu_dk[:] = (c*e - f*d) / denom

@njit(cache=True)
def superlink_boundary_flow_coefficients(params_dyn, coeffs, indexers):
        params_dyn = params_dyn[0]
        coeffs = coeffs[0]
        indexers = indexers[0]
        A_uk = params_dyn.A_uk
        A_dk = params_dyn.A_dk
        theta_uk = params_dyn.theta_uk
        theta_dk = params_dyn.theta_dk
        _U_Ik = coeffs.U_Ik
        _V_Ik = coeffs.V_Ik
        _W_Ik = coeffs.W_Ik
        _X_Ik = coeffs.X_Ik
        _Y_Ik = coeffs.Y_Ik
        _Z_Ik = coeffs.Z_Ik
        _E_Ik = coeffs.E_Ik
        _D_Ik = coeffs.D_Ik
        a_dk = coeffs.a_dk
        b_uk = coeffs.b_uk
        b_dk = coeffs.b_dk
        c_uk = coeffs.c_uk
        P_uk = coeffs.P_uk
        P_dk = coeffs.P_dk
        alpha_uk = coeffs.alpha_uk
        beta_uk = coeffs.beta_uk
        chi_uk = coeffs.chi_uk
        alpha_dk = coeffs.alpha_dk
        beta_dk = coeffs.beta_dk
        chi_dk = coeffs.chi_dk
        _I_1k = indexers.I_1k
        _I_Nk = indexers.I_Nk
        _I_Np1k = indexers.I_Np1k
        g = 9.81
        # Get boundary coefficients
        U_Nk = _U_Ik[_I_Nk]
        Z_1k = _Z_Ik[_I_1k]
        W_Nk = _W_Ik[_I_Nk]
        X_1k = _X_Ik[_I_1k]
        E_1k = _E_Ik[_I_1k]
        E_Np1k = _E_Ik[_I_Np1k]
        D_1k = _D_Ik[_I_1k]
        D_Np1k = _D_Ik[_I_Np1k]
        Y_1k = _Y_Ik[_I_1k]
        V_Nk = _V_Ik[_I_Nk]
        # Formulate expressions
        a = U_Nk - E_Np1k
        b = Z_1k
        c = W_Nk
        d = X_1k + E_1k
        e = Y_1k - D_1k
        f = D_Np1k + V_Nk
        q = (-A_dk * g + a_dk * U_Nk)
        r = (A_uk * g + c_uk * X_1k)
        s = a * b_dk
        t = d * b_uk
        u = (a_dk + b_dk)
        v = (b_uk + c_uk)
        w = (A_uk * g - c_uk * E_1k)
        x = (A_dk * g - a_dk * E_Np1k)
        y = (c_uk * D_1k - P_uk)
        z = (P_dk - b_dk * D_Np1k - u * V_Nk)
        p = (d * P_uk + w * Y_1k - r * D_1k)
        n = (a_dk * D_Np1k + P_dk)
        m = (P_uk + b_uk * D_1k - v * Y_1k)
        o = (a * P_dk - x * V_Nk + q * D_Np1k)
        # Create inverse matrix
        aa = A_uk * theta_uk * g * ((c * b * u) - d * (q + s))
        bb = A_dk * theta_dk * g * (b * w) 
        cc = A_uk * theta_uk * g * (c * x)
        dd = A_dk * theta_dk * g * (a * (r + t) - (c * b * v))
        ee = (-p * (q + s) - (b * c * u * y) - (b * w * z))
        ff = (-o * (r + t) + (b * c * v * n) + (c * x * m))
        denom =  (c * b * u * v) - (q + s) * (r + t)
        # Compute coefficients
        alpha_uk[:] = aa / denom
        beta_uk[:] = bb / denom
        chi_uk[:] = ee / denom
        alpha_dk[:] = cc / denom
        beta_dk[:] = dd / denom
        chi_dk[:] = ff / denom

@njit(cache=True)
def orifice_flow_coefficients(states, params_stat, params_dyn, coeffs, indexers, u, _unidir_o):
    states = states[0]
    params_stat = params_stat[0]
    params_dyn = params_dyn[0]
    coeffs = coeffs[0]
    indexers = indexers[0]
    # Input variables
    _H_j = states.H_j
    _Q_o = states.Q_o
    _C_o = params_stat.C_o
    _z_inv_j = params_stat.z_inv_j
    _z_o = params_stat.z_o
    _tau_o = params_stat.tau_o
    _y_max_o = params_stat.y_max_o
    #_unidir_o = params_stat.unidir_o  # Booleans not supported in structs
    _A_o = params_dyn.A_o
    _J_uo = indexers.J_uo
    _J_do = indexers.J_do
    # Output variables
    _alpha_o = coeffs.alpha_o
    _beta_o = coeffs.beta_o
    _chi_o = coeffs.chi_o
    # Specify orifice heads at previous timestep
    numba_orifice_flow_coefficients(_alpha_o, _beta_o, _chi_o, _H_j, _Q_o, u, _z_inv_j,
                                    _z_o, _tau_o, _C_o, _A_o, _y_max_o, _unidir_o, _J_uo, _J_do)

@njit(cache=True)
def weir_flow_coefficients(states, params_stat, params_dyn, coeffs, indexers, u):
    states = states[0]
    params_stat = params_stat[0]
    params_dyn = params_dyn[0]
    coeffs = coeffs[0]
    indexers = indexers[0]
    # Input variables
    _H_j = states.H_j
    _Q_w = states.Q_w
    _z_inv_j = params_stat.z_inv_j
    _z_w = params_stat.z_w
    _y_max_w = params_stat.y_max_w
    _Cwr = params_stat.Cwr
    _Cwt = params_stat.Cwt
    _s_w = params_stat.s_w
    _L_w = params_stat.L_w
    _H_w = params_dyn.H_w
    _J_uw = indexers.J_uw
    _J_dw = indexers.J_dw
    # Output variables
    _alpha_w = coeffs.alpha_w
    _beta_w = coeffs.beta_w
    _chi_w = coeffs.chi_w
    # Compute weir flow coefficients
    numba_weir_flow_coefficients(_H_w, _Q_w, _alpha_w, _beta_w, _chi_w, _H_j, _z_inv_j, _z_w,
                                 _y_max_w, u, _L_w, _s_w, _Cwr, _Cwt, _J_uw, _J_dw)

@njit(cache=True)
def pump_flow_coefficients(states, params_stat, params_dyn, coeffs, indexers, u):
    states = states[0]
    params_stat = params_stat[0]
    params_dyn = params_dyn[0]
    coeffs = coeffs[0]
    indexers = indexers[0]
    # Input variables
    _H_j = states.H_j
    _Q_p = states.Q_p
    _z_inv_j = params_stat.z_inv_j
    _z_p = params_stat.z_p
    _dHp_max = params_stat.dHp_max
    _dHp_min = params_stat.dHp_min
    _a_p = params_stat.a_p
    _b_p = params_stat.b_p
    _c_p = params_stat.c_p
    _J_up = indexers.J_up
    _J_dp = indexers.J_dp
    # Output variables
    _alpha_p = coeffs.alpha_p
    _beta_p = coeffs.beta_p
    _chi_p = coeffs.chi_p
    # Check max/min head differences
    assert (_dHp_min <= _dHp_max).all()
    # Compute pump flow coefficients
    numba_pump_flow_coefficients(_alpha_p, _beta_p, _chi_p, _H_j, _z_inv_j, _Q_p, u,
                                    _z_p, _dHp_max, _dHp_min, _a_p, _b_p, _c_p, _J_up, _J_dp)

@njit(cache=True)
def create_superjunction_matrix(inputs, params_dyn, coeffs, matrices, _bc, _dt, M):
    inputs = inputs[0]
    params_dyn = params_dyn[0]
    coeffs = coeffs[0]
    matrices = matrices[0]
    # Input variables
    #_bc = inputs.bc
    _Q_in = inputs.Q_in
    _H_bc = inputs.H_bc
    _A_sj = params_dyn.A_sj
    # Output variables
    _G_jhj = coeffs.G_jhj
    _G_jej = coeffs.G_jej
    _J = matrices.J
    numba_create_J_matrix(_J, _bc, _A_sj, _dt, M)
    _G_jhj[:] = np.where(_bc, 0., _A_sj / _dt)
    _G_jej[:] = np.where(_bc, _H_bc, _Q_in)
    # More efficient but harder to read
    #_G_jh[_bc] = 0.
    #_G_jh[~_bc] = (_A_sj[~_bc] / _dt)
    #_G_je[_bc] = _H_bc[_bc]
    #_G_je[~_bc] = _Q_in[~_bc] 

@njit(cache=True)
def create_superlink_matrix(params_stat, params_dyn, indexers, coeffs, matrices, _bc, _dt, NK, M):
    params_stat = params_stat[0]
    params_dyn = params_dyn[0]
    indexers = indexers[0]
    coeffs = coeffs[0]
    matrices = matrices[0]
    # Input variables
    #_bc = inputs.bc
    _dx_uk = params_stat.dx_uk
    _dx_dk = params_stat.dx_dk
    _A_sj = params_dyn.A_sj
    _B_uk = params_dyn.B_uk
    _B_dk = params_dyn.B_dk
    _theta_uk = params_dyn.theta_uk
    _theta_dk = params_dyn.theta_dk
    _J_uk = indexers.J_uk
    _J_dk = indexers.J_dk
    _alpha_uk = coeffs.alpha_uk
    _alpha_dk = coeffs.alpha_dk
    _beta_uk = coeffs.beta_uk
    _beta_dk = coeffs.beta_dk
    _chi_uk = coeffs.chi_uk
    _chi_dk = coeffs.chi_dk
    # Output variables
    _F_jj = coeffs.F_jj
    _G_jhk = coeffs.G_jhk
    _G_jek = coeffs.G_jek
    _K = matrices.K
    # Clear old data
    _F_jj.fill(0.)
    _G_jhk.fill(0.)
    _G_jek.fill(0.)
    numba_clear_off_diagonals(_K, _bc, _J_uk, _J_dk, NK)
    # Compute top width contributed by attached superlinks
    _xi_uk = xi_uk(_dx_uk, _B_uk, _theta_uk)
    _xi_dk = xi_dk(_dx_dk, _B_dk, _theta_dk)
    # Create A matrix
    numba_create_K_matrix(_K, _F_jj, _bc, _J_uk, _J_dk, _alpha_uk,
                          _alpha_dk, _beta_uk, _beta_dk, _xi_uk, _xi_dk,
                          _A_sj, _dt, M, NK)
    # Create RHS vector
    numba_add_at(_G_jhk, _J_uk, _xi_uk / _dt)
    numba_add_at(_G_jhk, _J_dk, _xi_dk / _dt)
    numba_add_at(_G_jek, _J_uk, -_chi_uk)
    numba_add_at(_G_jek, _J_dk, _chi_dk)
    # Ensure RHS is set to zero for boundary nodes
    _G_jhk[_bc] = 0.
    _G_jek[_bc] = 0.

@njit(cache=True)
def create_orifice_matrix(indexers, coeffs, matrices, n_o, M, bc):
    indexers = indexers[0]
    coeffs = coeffs[0]
    matrices = matrices[0]
    # Input variables
    #M = self.M
    #n_o = self.n_o
    #bc = self.bc
    _J_uo = indexers.J_uo               # Index of superjunction upstream of orifice o
    _J_do = indexers.J_do               # Index of superjunction upstream of orifice o
    _alpha_o = coeffs.alpha_o         # Orifice flow coefficient
    _beta_o = coeffs.beta_o           # Orifice flow coefficient
    _chi_o = coeffs.chi_o             # Orifice flow coefficient
    _O_diag = coeffs.O_diag           # Diagonal elements of matrix O
    # Output variables
    _G_jho = coeffs.G_jho
    _G_jeo = coeffs.G_jeo
    O = matrices.O
    # Set upstream and downstream coefficients
    _alpha_uo = _alpha_o
    _alpha_do = _alpha_o
    _beta_uo = _beta_o
    _beta_do = _beta_o
    _chi_uo = _chi_o
    _chi_do = _chi_o
    # Clear arrays
    _O_diag.fill(0.)
    _G_jho.fill(0.)
    _G_jeo.fill(0.)
    numba_clear_off_diagonals(O, bc, _J_uo, _J_do, n_o)
    # Set diagonal
    numba_create_OWP_matrix(O, _O_diag, bc, _J_uo, _J_do, _alpha_uo,
                            _alpha_do, _beta_uo, _beta_do, M, n_o)
    # Set right-hand side
    numba_add_at(_G_jeo, _J_uo, -_chi_uo)
    numba_add_at(_G_jeo, _J_do, _chi_do)
    # Ensure RHS is set to zero for boundary nodes
    _G_jho[bc] = 0.
    _G_jeo[bc] = 0.

@njit(cache=True)
def create_weir_matrix(indexers, coeffs, matrices, n_w, M, bc):
    indexers = indexers[0]
    coeffs = coeffs[0]
    matrices = matrices[0]
    # Input variables
    #M = self.M
    #n_o = self.n_o
    #bc = self.bc
    _J_uw = indexers.J_uw               # Index of superjunction upstream of orifice o
    _J_dw = indexers.J_dw               # Index of superjunction upstream of orifice o
    _alpha_w = coeffs.alpha_w         # Orifice flow coefficient
    _beta_w = coeffs.beta_w           # Orifice flow coefficient
    _chi_w = coeffs.chi_w             # Orifice flow coefficient
    _W_diag = coeffs.W_diag           # Diagonal elements of matrix O
    # Output variables
    _G_jhw = coeffs.G_jhw
    _G_jew = coeffs.G_jew
    W = matrices.W
    # Set upstream and downstream coefficients
    _alpha_uw = _alpha_w
    _alpha_dw = _alpha_w
    _beta_uw = _beta_w
    _beta_dw = _beta_w
    _chi_uw = _chi_w
    _chi_dw = _chi_w
    # Clear arrays
    _W_diag.fill(0.)
    _G_jhw.fill(0.)
    _G_jew.fill(0.)
    numba_clear_off_diagonals(W, bc, _J_uw, _J_dw, n_w)
    # Set diagonal
    numba_create_OWP_matrix(W, _W_diag, bc, _J_uw, _J_dw, _alpha_uw,
                            _alpha_dw, _beta_uw, _beta_dw, M, n_w)
    # Set right-hand side
    numba_add_at(_G_jew, _J_uw, -_chi_uw)
    numba_add_at(_G_jew, _J_dw, _chi_dw)
    # Ensure RHS is set to zero for boundary nodes
    _G_jhw[bc] = 0.
    _G_jew[bc] = 0.

@njit(cache=True)
def create_pump_matrix(indexers, coeffs, matrices, n_p, M, bc):
    indexers = indexers[0]
    coeffs = coeffs[0]
    matrices = matrices[0]
    # Input variables
    #M = self.M
    #n_o = self.n_o
    #bc = self.bc
    _J_up = indexers.J_up               # Index of superjunction upstream of orifice o
    _J_dp = indexers.J_dp               # Index of superjunction upstream of orifice o
    _alpha_p = coeffs.alpha_p         # Orifice flow coefficient
    _beta_p = coeffs.beta_p           # Orifice flow coefficient
    _chi_p = coeffs.chi_p             # Orifice flow coefficient
    _P_diag = coeffs.P_diag           # Diagonal elements of matrix O
    # Output variables
    _G_jhp = coeffs.G_jhp
    _G_jep = coeffs.G_jep
    P = matrices.P
    # Set upstream and downstream coefficients
    _alpha_up = _alpha_p
    _alpha_dp = _alpha_p
    _beta_up = _beta_p
    _beta_dp = _beta_p
    _chi_up = _chi_p
    _chi_dp = _chi_p
    # Clear arrays
    _P_diag.fill(0.)
    _G_jhp.fill(0.)
    _G_jep.fill(0.)
    numba_clear_off_diagonals(P, bc, _J_up, _J_dp, n_p)
    # Set diagonal
    numba_create_OWP_matrix(P, _P_diag, bc, _J_up, _J_dp, _alpha_up,
                            _alpha_dp, _beta_up, _beta_dp, M, n_p)
    # Set right-hand side
    numba_add_at(_G_jep, _J_up, -_chi_up)
    numba_add_at(_G_jep, _J_dp, _chi_dp)
    # Ensure RHS is set to zero for boundary nodes
    _G_jhp[bc] = 0.
    _G_jep[bc] = 0.

@njit(cache=True)
def combine_matrices(states_prev, inputs, coeffs, matrices, M, NK, n_o, n_w, n_p, _bc):
    states_prev = states_prev[0]
    inputs = inputs[0]
    coeffs = coeffs[0]
    matrices = matrices[0]
    # Input variables
    _H_j_prev = states_prev.H_j
    _H_bc = inputs.H_bc
    _J = matrices.J
    _K = matrices.K
    _O = matrices.O
    _W = matrices.W
    _P = matrices.P
    _G_jhj = coeffs.G_jhj
    _G_jej = coeffs.G_jej
    _G_jhk = coeffs.G_jhk
    _G_jek = coeffs.G_jek
    _G_jho = coeffs.G_jho
    _G_jeo = coeffs.G_jeo
    _G_jhw = coeffs.G_jhw
    _G_jew = coeffs.G_jew
    _G_jhp = coeffs.G_jhp
    _G_jep = coeffs.G_jep
    # Output variables
    _G_jh = coeffs.G_jh
    _G_je = coeffs.G_je
    _A = matrices.A
    _b = matrices.b
    # Clear output matrices
    _G_jh.fill(0.)
    _G_je.fill(0.)
    _A.fill(0.)
    _b.fill(0.)
    # Start with superjunction matrices
    _A[:] += _J
    _G_jh[:] += _G_jhj
    _G_je[:] += _G_jej
    if NK:
        _A[:] += _K
        _G_jh[:] += _G_jhk
        _G_je[:] += _G_jek
    if n_o:
        _A[:] += _O
        _G_jh[:] += _G_jho
        _G_je[:] += _G_jeo
    if n_w:
        _A[:] += _W
        _G_jh[:] += _G_jhw
        _G_je[:] += _G_jew
    if n_p:
        _A[:] += _P
        _G_jh[:] += _G_jhp
        _G_je[:] += _G_jep
    # Set right-hand side vector
    _b[:] = (_G_jh * _H_j_prev) + _G_je
    # Ensure boundary condition is specified
    _b[_bc] = _H_bc[_bc]

@njit(cache=True)
def sparse_matrix_equations(states_prev, inputs, params_stat, params_dyn, indexers,
                            coeffs, matrices, M, NK, n_o, n_w, n_p, bc, dt):
    """
    Construct sparse matrices A, O, W, P and b.
    """
    # Create component matrices
    create_superjunction_matrix(inputs, params_dyn, coeffs, matrices, bc, dt, M)
    if NK:
        create_superlink_matrix(params_stat, params_dyn, indexers, coeffs, matrices, bc, dt, NK, M)
    if n_o:
        create_orifice_matrix(indexers, coeffs, matrices, n_o, M, bc)
    if n_w:
        create_weir_matrix(indexers, coeffs, matrices, n_w, M, bc)
    if n_p:
        create_pump_matrix(indexers, coeffs, matrices, n_p, M, bc)
    # Combine matrices together to produce A and b
    combine_matrices(states_prev, inputs, coeffs, matrices, M, NK, n_o, n_w, n_p, bc)

@njit(cache=True)
def solve_sparse_matrix(states, matrices):
    """
    Solve sparse system Ax = b for superjunction heads at time t + dt.
    """
    states = states[0]
    matrices = matrices[0]
    # Import instance variables
    _H_j = states.H_j
    _A = matrices.A                    # Superlink/superjunction matrix
    _b = matrices.b                    # Right-hand side vector
    _H_j[:] = np.linalg.solve(_A, _b)
    assert np.isfinite(_H_j).all()

@njit(cache=True)
def solve_superlink_boundary_flows(states, coeffs, indexers):
    """
    Solve for superlink boundary discharges given superjunction
    heads at time t + dt.
    """
    states = states[0]
    coeffs = coeffs[0]
    indexers = indexers[0]
    # Import instance variables
    _H_j = states.H_j                # Head at superjunction j
    _Q_uk = states.Q_uk
    _Q_dk = states.Q_dk
    _J_uk = indexers.J_uk            # Index of superjunction upstream of superlink k
    _J_dk = indexers.J_dk            # Index of superjunction downstream of superlink k
    _alpha_uk = coeffs.alpha_uk    # Superlink flow coefficient
    _alpha_dk = coeffs.alpha_dk    # Superlink flow coefficient
    _beta_uk = coeffs.beta_uk      # Superlink flow coefficient
    _beta_dk = coeffs.beta_dk      # Superlink flow coefficient
    _chi_uk = coeffs.chi_uk        # Superlink flow coefficient
    _chi_dk = coeffs.chi_dk        # Superlink flow coefficient
    # Compute flow at next time step
    _Q_uk[:] = _alpha_uk * _H_j[_J_uk] + _beta_uk * _H_j[_J_dk] + _chi_uk
    _Q_dk[:] = _alpha_dk * _H_j[_J_uk] + _beta_dk * _H_j[_J_dk] + _chi_dk

@njit(cache=True)
def solve_orifice_flows(states, params_stat, params_dyn, indexers, _unidir_o, u):
    """
    Solve for orifice discharges given superjunction heads at time t + dt.
    """
    states = states[0]
    params_stat = params_stat[0]
    params_dyn = params_dyn[0]
    indexers = indexers[0]
    # Import instance variables
    #_unidir_o = params_stat.unidir_o
    _H_j = states.H_j                # Head at superjunction j
    _Q_o = states.Q_o
    _z_inv_j = params_stat.z_inv_j      # Invert elevation at superjunction j
    _z_o = params_stat.z_o              # Offset of orifice above upstream invert elevation
    _tau_o = params_stat.tau_o          # Orientation of orifice o (bottom/side)
    _y_max_o = params_stat.y_max_o      # Maximum height of orifice o
    _Co = params_stat.C_o                # Discharge coefficient of orifice o
    _Ao = params_dyn.A_o                # Maximum flow area of orifice o
    _J_uo = indexers.J_uo            # Index of superjunction upstream of orifice o
    _J_do = indexers.J_do            # Index of superjunction downstream of orifice o
    g = 9.81
    # Compute orifice flows
    _Q_o[:] = numba_solve_orifice_flows(_H_j, u, _z_inv_j, _z_o, _tau_o, _y_max_o, _Co, _Ao,
                                        _unidir_o, _J_uo, _J_do, g)

@njit(cache=True)
def solve_weir_flows(states, params_stat, params_dyn, indexers, u):
    """
    Solve for weir discharges given superjunction heads at time t + dt.
    """
    states = states[0]
    params_stat = params_stat[0]
    params_dyn = params_dyn[0]
    indexers = indexers[0]
    # Import instance variables
    _H_j = states.H_j              # Head at superjunction j
    _Q_w = states.Q_w              # Current flow rate through weir w
    _z_inv_j = params_stat.z_inv_j    # Invert elevation of superjunction j
    _z_w = params_stat.z_w            # Offset of weir w above invert of upstream superjunction
    _y_max_w = params_stat.y_max_w    # Maximum height of weir w
    _Cwr = params_stat.Cwr            # Discharge coefficient of rectangular portion of weir w
    _Cwt = params_stat.Cwt            # Discharge coefficient of triangular portion of weir w
    _s_w = params_stat.s_w            # Inverse side slope of triangular portion of weir w
    _L_w = params_stat.L_w            # Transverse length of rectangular portion of weir w
    _H_w = params_dyn.H_w              # Current effective head on weir w
    _J_uw = indexers.J_uw          # Index of superjunction upstream of weir w
    _J_dw = indexers.J_dw          # Index of superjunction downstream of weir w
    # Solve for weir flows
    _Q_w[:] = numba_solve_weir_flows(_H_w, _Q_w, _H_j, _z_inv_j, _z_w,
                                     _y_max_w, u, _L_w, _s_w, _Cwr,
                                     _Cwt, _J_uw, _J_dw)

@njit(cache=True)
def solve_pump_flows(states, params_stat, params_dyn, indexers, u):
    """
    Solve for pump discharges given superjunction heads at time t + dt.
    """
    states = states[0]
    params_stat = params_stat[0]
    params_dyn = params_dyn[0]
    indexers = indexers[0]
    # Import instance variables
    _H_j = states.H_j              # Head at superjunction j
    _Q_p = states.Q_p              # Current flow rate through pump p
    _z_inv_j = params_stat.z_inv_j    # Invert elevation of superjunction j
    _J_up = indexers.J_up          # Index of superjunction upstream of pump p
    _J_dp = indexers.J_dp          # Index of superjunction downstream of pump p
    _z_p = params_stat.z_p            # Offset of pump inlet above upstream invert
    _dHp_max = params_stat.dHp_max    # Maximum pump head difference
    _dHp_min = params_stat.dHp_min    # Minimum pump head difference
    _a_p = params_stat.a_p            # Pump curve parameter `a`
    _b_p = params_stat.b_p            # Pump curve parameter `b`
    _c_p = params_stat.c_p            # Pump curve parameter `c`
    # Compute pump flows
    _Q_p[:] = numba_solve_pump_flows(_H_j, u, _z_inv_j, _z_p, _dHp_max,
                                     _dHp_min, _a_p, _b_p, _c_p, _J_up, _J_dp)

@njit(cache=True)
def solve_superlink_boundary_depths(states, params_dyn, coeffs):
    """
    Solve for depths at superlink ends given discharges and
    superjunction heads at time t + dt.
    """
    states = states[0]
    coeffs = coeffs[0]
    # Import instance variables
    _Q_uk = states.Q_uk              # Flow rate at upstream end of superlink k
    _Q_dk = states.Q_dk              # Flow rate at downstream end of superlink k
    _kappa_uk = coeffs.kappa_uk      # Superlink head coefficient
    _kappa_dk = coeffs.kappa_dk      # Superlink head coefficient
    _lambda_uk = coeffs.lambda_uk    # Superlink head coefficient
    _lambda_dk = coeffs.lambda_dk    # Superlink head coefficient
    _mu_uk = coeffs.mu_uk            # Superlink head coefficient
    _mu_dk = coeffs.mu_dk            # Superlink head coefficient
    # Output variables
    _h_uk = params_dyn.h_uk
    _h_dk = params_dyn.h_dk
    # Compute flow at next time step
    _h_uk[:] = _kappa_uk * _Q_uk + _lambda_uk * _Q_dk + _mu_uk
    _h_dk[:] = _kappa_dk * _Q_uk + _lambda_dk * _Q_dk + _mu_dk

@njit(cache=True)
def solve_internals_backwards(states, params_dyn, coeffs, indexers, NK, min_depth):
    """
    Solve for internal states of each superlink in the backward direction.
    """
    states = states[0]
    params_dyn = params_dyn[0]
    coeffs = coeffs[0]
    indexers = indexers[0]
    # Import instance variables
    #NK = self.NK
    #min_depth = self.min_depth          # Minimum allowable water depth
    #max_depth_k = self.max_depth_k
    _h_Ik = states.h_Ik                  # Depth at junction Ik
    _Q_ik = states.Q_ik                  # Flow rate at link ik
    _nk = indexers.nk
    _I_1k = indexers.I_1k                  # Index of first junction in superlink k
    _i_1k = indexers.i_1k                  # Index of first link in superlink k
    _U_Ik = coeffs.U_Ik                  # Forward recurrence coefficient
    _V_Ik = coeffs.V_Ik                  # Forward recurrence coefficient
    _W_Ik = coeffs.W_Ik                  # Forward recurrence coefficient
    _X_Ik = coeffs.X_Ik                  # Backward recurrence coefficient
    _Y_Ik = coeffs.Y_Ik                  # Backward recurrence coefficient
    _Z_Ik = coeffs.Z_Ik                  # Backward recurrence coefficient
    _h_uk = params_dyn.h_uk                  # Depth at upstream end of superlink k
    _h_dk = params_dyn.h_dk                  # Depth at downstream end of superlink k
    # Solve internals
    numba_solve_internals(_h_Ik, _Q_ik, _h_uk, _h_dk, _U_Ik, _V_Ik, _W_Ik,
                            _X_Ik, _Y_Ik, _Z_Ik, _i_1k, _I_1k, _nk, NK,
                            min_depth, first_link_backwards=True)
    assert np.isfinite(_h_Ik).all()

@njit(cache=True)
def compute_boundary_flows(states, states_prev, inputs, params_dyn, indexers, bc, dt):
    states = states[0]
    states_prev = states_prev[0]
    inputs = inputs[0]
    params_dyn = params_dyn[0]
    indexers = indexers[0]
    # Import instance variables
    if not bc.any():
        return 0
    _H_j_next = states.H_j
    _H_j_prev = states_prev.H_j
    _Q_in = inputs.Q_in
    _A_sj = params_dyn.A_sj
    _J_uk = indexers.J_uk
    _J_dk = indexers.J_dk
    _J_uo = indexers.J_uo
    _J_do = indexers.J_do
    _J_uw = indexers.J_uw
    _J_dw = indexers.J_dw
    _J_up = indexers.J_up
    _J_dp = indexers.J_dp
    _Q_uk = states.Q_uk
    _Q_dk = states.Q_dk
    _Q_o = states.Q_o
    _Q_w = states.Q_w
    _Q_p = states.Q_p
    # Output variables
    _Q_bc = params_dyn.Q_bc
    # Compute boundary flows
    _Q_bc.fill(0.)
    _Q_bc -= _Q_in
    _Q_bc += (_H_j_next - _H_j_prev) * _A_sj / dt
    _Q_bc[_J_uk] += _Q_uk
    _Q_bc[_J_dk] -= _Q_dk
    _Q_bc[_J_uo] += _Q_o
    _Q_bc[_J_do] -= _Q_o
    _Q_bc[_J_uw] += _Q_w
    _Q_bc[_J_dw] -= _Q_w
    _Q_bc[_J_up] += _Q_p
    _Q_bc[_J_dp] -= _Q_p
    _Q_bc[~bc] = 0.
    return 1

@njit(cache=True)
def compute_step_ratio(dx, states, coeffs, indexers, matrices, _is_start, _is_end):
    dx = dx[0]
    states = states[0]
    coeffs = coeffs[0]
    indexers = indexers[0]
    matrices = matrices[0]
    _D_Ik = coeffs.D_Ik
    _Q_ik = states.Q_ik
    _Q_uk = states.Q_uk
    _Q_dk = states.Q_dk
    _Q_o = states.Q_o
    _Q_w = states.Q_w
    _Q_p = states.Q_p
    _kI = indexers.kI
    _forward_I_i = indexers.forward_I_i
    _backward_I_i = indexers.backward_I_i
    #_is_start = model._is_start
    #_is_end = model._is_end
    _D_j = matrices.b
    _J_uk = indexers.J_uk
    _J_dk = indexers.J_dk
    _J_uo = indexers.J_uo
    _J_do = indexers.J_do
    _J_uw = indexers.J_uw
    _J_dw = indexers.J_dw
    _J_up = indexers.J_up
    _J_dp = indexers.J_dp
    _dQ_ik = dx.Q_ik
    _dQ_uk = dx.Q_uk
    _dQ_dk = dx.Q_dk
    _dQ_o = dx.Q_o
    _dQ_w = dx.Q_w
    _dQ_p = dx.Q_p
    num_I = junction_numerator(_dQ_ik, _dQ_uk, _dQ_dk, _kI, 
                                _forward_I_i, _backward_I_i, _is_start, _is_end)
    denom_I = junction_denominator(_D_Ik, _Q_ik, _Q_uk, _Q_dk, _kI, 
                                    _forward_I_i, _backward_I_i, _is_start, _is_end)
    num_j = superjunction_numerator(_D_j, _dQ_uk, _dQ_dk, _dQ_o, _dQ_w, _dQ_p, 
                                    _J_uk, _J_dk, _J_uo, _J_do, _J_uw, _J_dw, _J_up, _J_dp)
    denom_j = superjunction_denominator(_D_j, _Q_uk, _Q_dk, _Q_o, _Q_w, _Q_p, 
                                        _J_uk, _J_dk, _J_uo, _J_do, _J_uw, _J_dw, _J_up, _J_dp)
    beta_I = (num_I / denom_I).max()
    beta_j = (num_j / denom_j).max()
    step_ratio = max(beta_I, beta_j)
    return step_ratio
 
@njit(cache=True)
def numba_interpolate_junction_geometries(_B_Ik, _A_Ik, _B_uik, _B_dik, _A_uik, _A_dik, 
                                          _B_duk, _A_duk, _B_udk, _A_udk, 
                                          _kI, _forward_I_i, _backward_I_i, _is_start, _is_end):
    # NOTE: For now, use simple averaging of upstream and downstream ends
    # May want to weight by length
    N = _B_Ik.size
    for I in range(N):
        k = _kI[I]
        if _is_start[I]:
            i = _forward_I_i[I]
            _B_Ik[I] = (_B_uik[i] + _B_duk[k]) / 2.
            _A_Ik[I] = (_A_uik[i] + _A_duk[k]) / 2.
        elif _is_end[I]:
            im1 = _backward_I_i[I]
            _B_Ik[I] = (_B_dik[im1] + _B_udk[k]) / 2.
            _A_Ik[I] = (_A_dik[im1] + _A_udk[k]) / 2.
        else:
            i = _forward_I_i[I]
            im1 = i - 1
            _B_Ik[I] = (_B_dik[im1] + _B_uik[i]) / 2.
            _A_Ik[I] = (_A_dik[im1] + _A_uik[i]) / 2.
    return 1

@njit(cache=True)
def interpolate_junction_geometries(params_dyn, indexers, _is_start, _is_end):
    # Import instance variables
    params_dyn = params_dyn[0]
    indexers = indexers[0]
    _B_uik = params_dyn.B_uik
    _B_dik = params_dyn.B_dik
    _B_duk = params_dyn.B_duk
    _B_udk = params_dyn.B_udk
    _A_uik = params_dyn.A_uik
    _A_dik = params_dyn.A_dik
    _A_duk = params_dyn.A_duk
    _A_udk = params_dyn.A_udk
    _kI = indexers.kI
    _forward_I_i = indexers.forward_I_i
    _backward_I_i = indexers.backward_I_i
    # Output variables
    _B_Ik = params_dyn.B_Ik
    _A_Ik = params_dyn.A_Ik
    # Interpolate geometries
    numba_interpolate_junction_geometries(_B_Ik, _A_Ik, _B_uik, _B_dik, _A_uik, _A_dik, 
                                          _B_duk, _A_duk, _B_udk, _A_udk, 
                                          _kI, _forward_I_i, _backward_I_i, _is_start, _is_end) 

@njit(cache=True)
def compute_froude_numbers(states, inputs, params_stat, params_dyn, indexers, bc):
    states = states[0]
    inputs = inputs[0]
    params_stat = params_stat[0]
    params_dyn = params_dyn[0]
    indexers = indexers[0]
    H_j = states.H_j
    h_Ik = states.h_Ik
    H_bc = inputs.H_bc
    _z_inv_j = params_stat.z_inv_j
    _z_inv_Ik = params_stat.z_inv_Ik
    _z_inv_uk = params_stat.z_inv_uk
    _z_inv_dk = params_stat.z_inv_dk
    _u_ik = params_dyn.u_ik
    _u_uk = params_dyn.u_uk
    _u_dk = params_dyn.u_dk
    _u_Ik = params_dyn.u_Ik
    _B_ik = params_dyn.B_ik
    _B_uk = params_dyn.B_uk
    _B_dk = params_dyn.B_dk
    _B_Ik = params_dyn.B_Ik
    _A_ik = params_dyn.A_ik
    _A_uk = params_dyn.A_uk
    _A_dk = params_dyn.A_dk
    _A_Ik = params_dyn.A_Ik
    _J_uk = indexers.J_uk
    _J_dk = indexers.J_dk
    _I_1k = indexers.I_1k
    _I_Np1k = indexers.I_Np1k
    # Output variables
    _Fr_ik = params_dyn.Fr_ik
    _Fr_Ik = params_dyn.Fr_Ik
    _Fr_uk = params_dyn.Fr_uk
    _Fr_dk = params_dyn.Fr_dk
    # Compute Froude numbers for links
    _Fr_ik[:] = _u_ik * np.sqrt(_B_ik) / np.sqrt(9.81 * _A_ik)
    # Compute Froude numbers for junctions
    _Fr_Ik[:] = _u_Ik * np.sqrt(_B_Ik) / np.sqrt(9.81 * _A_Ik)
    # Compute Froude numbers for superlink ends
    _Fr_uk[:] = _u_uk * np.sqrt(_B_uk) / np.sqrt(9.81 * _A_uk)
    _Fr_dk[:] = _u_dk * np.sqrt(_B_dk) / np.sqrt(9.81 * _A_dk)
    # Set to critical if overflow
    # TODO: Not sure about indexing of junction depth here; z_inv_dk vs. z_inv_Ik[I_Np1k] is ambiguous
    fwd_waterfall_uk = _z_inv_j[_J_uk] > h_Ik[_I_1k] + _z_inv_Ik[_I_1k]
    fwd_waterfall_dk = _z_inv_dk > H_j[_J_dk]
    bwd_waterfall_uk = H_j[_J_uk] < _z_inv_uk
    bwd_waterfall_dk = h_Ik[_I_Np1k] + _z_inv_Ik[_I_Np1k] < _z_inv_j[_J_dk]
    _Fr_uk[fwd_waterfall_uk] = 1.
    _Fr_uk[bwd_waterfall_uk] = -1.
    _Fr_dk[fwd_waterfall_dk] = 1.
    _Fr_dk[bwd_waterfall_dk] = -1.
    # TODO: Not sure if this is needed
    _Fr_Ik[_I_1k[fwd_waterfall_uk]] = 1.
    _Fr_Ik[_I_1k[bwd_waterfall_uk]] = -1.
    _Fr_Ik[_I_Np1k[fwd_waterfall_dk]] = 1.
    _Fr_Ik[_I_Np1k[bwd_waterfall_dk]] = -1.
    # TODO: May need to set froude number of most downstream junction to critical when uk/dk is critical
    # TODO: May need to set froude number to critical when boundary condition is active
    fwd_waterfall_bc_dk = (_z_inv_dk + h_Ik[_I_Np1k] > H_bc[_J_dk]) & (bc[_J_dk])
    bwd_waterfall_bc_dk = (_z_inv_dk + h_Ik[_I_Np1k] <= H_bc[_J_dk]) & (bc[_J_dk])
    fwd_waterfall_bc_uk = (_z_inv_dk + h_Ik[_I_1k] < H_bc[_J_uk]) & (bc[_J_uk])
    bwd_waterfall_bc_uk = (_z_inv_uk + h_Ik[_I_1k] >= H_bc[_J_uk]) & (bc[_J_uk])
    _Fr_dk[fwd_waterfall_bc_dk] = 1.
    _Fr_dk[bwd_waterfall_bc_dk] = -1.
    _Fr_uk[fwd_waterfall_bc_uk] = 1.
    _Fr_uk[bwd_waterfall_bc_uk] = -1.
    # TODO: Not sure if this is needed
    _Fr_Ik[_I_1k[fwd_waterfall_bc_uk]] = 1.
    _Fr_Ik[_I_1k[bwd_waterfall_bc_uk]] = -1.
    _Fr_Ik[_I_Np1k[fwd_waterfall_bc_dk]] = 1.
    _Fr_Ik[_I_Np1k[bwd_waterfall_bc_dk]] = -1.

@njit(cache=True)
def compute_inertial_damping(params_dyn):
    params_dyn = params_dyn[0]
    #_Fr_ik = params_dyn.Fr_ik
    #_Fr_uk = params_dyn.Fr_uk
    #_Fr_dk = params_dyn.Fr_dk
    _sigma_ik = params_dyn.sigma_ik
    _sigma_uk = params_dyn.sigma_uk
    _sigma_dk = params_dyn.sigma_dk
    #_Fr_t = 0.8
    #_sigma_ik[:] = np.maximum(1 - _Fr_ik**4, 0.)
    #_sigma_uk[:] = np.maximum(1 - _Fr_uk**4, 0.)
    #_sigma_dk[:] = np.maximum(1 - _Fr_dk**4, 0.)
    _sigma_ik[:] = 1.
    _sigma_uk[:] = 1.
    _sigma_dk[:] = 1.

@njit(cache=True)
def froude_weight(Fr):
    if Fr >= 1:
        return 1.
    elif Fr <= -1:
        return 0.
    else:
        return 0.5 * (1 + Fr)

@njit(cache=True)
def interpolate_depths_at_links(states, params_stat, params_dyn, indexers):
    states = states[0]
    params_stat = params_stat[0]
    params_dyn = params_dyn[0]
    indexers = indexers[0]
    _h_Ik = states.h_Ik
    _z_inv_Ik = params_stat.z_inv_Ik
    _h_ik = params_dyn.h_ik
    _Fr_ik = params_dyn.Fr_ik
    _Ik = indexers.Ik
    _Ip1k = indexers.Ip1k
    # TODO: Need to also interpolate depths at uk, dk
    n = len(_h_ik)
    for i in range(n):
        I = _Ik[i]
        Ip1 = _Ip1k[i]
        h_I = _h_Ik[I]
        h_Ip1 = _h_Ik[Ip1]
        z_I = _z_inv_Ik[I]
        z_Ip1 = _z_inv_Ik[Ip1]
        Fr_i = _Fr_ik[i]
        a = froude_weight(Fr_i)
        # TODO: Not sure if this hydrostatic reconstruction is correct
        eta_i = a * (h_I + z_I) + (1 - a) * (h_Ip1 + z_Ip1)
        z_i = a * z_I + (1 - a) * z_Ip1
        _h_ik[i] = max(eta_i - z_i, 1e-5)

@njit(cache=True)
def interpolate_depths_at_superlink_ends(states, params_stat, params_dyn, indexers):
    states = states[0]
    params_stat = params_stat[0]
    params_dyn = params_dyn[0]
    indexers = indexers[0]
    _H_j = states.H_j
    _h_Ik = states.h_Ik
    _z_inv_Ik = params_stat.z_inv_Ik
    _z_inv_uk = params_stat.z_inv_uk
    _z_inv_dk = params_stat.z_inv_dk
    _h_uik = params_dyn.h_uik
    _h_dik = params_dyn.h_dik
    _Fr_uk = params_dyn.Fr_uk
    _Fr_dk = params_dyn.Fr_dk
    _J_uk = indexers.J_uk
    _J_dk = indexers.J_dk
    _I_1k = indexers.I_1k
    _I_Np1k = indexers.I_Np1k
    # TODO: Need to also interpolate depths at uk, dk
    _H_uk = _H_j[_J_uk]
    _H_dk = _H_j[_J_dk]
    n = len(_h_uik)
    for k in range(n):
        I_1 = _I_1k[k]
        H_u = _H_uk[k]
        z_uu = _z_inv_uk[k]
        h_du = _h_Ik[I_1]
        z_du = _z_inv_Ik[I_1]
        Fr_u = _Fr_uk[k]
        a = froude_weight(Fr_u)
        # TODO: Not sure if this hydrostatic reconstruction is correct
        eta_u = a * (H_u) + (1 - a) * (h_du + z_du)
        z_u = a * z_uu + (1 - a) * z_du
        _h_uik[k] = max(eta_u - z_u, 1e-5)
    for k in range(n):
        I_Np1 = _I_Np1k[k]
        H_d = _H_dk[k]
        z_dd = _z_inv_dk[k]
        h_ud = _h_Ik[I_Np1]
        z_ud = _z_inv_Ik[I_Np1]
        Fr_d = _Fr_dk[k]
        a = froude_weight(Fr_d)
        # TODO: Not sure if this hydrostatic reconstruction is correct
        eta_d = a * (h_ud + z_ud) + (1 - a) * (H_d)
        z_d = a * z_ud + (1 - a) * z_dd
        _h_dik[k] = max(eta_d - z_d, 1e-5)

@njit(cache=True)
def interpolate_velocities_at_junctions(states, params_stat, params_dyn, indexers,
                                        _is_start, _is_end):
    states = states[0]
    params_stat = params_stat[0]
    params_dyn = params_dyn[0]
    indexers = indexers[0]
    h_Ik = states.h_Ik
    u_ik = params_dyn.u_ik
    u_uk = params_dyn.u_uk
    u_dk = params_dyn.u_dk
    u_Ik = params_dyn.u_Ik
    _Fr_Ik = params_dyn.Fr_Ik
    _kI = indexers.kI
    _forward_I_i = indexers.forward_I_i
    _backward_I_i = indexers.backward_I_i
    N = len(u_Ik)
    for I in range(N):
        k = _kI[I]
        Fr_I = _Fr_Ik[I]
        h_I = h_Ik[I]
        a = froude_weight(Fr_I)
        if h_I <= 1e-5:
            u_Ik[I] = 0.
        elif _is_start[I]:
            i = _forward_I_i[I]
            u_Ik[I] = a * u_uk[k] + (1 - a) * u_ik[i]
        elif _is_end[I]:
            im1 = _backward_I_i[I]
            u_Ik[I] = a * u_ik[im1] + (1 - a) * u_dk[k]
        else:
            i = _forward_I_i[I]
            im1 = i - 1
            u_Ik[I] = a * u_ik[im1] + (1 - a) * u_ik[i]
    return 1