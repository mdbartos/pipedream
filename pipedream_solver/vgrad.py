import numpy as np
from numba import njit
from numba.types import float64, int64, uint32, uint16, uint8, boolean, UniTuple, Tuple, List, DictType, void
from pipedream_solver._nsuperlink import numba_add_at

@njit(cache=True)
def compute_errors(errors, states, states_prev, inputs, params_stat, params_dyn, coeffs, indexers, _dt, _bc,
                   _is_start, _is_end, _link_start, _link_end):
    errors = errors[0]
    states = states[0]
    states_prev = states_prev[0]
    inputs = inputs[0]
    params_stat = params_stat[0]
    params_dyn = params_dyn[0]
    coeffs = coeffs[0]
    indexers = indexers[0]
    #_dt = model._dt
    #bc = model.bc
    _Q_in = inputs.Q_in
    _H_j_next = states.H_j
    _H_j_prev = states_prev.H_j
    _Q_ik = states.Q_ik
    _h_Ik = states.h_Ik
    _Q_uk = states.Q_uk
    _Q_dk = states.Q_dk
    _Q_o = states.Q_o
    _Q_w = states.Q_w
    _Q_p = states.Q_p
    _A_sj = params_dyn.A_sj
    _B_uk = params_dyn.B_uk
    _B_dk = params_dyn.B_dk
    _E_Ik = coeffs.E_Ik
    _D_Ik = coeffs.D_Ik
    _a_ik = coeffs.a_ik
    _b_ik = coeffs.b_ik
    _c_ik = coeffs.c_ik
    _P_ik = coeffs.P_ik
    _b_uk = coeffs.b_uk
    _c_uk = coeffs.c_uk
    _a_dk = coeffs.a_dk
    _b_dk = coeffs.b_dk
    _A_uik = params_dyn.A_uik
    _A_dik = params_dyn.A_dik
    _A_uuk = params_dyn.A_uuk
    _A_udk = params_dyn.A_udk
    _A_duk = params_dyn.A_duk
    _A_ddk = params_dyn.A_ddk
    _dx_uk = params_stat.dx_uk
    _dx_dk = params_stat.dx_dk
    _P_uk = coeffs.P_uk
    _P_dk = coeffs.P_dk
    _theta_uk = params_dyn.theta_uk
    _theta_dk = params_dyn.theta_dk
    _alpha_o = coeffs.alpha_o
    _beta_o = coeffs.beta_o
    _chi_o = coeffs.chi_o
    _alpha_w = coeffs.alpha_w
    _beta_w = coeffs.beta_w
    _chi_w = coeffs.chi_w
    _alpha_p = coeffs.alpha_p
    _beta_p = coeffs.beta_p
    _chi_p = coeffs.chi_p
    _J_uk = indexers.J_uk
    _J_dk = indexers.J_dk
    _J_uo = indexers.J_uo
    _J_do = indexers.J_do
    _J_uw = indexers.J_uw
    _J_dw = indexers.J_dw
    _J_up = indexers.J_up
    _J_dp = indexers.J_dp
    #_is_start = indexers.is_start
    #_is_end = indexers.is_end
    #_link_start = indexers.link_start
    #_link_end = indexers.link_end
    _forward_I_i = indexers.forward_I_i
    _backward_I_i = indexers.backward_I_i
    _ki = indexers.ki
    _kI = indexers.kI
    _i_1k = indexers.i_1k
    _I_1k = indexers.I_1k
    _i_nk = indexers.i_nk
    _I_Np1k = indexers.I_Np1k
    _Im1k = indexers.Ik
    _Ip1k = indexers.Ip1k
    # Derived variables
    _h_Im1k = _h_Ik[_Im1k]
    _h_Ip1k = _h_Ik[_Ip1k]
    # Output variables
    cont_err_j = errors.cont_err_j
    cont_err_Ik = errors.cont_err_Ik
    mom_err_ik = errors.mom_err_ik
    mom_err_uk = errors.mom_err_uk
    mom_err_dk = errors.mom_err_dk
    mom_err_o = errors.mom_err_o
    mom_err_w = errors.mom_err_w
    mom_err_p = errors.mom_err_p
    # Compute errors
    cont_err_j[:] = numba_continuity_error_j(_H_j_next, _H_j_prev, _A_sj, 
                                             _Q_in, _Q_uk, _Q_dk, _Q_o, _Q_w, _Q_p,
                                             _J_uk, _J_dk, _J_uo, _J_do, _J_uw, _J_dw, _J_up, _J_dp, 
                                             _B_uk, _B_dk, _dx_uk, _dx_dk, _theta_uk, _theta_dk,
                                             _bc, _dt)
    cont_err_Ik[:] = numba_continuity_error_Ik(_h_Ik, _Q_ik, _Q_uk, _Q_dk, _E_Ik, _D_Ik, 
                                               _is_start, _is_end, _forward_I_i, _backward_I_i, _kI)
    mom_err_ik[:] = numba_momentum_error_ik(_Q_ik, _h_Im1k, _h_Ip1k, _Q_uk, _Q_dk, _A_uik, _A_dik,
                                            _a_ik, _b_ik, _c_ik, _P_ik, _ki, _link_start, _link_end)
    mom_err_uk[:] = numba_momentum_error_uk(_Q_uk, _Q_ik, _H_j_next, _h_Ik, _b_uk, _c_uk, _P_uk, 
                                            _A_uuk, _A_duk, _theta_uk, _i_1k, _I_1k, _J_uk)
    mom_err_dk[:] = numba_momentum_error_dk(_Q_dk, _Q_ik, _H_j_next, _h_Ik, _b_dk, _a_dk, _P_dk, 
                                            _A_udk, _A_ddk, _theta_dk, _i_nk, _I_Np1k, _J_dk)
    mom_err_o[:] = numba_momentum_error_o(_Q_o, _H_j_next, _alpha_o, _beta_o, _chi_o, _J_uo, _J_do)
    mom_err_w[:] = numba_momentum_error_w(_Q_w, _H_j_next, _alpha_w, _beta_w, _chi_w, _J_uw, _J_dw)
    mom_err_p[:] = numba_momentum_error_p(_Q_p, _H_j_next, _alpha_p, _beta_p, _chi_p, _J_up, _J_dp)


@njit(float64[:](float64[:], float64[:], float64[:], 
                 float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], 
                 int64[:], int64[:], int64[:], int64[:], int64[:], int64[:], int64[:], int64[:],
                 float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], 
                 boolean[:], float64),
      cache=True)
def numba_continuity_error_j(_H_j_next, _H_j_prev, _A_sj, 
                             _Q_in, _Q_uk, _Q_dk, _Q_o, _Q_w, _Q_p,
                             _J_uk, _J_dk, _J_uo, _J_do, _J_uw, _J_dw, _J_up, _J_dp, 
                             _B_uk, _B_dk, _dx_uk, _dx_dk, _theta_uk, _theta_dk,
                             _bc, _dt):
    """
    err = [A_sj (dH_j / dt) + Q_dk - Q_uk] - [Q_in] 
    """
    error = np.zeros(_H_j_next.size, dtype=np.float64)
    Q_in = _Q_in
    error += _A_sj / _dt
    numba_add_at(error, _J_uk, _B_uk * _dx_uk * _theta_uk / 2 / _dt)
    numba_add_at(error, _J_dk, _B_dk * _dx_dk * _theta_dk / 2 / _dt)
    error *= (_H_j_next - _H_j_prev)
    numba_add_at(error, _J_uk, _Q_uk)
    numba_add_at(error, _J_dk, -_Q_dk)
    numba_add_at(error, _J_uo, _Q_o)
    numba_add_at(error, _J_do, -_Q_o)
    numba_add_at(error, _J_uw, _Q_w)
    numba_add_at(error, _J_dw, -_Q_w)
    numba_add_at(error, _J_up, _Q_p)
    numba_add_at(error, _J_dp, -_Q_p)
    error -= Q_in
    error[_bc] = 0.
    return error

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], 
                 float64[:], float64[:], float64[:], int64[:], int64[:], int64[:]),
      cache=True)
def numba_momentum_error_uk(_Q_uk, _Q_ik, _H_j, _h_Ik, _b_uk, _c_uk, _P_uk, 
                            _A_uuk, _A_duk, _theta_uk, _i_1k, _I_1k, _J_uk):
    """
    err = [b_uk Q_uk + c_uk Q_1k] - [P_uk + g A_uuk theta_uk H_juk - A_duk h_uk] 
    """
    g = 9.81
    error = np.zeros(_Q_uk.size, dtype=np.float64)
    Q_1k_next = _Q_ik[_i_1k]
    Q_uk_next = _Q_uk
    h_uk_next = _h_Ik[_I_1k]
    H_juk_next = _H_j[_J_uk]
    b_uk = _b_uk
    c_uk = _c_uk
    P_uk = _P_uk
    A_uuk = _A_uuk
    A_duk = _A_duk
    theta_uk = _theta_uk
    LHS = b_uk * Q_uk_next + c_uk * Q_1k_next
    RHS = P_uk + g * (A_uuk * theta_uk * H_juk_next - A_duk * h_uk_next)
    error = LHS - RHS
    return error

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], 
                 float64[:], float64[:], float64[:], int64[:], int64[:], int64[:]),
      cache=True)
def numba_momentum_error_dk(_Q_dk, _Q_ik, _H_j, _h_Ik, _b_dk, _a_dk, _P_dk, 
                            _A_udk, _A_ddk, _theta_dk, _i_nk, _I_Np1k, _J_dk):
    """
    err = [b_dk Q_dk + a_dk Q_nk] - [P_dk + g A_udk h_dk - A_ddk theta_dk H_jdk] 
    """
    g = 9.81
    error = np.zeros(_Q_dk.size, dtype=np.float64)
    Q_dk_next = _Q_dk
    Q_nk_next = _Q_ik[_i_nk]
    h_dk_next = _h_Ik[_I_Np1k]
    H_jdk_next = _H_j[_J_dk]
    b_dk = _b_dk
    a_dk = _a_dk
    A_udk = _A_udk
    A_ddk = _A_ddk
    P_dk = _P_dk
    theta_dk = _theta_dk
    # Friction and local losses
    LHS = b_dk * Q_dk_next + a_dk * Q_nk_next
    RHS = P_dk + g * (A_udk * h_dk_next - A_ddk * theta_dk * H_jdk_next)
    error = LHS - RHS
    return error

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
                 boolean[:], boolean[:], int64[:], int64[:], int64[:]),
      cache=True)
def numba_continuity_error_Ik(_h_Ik_next, _Q_ik, _Q_uk, _Q_dk, _E_Ik, _D_Ik, 
                              _is_start, _is_end, _forward_I_i, _backward_I_i, _kI):
    """
    err = [E_Ik h_Ik - Q_im1k + Q_ik] - [D_Ik] 
    """
    N = _h_Ik_next.size
    error = np.zeros(N, dtype=np.float64)
    for I in range(N):
        k = _kI[I]
        error[I] += _E_Ik[I] * _h_Ik_next[I]
        error[I] -= _D_Ik[I]
        if _is_start[I]:
            i = _forward_I_i[I]
            _Q_in = _Q_uk[k]
            _Q_out = _Q_ik[i]
        elif _is_end[I]:
            im1 = _backward_I_i[I]
            _Q_in = _Q_ik[im1]
            _Q_out = _Q_dk[k]
        else:
            i = _forward_I_i[I]
            im1 = i - 1
            _Q_in = _Q_ik[im1]
            _Q_out = _Q_ik[i]
        error[I] -= _Q_in
        error[I] += _Q_out
    return error

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
                 float64[:], float64[:], float64[:], float64[:], int64[:], boolean[:], boolean[:]),
      cache=True)
def numba_momentum_error_ik(_Q_ik, _h_Im1k_next, _h_Ip1k_next, _Q_uk, _Q_dk, _A_uik, _A_dik, 
                            _a_ik, _b_ik, _c_ik, _P_ik, _ki, _link_start, _link_end):
    """
    err = [a_ik Q_im1k + b_ik Q_ik + c_ik Q_ip1k] - [P_ik + g A_uik h_Ik - g A_dik h_Ip1k]
    """
    g = 9.81
    n = _Q_ik.size
    error = np.zeros(n, dtype=np.float64)
    for i in range(n):
        ip1 = i + 1
        im1 = i - 1
        link_is_start = _link_start[i]
        link_is_end = _link_end[i]
        single_link = link_is_start and link_is_end
        k = _ki[i]
        error[i] += _b_ik[i] * _Q_ik[i]
        error[i] -= _P_ik[i]
        error[i] -= g * (_A_uik[i] * _h_Im1k_next[i] - _A_dik[i] * _h_Ip1k_next[i])
        if single_link:
            error[i] += _a_ik[i] * _Q_uk[k]
            error[i] += _c_ik[i] * _Q_dk[k]
        else:
            if link_is_start:
                error[i] += _a_ik[i] * _Q_uk[k]
                error[i] += _c_ik[i] * _Q_ik[ip1]
            elif link_is_end:
                error[i] += _a_ik[i] * _Q_ik[im1]
                error[i] += _c_ik[i] * _Q_dk[k]
            else:
                error[i] += _a_ik[i] * _Q_ik[im1]
                error[i] += _c_ik[i] * _Q_ik[ip1]
    return error

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], int64[:], int64[:]),
      cache=True)
def numba_momentum_error_o(_Q_o, _H_j, _alpha_o, _beta_o, _chi_o, _J_uo, _J_do):
    H_juo = _H_j[_J_uo]
    H_jdo = _H_j[_J_do]
    error = _Q_o - _alpha_o * H_juo - _beta_o * H_jdo - _chi_o
    return error

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], int64[:], int64[:]),
      cache=True)
def numba_momentum_error_w(_Q_w, _H_j, _alpha_w, _beta_w, _chi_w, _J_uw, _J_dw):
    H_juw = _H_j[_J_uw]
    H_jdw = _H_j[_J_dw]
    error = _Q_w - _alpha_w * H_juw - _beta_w * H_jdw - _chi_w
    return error

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], int64[:], int64[:]),
      cache=True)
def numba_momentum_error_p(_Q_p, _H_j, _alpha_p, _beta_p, _chi_p, _J_up, _J_dp):
    H_jup = _H_j[_J_up]
    H_jdp = _H_j[_J_dp]
    error = _Q_p - _alpha_p * H_jup - _beta_p * H_jdp - _chi_p
    return error

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
                 float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], 
                 float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
                 int64[:], int64[:], int64[:], int64[:], int64[:], int64[:], int64[:], int64[:],
                 boolean[:], float64),
      cache=True)
def numba_grad_j(err_j, err_uk, err_dk, err_o, err_w, err_p, 
                 _A_sj, _B_uk, _B_dk, _dx_uk, _dx_dk, _A_uuk, _A_ddk, _theta_uk, _theta_dk,
                 _alpha_o, _beta_o, _alpha_w, _beta_w, _alpha_p, _beta_p,
                 _J_uk, _J_dk, _J_uo, _J_do, _J_uw, _J_dw, _J_up, _J_dp,
                 _bc, _dt):
    g = 9.81
    _grad_j = np.zeros(err_j.size, dtype=np.float64)
    _grad_j[:] = err_j * _A_sj / _dt
    numba_add_at(_grad_j, _J_uk, err_j[_J_uk] * ((_theta_uk * _B_uk * _dx_uk / 2) / _dt) + (err_uk * (-g * _A_uuk * _theta_uk)))
    numba_add_at(_grad_j, _J_dk, err_j[_J_dk] * ((_theta_dk * _B_dk * _dx_dk / 2) / _dt) + (err_dk * (g * _A_ddk * _theta_dk)))
    numba_add_at(_grad_j, _J_uo, err_o * (-_alpha_o))
    numba_add_at(_grad_j, _J_do, err_o * (-_beta_o))
    numba_add_at(_grad_j, _J_uw, err_w * (-_alpha_w))
    numba_add_at(_grad_j, _J_dw, err_w * (-_beta_w))
    numba_add_at(_grad_j, _J_up, err_p * (-_alpha_p))
    numba_add_at(_grad_j, _J_dp, err_p * (-_beta_p))
    _grad_j[_bc] = err_j[_bc]
    return _grad_j

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
                 int64[:], boolean[:], boolean[:]),
      cache=True)
def numba_grad_uk(err_Ik, err_ik, err_uk, err_j, _a_ik, _b_uk, _J_uk, _is_start, _link_start):
    g = 9.81
    _grad_uk = np.zeros(err_uk.size, dtype=np.float64)
    _grad_uk[:] = (1 * err_j)[_J_uk] + (-1 * err_Ik)[_is_start] + (err_uk * _b_uk) + (err_ik * _a_ik)[_link_start]
    return _grad_uk

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
                 int64[:], boolean[:], boolean[:]),
      cache=True)
def numba_grad_dk(err_Ik, err_ik, err_dk, err_j, _c_ik, _b_dk, _J_dk, _is_end, _link_end):
    g = 9.81
    _grad_dk = np.zeros(err_dk.size, dtype=np.float64)
    _grad_dk[:] = (1 * err_Ik)[_is_end] + (-1 * err_j)[_J_dk] + (err_dk * _b_dk) + (err_ik * _c_ik)[_link_end]
    return _grad_dk

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
                 int64[:], int64[:], boolean[:], boolean[:], int64[:]),
      cache=True)
def numba_grad_Ik(err_Ik, err_ik, err_uk, err_dk, _E_Ik, _A_uik, _A_dik, _A_duk, _A_udk, 
                  _forward_I_i, _backward_I_i, _is_start, _is_end, _kI):
    g = 9.81
    N = err_Ik.size
    _grad_Ik = np.zeros(N, dtype=np.float64)
    for I in range(N):
        k = _kI[I]
        if _is_start[I]:
            i = _forward_I_i[I]
            _grad_Ik[I] = (err_uk[k] * g * _A_duk[k]) + (err_Ik[I] * _E_Ik[I]) + (err_ik[i] * -g * _A_uik[i])
        elif _is_end[I]:
            im1 = _backward_I_i[I]
            _grad_Ik[I] = (err_ik[im1] * g * _A_dik[im1]) + (err_Ik[I] * _E_Ik[I]) + (err_dk[k] * -g * _A_udk[k])
        else:
            i = _forward_I_i[I]
            im1 = i - 1
            _grad_Ik[I] = (err_ik[im1] * g * _A_dik[im1]) + (err_Ik[I] * _E_Ik[I]) + (err_ik[i] * -g * _A_uik[i])
    return _grad_Ik

@njit(float64[:](float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:],
                 boolean[:], boolean[:], int64[:], int64[:], int64[:]),
      cache=True)
def numba_grad_ik(err_Ik, err_ik, err_uk, err_dk, _a_ik, _b_ik, _c_ik, _c_uk, _a_dk, 
                  _link_start, _link_end, _ki, _Im1k, _Ip1k):
    # TODO: Check edge case of single link
    g = 9.81
    n = err_ik.size
    _grad_ik = np.zeros(n, dtype=np.float64)
    err_Im1k = err_Ik[_Im1k]
    err_Ip1k = err_Ik[_Ip1k]
    for i in range(n):
        ip1 = i + 1
        im1 = i - 1
        link_is_start = _link_start[i]
        link_is_end = _link_end[i]
        single_link = link_is_start and link_is_end
        k = _ki[i]
        _grad_ik[i] += (1 * err_Im1k[i]) + (-1 * err_Ip1k[i])
        _grad_ik[i] += err_ik[i] * _b_ik[i]
        if single_link:
            _grad_ik[i] += err_uk[k] * _c_uk[k]
            _grad_ik[i] += err_dk[k] * _a_dk[k]
        else:
            if link_is_start:
                _grad_ik[i] += err_uk[k] * _c_uk[k]
                _grad_ik[i] += err_ik[ip1] * _a_ik[ip1]
            elif link_is_end:
                _grad_ik[i] += err_dk[k] * _a_dk[k]
                _grad_ik[i] += err_ik[im1] * _c_ik[im1]
            else:
                _grad_ik[i] += err_ik[im1] * _c_ik[im1]
                _grad_ik[i] += err_ik[ip1] * _a_ik[ip1]
    return _grad_ik

@njit(float64[:](float64[:], float64[:], int64[:], int64[:]),
      cache=True)
def numba_grad_o(err_j, err_o, _J_uo, _J_do):
    _grad_o = np.zeros(err_o.size, dtype=np.float64)
    # TODO: Check signs on these...
    _grad_o[:] = (1 * err_j)[_J_uo] + (-1 * err_j)[_J_do] + (1 * err_o)
    return _grad_o

@njit(float64[:](float64[:], float64[:], int64[:], int64[:]),
      cache=True)
def numba_grad_w(err_j, err_w, _J_uw, _J_dw):
    _grad_w = np.zeros(err_w.size, dtype=np.float64)
    # TODO: Check signs on these...
    _grad_w[:] = (1 * err_j)[_J_uw] + (-1 * err_j)[_J_dw] + (1 * err_w)
    return _grad_w

@njit(float64[:](float64[:], float64[:], int64[:], int64[:]),
      cache=True)
def numba_grad_p(err_j, err_p, _J_up, _J_dp):
    _grad_p = np.zeros(err_p.size, dtype=np.float64)
    # TODO: Check signs on these...
    _grad_p[:] = (1 * err_j)[_J_up] + (-1 * err_j)[_J_dp] + (1 * err_p)
    return _grad_p

@njit(cache=True)
def compute_gradients(grad, errs, params_stat, params_dyn, coeffs, indexers,
                      _is_start, _is_end, _link_start, _link_end, _dt, _bc):
    #_dt = model._dt
    #_bc = model.bc
    # Import instance variables
    errs = errs[0]
    params_stat = params_stat[0]
    params_dyn = params_dyn[0]
    coeffs = coeffs[0]
    indexers = indexers[0]
    err_j = errs.cont_err_j
    err_uk = errs.mom_err_uk
    err_dk = errs.mom_err_dk
    err_Ik = errs.cont_err_Ik
    err_ik = errs.mom_err_ik
    err_o = errs.mom_err_o
    err_w = errs.mom_err_w
    err_p = errs.mom_err_p
    _dx_uk = params_stat.dx_uk
    _dx_dk = params_stat.dx_dk
    _A_sj = params_dyn.A_sj
    _B_uk = params_dyn.B_uk
    _B_dk = params_dyn.B_dk
    _E_Ik = coeffs.E_Ik
    _a_ik = coeffs.a_ik
    _b_ik = coeffs.b_ik
    _c_ik = coeffs.c_ik
    _b_uk = coeffs.b_uk
    _c_uk = coeffs.c_uk
    _a_dk = coeffs.a_dk
    _b_dk = coeffs.b_dk
    _A_uik = params_dyn.A_uik
    _A_dik = params_dyn.A_dik
    _A_uuk = params_dyn.A_uuk
    _A_udk = params_dyn.A_udk
    _A_duk = params_dyn.A_duk
    _A_ddk = params_dyn.A_ddk
    _theta_uk = params_dyn.theta_uk
    _theta_dk = params_dyn.theta_dk
    _alpha_o = coeffs.alpha_o
    _beta_o = coeffs.beta_o
    _alpha_w = coeffs.alpha_w
    _beta_w = coeffs.beta_w
    _alpha_p = coeffs.alpha_p
    _beta_p = coeffs.beta_p
    _J_uk = indexers.J_uk
    _J_dk = indexers.J_dk
    _J_uo = indexers.J_uo
    _J_do = indexers.J_do
    _J_uw = indexers.J_uw
    _J_dw = indexers.J_dw
    _J_up = indexers.J_up
    _J_dp = indexers.J_dp
    #_is_start = model._is_start
    #_is_end = model._is_end
    #_link_start = model._link_start
    #_link_end = model._link_end
    _forward_I_i = indexers.forward_I_i
    _backward_I_i = indexers.backward_I_i
    _ki = indexers.ki
    _kI = indexers.kI
    _Im1k = indexers.Ik
    _Ip1k = indexers.Ip1k
    # Output variables
    grad_j = grad.H_j
    grad_uk = grad.Q_uk
    grad_dk = grad.Q_dk
    grad_Ik = grad.h_Ik
    grad_ik = grad.Q_ik
    grad_o = grad.Q_o
    grad_w = grad.Q_w
    grad_p = grad.Q_p
    # Compute gradients
    grad_j[:] = numba_grad_j(err_j, err_uk, err_dk, err_o, err_w, err_p, 
                               _A_sj, _B_uk, _B_dk, _dx_uk, _dx_dk, _A_uuk, _A_ddk, _theta_uk, _theta_dk,
                               _alpha_o, _beta_o, _alpha_w, _beta_w, _alpha_p, _beta_p,
                               _J_uk, _J_dk, _J_uo, _J_do, _J_uw, _J_dw, _J_up, _J_dp,
                               _bc, _dt)
    grad_uk[:] = numba_grad_uk(err_Ik, err_ik, err_uk, err_j, _a_ik, _b_uk, _J_uk, _is_start, _link_start)
    grad_dk[:] = numba_grad_dk(err_Ik, err_ik, err_dk, err_j, _c_ik, _b_dk, _J_dk, _is_end, _link_end)
    grad_Ik[:] = numba_grad_Ik(err_Ik, err_ik, err_uk, err_dk, _E_Ik, _A_uik, _A_dik, _A_duk, _A_udk, 
                               _forward_I_i, _backward_I_i, _is_start, _is_end, _kI)
    grad_ik[:] = numba_grad_ik(err_Ik, err_ik, err_uk, err_dk, _a_ik, _b_ik, _c_ik, _c_uk, _a_dk, 
                            _link_start, _link_end, _ki, _Im1k, _Ip1k)
    grad_o[:] = numba_grad_o(err_j, err_o, _J_uo, _J_do)
    grad_w[:] = numba_grad_w(err_j, err_w, _J_uw, _J_dw)
    grad_p[:] = numba_grad_p(err_j, err_p, _J_up, _J_dp)
    return grad