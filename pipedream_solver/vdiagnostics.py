import sys
import copy
import logging
import numpy as np
#from pipedream_solver._vsuperlink import numba_compute_functional_storage_volumes, numba_compute_tabular_storage_volumes, numba_add_at
from pipedream_solver._vsuperlink import compute_step_ratio
from pipedream_solver.callbacks import BaseCallback
from pipedream_solver.vgrad import compute_errors, compute_gradients
from time import perf_counter

from numba import njit, prange
from numba.types import float64, int64, uint32, uint16, uint8, boolean, UniTuple, Tuple, List, DictType, void

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s]: %(message)s",
)
console = logging.StreamHandler()
console.setLevel(logging.WARNING)

class PerformanceTracker(BaseCallback):
    def __init__(self, model):
        self.step_start_time = 0.
        self.step_end_time = 0.

    @property
    def step_time_elapsed(self):
        result = self.step_end_time - self.step_start_time
        return result

    def __on_step_start__(self, *args, **kwargs):
        # TODO: Need a function to save and load volumes
        self.step_start_time = perf_counter()

    def __on_step_end__(self, *args, **kwargs):
        self.step_end_time = perf_counter()


class CFLTracker(BaseCallback):
    def __init__(self, model, safety_factor=1., dt_min=1., dt_max=1800):
        self.model = model
        self.safety_factor = safety_factor
        self.dt_min = dt_min
        self.dt_max = dt_max
    
    def cfl_timestep(self):
        model = self.model
        safety_factor = self.safety_factor
        dt_min = self.dt_min
        dt_max = self.dt_max
        # TODO: Clean this up
        _dx_ik = model.params_static[0]['dx_ik']
        _dx_uk = model.params_static[0]['dx_uk']
        _dx_dk = model.params_static[0]['dx_dk']
        _u_ik = model.params_dynamic[0]['u_ik']
        _u_uk = model.params_dynamic[0]['u_uk']
        _u_dk = model.params_dynamic[0]['u_dk']
        _B_ik = model.params_dynamic[0]['B_ik']
        _A_ik = model.params_dynamic[0]['A_ik']
        _B_uk = model.params_dynamic[0]['B_uk']
        _A_uk = model.params_dynamic[0]['A_uk']
        _B_dk = model.params_dynamic[0]['B_dk']
        _A_dk = model.params_dynamic[0]['A_dk']
        _c_ik = np.sqrt(9.81 * _A_ik) / np.sqrt(_B_ik)
        _c_uk = np.sqrt(9.81 * _A_uk) / np.sqrt(_B_uk)
        _c_dk = np.sqrt(9.81 * _A_dk) / np.sqrt(_B_dk)
        dt_ik = np.abs(safety_factor * _dx_ik / (_u_ik + _c_ik)).min()
        dt_uk = np.abs(safety_factor * _dx_uk /(_u_uk + _c_uk)).min()
        dt_dk = np.abs(safety_factor * _dx_dk / (_u_dk + _c_dk)).min()
        dt = min(dt_ik, dt_uk, dt_dk)
        dt = min(max(dt, dt_min), dt_max)
        return dt

class VolumeTracker(BaseCallback):
    def __init__(self, model):
        self.model = model
        self.volume_j = np.zeros(model.M)
        self.volume_Ik = np.zeros(model.NIk)
        self.volume_ik = np.zeros(model.Nik)
        self.volume_uk = np.zeros(model.NK)
        self.volume_dk = np.zeros(model.NK)
        self.volume_flux_j = np.zeros(model.M)
        self.volume_flux_Ik = np.zeros(model.NIk)
        self.cumulative_vol_flux_j = np.zeros(model.M)
        self.cumulative_vol_flux_Ik = np.zeros(model.NIk)
        self.set_init_volume()

    @property
    def init_volume(self):
        result = (self.init_volume_j.sum() + self.init_volume_Ik.sum() + self.init_volume_ik.sum() 
                  + self.init_volume_uk.sum() + self.init_volume_dk.sum())
        return result

    @property
    def total_volume(self):
        result = (self.volume_j.sum() + self.volume_Ik.sum() + self.volume_ik.sum() 
                  + self.volume_uk.sum() + self.volume_dk.sum())
        return result

    @property
    def total_volume_flux(self):
        result = (self.volume_flux_j.sum() + self.volume_flux_Ik.sum())
        return result

    @property
    def cumulative_volume_flux(self):
        result = (self.cumulative_vol_flux_j.sum() + self.cumulative_vol_flux_Ik.sum())
        return result

    # TODO: Does this include contribution of attached superlinks?
    def _volume_j(self, model):
        model._compute_storage_volumes()
        return model._V_sj.copy()

    def _volume_uk(self, model):
        V_uk = model._A_uk * model._dx_uk
        return V_uk

    def _volume_dk(self, model):
        V_dk = model._A_dk * model._dx_dk
        return V_dk

    def _volume_Ik(self, model):
        V_Ik = model._A_SIk * model.h_Ik
        return V_Ik

    def _volume_ik(self, model):
        V_ik = model._A_ik * model._dx_ik
        return V_ik

    def _volume_flux_j(self, Q_in, Q_bc, dt):
        V_in_exog_j = Q_in * dt
        V_bc_j = Q_bc * dt
        V_in_j = V_in_exog_j + V_bc_j
        return V_in_j

    def _volume_flux_Ik(self, Q_0Ik, dt):
        V_in_Ik = Q_0Ik * dt
        return V_in_Ik

    def set_init_volume(self):
        model = self.model
        self.init_volume_j = self._volume_j(model)
        self.init_volume_Ik = self._volume_Ik(model)
        self.init_volume_ik = self._volume_ik(model)
        self.init_volume_uk = self._volume_uk(model)
        self.init_volume_dk = self._volume_dk(model)
        self.cumulative_vol_flux_j[:] = 0.
        self.cumulative_vol_flux_Ik[:] = 0.

    def __on_step_start__(self, *args, **kwargs):
        # TODO: Need a function to save and load volumes
        self.total_volume_previous = self.total_volume

    def __on_step_end__(self, *args, **kwargs):
        model = self.model
        dt = model._dt
        Q_in = model.Q_in
        Q_0Ik = model.Q_0Ik
        Q_bc = model._Q_bc
        self.volume_j = self._volume_j(model)
        self.volume_Ik = self._volume_Ik(model)
        self.volume_ik = self._volume_ik(model)
        self.volume_uk = self._volume_uk(model)
        self.volume_dk = self._volume_dk(model)
        self.volume_flux_j = self._volume_flux_j(Q_in, Q_bc, dt)
        self.volume_flux_Ik = self._volume_flux_Ik(Q_0Ik, dt)
        self.cumulative_vol_flux_j += self.volume_flux_j
        self.cumulative_vol_flux_Ik += self.volume_flux_Ik


class ErrorTracker(BaseCallback):
    """
    Tracks the error between the left-hand and right-hand side of each equation
    """
    def __init__(self, model, rtol=1e-1, atol=1e-10):
        self.model = model
        self.error_struct = np.dtype([
                                      ('cont_err_j', np.float64, (model.M,)),
                                      ('mom_err_uk', np.float64, (model.NK,)),
                                      ('mom_err_dk', np.float64, (model.NK,)),
                                      ('cont_err_Ik', np.float64, (model.NIk,)), 
                                      ('mom_err_ik', np.float64, (model.Nik,)),
                                      ('mom_err_o', np.float64, (model.n_o,)),
                                      ('mom_err_w', np.float64, (model.n_w,)),
                                      ('mom_err_p', np.float64, (model.n_p,))
                                      ], align=False)
        self.errors = np.zeros(1, dtype=self.error_struct)
        self.active = True
        self.logger = logging.getLogger('error_tracker')
        self.logger.setLevel(logging.WARNING)
        self.logger.addHandler(console)
        self.logger.propagate = False

    def _numba_compute_error(self, *args, **kwargs):
        # Sign convention: coefficient on state variable associated with equation should be positive
        # TODO: This could cause problems, need to make sure this stays updated at each step
        if self.active:
            model = self.model
            errors = self.errors
            state = model.state
            state_prev = model.state_prev
            inputs = model.inputs
            params_stat = model.params_static
            params_dyn = model.params_dynamic
            coeffs = model.coefficients
            indexers = model.indexers
            # TODO: Remove
            _dt = model._dt
            _bc = inputs[0]['bc'].astype(np.bool_)
            _is_start = indexers[0]['is_start'].astype(np.bool_)
            _is_end = indexers[0]['is_end'].astype(np.bool_)
            _link_start = indexers[0]['link_start'].astype(np.bool_)
            _link_end = indexers[0]['link_end'].astype(np.bool_)
            # Compute errors
            compute_errors(errors, state, state_prev, inputs, params_stat, params_dyn,
                           coeffs, indexers, _dt, _bc, _is_start, _is_end, _link_start, _link_end)
        else:
            pass

    def __on_step_end__(self, *args, **kwargs):
        #self._compute_error(*args, **kwargs)
        #self._compute_magnitudes(*args, **kwargs)
        pass


class ConvergenceTracker(BaseCallback):
    def __init__(self, model, xtol=1e-6, max_learning_rate=0.5, min_learning_rate=0.01, 
                 beta=2., line_search_iterations=100):
        self.model = model
        self.x_old = self._compute_prior_guess()
        self.x_new = self._compute_next_guess()
        self.dx = self._compute_guess_difference(self.x_old, self.x_new)
        self.xtol = xtol
        self.max_learning_rate = max_learning_rate
        self.min_learning_rate = min_learning_rate
        self.learning_rate = max_learning_rate
        self.line_search_iterations = line_search_iterations
        self.beta = beta
        self.success = None
        self.convergence_queue = []
        self.learning_queue = []
        self.error_queue = []
        self.convergence_metric = np.inf
        # NOTE: These field labels are not accurate, but work better with dx
        self.grad_struct = np.dtype([
                                    ('H_j', np.float64, (model.M,)),
                                    ('Q_uk', np.float64, (model.NK,)),
                                    ('Q_dk', np.float64, (model.NK,)),
                                    ('h_Ik', np.float64, (model.NIk,)), 
                                    ('Q_ik', np.float64, (model.Nik,)),
                                    ('Q_o', np.float64, (model.n_o,)),
                                    ('Q_w', np.float64, (model.n_w,)),
                                    ('Q_p', np.float64, (model.n_p,))
                                    ], align=False)
        self.grad = np.zeros(1, dtype=self.grad_struct)
        # TODO: Temporary
        assert self.grad.dtype.fields == model.state.dtype.fields
        # Configure logging
        self.logger = logging.getLogger('convergence_tracker')
        self.logger.setLevel(logging.WARNING)
        self.logger.addHandler(console)
        self.logger.propagate = False

    def _compute_prior_guess(self):
        x_old = self.model.state.copy()
        return x_old
    
    def _compute_next_guess(self):
        x_new = self.model.state.copy()
        return x_new

    def _compute_guess_difference(self, x_old, x_new):
        dx = (x_new.view(np.float64) - x_old.view(np.float64)).view(x_new.dtype)
        return dx

    def _convergence_met(self, convergence_metric, xtol):
        condition = (convergence_metric <= xtol)
        return condition

    def _set_states(self, x_old, x_new, learning_rate):
        model = self.model
        updated_state = ((1 - learning_rate) * x_old.view(np.float64) 
                          + (learning_rate) * x_new.view(np.float64)).view(x_new.dtype)
        model.state[:] = updated_state[:]

    def _norm_2_squared(self, v):
        norm_2_squared = (v.view(np.float64)**2).sum()
        return norm_2_squared

    def _numba_compute_gradients(self, errs):
        model = self.model
        grad = self.grad
        inputs = model.inputs
        params_stat = model.params_static
        params_dyn = model.params_dynamic
        coeffs = model.coefficients
        indexers = model.indexers
        # TODO: Remove
        _dt = model._dt
        _bc = inputs[0]['bc'].astype(np.bool_)
        _is_start = indexers[0]['is_start'].astype(np.bool_)
        _is_end = indexers[0]['is_end'].astype(np.bool_)
        _link_start = indexers[0]['link_start'].astype(np.bool_)
        _link_end = indexers[0]['link_end'].astype(np.bool_)
        # Compute gradients
        compute_gradients(grad, errs, params_stat, params_dyn, coeffs, indexers,
                          _is_start, _is_end, _link_start, _link_end, _dt, _bc)
        return grad
    
    def _compute_step_ratio(self, dx):
        model = self.model
        state = model.state
        coefficients = model.coefficients
        matrices = model.matrices
        indexers = model.indexers
        # TODO: Remove
        _is_start = indexers[0]['is_start'].astype(np.bool_)
        _is_end = indexers[0]['is_end'].astype(np.bool_)
        # Compute step ratio
        step_ratio = compute_step_ratio(dx, state, coefficients, indexers, matrices, _is_start, _is_end)
        return step_ratio

    def _compute_newton_decrement(self, grads, dx):
        newton_decrement = -grads.view(np.float64) @ dx.view(np.float64)
        return newton_decrement

    def _compute_learning_rate(self, step_ratio):
        max_learning_rate = self.max_learning_rate
        min_learning_rate = self.min_learning_rate
        threshold = 1 / self.beta
        if step_ratio > threshold:
            learning_rate = min(threshold / step_ratio, 1.)
        else:
            learning_rate = 1.
        if learning_rate <= min_learning_rate:
            self.logger.info(f'Required step size for positivity {learning_rate} less than minimum learning rate {min_learning_rate} (t={self.model.t}, iter={self.model.iter_elapsed})')
        learning_rate = max(min(learning_rate, max_learning_rate), min_learning_rate)
        return learning_rate

    def __on_step_end__(self, H_bc=None, Q_in=None, Q_0Ik=None, u_o=None, u_w=None, u_p=None, dt=None,
                        first_time=False, implicit=True, banded=None, first_iter=True,
                        num_iter=1, rtol=None, atol=None, head_tol=0.0015):
        # Perform fixed-point iteration until convergence
        alpha = 1.
        line_search_iterations = self.line_search_iterations
        self.model.iter_elapsed = 1
        if (num_iter > 0):
            self.convergence_queue = []
            self.learning_queue = []
            self.error_queue = []
            self.decrement_queue = []
            self.success = False
            while True:
                # TODO: Rename this to step count
                self.model.iter_count -= 1
                # Get x_{k}
                self.x_old = self._compute_prior_guess()
                # Compute f(x_{k})
                self.model.error_tracker._numba_compute_error()
                err_old = self.model.error_tracker.errors
                # Compute ∇f(x_{k})
                self.grads = self._numba_compute_gradients(err_old)
                err_norm_old = self._norm_2_squared(err_old) / 2
                # Solve for model states x_{k+1} = x_{k} - ∇²f(x_{k}⁻¹ ∇f(x_{k})
                self.model._solve_step()
                # Get x_{k+1}
                self.x_new = self._compute_next_guess()
                # Get Δx
                self.dx = self._compute_guess_difference(self.x_old, self.x_new)
                # Compute newton decrement λ²(x_{k}) = ∇f(x_{k}) Δx
                newton_decrement = self._compute_newton_decrement(self.grads, self.dx)
                # Ensure step size doesn't violate CFL condition
                self.step_ratio = self._compute_step_ratio(self.dx)
                self.learning_rate = self._compute_learning_rate(self.step_ratio)
                adjusted_learning_rate = max(self.learning_rate, self.min_learning_rate)
                # Backtracking with line search
                for _ in range(line_search_iterations):
                    # Set model states x_{k+1} = x_{k} - α ∇²f(x_{k}⁻¹ ∇f(x_{k})
                    self._set_states(self.x_old, self.x_new, adjusted_learning_rate)
                    self.model._set_positive_depths()
                    # Recompute nonlinear coefficients
                    self.model._setup_step()
                    # Recompute error
                    self.model.error_tracker._numba_compute_error()
                    err_new = self.model.error_tracker.errors
                    err_norm_new = self._norm_2_squared(err_new) / 2
                    if err_norm_new <= err_norm_old - 1e-4 * adjusted_learning_rate * newton_decrement:
                        break
                    else:
                        adjusted_learning_rate *= 0.5
                        if adjusted_learning_rate < self.min_learning_rate:
                            self.logger.info(f'Minimum Newton step size exceeded (t={self.model.t}, iter={self.model.iter_elapsed})')
                            break
                self.convergence_metric = newton_decrement
                self.success = self._convergence_met(self.convergence_metric, self.xtol)
                self.convergence_queue.append(self.convergence_metric)
                self.learning_queue.append(adjusted_learning_rate)
                self.error_queue.append(err_norm_new)
                self.decrement_queue.append(newton_decrement)
                self.model.iter_elapsed += 1
                if self.success:
                    break
                else:
                    if self.model.iter_elapsed < num_iter:
                        self.model.t -= dt
                        continue
                    else:
                        self.logger.info(f'Failed to converge (t={self.model.t}, iter={self.model.iter_elapsed})')
                        break
        #self.model.iter_elapsed = iter_elapsed 
        # Enforce minimum depth
        self.model._set_positive_depths()