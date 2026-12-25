import copy
import numpy as np
import pandas as pd
import pipedream_solver
from pipedream_solver.superlink import SuperLink
from pipedream_solver.nsuperlink import nSuperLink
from pipedream_solver.simulation import Simulation
from pipedream_solver.infiltration import GreenAmpt
from pipedream_solver.ninfiltration import nGreenAmpt
from pipedream_solver.nquality import QualityBuilder

hillslope_superjunctions = pd.read_csv('data/hillslope/hillslope_superjunctions.csv')
hillslope_superlinks = pd.read_csv('data/hillslope/hillslope_superlinks.csv')
hillslope_soil_params = pd.read_csv('data/hillslope/hillslope_soil_params.csv')
hillslope_superlink_wq_params = pd.read_csv('data/hillslope/hillslope_superlink_wq_params.csv')
hillslope_superjunction_wq_params = pd.read_csv('data/hillslope/hillslope_superjunction_wq_params.csv')

internal_links = 24

hillslope_superlink_model = SuperLink(hillslope_superlinks,
                                      hillslope_superjunctions,
                                      internal_links=internal_links)

hillslope_nsuperlink_model = nSuperLink(hillslope_superlinks,
                                       hillslope_superjunctions,
                                       internal_links=internal_links)

hillslope_greenampt_model = GreenAmpt(hillslope_soil_params)
hillslope_ngreenampt_model = nGreenAmpt(hillslope_soil_params)

hillslope_water_quality_model = QualityBuilder(hillslope_nsuperlink_model,
                                               superjunction_params=hillslope_superjunction_wq_params,
                                               superlink_params=hillslope_superlink_wq_params)

initial_nsuperlink_states = copy.deepcopy(hillslope_nsuperlink_model.states)

def test_superlink_step():
    hillslope_superlink_model = SuperLink(hillslope_superlinks,
                                        hillslope_superjunctions,
                                        internal_links=4)
    dt = 10
    Q_in = 1e-2 * np.asarray([1., 0.])
    Q_0Ik = 1e-3 * np.ones(hillslope_superlink_model.NIk)
    hillslope_superlink_model.step(dt=dt, Q_in=Q_in, Q_0Ik=Q_0Ik)
    hillslope_superlink_model.reposition_junctions()

def test_nsuperlink_step():
    dt = 10
    Q_in = 1e-2 * np.asarray([1., 0.])
    Q_0Ik = 1e-3 * np.ones(hillslope_nsuperlink_model.NIk)
    hillslope_nsuperlink_model.step(dt=dt, Q_in=Q_in, Q_0Ik=Q_0Ik)
    hillslope_nsuperlink_model.reposition_junctions()

def test_superlink_spinup():
    hillslope_superlink_model = SuperLink(hillslope_superlinks,
                                        hillslope_superjunctions,
                                        internal_links=4)
    hillslope_superlink_model.spinup(n_steps=100)

def test_superlink_convergence():
    hillslope_superlink_model = SuperLink(hillslope_superlinks,
                                        hillslope_superjunctions,
                                        internal_links=4)
    dt = 10
    Q_in = 1e-2 * np.asarray([1., 0.])
    Q_0Ik = 1e-3 * np.ones(hillslope_superlink_model.NIk)
    hillslope_superlink_model.step(dt=dt, Q_in=Q_in, Q_0Ik=Q_0Ik, num_iter=8)

def test_superlink_banded_step():
    hillslope_superlink_model = SuperLink(hillslope_superlinks,
                                          hillslope_superjunctions,
                                          internal_links=4, auto_permute=True)
    dt = 10
    Q_in = 1e-2 * np.asarray([1., 0.])
    Q_0Ik = 1e-3 * np.ones(hillslope_superlink_model.NIk)
    hillslope_superlink_model.step(dt=dt, Q_in=Q_in, Q_0Ik=Q_0Ik)

def test_superlink_recurrence_method():
    hillslope_superlink_model = SuperLink(hillslope_superlinks,
                                          hillslope_superjunctions,
                                          internal_links=4, method='f')
    dt = 10
    Q_in = 1e-2 * np.asarray([1., 0.])
    Q_0Ik = 1e-3 * np.ones(hillslope_superlink_model.NIk)
    hillslope_superlink_model.step(dt=dt, Q_in=Q_in, Q_0Ik=Q_0Ik)
    hillslope_superlink_model = SuperLink(hillslope_superlinks,
                                          hillslope_superjunctions,
                                          internal_links=4, method='nnls')
    hillslope_superlink_model.step(dt=dt, Q_in=Q_in, Q_0Ik=Q_0Ik)
    hillslope_superlink_model = SuperLink(hillslope_superlinks,
                                          hillslope_superjunctions,
                                          internal_links=4, method='lsq')
    hillslope_superlink_model.step(dt=dt, Q_in=Q_in, Q_0Ik=Q_0Ik)

def test_simulation_manager():
    dt = 10
    hillslope_superlink_model = SuperLink(hillslope_superlinks,
                                          hillslope_superjunctions,
                                          internal_links=24)
    Q_in = pd.DataFrame.from_dict(
        {
            0 :  np.zeros(hillslope_superlink_model.M),
            3600: np.zeros(hillslope_superlink_model.M),
            3601: 1e-3 * np.ones(hillslope_superlink_model.M),
            18000 : 1e-3 * np.ones(hillslope_superlink_model.M),
            18001 : np.zeros(hillslope_superlink_model.M),
            28000 : np.zeros(hillslope_superlink_model.M)
        }, orient='index')

    Q_Ik = pd.DataFrame.from_dict(
        {
            0 :  np.zeros(hillslope_superlink_model.NIk),
            3600: np.zeros(hillslope_superlink_model.NIk),
            3601: 1e-3 * np.ones(hillslope_superlink_model.NIk),
            18000 : 1e-3 * np.ones(hillslope_superlink_model.NIk),
            18001 : np.zeros(hillslope_superlink_model.NIk),
            28000 : np.zeros(hillslope_superlink_model.NIk)
        }, orient='index'
    )
    # Create simulation context manager
    with Simulation(hillslope_superlink_model, Q_in=Q_in, Q_Ik=Q_Ik) as simulation:
        # While simulation time has not expired...
        while simulation.t <= simulation.t_end:
            # Step hillslope_superlink_model forward in time
            simulation.step(dt=dt)
            # Record internal depth and flow states
            simulation.record_state()
            # Print progress bar
            simulation.print_progress()

def test_adaptive_timestep():
    dt = 10
    hillslope_superlink_model = SuperLink(hillslope_superlinks,
                                          hillslope_superjunctions,
                                          internal_links=24)
    Q_in = pd.DataFrame.from_dict(
        {
            0 :  np.zeros(hillslope_superlink_model.M),
            3600: np.zeros(hillslope_superlink_model.M),
            3601: 1e-3 * np.ones(hillslope_superlink_model.M),
            18000 : 1e-3 * np.ones(hillslope_superlink_model.M),
            18001 : np.zeros(hillslope_superlink_model.M),
            28000 : np.zeros(hillslope_superlink_model.M)
        }, orient='index')

    Q_Ik = pd.DataFrame.from_dict(
        {
            0 :  np.zeros(hillslope_superlink_model.NIk),
            3600: np.zeros(hillslope_superlink_model.NIk),
            3601: 1e-3 * np.ones(hillslope_superlink_model.NIk),
            18000 : 1e-3 * np.ones(hillslope_superlink_model.NIk),
            18001 : np.zeros(hillslope_superlink_model.NIk),
            28000 : np.zeros(hillslope_superlink_model.NIk)
        }, orient='index'
    )
    # Create simulation context manager
    with Simulation(hillslope_superlink_model, Q_in=Q_in, Q_Ik=Q_Ik) as simulation:
        coeffs = simulation.h0321
        tol = 0.25
        # While simulation time has not expired...
        while simulation.t <= simulation.t_end:
            # Step hillslope_superlink_model forward in time
            simulation.step(dt=dt, subdivisions=2,
                            retries=10)
            # Record internal depth and flow states
            simulation.record_state()
            # Adjust step size
            dt = simulation.filter_step_size(tol=tol, coeffs=coeffs)
            # Print progress bar
            simulation.print_progress()

def test_superlink_geometry():
    geoms = ['circular', 'rect_closed', 'rect_open', 'triangular', 'trapezoidal', 'wide']
    hillslope_superlinks['g1'] = 1
    hillslope_superlinks['g2'] = 1
    hillslope_superlinks['g3'] = 1
    for geom in geoms:
        hillslope_superlinks['shape'] = geom
        hillslope_superlink_model = SuperLink(hillslope_superlinks,
                                            hillslope_superjunctions,
                                            internal_links=4)
        dt = 10
        Q_in = 1e-2 * np.asarray([1., 0.])
        Q_0Ik = 1e-3 * np.ones(hillslope_superlink_model.NIk)
        hillslope_superlink_model.step(dt=dt, Q_in=Q_in, Q_0Ik=Q_0Ik)
    hillslope_superlinks['shape'] = 'rect_open'
    hillslope_superlinks['g1'] = 10
    hillslope_superlinks['g2'] = 5

def test_plot_profile():
    hillslope_superlink_model.plot_profile([0, 1], width=100)
    hillslope_nsuperlink_model.plot_profile([0, 1], width=100)

def test_plot_network_2d():
    hillslope_superlink_model.plot_network_2d(junction_kwargs={'s' : 4})
    hillslope_nsuperlink_model.plot_network_2d(junction_kwargs={'s' : 4})

def test_greenampt_step():
    dt = 120
    i = 50 / 1000 / 3600 * np.ones(hillslope_superlink_model.NIk)
    infiltration_model = hillslope_greenampt_model
    for _ in range(100):
        infiltration_model.step(dt=dt, i=i)

def test_ngreenampt_step():
    dt = 10
    i = 50 / 1000 / 3600 * np.ones(hillslope_superlink_model.NIk)
    hydraulic_model = hillslope_nsuperlink_model
    infiltration_model = hillslope_ngreenampt_model
    hydraulic_model.load_state(initial_nsuperlink_states)
    for _ in range(1000):
        infiltration_model.d = hydraulic_model.h_Ik
        infiltration_model.step(dt=dt, i=i)
        Q_0Ik = infiltration_model.Q
        hydraulic_model.step(dt=dt, Q_0Ik=Q_0Ik)

def test_water_quality_step():
    dt = 10
    Q_in = 1e-2 * np.asarray([1., 0.])
    Q_0Ik = 1e-3 * np.ones(hillslope_nsuperlink_model.NIk)
    c_0j = 10. * np.asarray([1., 0.])
    for _ in range(100):
        hillslope_nsuperlink_model.step(dt=dt, Q_in=Q_in, Q_0Ik=Q_0Ik)
        hillslope_water_quality_model.step(dt=dt, c_0j=c_0j)

def test_orifice():
    superjunctions = copy.deepcopy(hillslope_superjunctions)
    superlinks = hillslope_superlinks
    superjunctions.loc[2] = superjunctions.loc[0]
    superjunctions.loc[2, ['name', 'id']] = 2
    superjunctions.loc[2, 'h_0'] = 2.0
    orifices = {
        'id' : 0,
        'sj_0' : 2,
        'sj_1' : 0,
        'A' : 0.3048**2,
        'orientation' : 'side',
        'z_o' : 0,
        'y_max' : 0.3048,
        'C' : 0.67}
    orifices = pd.DataFrame(orifices, index=[0])
    hydraulic_model = SuperLink(superlinks, superjunctions, orifices=orifices,
                                internal_links=internal_links)
    dt = 10
    Q_in = 1e-2 * np.asarray([0., 0., 0.])
    Q_0Ik = 1e-3 * np.ones(hydraulic_model.NIk)
    for _ in range(100):
        if (hydraulic_model.t > 200):
            u_o = 0.5 * np.ones(1)
        else:
            u_o = np.zeros(1)
        hydraulic_model.step(dt=dt, Q_in=Q_in, Q_0Ik=Q_0Ik, u_o=u_o)

def test_norifice():
    superjunctions = copy.deepcopy(hillslope_superjunctions)
    superlinks = hillslope_superlinks
    superjunctions.loc[2] = superjunctions.loc[0]
    superjunctions.loc[2, ['name', 'id']] = 2
    superjunctions.loc[2, 'h_0'] = 2.0
    orifices = {
        'id' : 0,
        'sj_0' : 2,
        'sj_1' : 0,
        'A' : 0.3048**2,
        'orientation' : 'side',
        'z_o' : 0,
        'y_max' : 0.3048,
        'C' : 0.67}
    orifices = pd.DataFrame(orifices, index=[0])
    hydraulic_model = nSuperLink(superlinks, superjunctions, orifices=orifices,
                                internal_links=internal_links)
    dt = 10
    Q_in = 1e-2 * np.asarray([0., 0., 0.])
    Q_0Ik = 1e-3 * np.ones(hydraulic_model.NIk)
    for _ in range(1000):
        if (hydraulic_model.t > 2000):
            u_o = 0.5 * np.ones(1)
        else:
            u_o = np.zeros(1)
        hydraulic_model.step(dt=dt, Q_in=Q_in, Q_0Ik=Q_0Ik, u_o=u_o)

def test_weir():
    superjunctions = copy.deepcopy(hillslope_superjunctions)
    superlinks = hillslope_superlinks
    superjunctions.loc[2] = superjunctions.loc[0]
    superjunctions.loc[2, ['name', 'id']] = 2
    superjunctions.loc[2, 'h_0'] = 2.0
    weirs = {
        'id' : 0,
        'sj_0' : 2,
        'sj_1' : 0,
        'z_w' : 0,
        'y_max' : 0.3048,
        'Cr' : 0.67,
        'Ct' : 0.67,
        'L' : 0.3048,
        's' : 0.01
    }
    weirs = pd.DataFrame(weirs, index=[0])
    hydraulic_model = SuperLink(superlinks, superjunctions, weirs=weirs,
                                internal_links=internal_links)
    dt = 10
    Q_in = 1e-2 * np.asarray([0., 0., 0.])
    Q_0Ik = 1e-3 * np.ones(hydraulic_model.NIk)
    for _ in range(100):
        if (hydraulic_model.t > 200):
            u_w = 0.5 * np.ones(1)
        else:
            u_w = np.zeros(1)
        hydraulic_model.step(dt=dt, Q_in=Q_in, Q_0Ik=Q_0Ik, u_w=u_w)

def test_nweir():
    superjunctions = copy.deepcopy(hillslope_superjunctions)
    superlinks = hillslope_superlinks
    superjunctions.loc[2] = superjunctions.loc[0]
    superjunctions.loc[2, ['name', 'id']] = 2
    superjunctions.loc[2, 'h_0'] = 2.0
    weirs = {
        'id' : 0,
        'sj_0' : 2,
        'sj_1' : 0,
        'z_w' : 0,
        'y_max' : 0.3048,
        'Cr' : 0.67,
        'Ct' : 0.67,
        'L' : 0.3048,
        's' : 0.01
    }
    weirs = pd.DataFrame(weirs, index=[0])
    hydraulic_model = nSuperLink(superlinks, superjunctions, weirs=weirs,
                                internal_links=internal_links)
    dt = 10
    Q_in = 1e-2 * np.asarray([0., 0., 0.])
    Q_0Ik = 1e-3 * np.ones(hydraulic_model.NIk)
    for _ in range(1000):
        if (hydraulic_model.t > 2000):
            u_w = 0.5 * np.ones(1)
        else:
            u_w = np.zeros(1)
        hydraulic_model.step(dt=dt, Q_in=Q_in, Q_0Ik=Q_0Ik, u_w=u_w)

def test_pump():
    superjunctions = copy.deepcopy(hillslope_superjunctions)
    superlinks = hillslope_superlinks
    superjunctions.loc[2] = superjunctions.loc[0]
    superjunctions.loc[2, ['name', 'id']] = 2
    superjunctions.loc[2, 'h_0'] = 2.0
    pumps = {
        'id' : 0,
        'sj_0' : 0,
        'sj_1' : 2,
        'z_p' : 0,
        'a_q' : 2.0,
        'a_h' : 0.1,
        'dH_min' : 0.5,
        'dH_max' : 2.0
    }
    pumps = pd.DataFrame(pumps, index=[0])
    hydraulic_model = SuperLink(superlinks, superjunctions, pumps=pumps,
                                internal_links=internal_links)
    dt = 10
    Q_in = 1e-2 * np.asarray([0., 0., 0.])
    Q_0Ik = 1e-3 * np.ones(hydraulic_model.NIk)
    for _ in range(100):
        if (hydraulic_model.t > 200):
            u_p = 0.5 * np.ones(1)
        else:
            u_p = np.zeros(1)
        hydraulic_model.step(dt=dt, Q_in=Q_in, Q_0Ik=Q_0Ik, u_p=u_p)

def test_npump():
    superjunctions = copy.deepcopy(hillslope_superjunctions)
    superlinks = hillslope_superlinks
    superjunctions.loc[2] = superjunctions.loc[0]
    superjunctions.loc[2, ['name', 'id']] = 2
    superjunctions.loc[2, 'h_0'] = 2.0
    pumps = {
        'id' : 0,
        'sj_0' : 0,
        'sj_1' : 2,
        'z_p' : 0,
        'a_q' : 2.0,
        'a_h' : 0.1,
        'dH_min' : 0.5,
        'dH_max' : 2.0
    }
    pumps = pd.DataFrame(pumps, index=[0])
    hydraulic_model = nSuperLink(superlinks, superjunctions, pumps=pumps,
                                 internal_links=internal_links)
    dt = 10
    Q_in = 1e-2 * np.asarray([0., 0., 0.])
    Q_0Ik = 1e-3 * np.ones(hydraulic_model.NIk)
    for _ in range(1000):
        if (hydraulic_model.t > 2000):
            u_p = 0.5 * np.ones(1)
        else:
            u_p = np.zeros(1)
        hydraulic_model.step(dt=dt, Q_in=Q_in, Q_0Ik=Q_0Ik, u_p=u_p)



def _superlink_imbalance(model, k):
    # Storage change of superlink k this step minus its net end inflow
    n = int(model.nk[k])
    I = np.arange(model._I_1k[k], model._I_1k[k] + n + 1)
    r = model._E_Ik[I] * model.h_Ik[I] - model._D_Ik[I]
    return r, r.sum() - (model.Q_uk[k] - model.Q_dk[k])

def test_conserve_mass():
    # With conserve_mass, each superlink's storage change equals its end flows
    # every step, every internal junction is continuous with its flows, and no
    # depth is lowered below min_depth
    model = nSuperLink(hillslope_superlinks, hillslope_superjunctions,
                       internal_links=internal_links, method='nnls',
                       conserve_mass=True)
    Q_in = np.zeros(model.M)
    Q_in[0] = 1e-2
    for _ in range(200):
        model.step(Q_in=Q_in, dt=1.0)
        for k in range(model.NK):
            r, excess = _superlink_imbalance(model, k)
            assert abs(excess) < 1e-12
            i = np.arange(model._i_1k[k], model._i_1k[k] + model.nk[k])
            assert np.allclose(r[1:-1], model.Q_ik[i[:-1]] - model.Q_ik[i[1:]], atol=1e-12)

def test_conserve_internals_corrects_made_water():
    # Water made or lost inside a superlink by its internal solve is put right
    model = nSuperLink(hillslope_superlinks, hillslope_superjunctions,
                       internal_links=internal_links, method='nnls')
    Q_in = np.zeros(model.M)
    Q_in[0] = 1e-2
    for _ in range(50):
        model.step(Q_in=Q_in, dt=1.0)
    n = int(model.nk[0])
    inner = np.arange(model._I_1k[0] + 1, model._I_1k[0] + n)
    for dh in (1e-3, -1e-4):
        h = model._h_Ik.copy()
        model._h_Ik[inner] += dh
        assert abs(_superlink_imbalance(model, 0)[1]) > 1e-6
        model.conserve_internals()
        assert abs(_superlink_imbalance(model, 0)[1]) < 1e-12
        assert (model._h_Ik[inner] >= np.minimum(h[inner] + dh, model.min_depth) - 1e-11).all()
        model._h_Ik[:] = h

def test_conserve_mass_nearly_dry_pipe_does_not_swing():
    # Water backing up a nearly dry pipe from its lower end: correcting depths
    # and taking flows from continuity swung to tens of m3/s here
    superjunctions = pd.DataFrame(
        {'id': [0, 1], 'z_inv': [0.5522, 0.0], 'h_0': [0.001, 0.001],
         'bc': [False, False], 'storage': ['functional'] * 2,
         'a': [0.0, 0.0], 'b': [0.0, 0.0], 'c': [0.81, 0.81],
         'max_depth': [np.inf, np.inf]})
    superlinks = pd.DataFrame(
        {'id': [0], 'sj_0': [0], 'sj_1': [1], 'in_offset': [0.0], 'out_offset': [0.0],
         'dx': [35.0], 'n': [0.013], 'shape': ['circular'], 'g1': [0.9], 'g2': [0.009],
         'g3': [0.0], 'g4': [0.0], 'Q_0': [0.0], 'h_0': [0.001], 'C_uk': [0.5],
         'C_dk': [1.0], 'A_s': [1e-4], 'ctrl': [False], 'A_c': [0.0], 'C': [0.0]})
    model = nSuperLink(superlinks, superjunctions, internal_links=6, method='nnls',
                       conserve_mass=True, min_depth=0.001)
    for rate in range(20000):
        backwater = min(0.004 * rate * 0.01, 0.6)
        model.step(Q_in=np.array([0.0005, 2 * (backwater - model.H_j[1])]), dt=0.01)
        assert np.abs(model.Q_ik).max() < 0.5
        assert model.h_Ik[1:-1].min() >= 0        # the end depths are the pits'
