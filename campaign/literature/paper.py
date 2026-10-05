import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PAPER_PARAMS = {
    'lshade': dict(
        source='Tanabe & Fukunaga, CEC 2014, Table II and Sec. II',
        params={'r_Ninit (N_init = round(r x D))': 18, 'r_arc (|A| = round(N_init x r))': 2.6,
                'p (current-to-pbest/1)': 0.11, 'H (memory size)': 6, 'N_min': 4,
                'M_CR, M_F initial value': 0.5, 'CR ~ randn(M_CR, 0.1)': True,
                'F ~ randc(M_F, 0.1)': True,
                'bound handling': 'Eq. (4), midpoint between bound and parent',
                'population reduction': 'Eq. (10), linear in FES'},
        config={'H_mem': 6, 'p_best': 0.11, 'arc_rate': 2.6, 'n_min': 4,
                'mF_init': 0.5, 'mCR_init': 0.5}),
    'nlshade-rsp': dict(
        source='Stanovov, Akhmedova & Semenkin, CEC 2021, Algorithm 1 and sec. III',
        params={'N_max (N_init)': '30 x D', 'H (memory size)': '20 x D',
                'M_F, M_Cr initial value': 0.2, 'NA (archive)': '2.1 x NP',
                'p_A initial': 0.5, 'p_A clipped to': '[0.1, 0.9], Eq. (14)',
                'pb': 'linear, 0.2 up to 0.4 (released code, line 452)',
                'memory update': 'assignment, as the code has it (paper: c = 0.5)',
                'k_p (rank pressure)': 1.0,
                'N_min': 4, 'population reduction': 'non-linear, Eq. (13)',
                'crossover': 'binomial and exponential, 0.5 each',
                'RSP applies to': 'r2 only, and only from the population',
                'bound handling': 'uniform resample inside the box'},
        config={'arc_rate': 2.1, 'kp': 1.0, 'n_min': 4, 'c_memory': 0.5,
                'memory_update': 'code', 'pb_max': 0.4, 'pb_min': 0.2,
                'mF_init': 0.2, 'mCR_init': 0.2, 'pA_init': 0.5}),
    'lsrtde': dict(
        source='Stanovov & Semenkin, CEC 2024, sec. III and IV',
        params={'N_init': '20 x D', 'N_min': 4, 'H (memory cells)': 5,
                'M_Cr initial value': 1.0, 'k_p (selective pressure)': 3.0,
                'mF': 'Eq. (9): 0.4 + 0.25 tanh(5 SR)', 'F ~ randn(mF, 0.02)': True,
                'pb': 'Eq. (10): 0.7 exp(-7 SR), pbest from max(2, pb N)',
                'Cr ~ randn(M_Cr, 0.05)': True, 'crossover rate': 'repaired',
                'bound handling': 'uniform resample inside the box'},
        config={'H_mem': 5, 'n_min': 4, 'mCR_init': 1.0, 'kp': 3.0,
                'sigma_F': 0.02, 'sigma_CR': 0.05}),
    'rdex': dict(
        source='Tao et al., RDEx-SOP, arXiv:2603.27089, and the released RDEx.cpp',
        params={'N_init': '18 x D (RDEx.cpp main())', 'N_min': 4,
                'H (memory cells)': 5, 'M_Cr, M_F initial value': 1.0,
                'k_p (selective pressure)': 3.0,
                'mF': 'Eq. (9): 0.4 + 0.25 tanh(5 SR), as L-SRTDE',
                'pb': 'Eq. (10): 0.7 exp(-7 SR)',
                'F ~ randn(mF, 0.02)': True, 'Cr ~ randn(M_Cr, 0.05)': True,
                'EB branch': 'three donors ordered by fitness, Eq. (5)',
                'EB rate initial': 0.7,
                'crossover rate': 'repaired', 'population reduction': 'linear in FES',
                'bound handling': 'uniform resample inside the box',
                'EB opens after': '0.7 of the budget',
                'EB gate scaled by (1 - NFE/MaxFE)':
                    'no: RDEx.cpp divides two ints, so the factor is 1',
                'Cauchy perturbation': '0.4 in the source, 0.1 in the paper',
                'perturbed components': 'not repaired in RDEx.cpp; repaired '
                                        'here, see BIBLIOGRAPHY 2.6'},
        config={'H_mem': 5, 'n_min': 4, 'mCR_init': 1.0, 'mF_init': 1.0,
                'kp': 3.0, 'sigma_F': 0.02, 'sigma_CR': 0.05,
                'eb_rate_init': 0.7, 'eb_early_frac': 0.7,
                'p_perturb': 0.4, 'repair_perturbed': True,
                'eb_gate_scaled': False}),
    'rde26': dict(
        source='Tao et al., RDE26-SOP, the CEC 2026 entry point of rdex_sop.cpp',
        params={'N_init': '435 at D = 30 (entry point)', 'N_min': 4,
                'H (memory cells)': 5, 'M_Cr, M_F initial value': 1.0,
                'k_p (selective pressure)': 3.0,
                'mF': 'Eq. (9): 0.4 + 0.25 tanh(5 SR), as L-SRTDE',
                'pb': 'Eq. (10): 0.7 exp(-7 SR)',
                'F ~ randn(mF, 0.02)': True, 'Cr ~ randn(M_Cr, 0.05)': True,
                'EB branch': 'three donors ordered by fitness, Eq. (5)',
                'EB rate initial': 0.7,
                'crossover rate': 'repaired', 'population reduction': 'linear in FES',
                'bound handling': 'uniform resample inside the box',
                'EB opens after': '0.6 of the budget',
                'EB gate scaled by (1 - NFE/MaxFE)':
                    'yes: rdex_sop.cpp casts both to double',
                'Cauchy perturbation': 0.02,
                'perturbed components': 'repaired into the box'},
        config={'H_mem': 5, 'n_min': 4, 'mCR_init': 1.0, 'mF_init': 1.0,
                'kp': 3.0, 'sigma_F': 0.02, 'sigma_CR': 0.05,
                'eb_rate_init': 0.7, 'eb_early_frac': 0.6,
                'p_perturb': 0.02, 'repair_perturbed': True,
                'eb_gate_scaled': True}),
    'cmaes': dict(
        source='Hansen, The CMA Evolution Strategy: A Tutorial',
        params={'lambda': '4 + floor(3 ln D)', 'mu': 'floor(lambda / 2)',
                'w_i': 'ln(lambda/2 + 1/2) - ln(i), normalised',
                'c_sigma': '(mu_eff + 2) / (D + mu_eff + 5)',
                'd_sigma': '1 + 2 max(0, sqrt((mu_eff-1)/(D+1)) - 1) + c_sigma',
                'c_c': '(4 + mu_eff/D) / (D + 4 + 2 mu_eff/D)',
                'sigma_0': '0.3 x the box width'},
        config={}),
    'ga': dict(
        source='no paper: a configuration made here, stated so a reader can rebuild it',
        params={'crossover': 'one-point, cxpb = 0.75',
                'mutation': 'Gaussian, sigma = 0.5, mutpb = 0.1 per individual, '
                            'indpb = 0.75 per gene',
                'selection': 'tournament, size 2',
                'replacement': 'mu + lambda',
                'population': '100, independent of D',
                'bound handling': 'out-of-box components resampled uniformly',
                'reference table': 'none is possible - see make_reference.py '
                                   '--host ga'},
        config={'mate': 'cxOnePoint', 'cxpb': 0.75, 'mutate': 'mutGaussian',
                'sigma': 0.5, 'mutpb': 0.1, 'indpb': 0.75,
                'select': 'selTournament', 'tournsize': 2,
                'replacement_operator': 'mu_plus_lambda'}),
    'de': dict(
        source='Storn & Price 1997; the settings used in the CEC comparisons',
        params={'strategy': 'DE/rand/1/bin', 'F': 0.5, 'CR': 0.9,
                'NP': '100 in the comparative studies; 18 x D here, matched to L-SHADE',
                'bound handling': 'uniform resample inside the box'},
        config={'F': 0.5, 'CR': 0.9}),
}

def show_params():
    '''Print what each paper prescribes, and what the code actually holds.'''
    from deapsleep.src.core import popsize
    print('Parameters prescribed by the original papers, and what the package uses.\n')
    for host, info in PAPER_PARAMS.items():
        print(f'{host}   [{info["source"]}]')
        for k, v in info['params'].items():
            print(f'    {k:44s} {v}')
        for key, verdict in sorted(check_config(host).items()):
            print(f'    {"-> " + key:44s} {verdict}')
        print(f'    {"-> prescribed population, D = 30":44s} {popsize(host, 30)}\n')

def check_config(host: str) -> dict:
    '''Every constant the paper fixes, against the merged configuration.'''
    from utils.utils import load_internal
    ev = load_internal('single.rastrigin', algorithm=host)['base']['evolparams']
    out = {}
    for key, want in PAPER_PARAMS[host].get('config', {}).items():
        got = ev.get(key)
        if got is None:
            out[key] = f'MISSING - the paper prescribes {want}, no layer declares it'
        elif got != want:
            out[key] = f'MISMATCH - the paper prescribes {want}, the layer holds {got}'
        else:
            out[key] = f'ok ({got})'
    return out