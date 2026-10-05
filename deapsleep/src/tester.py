import os
import re
import random
import pickle
import inspect
import importlib
import numpy as np
from pprint import pformat
from tqdm.auto import tqdm
from warnings import warn
from pymoo.problems import get_problem
from deapsleep.src.utils import Storer
from deapsleep.src.core import Initializer, EVOLVERS, popsize
from utils.utils import converter
from utils.paths import RESULTS_DIR
from deapsleep.src.utils.storer import (
    CEC2006_CHECKPOINTS, CEC2017_CHECKPOINTS, CEC2017C_CHECKPOINTS,
    CEC2024_CHECKPOINTS, CEC2026_CHECKPOINTS,
)

CHECKPOINT_GRIDS = {
    'cec2006': CEC2006_CHECKPOINTS,
    'cec2017': CEC2017_CHECKPOINTS,
    'cec2017c': CEC2017C_CHECKPOINTS,
    'cec2024': CEC2024_CHECKPOINTS,
    'cec2026': CEC2026_CHECKPOINTS,
}

def _build_problem(probname, n_var, additional, optimum, evolparams):
    '''The pymoo problem this run optimises, and the attributes an individual takes.'''
    if 'generator' in additional:
        mdl, func = additional['generator'].rsplit('.', 1)
        generator = getattr(importlib.import_module(mdl), func)
        valids = inspect.signature(generator).parameters.keys()
        p = generator(
            n_var,
            **{
                k: v
                for k, v in additional.items()
                if k in valids and k != 'generator'
                }
            )
    else:
        try:
            p = get_problem(probname.lower(), n_var=n_var, **additional)
        except TypeError:
            p = get_problem(probname.lower(), **additional)
            if n_var is not None and int(n_var) != int(p.n_var):
                warn(f"\n{probname} has a fixed number of variables and the layer "
                     f"asks for n_var={n_var}; it has {p.n_var}.\n")

    declared = evolparams.get('n_obj')
    if declared is not None and int(declared) != int(p.n_obj):
        raise ValueError(
            f"the configuration says n_obj={int(declared)} and {probname} has "
            f'{int(p.n_obj)}.'
            )

    for param, value in additional.items():
        if param != 'generator' and hasattr(p, param) and value is not None:
            if isinstance(value, (list, tuple)):
                setattr(p, param, np.array(value))
            else:
                setattr(p, param, value)

    try:
        if p.vtype in (int, bool) and not (
                p.xl.dtype.kind in ('i', 'b')
                and p.xu.dtype.kind in ('i', 'b')
                ):
            p.xl = np.array(p.xl, dtype=int)
            p.xu = np.array(p.xu, dtype=int)
        attr, func = converter[p.vtype]
    except KeyError:
        attr, func = 'attr_float', random.uniform

    if optimum is not None:
        p.f_star = float(optimum)

    evolparams['problem'] = p
    if 'target' not in evolparams:
        f_star = getattr(p, 'f_star', None)
        if f_star is not None:
            evolparams['target'] = float(f_star)

    return p, [[attr, func, lb, ub] for lb, ub in zip(p.xl, p.xu)]

def test(
    probname: str,
    config: dict,
    n_runs: int,
    n_var: int | None = None,
    additional: dict | None = None,
    save_results: bool = False,
    aggr_op: str = 'mean',
    version: str = 'std',
    _pymoo: bool = True,
    seed: int | None = None,
    optimum: float | None = None
):
    '''Run n_runs of an experiment, store the logs and stats, optionally save the aggregate.'''
    def _set_seed(s: int):
        '''Set random seed for reproducibility.'''
        random.seed(s)
        np.random.seed(s)

    additional = additional or {}
    storer = Storer(probname, version)
    initparams = config['initparams']
    evolparams = config['evolparams']

    algorithm = evolparams.get('algorithm', 'ga')
    if algorithm not in EVOLVERS:
        raise ValueError(
            f"Unknown algorithm '{algorithm}'. Accepted: {', '.join(EVOLVERS)}."
        )

    if _pymoo:
        p, initattr = _build_problem(probname, n_var, additional, optimum, evolparams)

    else:
        initattr = config['initattr']
        p = evolparams.get('problem')

    if initparams.get('pop_size') == 'auto':
        width = n_var or (p.n_var if p is not None else None)
        if width is None:
            raise ValueError(
                "pop_size='auto' needs the number of variables, and neither "
                "n_var nor a problem in evolparams gives it.")
        initparams['pop_size'] = popsize(algorithm, width)

    save_pop = evolparams.get('save_pop', False)
        
    if initparams.get('is_permutation', False):
        initparams['n_var'] = n_var
        evolparams['is_permutation'] = True

    tqdm.monitor_interval = 0
    pbar = tqdm(total=n_runs, desc=f'Optimizing {probname}', unit='run')
    for i in range(n_runs):
        if seed is not None:
            _set_seed(seed + i)

        initializer = Initializer(*initattr, **initparams)
        evol = EVOLVERS[algorithm](initializer.toolbox, **evolparams)

        n_obj = p.n_obj if _pymoo else evolparams.get('n_obj', 1)
        if n_obj > 1:
            if save_pop:
                logbook, archive, pop = evol.moo()
            else:
                logbook, archive = evol.moo()
            storer.add_pareto(archive)
        else:
            if save_pop:
                logbook, archive, pop = evol.soo()
            else:
                logbook, archive = evol.soo()

        storer.add_log(logbook)
        storer.add_evolution(logbook, archive)
        storer.add_stats(logbook, evolparams['statparams'].keys())
        storer.add_feasibility(archive, constrained=bool(
            getattr(p, 'n_ieq_constr', 0) or getattr(p, 'n_eq_constr', 0))
            if p is not None else False)

        pbar.update(1)
    pbar.close()

    if config.get('do_opt'):
        return storer.lastats['min']

    if save_results:
        storer.save(
            op=aggr_op,
            align_on='nevals' if evolparams.get('budget') else None,
            checkpoints=(CHECKPOINT_GRIDS.get(
                             str(evolparams.get('cec_checkpoints')).lower(),
                             CEC2017_CHECKPOINTS)
                         if evolparams.get('cec_checkpoints') else None),
            budget=evolparams.get('budget')
        )
        savepath = os.path.join(RESULTS_DIR, probname, version)
        _write_run_table(storer, savepath, p, n_obj)
        with open(os.path.join(savepath, 'problem_dict.txt'), 'w') as f:
            f.write(_stable(pformat(p.__dict__, sort_dicts=False)))
        with open(os.path.join(savepath, 'problem_instance.pkl'), 'wb') as f:
            pickle.dump(p, f)
        if save_pop:
            with open(os.path.join(savepath, 'populations.pkl'), 'wb') as f:
                pickle.dump(pop, f)

def _stable(text: str) -> str:
    '''The same record for the same run, with the addresses taken out.'''
    text = re.sub(r', handle [0-9a-fA-F]+', '', text)
    return re.sub(r' at 0x[0-9a-fA-F]+', '', text)

def _write_run_table(storer, savepath, problem, n_obj):
    '''The CEC table of this one version, which needs no comparison to exist.'''
    from deapsleep.main.compare import single_objective_optimum
    from deapsleep.src.metrics.so_metrics import cec_table, report_constraints
    from utils.utils import ref_front

    if n_obj > 1:
        return
    archives = storer.evolres.get('best') or []
    bests, violations, constraints = [], [], []
    for archive in archives:
        first = next(iter(archive), None)
        if first is None:
            continue
        bests.append(float(np.ravel(getattr(first, 'f_raw',
                                            first.fitness.values))[0]))
        violations.append(float(getattr(first, 'violation', 0.0)))
        cons = getattr(first, 'constraints', {}) or {}
        constraints.append(report_constraints(cons.get('G', []), cons.get('H', [])))
    if not bests:
        return

    front = ref_front(problem)
    optimum = single_objective_optimum(
        problem, None if front is None else front.min(axis=0))

    constrained = any(v > 0 for v in violations) or any(
        np.size(c) for c in constraints)
    table = cec_table(
        {'Baseline': np.asarray(bests, float)},
        optimum=optimum,
        violations={'Baseline': np.asarray(violations, float)} if constrained else None,
        constraints={'Baseline': constraints} if constrained else None)
    table.to_csv(os.path.join(savepath, 'run_table.csv'))
