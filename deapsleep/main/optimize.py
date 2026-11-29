import os
import pickle
import argparse
import deapsleep.main as d_
from utils.paths import CONFIG_DIR

MECHANISMS = ('idrop', 'pdrop', 'pexempt', 'm1', 'm2')

def mechanisms(arg: str) -> list:
    '''Parse one --mechanisms token, accepting 'pdrop idrop' and 'pdrop,idrop' alike.'''
    if arg.startswith('-'):
        raise argparse.ArgumentTypeError(
            f"'{arg}' was read as a mechanism because it contains a space. "
            'Remove it (--indD_rate=[0.5,0.1]), or pass one token '
            '(--mechanisms pdrop,idrop).')
    names = [n for n in arg.split(',') if n]
    unknown = [n for n in names if n not in MECHANISMS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown mechanism {', '.join(unknown)}. Choose from: "
            f"{', '.join(MECHANISMS)}")
    return names

def run_experiment(params):
    '''Run experiments based on the provided configuration parameters.'''
    (problem, n_runs, n_var, save_results, aggr_op, version, seed,
     optimum) = d_.extract_params(
        params,
        ['problem'],
        {
            'n_runs': 30,
            'n_var': None,
            'save_results': False,
            'aggregation_op': 'median',
            'version': '1.0',
            'seed': 42,
            'optimum': None
        }
    )

    if params.get('use_opt_config', False):
        cfg_path = os.path.join(CONFIG_DIR, problem, f'{problem}_best_config.pkl')
        if not os.path.exists(cfg_path):
            for sub in ('single', 'multi'):
                alt = os.path.join(CONFIG_DIR, sub, problem, f'{problem}_best_config.pkl')
                if os.path.exists(alt):
                    cfg_path = alt
                    break
        if not os.path.exists(cfg_path):
            raise FileNotFoundError(
                'Optimized configuration not found. '
                'Either create it or set use_opt_config=False.'
            )
        with open(cfg_path, 'rb') as f:
            config = pickle.load(f)
    else:
        config = params['base']
    
    additional = params.get('additional', {})

    if 'instance' in params and 'bbob' in problem:
        problem += f"-{params['instance']}"

    d_.test(
        problem,
        config,
        n_runs,
        n_var=n_var,
        save_results=save_results,
        aggr_op=aggr_op,
        version=version,
        seed=seed,
        additional=additional,
        optimum=optimum
    )

def run():
    '''Parse command-line arguments and run the experiment.'''
    parser = argparse.ArgumentParser(
        description='Run experiments (single- or multi-run) based on a YAML configuration.'
    )
    parser.add_argument(
        '--config', type=str, required=True,
        help='Path to the YAML configuration file.'
    )
    parser.add_argument(
        '-i', '--internal', action='store_true',
        help='Load an internal configuration instead of a YAML file.'
    )
    parser.add_argument(
        '--mechanisms', nargs='*', default=(), type=mechanisms, metavar='M',
        help="combine them: 'pdrop idrop' is I&PDrop1, 'pexempt idrop' I&PDrop2, "
             "'pdrop pexempt idrop' I&PDrop3. m1/m2 are the decoupled ablation "
             "ones. 'pdrop,idrop' is accepted too, and is the safe form when other "
             'overrides follow.'
    )
    parser.add_argument(
        '--constraints', default=None,
        choices=['deb', 'eps', 'grad', 'grad-init', 'penalty'],
        help='Constraint handling strategy (default: deb).'
    )
    args, remaining = parser.parse_known_args()

    overrides = d_.parse_extra_args(remaining)
    params = (d_.load_internal(args.config, algorithm=overrides.get('algorithm'),
                               mechanisms=[m for g in args.mechanisms for m in g],
                               constraints=args.constraints)
              if args.internal else d_.load_yaml(args.config))
    if overrides:
        d_.apply_overrides(params, overrides)
    
    run_experiment(params)

if __name__ == '__main__':
    run()