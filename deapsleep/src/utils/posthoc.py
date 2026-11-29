import json
import os
from functools import partial

import numpy as np
import pandas as pd

from deapsleep.src.utils.posthoc_plots import PostHocPlots

METHOD_COLORS = {'Baseline': 'skyblue', 'PDrop': 'salmon', 'IDrop': 'lightgreen',
                 'I&PDrop1': 'plum', 'I&PDrop2': 'gold', 'I&PDrop3': 'turquoise'}


def _plain(label: str) -> str:
    '''Strip the TeX wrapping so both spellings of a label hit the same colour.'''
    for old, new in (('$', ''), (r'\text{', ''), ('\\', ''), ('}', '')):
        label = label.replace(old, new)
    return label

class PostHocAnalysis(PostHocPlots):

    def __init__(
        self, 
        hofs: dict[str, dict], 
        probname: str | None = None, 
        v1: str = 'Baseline', 
        v2: str = 'Individual Dropout',
        ngen: int = 0,
        nvar: int = 0,
        targets: list[float] | None = None,
        symlog_thresh: float | None = None,
        y_lower_range: tuple[float, float] | None = None,
        y_upper_range: tuple[float, float] | None = None
        ):
        self.hofs = hofs
        self.probname = probname
        self.v1 = v1
        self.v2 = v2
        self.ngen = ngen
        self.nvar = nvar
        self.targets = targets
        self.symlog_thresh = symlog_thresh
        self._assemble_dataframe()
        self.y_lower_range = y_lower_range
        self.y_upper_range = y_upper_range
        self.colors = {v: METHOD_COLORS.get(_plain(v), fallback)
                       for v, fallback in zip((v1, v2), ('steelblue', 'indianred'))}

    def _assemble_dataframe(self):
        '''Assemble a DataFrame from the Hall of Fame data.'''
        records = []
        self.n_runs = {v: len(d['best']) for v, d in self.hofs.items()}
        for version, data in self.hofs.items():
            for run_idx, solutions in enumerate(data['best'], start=1):
                for sol_idx, indiv in enumerate(solutions, start=1):
                    fit = np.atleast_1d(indiv.fitness.values).flatten()
                    record = {
                        'Run': run_idx,
                        'ID': sol_idx,
                        'Version': version,
                        'Violation': float(getattr(indiv, 'violation', 0.0)),
                        'Raw': float(np.ravel(getattr(indiv, 'f_raw',
                                                      indiv.fitness.values))[0]),
                        'G': np.ravel(getattr(indiv, 'constraints', {}).get('G', [])),
                        'H': np.ravel(getattr(indiv, 'constraints', {}).get('H', [])),
                        'Constrained': bool(
                            np.size(getattr(indiv, 'constraints', {}).get('G', []))
                            or np.size(getattr(indiv, 'constraints', {}).get('H', []))),
                    }
                    for i, f in enumerate(fit, start=1):
                        record[f'Fitness_{i}'] = float(f)
                    records.append(record)

        self.df = pd.DataFrame(records)
        self.fitness_cols = [col for col in self.df.columns if 'Fitness' in col]

    def extract_fronts(self):
        '''Extract Pareto fronts per version and run from self.df.'''
        fronts = {}
        for version, df_ver in self.df.groupby('Version'):
            by_run = {int(r): g[self.fitness_cols].to_numpy(dtype=float)
                      for r, g in df_ver.groupby('Run')}
            n = max(self.n_runs.get(version, 0), max(by_run, default=0))
            empty = np.empty((0, len(self.fitness_cols)), float)
            fronts[version] = [by_run.get(r, empty) for r in range(1, n + 1)]

        return fronts

    def feasible_runs(self) -> dict:
        '''Which runs of each version ended with a feasible solution.'''
        out = {}
        for version, df_ver in self.df.groupby('Version'):
            if not bool(df_ver.get('Constrained', pd.Series([False])).any()):
                out[version] = [True] * self.n_runs.get(version, 0)
                continue
            least = df_ver.groupby('Run')['Violation'].min()
            n = max(self.n_runs.get(version, 0), int(least.index.max() or 0))
            out[version] = [bool(least.get(r, np.nan) <= 0.0)
                            for r in range(1, n + 1)]
        return out


    def _combine_distrib(self):
        '''Combine two DataFrame distributions into a single DataFrame for plotting.'''
        df1 = pd.DataFrame({k: pd.Series(v, dtype=float) for k, v in self.d1.items()})
        df1['Run'] = df1.index + 1
        df1['Version'] = self.v1

        df2 = pd.DataFrame({k: pd.Series(v, dtype=float) for k, v in self.d2.items()})
        df2['Run'] = df2.index + 1
        df2['Version'] = self.v2

        return pd.concat(
            [df1, df2], 
            ignore_index=True
        ).melt(
            id_vars=['Run', 'Version'], 
            var_name='Metric', 
            value_name='Value'
        )

    def compute_grouped_stats(self):
        '''Group by ('Run', 'Version') and compute summary stats for one or more fitness.'''
        q1 = partial(np.nanpercentile, q=25)
        q3 = partial(np.nanpercentile, q=75)

        agg_funcs = {
            'Mean': 'mean',
            'Std': 'std',
            'Min': 'min',
            'Q1': q1,
            'Median': 'median',
            'Q3': q3,
            'Max': 'max',
            'Count': 'count'
        }

        named_aggs = {}
        for col in self.fitness_cols:
            for stat_name, func in agg_funcs.items():
                out_col = f'{col}_{stat_name}'
                named_aggs[out_col] = pd.NamedAgg(column=col, aggfunc=func)

        grouped = (
            self.df
                .groupby(['Run', 'Version'])
                .agg(**named_aggs)
                .reset_index()
        )

        for col in self.fitness_cols:
            grouped[f'{col}_IQR'] = grouped[f'{col}_Q3'] - grouped[f'{col}_Q1']

        self.grouped = grouped

    def count_head2head_wins(self, obj: int = 0) -> pd.DataFrame:
        '''For each run, which version's result is the better one.'''
        constrained = bool(self.df.get('Constrained', pd.Series([False])).any())
        # the raw objective, which is the column cec_table ranks on. Fitness_1 is
        # what selection saw, and under Deb's penalty an infeasible point carries
        # `worst feasible + violation` there - the objective thrown away - so two
        # infeasible entries at the same violation tie here and do not in the table.
        fc = ('Raw' if obj == 0 and 'Raw' in self.df else self.fitness_cols[obj])
        # The run is summarised by the entry the archive itself put first, which is
        # the one cec_table reports. Taking the smallest objective and the smallest
        # violation separately describes no solution that was ever found: on a run
        # that never reached the feasible region - and the g-suite and the CEC
        # constrained set keep ten entries - the pair can be the objective of one
        # point and the violation of another, and the winner comes out reversed.
        first = self.df[self.df['ID'] == 1]
        cols = {}
        for tag, version in (('V1', self.v1), ('V2', self.v2)):
            g = first[first['Version'] == version].set_index('Run')
            best = g[fc]
            cols[f'Min{tag}'] = best
            cols[f'Violation{tag}'] = (g['Violation'] if constrained
                                       else pd.Series(0.0, index=best.index))
        merged = pd.DataFrame(cols).reset_index()

        def key(f, v):
            '''(infeasible?, violation if infeasible, objective) - low wins.'''
            return (v > 0, v if v > 0 else 0.0, f)

        def decide(row):
            b, p = row['MinV1'], row['MinV2']
            bv, pv = row['ViolationV1'], row['ViolationV2']
            if pd.isna(b) or pd.isna(p) or pd.isna(bv) or pd.isna(pv):
                return np.nan
            kb, kp = key(b, bv), key(p, pv)
            if kp < kb:
                return 'v2'
            if kp > kb:
                return 'v1'
            return 'Tie'

        merged['Winner'] = merged.apply(decide, axis=1)
        return merged

    def save_summary(self, path: str, filename: str, objs: tuple = (0,)):
        '''Count how many runs each version wins and save percentages as JSON.'''
        for obj in objs:
            name = f'{filename}_obj_{obj}' if len(objs) > 1 else filename
            head2head = self.count_head2head_wins(obj=obj)
            counts = head2head['Winner'].value_counts(dropna=True)
            total = counts.sum()

            minv1 = head2head['MinV1'].dropna()
            minv2 = head2head['MinV2'].dropna()

            mean_best_v1 = minv1.mean()
            median_best_v1 = minv1.median()
            std_best_v1 = minv1.std()
            iqr_best_v1 = minv1.quantile(0.75) - minv1.quantile(0.25)

            mean_best_v2 = minv2.mean()
            median_best_v2 = minv2.median()
            std_best_v2 = minv2.std()
            iqr_best_v2 = minv2.quantile(0.75) - minv2.quantile(0.25)

            feas = {}
            if bool(self.df.get('Constrained', pd.Series([False])).any()):
                for v in (self.v1, self.v2):
                    d = self.df[self.df['Version'] == v].groupby('Run')['Violation'].min()
                    if len(d):
                        feas[f'Feasibility rate - {v}'] = float((d <= 1e-8).mean() * 100)
                        feas[f'Median violation - {v}'] = f'{d.median():.3g}'

            summary = {
                'Total Runs': int(total),
                f'{self.v1} Wins': int(counts.get('v1', 0)),
                f'{self.v2} Wins': int(counts.get('v2', 0)),
                'Ties': int(counts.get('Tie', 0)),
                f'Mean best objective value - {self.v1}': f'{mean_best_v1:.3g}',
                f'Median best objective value - {self.v1}': f'{median_best_v1:.3g}',
                f'Std dev - {self.v1}': f'{std_best_v1:.3g}',
                f'IQR - {self.v1}': f'{iqr_best_v1:.3g}',
                f'Mean best objective value - {self.v2}': f'{mean_best_v2:.3g}',
                f'Median best objective value - {self.v2}': f'{median_best_v2:.3g}',
                f'Std dev - {self.v2}': f'{std_best_v2:.3g}',
                f'IQR - {self.v2}': f'{iqr_best_v2:.3g}',
            }
            if total > 0:
                summary.update({
                    f'{self.v1} Wins (%)': counts.get('v1', 0) / total * 100,
                    f'{self.v2} Wins (%)': counts.get('v2', 0) / total * 100,
                    'Ties (%)': counts.get('Tie', 0) / total * 100
                })

            summary.update(feas)
            with open(os.path.join(path, name), 'w') as f:
                    json.dump(summary, f, indent=4)

    def save_csv(self, path: str, filename: str):
        '''Save the raw DataFrame of all solutions to CSV.'''
        self.df.to_csv(os.path.join(path, filename), index=False)

    def save_grouped_csv(self, path: str, filename: str):
        '''Save the grouped-stats DataFrame to CSV.'''
        self.grouped.to_csv(os.path.join(path, filename), index=False)

    def save_markdown(self, path: str, filename: str):
        '''Save the raw DataFrame to a Markdown-formatted table.'''
        with open(os.path.join(path, filename), 'w') as f:
            f.write(self.df.to_markdown(tablefmt='grid'))

    def save_grouped_markdown(self, path: str, filename: str):
        '''Save the grouped stats to a Markdown-formatted table.'''
        with open(os.path.join(path, filename), 'w') as f:
            f.write(self.grouped.to_markdown(tablefmt='grid'))

    def show_grouped(self, path: str, filename: str, objs: tuple = (0,)):
        '''Alias for plotting side-by-side boxplots.'''
        for obj in objs:
            name = f'{filename}_obj_{obj}' if len(objs) > 1 else filename
            self.plot_boxplots(path, name, obj)