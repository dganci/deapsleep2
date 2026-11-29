import os
import numpy as np
import deapsleep.main as d_
from warnings import warn
from tabulate import tabulate
from ._compare_stats import LOWER_IS_BETTER, a12, wilcoxon

class ReportMixin:
    '''What a comparison writes once it has the data, one method per problem type.'''

    def _report_single(self, agg_logs, loglists, pha):
        '''Tables, metrics and the paired test, for one objective.'''
        pha.compute_grouped_stats()
        if self.save_full:
            pha.save_markdown(self.path2, f'{self.v1}_{self.v2}_results_table.txt')
        pha.show_grouped(self.path2, 'boxplot.png')
        pha.save_summary(self.path2, 'summary.txt')

        metrics = d_.SOPerformanceMetrics(
            agg_logs, loglists, self.stat,
            target=self.optimum,
            max_gen=self.n_gen, thr=getattr(self, 'thr', None),
            budget=getattr(self, 'fe_budget', None)
        )
        metrics.save_markdown(self.path2, 'so_metrics.txt')

        # the U-score is defined on the error value alone, so on a constrained
        # problem it would rank an infeasible run above a feasible one
        if bool(pha.df['Constrained'].any()):
            warn('no U-score on a constrained problem: it scores the objective '
                 'and would ignore feasibility. See BIBLIOGRAPHY 4.1.')
        else:
            try:
                d_.UScore(loglists, self.stat).save_markdown(self.path2, 'uscore.txt')
            except ValueError as why:
                warn(f'no U-score for this pair: {why}')

        best = pha.df[pha.df['ID'] == 1]
        groups = {v: g for v, g in best.groupby('Version')}
        constrained = bool(best['Constrained'].any())
        table = d_.cec_table(
            {v: g['Raw'].to_numpy() for v, g in groups.items()},
            optimum=self.optimum,
            violations=({v: g['Violation'].to_numpy() for v, g in groups.items()}
                        if constrained else None),
            constraints=({v: [d_.report_constraints(r['G'], r['H'])
                              for _, r in g.iterrows()]
                          for v, g in groups.items()} if constrained else None)
        )
        table.to_csv(os.path.join(self.path2, 'cec_table.csv'))
        interi = ['Runs', 'c>1', 'c>0.01', 'c>1e-4']
        fmt = ['.0f' if c in interi else '.1f' if c == 'Feasible (%)' else '.4e'
               for c in table.columns]
        table = table.astype({c: int for c in interi if c in table.columns})
        with open(os.path.join(self.path2, 'cec_table.txt'), 'w') as f:
            f.write(tabulate(table, headers='keys', tablefmt='grid',
                             floatfmt=['', *fmt]))

        # the best solution each run found, as the table reports it: the last
        # population's best is worse wherever the replacement is not elitist
        distrib1, distrib2 = (groups[v].sort_values('Run')['Raw'].to_numpy()
                              for v in (self.v1, self.v2))
        M, p_val = wilcoxon(distrib1, distrib2)
        eff = a12(distrib2, distrib1)
        size = ('negligible' if abs(eff - 0.5) < 0.06 else
                'small' if abs(eff - 0.5) < 0.14 else
                'medium' if abs(eff - 0.5) < 0.21 else 'large')
        text = (f"\n--- Wilcoxon signed-rank test (paired: same seed per run) ---"
                f"\nStatistic = {M}\np-value = {p_val}"
                f"\nVargha-Delaney A12 = {eff:.4f} ({size}); "
                f"above 0.5 favours {self.version2}"
                f"\nRuns = {len(distrib1)}"
                f"\nNote: one test per problem. Across a campaign, correct for"
                f" multiple comparisons - campaign/collect.py applies Holm.\n")
        with open(os.path.join(self.path2, 'summary.txt'), 'a') as f:
            f.write(text)

    def _report_multi(self, pha):
        '''Fronts, a test per metric, and feasibility, for several.'''
        fronts = pha.extract_fronts()

        metrics = d_.MOPerformanceMetrics(
            fronts,
            self.ref_front,
            ref_points=self.ref_points,
            feasible=pha.feasible_runs()
        )

        distribs1 = metrics.get_distributions(self.v1)
        distribs2 = metrics.get_distributions(self.v2)

        metrics.save_markdown(
            self.path2,
            'summary.txt'
        )
        metrics.df.to_csv(os.path.join(self.path2, 'mo_table.csv'))

        pha.plot_scatterplot(
            distribs1,
            distribs2,
            self.path2,
            'scatter.png'
        )

        for metric in distribs1.keys():
            a = np.asarray(distribs1[metric], float)
            b = np.asarray(distribs2[metric], float)
            if a.size != b.size:
                warn(f"Skipping Wilcoxon for '{metric}': {self.v1} has "
                     f'{a.size} runs and {self.v2} has {b.size}.')
                continue
            keep = np.isfinite(a) & np.isfinite(b)
            distrib1, distrib2 = a[keep], b[keep]
            if distrib1.size < 2:
                warn(f"Skipping Wilcoxon for '{metric}': "
                     f'{int(keep.sum())} usable pairs out of {a.size}.')
                continue

            M, p_val = wilcoxon(distrib1, distrib2)
            lower_better = LOWER_IS_BETTER.get(str(metric), True)
            eff = (a12(distrib2, distrib1) if lower_better
                   else a12(distrib1, distrib2))
            direction = 'lower is better' if lower_better else 'higher is better'
            text = (f"\n--- Wilcoxon signed-rank test - {metric} "
                    f"(paired: same seed per run) ---\nStatistic = {M}"
                    f"\np-value = {p_val}\nVargha-Delaney A12 = {eff:.4f}"
                    f" (above 0.5 favours {self.version2}; {metric}: "
                    f"{direction})\nPairs = {int(keep.sum())} of {a.size}"
                    ' runs\n')
            with open(os.path.join(self.path2, 'summary.txt'), 'a') as f:
                f.write(text)

        feas = pha.feasible_runs()
        lines = ['\n--- Feasibility ---']
        for v in (self.v1, self.v2):
            runs = feas.get(v, [])
            if runs:
                lines.append(f'{v}: {100 * sum(runs) / len(runs):.1f}% of '
                             f'{len(runs)} runs ended feasible')
        with open(os.path.join(self.path2, 'summary.txt'), 'a') as f:
            f.write('\n'.join(lines) + '\n')
