# deapsleep2

Dropout-inspired operators for evolutionary algorithms, built on DEAP: Individual
Dropout (IDrop), Population Dropout (PDrop), the exemption of individuals from IDrop
and their combinations (I&PDrop1-3), for a real-coded GA and NSGA-II. The repository
holds the package, the experiment campaign and the analysis scripts of the paper. The
package also contains optimizers and benchmark suites that the paper does not use
(CMA-ES, DE, the L-SHADE family, RDE, CEC 2017, the CEC 2020 real-world problems).

## Installation

With Python 3.11:

    pip install --no-deps -r requirements.txt
    pip install --no-deps -e .

`campaign/00_setup.sbatch` builds the same environment on a SLURM cluster.

## Reproducing the paper

The experiment is a set of manifests in `campaign/manifest/`, one line per cell
(problem, size, configuration and budget). `campaign/README.md` explains how to make a
manifest and run it on SLURM, for instance:

    python campaign/make_manifest.py --paper standard fes --out campaign/manifest/paper-standard-fes
    DEAPSLEEP_RESULTS=$HOME/deapsleep2-results-paper-standard-fes \
        ./campaign/submit.sh paper --manifest campaign/manifest/paper-standard-fes

The manifests of the paper:

- `paper-standard-fes`, `paper-standard-gens` - every cell, at an equal number of
  evaluations and at an equal number of generations: `paper.tsv` runs them (30 runs
  each, seeds 42 to 71) and `comparisons.tsv` compares each configuration with the
  baseline.
- `fbias-fes`, `fbias-gens` - the BBOB cells of I&PDrop2 and I&PDrop3 run again with
  the offset f* kept out of the 1/pi correction (`--f_bias`); the paper uses them in
  place of the first runs. The BBOB problem files now set `f_bias`, so
  `paper-standard-*` gives these cells directly; in the other cells the offset changes
  nothing.
- `recompare-*` - the comparisons alone, run again on the same runs (`recompare-fes`,
  `recompare-gens` for the first runs, `recompare-fbias-*` for the reruns).
- `xpl`, `xpl-fes` - the cells run again with the diversity logged (`--log_div`), from
  which the exploration (XPL%) is measured.
- `paper-paper-fes`, `paper-paper-gens` - the same cells with the GA configuration of
  the original study.

The analysis reads the results folders; each script describes its options with
`--help`:

- `campaign/paper_verdicts.py` - the verdict of every configuration, problem and size:
  paired Wilcoxon tests, Benjamini-Hochberg correction and A12.
- `campaign/traces.py --paper`, `campaign/paper_hv.py`, `campaign/paper_xpl.py` - the
  error trajectories and the fronts, the hypervolume and IGD, and XPL%. They read the
  runs where they are, on the cluster.
- `campaign/paper_figures.py` - the figures and LaTeX tables of the paper.
- `campaign/paper_export.py` (`campaign/paper_export.sbatch` on SLURM) - every run as
  plain files, checked against the tables.
- `campaign/paper_supplementary.py` - the supplementary materials.
