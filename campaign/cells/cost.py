MEASURED = {'ga': 1.00, 'de': 1.73, 'lshade': 1.14, 'nlshade-rsp': 1.18,
            'lsrtde': 2.35, 'rdex': 2.16, 'rde26': 2.10, 'cmaes': 0.86} # on rastrigin, 30 D

SEC_PER_10K = 2.4

# Set from the cluster, not from the estimate. The estimate gets the median about
# right and says nothing of the tail: on the first campaign the cells that
# finished took, median and longest, bound 0:23 and 1:50, constrained 0:28 and
# 2:00, multi 0:19 and 0:57, reference 2:36 and 2:56 - and 46 constrained, 58
# multi and 24 reference cells were killed at limits of 2, 1 and 3 hours.
TIME_LIMITS = {'bound': 6 * 3600, 'constrained': 12 * 3600, 'multi': 12 * 3600,
               'ablation': 4 * 3600, 'rates': 4 * 3600,
               'estimator': 6 * 3600, 'reference': 24 * 3600, 'comparisons': 1800,
               # measured on a laptop at 1000 generations of 200: 25 minutes a cell on
               # a single-objective problem, 45 on ZDT, IDrop a quarter longer
               'paper': 8 * 3600}
